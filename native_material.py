"""Surgical native MTL edits and the matching template MESH flag policy."""
import os
import re

from .engine_text import blocks, code_mask, command
from .mtl_source import effective_alpha_ref, material_blend_mode
from .texture_resources import MATERIAL_TEXTURE_KEYS as TEXTURE_KEYS

_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|[^\s{}]+')


def directives(content):
    """Return only active direct commands inside one material block."""
    material = [node for node in blocks(content) if command(node) == 'material']
    if len(material) != 1:
        raise ValueError('Expected one native MTL material block')
    mask = code_mask(content, strings=True)
    code = ''.join(char if mask[index] or char in '\r\n' else ' '
                   for index, char in enumerate(content))
    result = []
    for child in material[0]['children']:
        key = command(child)
        if not key:
            continue
        # Values of nested options (e.g. {AlphaChannel 0}) belong to the child
        # option, not to the enclosing diffuse command's argument list.
        tokens = [_TOKEN.match(code, start, end)
                  for _value, start, end in child['values'][1:]]
        assert all(token is not None for token in tokens)
        result.append({'key': key, 'span': (child['start'], child['end']),
                       'tokens': tokens, 'code': code})
    return result, material[0]['end'] - 1


def _value(rows, key, fallback):
    for row in rows:
        if row['key'] == key and len(row['tokens']) == 1:
            return row['tokens'][0].group().strip('"')
    return fallback


def alpha_ref(value):
    try:
        value = int(float(value))
    except (TypeError, ValueError, OverflowError):
        value = 127
    return max(0, min(255, value))


def source_settings(content):
    rows, _end = directives(content)
    mode = str(_value(rows, 'blend', 'none')).casefold()
    if mode not in {'none', 'blend', 'test'}:
        mode = 'none'
    material = next(node for node in blocks(content) if command(node) == 'material')
    return mode, alpha_ref(effective_alpha_ref(material))


def texture_references(content):
    """Known direct texture bindings, retaining duplicate/secondary references."""
    rows, _closing = directives(content)
    result = []
    for row in rows:
        if row['key'] in TEXTURE_KEYS and len(row['tokens']) == 1:
            result.append((row['key'], row['tokens'][0].group().strip('"')))
    return result


def matching_native_texture_token(content, role, token):
    """Recover a unique game path from this MTL, not an unrelated texture."""
    basename = token.replace('\\', '/').rsplit('/', 1)[-1].casefold()
    matches = {value for key, value in texture_references(content)
               if key == role and value.startswith('$')
               and value.replace('\\', '/').rsplit('/', 1)[-1].casefold() == basename}
    return next(iter(matches)) if len(matches) == 1 else None


def shader_contract_signature(content):
    """Known imported shader bindings/settings, not comments or unknown fields.

    Native templates support direct sidecar authoring after import. Preserve
    that workflow for encoding/comments and unmodeled commands, but do not mix
    changed known bindings, marker/alpha writes or nested texture options with
    the old Blender material. Command order matters for repeated alpha writes.
    """
    materials = [node for node in blocks(content) if command(node) == 'material']
    if len(materials) != 1:
        raise ValueError('Expected one native MTL material block')
    material = materials[0]
    values = material['values']
    kind = values[1][0].casefold() if len(values) > 1 else 'simple'
    fields = TEXTURE_KEYS | {'blend', 'alpharef', 'alphatocoverage', 'color', 'full_specular'}

    def active(node):
        key = command(node)
        arguments = tuple(value for value, _start, _end in node['values'][1:])
        if key == 'blend':
            arguments = tuple(value.casefold() for value in arguments)
        elif key == 'alpharef':
            arguments = tuple(float(value) for value in arguments)
        elif key == 'color' and kind == 'bump' and len(arguments) == 1:
            arguments = tuple(float(value) for value in arguments[0].split())
        return (key, arguments,
                tuple(active(child) for child in node['children']))

    return kind, tuple(active(child) for child in material['children']
                       if command(child) in fields)


def skip_texture_references(content, bindings):
    """Omit only exact optional bindings whose local files could not be recovered."""
    bindings = set(bindings)
    if not bindings:
        return content
    rows, _closing = directives(content)
    spans = [row['span'] for row in rows if row['key'] in TEXTURE_KEYS
             and len(row['tokens']) == 1
             and (row['key'], row['tokens'][0].group().strip('"')) in bindings]
    for start, end in reversed(spans):
        content = content[:start] + content[end:]
    return content


def patch_texture_references(content, replacements):
    """Relocate exact (role, source-token) bindings without collapsing siblings."""
    rows, _closing = directives(content)
    edits = []
    for row in rows:
        if row['key'] not in TEXTURE_KEYS or len(row['tokens']) != 1:
            continue
        token = row['tokens'][0]
        original = token.group().strip('"')
        value = replacements.get((row['key'], original))
        if value is None or value == original:
            continue
        if not value or any(char in value for char in ('"', '\r', '\n', '\x00')):
            raise ValueError('Invalid native MTL texture token')
        edits.append((*token.span(), '"' + value + '"'))
    for start, end, value in reversed(edits):
        content = content[:start] + value + content[end:]
    return content


def material_alpha_ref(material, content, *, legacy_import=False):
    """Distinguish old parser defaults from real edits to a verified source.

    Pre-snapshot importers stored the first explicit alpharef, or 127; they
    did not model the last Bump color.A write. Only verified legacy documents
    may recover that unedited baseline. New snapshots and bare settings treat
    their current value as explicit, including a deliberate edit back to 127.
    A changed blend mode also retains the user's chosen threshold.
    """
    original, threshold = source_settings(content)
    current = alpha_ref(material.get('gem2_alpha_ref', threshold))
    if (not legacy_import or 'gem2_alpha_ref' not in material
            or material_blend_mode(material, original) != original):
        return current
    node = next(node for node in blocks(content) if command(node) == 'material')
    imported_default = next((child['values'][1][0] for child in node['children']
                             if command(child) == 'alpharef'
                             and len(child['values']) > 1), '127')
    return threshold if current == alpha_ref(imported_default) else current


def material_signature(material, content, *, legacy_import=False):
    original, _threshold = source_settings(content)
    mode = material_blend_mode(material, original)
    return mode, (material_alpha_ref(material, content, legacy_import=legacy_import)
                  if mode == 'test' else None)


def template_mesh_flags(material, flags):
    result = flags
    sidedness = material.get('gem2_two_sided')
    if isinstance(sidedness, bool):
        result = (result & ~1) | int(sidedness)
    original = material.get('gem2_ply_blend_mode')
    if original not in {'none', 'blend', 'test'}:
        # Old saved scenes predate the import snapshot. Read their exact source
        # MTL rather than making an unrelated correction to native source bits.
        path = material.get('gem2_mtl_source') or material.get('gem2_ply_mtl_source')
        if path and os.path.isfile(path):
            from .mdl_resources import read_resource_document
            original = source_settings(read_resource_document(path)[0])[0]
        else:
            original = 'blend' if flags & 2 else 'none'
    mode = material_blend_mode(material, original)
    if mode != original:
        result = (result & ~2) | (2 if mode == 'blend' else 0)
    return result


def patch_mtl(content, material, texture_tokens=None, *, legacy_import=False):
    """Retain unknown commands/comments; update only representable settings."""
    rows, closing = directives(content)
    by_key = {}
    for row in rows:
        by_key.setdefault(row['key'], []).append(row)
    edits, added = [], []
    newline = '\r\n' if '\r\n' in content else '\n'

    def set_value(key, value):
        commands = by_key.get(key, [])
        if not commands:
            added.append(' {' + key + ((' ' + value) if value else '') + '}')
            return
        for row in commands:
            if len(row['tokens']) != 1:
                raise ValueError('Unsupported native MTL command: ' + key)
            token = row['tokens'][0]
            if token.group() != value:
                edits.append((*token.span(), value))

    def set_color_alpha(value):
        material_node = next(node for node in blocks(content) if command(node) == 'material')
        if (len(material_node['values']) < 2
                or material_node['values'][1][0].casefold() != 'bump'):
            return
        for row in by_key.get('color', []):
            if len(row['tokens']) != 1:
                raise ValueError('Unsupported native MTL command: color')
            token = row['tokens'][0]
            spelling = token.group()
            quoted = spelling.startswith('"')
            components = list(re.finditer(r'\S+', spelling[1:-1] if quoted else spelling))
            if len(components) != 4:
                raise ValueError('Unsupported native MTL command: color')
            component = components[3]
            if alpha_ref(component.group()) != value:
                offset = token.start() + int(quoted)
                edits.append((offset + component.start(), offset + component.end(), str(value)))

    original, threshold = source_settings(content)
    mode, active_threshold = material_signature(material, content, legacy_import=legacy_import)
    if mode != original:
        set_value('blend', mode)
        if mode == 'test':
            set_value('alpharef', str(active_threshold))
            set_color_alpha(active_threshold)
            if 'alphatocoverage' not in by_key:
                added.append(' {alphatocoverage}')
        else:
            for key in ('alpharef', 'alphatocoverage'):
                edits.extend((*row['span'], '') for row in by_key.get(key, []))
    elif mode == 'test' and active_threshold != threshold:
        set_value('alpharef', str(active_threshold))
        set_color_alpha(active_threshold)
    for role, token in (texture_tokens or {}).items():
        if role in TEXTURE_KEYS and token:
            if any(char in token for char in ('"', '\r', '\n')):
                raise ValueError('Invalid native MTL texture token')
            set_value(role, '"' + token + '"')
    if added:
        # A source's closing brace may share a line with the last command.
        prefix = '' if closing and content[closing - 1] in '\r\n' else newline
        edits.append((closing, closing, prefix + newline.join(added) + newline))
    for start, end, replacement in sorted(edits, reverse=True):
        content = content[:start] + replacement + content[end:]
    return content
