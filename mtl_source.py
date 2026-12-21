"""Pure, comment-aware MTL parsing and content-based import identities."""
import hashlib
import json
import math

from .engine_text import blocks, command, walk
from .entity_resources import decode_def_bytes
from .export_files import filesystem_path


def material_stem(token):
    """Remove only a terminal MTL extension, never matching directory text."""
    token = str(token)
    return token[:-4] if token.casefold().endswith('.mtl') else token


def material_blend_mode(material, inferred=None):
    """Resolve the same blend policy for Blender and pure native-text editors."""
    explicit = str(material.get('gem2_blend_mode', '') or '').lower()
    if explicit in {'none', 'blend', 'test'}:
        return explicit
    inferred = str(inferred or 'none').lower()
    return inferred if inferred in {'none', 'blend', 'test'} else 'none'


def decode_mtl_bytes(raw):
    """Keep the source codec/BOM for lossless native-material snapshots."""
    if raw.startswith(b'\xef\xbb\xbf'):
        return raw.decode('utf-8-sig'), 'utf-8-sig'
    return decode_def_bytes(raw)


def texture_read_token(token):
    """Recognize a readable filename value, not an output-directory policy.

    Absolute/UNC/sibling/native-root input reads do not create output files.
    Height/lightmap and other unmodeled slots must accept the same explicitly
    authored reads as diffuse/bump, then allocate independent output names.
    """
    value = str(token).replace('\\', '/')
    if not value or any(char in value for char in ('"', '\r', '\n', '\x00')):
        return False
    return bool(value.strip() and (not value.startswith('$') or value[1:].lstrip('/')))


def effective_alpha_ref(material, default=127.0):
    """Read direct alpha writes in engine order, including Bump color.A.

    Bump ``color`` and ``alpharef`` address the same material-parameter field.
    Nested examples and comments do not write it; the last live write wins.
    Simple does not support color, so never reinterpret its unknown commands
    as a supported shader marker or add color when exporting Simple.
    """
    values = material['values']
    bump = len(values) > 1 and values[1][0].casefold() == 'bump'
    result = float(default)
    for child in material['children']:
        key, arguments = command(child), child['values'][1:]
        if key == 'alpharef':
            if len(arguments) != 1:
                raise ValueError('MTL alpharef requires one finite value')
            result = float(arguments[0][0])
        elif key == 'color' and bump:
            if len(arguments) != 1:
                raise ValueError('MTL color requires four finite components')
            components = arguments[0][0].split()
            if len(components) != 4:
                raise ValueError('MTL color requires four finite components')
            components = [float(value) for value in components]
            if not all(math.isfinite(value) for value in components):
                raise ValueError('MTL color components must be finite')
            result = components[3]
        else:
            continue
        if not math.isfinite(result):
            raise ValueError('MTL alpharef must be finite')
    return max(0.0, min(255.0, result))


def parse_mtl_bytes(raw):
    """Read the first live material without classifying comments as syntax.

    Texture paths retain their engine spelling, including Windows slashes.
    Only direct material children are properties; nested examples are not.
    A file without a material returns None before the caller edits any nodes.
    """
    # Match the resource reader: an explicit UTF-8 BOM must not silently fall
    # through to a permissive legacy codec if the declared payload is corrupt.
    text, _encoding = decode_mtl_bytes(raw)
    material = next((node for node in walk(blocks(text))
                     if command(node) == 'material'), None)
    if material is None:
        return None
    values = material['values']
    kind = values[1][0].casefold() if len(values) > 1 else 'simple'
    properties = {}
    for child in material['children']:
        name = command(child)
        if len(child['values']) > 1 and name not in properties:
            properties[name] = child['values'][1][0].strip()
    alpha_ref = effective_alpha_ref(material)
    return {
        'kind': 'bump' if kind == 'bump' else 'simple',
        'diffuse': properties.get('diffuse') or None,
        'bump': properties.get('bump') or None,
        'specular': properties.get('specular') or None,
        'blend_mode': properties.get('blend', 'none').casefold(),
        'alpha_ref': max(0.0, min(255.0, alpha_ref)),
    }


def hash_file(path):
    digest = hashlib.sha256()
    with open(filesystem_path(path), 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def import_signature(raw, textures):
    """Include resolved paths, bytes, and missing state, not just mtimes."""
    identity = {
        'schema': 1,
        'mtl_sha256': hashlib.sha256(raw).hexdigest(),
        'textures': textures,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True,
        ensure_ascii=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def image_signature(path, digest, colorspace):
    return hashlib.sha256(json.dumps([1, path, digest, colorspace],
        ensure_ascii=True, separators=(',', ':')).encode('utf-8')).hexdigest()
