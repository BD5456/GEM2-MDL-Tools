"""Pure, scoped MDL commands shared by discovery, skeleton and collision reads.

Offsets remain in the original document. Only declarations in their native
scope are interpreted; an editor/property block is not a skeleton or mesh.
"""
import math
import re

from .engine_text import blocks, command


NUMBER = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\Z')
IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\Z')


def direct_commands(node, kind):
    return [child for child in node['children']
            if child['close'] == '}' and command(child) == kind.casefold()]


def quoted_argument(text, node, index=1):
    if len(node['values']) <= index:
        return None
    value, start, end = node['values'][index]
    return value if text[start:start + 1] == '"' and text[end - 1:end] == '"' else None


def numeric_values(text, node, count, label):
    counts = (count,) if isinstance(count, int) else tuple(count)
    tokens = node['values'][1:]
    if len(tokens) not in counts or node['children']:
        raise ValueError('%s requires %s numeric values, found %d'
                         % (label, '/'.join(map(str, counts)), len(tokens)))
    values = []
    for token, start, _end in tokens:
        if text[start:start + 1] == '"' or NUMBER.fullmatch(token) is None:
            raise ValueError('%s contains invalid numeric value %r' % (label, token))
        value = float(token)
        if not math.isfinite(value):
            raise ValueError('%s contains a non-finite numeric value %r' % (label, token))
        values.append(value)
    return values


def numeric_field(text, node, kind, count, label, *, repeated_identical=False):
    fields = direct_commands(node, kind)
    if not fields:
        return None
    values = [numeric_values(text, field, count, label + ' ' + kind) for field in fields]
    if len(values) > 1 and not (repeated_identical and all(value == values[0] for value in values)):
        raise ValueError('%s has multiple conflicting %s declarations' % (label, kind))
    return values[0]


def node_transform(text, node, label='MDL node'):
    matrix = numeric_field(text, node, 'matrix34', 12, label)
    orientation = numeric_field(text, node, 'orientation', 9, label)
    position = numeric_field(text, node, 'position', 3, label)
    return {
        'matrix': [matrix[index:index + 3] for index in range(0, 12, 3)] if matrix is not None else None,
        'orientation': [orientation[index:index + 3] for index in range(0, 9, 3)] if orientation is not None else None,
        'position': tuple(position) if position is not None else None,
    }


def bone_header(text, node):
    if node['close'] != '}' or command(node) != 'bone':
        return None
    values = node['values']
    if len(values) == 2:
        name = quoted_argument(text, node)
        kind = ''
    elif len(values) == 3 and IDENTIFIER.fullmatch(values[1][0]):
        # A quoted word is a name, not a joint type.
        if text[values[1][1]:values[1][1] + 1] == '"':
            return None
        name = quoted_argument(text, node, 2)
        kind = values[1][0].casefold()
    else:
        return None
    return (name, kind) if name else None


def skeleton_block(nodes):
    skeletons = [node for node in nodes if node['close'] == '}' and command(node) == 'skeleton']
    if len(skeletons) > 1:
        raise ValueError('MDL contains multiple top-level Skeleton declarations')
    return skeletons[0] if skeletons else None


def bone_blocks(text, nodes=None, *, allow_root_bones=False):
    nodes = blocks(text) if nodes is None else nodes
    skeleton = skeleton_block(nodes)
    roots = skeleton['children'] if skeleton else (nodes if allow_root_bones else [])

    def walk(children):
        for node in children:
            if bone_header(text, node) is None:
                continue
            yield node
            yield from walk(node['children'])

    yield from walk(roots)


def find_bone_block(text, name, label='MDL bone'):
    matches = [node for node in bone_blocks(text, allow_root_bones=True)
               if bone_header(text, node)[0] == name]
    if len(matches) != 1:
        raise RuntimeError('Expected exactly one %s %r, found %d' % (label, name, len(matches)))
    return matches[0]


def lod_view_blocks(node):
    # Vanilla GOH/MOWAS2 LOD items are direct VolumeView/Off/SpriteView
    # commands. A VolumeView buried in Properties is not an LOD item.
    return direct_commands(node, 'volumeview')


def primary_lod_view(node):
    for child in node['children']:
        if child['close'] != '}':
            continue
        kind = command(child)
        if kind == 'volumeview':
            return child
        if kind in {'off', 'spriteview'}:
            return None  # Never substitute a lower PLY for a non-PLY primary.
    return None


def render_view_blocks(node, *, primary_only=False):
    direct = direct_commands(node, 'volumeview')
    lods = direct_commands(node, 'lodview')
    if primary_only:
        # Keep the existing direct-family priority. All independent LOD groups
        # contribute their primary when the bone has no direct render family.
        return direct or [primary for lod in lods if (primary := primary_lod_view(lod)) is not None]
    result = []
    for child in node['children']:
        if child in direct:
            result.append(child)
        elif child in lods:
            result.extend(lod_view_blocks(child))
    return result


def render_view_instances(text, reference):
    """Keep the native occurrence order for one PLY's independent families."""
    from .mdl_resources import normalized_read_reference
    key = normalized_read_reference(reference).casefold()
    result = []
    for owner in bone_blocks(text):
        for view in render_view_blocks(owner, primary_only=True):
            if normalized_read_reference(str(quoted_argument(text, view) or '')).casefold() != key:
                continue
            family = next((child for child in owner['children']
                           if command(child) == 'lodview' and child['start'] <= view['start'] < child['end']), view)
            result.append((owner, view, family))
    return result


def parse_skeleton(text, nodes=None):
    skeleton = skeleton_block(blocks(text) if nodes is None else nodes)
    if skeleton is None:
        return [], None
    seen = {}
    mesh_parent = None

    def signature(node):
        return (tuple(value for value, _start, _end in node['values']),
                tuple(signature(child) for child in node['children']), node['close'])

    def parse_node(node, parent_name=None):
        nonlocal mesh_parent
        header = bone_header(text, node)
        if header is None:
            return None  # Do not promote children of an invalid declaration.
        name, kind = header
        if name in seen:
            previous = seen[name]
            # Stock BAR and sdkfz250 contain an identical non-render helper
            # declared twice under the same parent. One Blender bone is exact
            # for that case; different pivots/parents/render instances are not.
            leaf = not any(direct_commands(node, field) for field in ('bone', 'volumeview', 'lodview'))
            if (leaf and parent_name == previous['parent'] and previous['info'] is not None
                    and signature(node) == signature(previous['node'])):
                previous['info']['duplicate_declarations'] += 1
                return None
            raise ValueError('MDL skeleton contains duplicate bone name %r with conflicting declarations' % name)
        seen[name] = {'parent': parent_name, 'node': node, 'info': None}
        views = [reference for view in render_view_blocks(node)
                 if (reference := quoted_argument(text, view))]
        info = {'name': name, **node_transform(text, node, 'MDL bone %r' % name),
                'children': [], 'has_volumeview': bool(views), 'volume_views': views,
                'bone_type': kind, 'is_revolute': kind == 'revolute',
                'is_prizmatic': kind in {'prizmatic', 'prismatic'}, 'duplicate_declarations': 1}
        seen[name]['info'] = info
        parameters = direct_commands(node, 'parameters')
        info['params'] = quoted_argument(text, parameters[0]) if parameters else None
        # A single limit is a legitimate native declaration. Preserve it as
        # declared; do not invent a symmetric min/max interpretation.
        limits = numeric_field(text, node, 'limits', (1, 2), 'MDL bone %r' % name,
                               repeated_identical=True)
        info['limits'] = tuple(limits) if limits is not None else None
        speed = numeric_field(text, node, 'speed', 1, 'MDL bone %r' % name,
                              repeated_identical=True)
        info['speed'] = speed[0] if speed is not None else None
        if views:
            mesh_parent = name
        for child in node['children']:
            if bone_header(text, child) is not None:
                parsed = parse_node(child, name)
                if parsed is not None:
                    info['children'].append(parsed)
        return info

    roots = []
    for node in skeleton['children']:
        if bone_header(text, node) is not None:
            parsed = parse_node(node)
            if parsed is not None:
                roots.append(parsed)
    return roots, mesh_parent


def render_reference_map(text, *, primary_only=True, validate_skeleton=True):
    nodes = blocks(text)
    if validate_skeleton:
        parse_skeleton(text, nodes)  # Reject corrupt transforms/duplicate ownership.
    result = {}
    for node in bone_blocks(text, nodes):
        name, _kind = bone_header(text, node)
        references = [reference for view in render_view_blocks(node, primary_only=primary_only)
                      if (reference := quoted_argument(text, view))]
        if references:
            # Ownership discovery may inspect an unselected broken model.
            # Retain every reference until its actual import is validated.
            result.setdefault(name, []).extend(references)
    return result


def skeleton_metadata(flat):
    """The same complete joint metadata for MDL and PLY armature builders."""
    metadata = {}
    duplicates = {}
    for name, info in flat.items():
        item = {}
        if info.get('bone_type'):
            item['t'] = info['bone_type']
        if info.get('is_revolute'):
            item['r'] = True
        if info.get('is_prizmatic'):
            item['z'] = True
        if info.get('params'):
            item['p'] = info['params']
        if info.get('limits'):
            item['l'] = list(info['limits'])
        if info.get('speed') is not None:
            item['s'] = info['speed']
        if item:
            metadata[name] = item
        if info.get('duplicate_declarations', 1) > 1:
            duplicates[name] = info['duplicate_declarations']
    return metadata, duplicates


def volume_blocks(text, nodes=None):
    nodes = blocks(text) if nodes is None else nodes
    return [node for node in nodes if node['close'] == '}' and command(node) == 'volume'
            and quoted_argument(text, node)]
