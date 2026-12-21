"""Read and extend the Chassis TextureScroller used by stock tracked vehicles."""
import os

from .engine_text import blocks, command
from .mdl_resources import read_resource_text, resource_read_path
from .mdl_transform_contract import number


def _entity(nodes):
    return next((n for n in nodes if command(n) in {'game_entity', 'entity', 'actor'}), None)


def _arg(node):
    return node['values'][1][0] if len(node['values']) >= 2 else ''


def _scrollers(nodes, directory=None, scope='entity', seen=None):
    """Follow local includes in their caller's scope. Macro definitions are inert."""
    result = {}
    seen = set() if seen is None else seen
    for node in nodes:
        kind, children = command(node), node['children']
        if kind == 'include' and directory:
            name = _arg(node)
            if not name or name.startswith('%'):
                continue
            try:
                path = resource_read_path(directory, name)
                key = (os.path.normcase(os.path.realpath(path)), scope)
                if key in seen or not os.path.isfile(path):
                    continue
                seen.add(key)
                included = blocks(read_resource_text(path))
                result.update(_scrollers(included, os.path.dirname(path), scope, seen))
            except (OSError, ValueError, RuntimeError):
                continue
        elif kind == 'chassis' and scope == 'entity':
            result.update(_scrollers(children, directory, 'chassis', seen))
        elif kind in {'tank_trace', 'tank_trace_ex'} and scope == 'chassis':
            result.update(l='TrackL', r='TrackR')
        elif kind == 'track' and scope == 'chassis' and _arg(node).casefold() in {'left', 'right'}:
            result.update(_scrollers(children, directory, _arg(node)[0].lower(), seen))
        elif kind == 'texturescroller' and scope in {'l', 'r'}:
            bone = next((_arg(n) for n in children if command(n) == 'bone'), '')
            if bone:
                result[scope] = bone
    return result


def source_mounts(rig):
    from .entity_resources import find_source_entity_def
    mdl = (rig or {}).get('gem2_mdl_path')
    if not mdl or not os.path.isfile(mdl):
        return {}
    try:
        path = find_source_entity_def(os.path.dirname(mdl), mdl, for_import=True,
                                      definition=rig.get('gem2_entity_def_path'))
        if path:
            owner = _entity(blocks(read_resource_text(path)))
            if owner:
                return _scrollers(owner['children'], os.path.dirname(path))
    except (OSError, ValueError, RuntimeError):
        pass
    return {}


def track_settings(meshes, rig):
    from .native_binding_contract import TRACK_SIDE, mesh_bone
    return {side: (mesh_bone(obj, rig), rig.get('gem2_track_length_' + side, 1.0))
            for obj in meshes if rig and (side := obj.get(TRACK_SIDE)) in {'l', 'r'}}


def with_scrollers(text, settings, directory=None):
    """Insert only missing tracks/scrollers, retaining existing tracers and pitch."""
    if not settings:
        return text
    owner = _entity(blocks(text))
    if not owner:
        return text
    existing = _scrollers(owner['children'], directory)
    chassis = [n for n in owner['children'] if command(n) == 'chassis']
    tracks = {_arg(n).casefold(): n for c in chassis for n in c['children'] if command(n) == 'track'}
    newline = '\r\n' if '\r\n' in text else '\n'
    edits, new_tracks = [], []
    for side, (bone, length) in sorted(settings.items()):
        inherited = existing.get(side)
        if inherited and inherited.casefold() == bone.casefold():
            continue
        name = 'left' if side == 'l' else 'right'
        quoted = '"' + bone.replace('\\', '\\\\').replace('"', '\\"') + '"'
        track = tracks.get(name)
        local = next((n for n in reversed(track['children']) if command(n) == 'texturescroller'), None) if track else None
        if local:
            field = next((n for n in local['children'] if command(n) == 'bone'), None)
            if field and len(field['values']) >= 2:
                _old, start, end = field['values'][1]
                edits.append((start, end, quoted))
            else:
                edits.append((local['end'] - 1, local['end'] - 1, ' {Bone ' + quoted + '}'))
            continue
        # An inherited scroller already defines the distance. Override only
        # its target if the view was attached to another bone after setup.
        pitch = '' if inherited else ' {Length ' + number(length) + '}'
        scroller = '{TextureScroller {Bone ' + quoted + '}' + pitch + '}'
        if track and not inherited:
            edits.append((track['end'] - 1, track['end'] - 1, ' ' + scroller))
        else:
            new_tracks.append('\t\t{Track "' + name + '" ' + scroller + '}')
    if new_tracks:
        body = newline.join(new_tracks)
        if chassis:
            index = chassis[-1]['end'] - 1
            edits.append((index, index, newline + body + newline + '\t'))
        else:
            index = owner['end'] - 1
            edits.append((index, index, newline + '\t{Chassis' + newline + body + newline + '\t}' + newline))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    return text
