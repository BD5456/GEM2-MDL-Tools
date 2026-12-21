"""Deform roles and export recovery for the standard native human rig."""
import json

from .native_rig_contract import BONE_SOURCE_KEY, bone_sources


# Identify the native rig by its stored hierarchy, not a mesh filename or
# the presence of a bone called "body". Custom branches may extend this rig.
_HUMAN_CHAIN = {
    'basis': '', 'body': 'basis',
    'ik_leftright': 'body', 'ik_updown': 'ik_leftright', 'head': 'ik_updown',
}
_HELPERS = {
    'basis': ('', 'body'),
    'placement': ('body', 'body'),
    'skin': ('basis', 'ik_updown'),
    'foresight2rot': ('basis', 'ik_updown'),
    'visor': ('head', 'head'),
    'gun_back': ('ik_updown', 'ik_updown'),
    'bone03': ('foot2r', 'foot2r'),
    'bone05': ('foot3r', 'foot3r'),
    'bone06': ('foot2l', 'foot2l'),
    'bone07': ('foot3l', 'foot3l'),
    'em3': ('right_hand', 'palm1r'),
}
_SOCKETS = {'visor', 'gun_back', 'left_hand', 'right_hand', 'em3'}
for _side, _label in (('l', 'left'), ('r', 'right')):
    _HUMAN_CHAIN.update({
        'foot1' + _side: 'body', 'foot2' + _side: 'foot1' + _side,
        'foot3' + _side: 'foot2' + _side, 'clavicle_' + _label: 'ik_updown',
        'hand1' + _side: 'clavicle_' + _label, 'hand2' + _side: 'hand1' + _side,
        'hand_rot1' + _side: 'hand2' + _side, 'palm1' + _side: 'hand_rot1' + _side,
    })
    _HELPERS['hand3' + _side] = ('hand2' + _side, 'palm1' + _side)
    _HELPERS[_label + '_hand'] = ('hand2' + _side, 'palm1' + _side)


def helper_targets(armature):
    """Use native identities for renamed bones; leave repurposed branches alone."""
    if armature is None or not armature.get('gem2_mdl_path'):
        return {}
    try:
        parents = json.loads(armature.get('gem2_parents', '{}'))
    except (TypeError, ValueError):
        return {}
    if not isinstance(parents, dict) or any(
            parents.get(name) != parent for name, parent in _HUMAN_CHAIN.items()):
        return {}
    sources = bone_sources(armature)
    names = {name: live for live, name in sources.items()}
    result = {}
    for helper, (parent, target) in _HELPERS.items():
        if parents.get(helper) != parent or target not in names:
            continue
        live = names.get(helper, helper)
        bone = armature.data.bones.get(live)
        if bone is not None:
            current_parent = sources.get(bone.parent.name) if bone.parent else ''
            if current_parent != parent or sources.get(live) != helper:
                continue
        result[live] = names[target]
    return result


def configure_imported_deform(armature, meshes=()):
    """Keep helpers out of auto weights unless a loaded part actually uses them."""
    helpers = helper_targets(armature)
    if not helpers:
        return
    bound = set()
    for mesh in meshes:
        groups = {group.index: group.name for group in mesh.vertex_groups
                  if group.name in helpers and group.name not in bound}
        if groups:
            bound.update(groups[item.group] for vertex in mesh.data.vertices
                         for item in vertex.groups if item.group in groups and item.weight > 1e-6)
    for name in helpers:
        bone = armature.data.bones.get(name)
        if bone is not None:
            bone.use_deform = name in bound


def body_targets(obj, armature, targets=None):
    from .vehicle_io import RIGID_MOD_KEY, VOL_KEY, PRIMITIVE_VOL_KEY
    if (obj.get(RIGID_MOD_KEY) or obj.get(VOL_KEY) or obj.get(PRIMITIVE_VOL_KEY)
            or (obj.parent_type == 'BONE' and obj.parent == armature)
            or obj.get('gem2_preserve_helper_weights')):
        return {}
    return helper_targets(armature) if targets is None else targets


def remap_row(row, targets):
    result = {}
    for name, weight in row.items():
        target = targets.get(name, name)
        result[target] = result.get(target, 0.) + weight
    return result


def _socket_islands(mesh, rows, sockets):
    """Find detached surfaces weighted solely to helpers for one hand."""
    palms = {}
    for index, row in rows.items():
        targets = {sockets.get(name) for name in row}
        if len(targets) == 1 and None not in targets:
            palms[index] = targets.pop()
    if not any(len(rows[index]) > 1 for index in palms):
        return

    # PLY splits seams by UV and normal. Coincident records with the same
    # weights share a point for adjacency; the exported mesh keeps its seams.
    points, samples = {}, {}
    for index, row in rows.items():
        key = tuple(mesh.vertices[index].co), tuple(sorted(row.items()))
        records = points.setdefault(key, [])
        records.append(index)
        samples[index] = records
    neighbors = {records[0]: set() for records in points.values() if records[0] in palms}
    for edge in mesh.edges:
        a, b = edge.vertices
        if edge.is_loose or a not in samples or b not in samples:
            continue
        a, b = samples[a][0], samples[b][0]
        if a in neighbors:
            neighbors[a].add(b)
        if b in neighbors:
            neighbors[b].add(a)
    pending = set(neighbors)
    while pending:
        first = pending.pop()
        palm = palms[first]
        island = [first]
        detached = True
        for index in island:
            for neighbor in neighbors[index]:
                if palms.get(neighbor) != palm:
                    detached = False
                elif neighbor in pending:
                    pending.remove(neighbor)
                    island.append(neighbor)
        if detached and any(len(rows[index]) > 1 for index in island):
            yield [samples[index] for index in island]


def _socket_surface_weights(obj, armature, rows, targets):
    """Recover off-hand islands using weight support from the same mesh."""
    from mathutils.kdtree import KDTree

    live = {source: name for name, source in bone_sources(armature).items()}
    palms = {live.get('palm1l'), live.get('palm1r')}
    sockets = {name: palm for name, palm in targets.items() if palm in palms}
    islands = list(_socket_islands(obj.data, rows, sockets))
    if not islands:
        return {}
    donors = {index: remap_row(row, targets) for index, row in rows.items()
              if row and not sockets.keys() & row.keys()}
    torso_legs = {live[source] for source in live.keys() & _HUMAN_CHAIN.keys()
                  if source == 'body' or source.startswith(('ik_', 'foot'))}
    body_rows = {index: {name: weight for name, weight in row.items() if name in torso_legs}
                 for index, row in donors.items() if max(row, key=row.get) in torso_legs}
    if not body_rows:
        return {}

    vertices = obj.data.vertices

    def tree(indices):
        result = KDTree(len(indices))
        for index in indices:
            result.insert(vertices[index].co, index)
        result.balance()
        return result

    closest, body = tree(donors), tree(body_rows)
    solved = {}
    for points in islands:
        # A belt or thigh piece can lie beside the wrist in the bind pose.
        # Classify the whole surface so part of it cannot follow the hand.
        nearby = [closest.find(vertices[records[0]].co)[1] for records in points]
        if sum(index in body_rows for index in nearby) * 2 <= len(points):
            continue
        for records in points:
            _, index, _ = body.find(vertices[records[0]].co)
            solved.update(dict.fromkeys(records, body_rows[index]))
    return solved


def weight_repairs(source, obj, armature, targets=None):
    """Plan moves of positive helper contributions on rendered vertices only."""
    targets = body_targets(source, armature, targets)
    if not targets or not any(group.name in targets for group in obj.vertex_groups):
        return []
    names = {group.index: group.name for group in obj.vertex_groups
             if group.name in armature.data.bones or group.name in targets}
    used = {index for face in obj.data.polygons for index in face.vertices}
    rows = {index: {names[item.group]: float(item.weight) for item in obj.data.vertices[index].groups
                   if item.group in names and item.weight > 1e-6} for index in sorted(used)}
    used_names = {name for row in rows.values() for name in row}
    if len(used_names) == 1:
        name = next(iter(used_names))
        bone = armature.data.bones.get(name)
        if bone and bone.get(BONE_SOURCE_KEY, name) in _SOCKETS:
            return []  # An entire part rigidly bound to an equipment socket.
    surface = _socket_surface_weights(obj, armature, rows, targets) if used_names & targets.keys() else {}
    return [(index, moved, surface[index] if index in surface else remap_row(row, targets))
            for index, row in rows.items() if (moved := targets.keys() & row.keys())]


def apply_weight_repairs(source, obj, changes):
    """Apply only to an owned export mesh. Do not delete groups or topology."""
    if not changes:
        return None
    groups = {group.name: group for group in obj.vertex_groups}
    moved_names = set()
    for index, moved, row in changes:
        moved_names.update(moved)
        for name in moved:
            groups[name].remove([index])
        total = sum(row.values())
        for name, weight in row.items():
            if name not in groups:
                groups[name] = obj.vertex_groups.new(name=name)
            groups[name].add([index], weight / total, 'REPLACE')
    report = {'object': source.name, 'binding_recovery': 'human_weights',
              'human_vertices': len(changes), 'bones': sorted(moved_names)}
    print('[export-recovery]', report)
    return report
