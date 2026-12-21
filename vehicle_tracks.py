"""Set up existing track meshes or build closed belts around a vehicle's wheels."""
from bisect import bisect_right
from math import atan2, ceil, cos, pi, sin
import re
from statistics import median
from typing import NamedTuple

import bpy
from mathutils import Matrix, Vector, geometry

from .equipment_weights import source_rig
from .i18n import _
from .native_binding_contract import ARMATURE_KEY, MESH_KEY, TRACK_SIDE, model_meshes, model_root, resolve_root_armature
from .native_parts import set_bone_parameters
from .vehicle_io import BONE_KEY, RIGID_MOD_KEY, SKIN_MOD_KEY, is_collision_volume


_WHEEL_RIG = 'gem2_track_wheel_rig'
_WHEEL_SIDE = 'gem2_track_wheel_side'
_DEFAULT_MAT = 'gem2_generated_tread_material'
_WHEEL = re.compile(r'wheel[_. -]*(left|right|l|r)[_. -]*\d*$', re.I)
_TRACK = re.compile(r'track[_. -]*(left|right|l|r)$', re.I)


class Wheel(NamedTuple):
    center: Vector
    radius: float
    width: float
    support: str
    obj: bpy.types.Object


def _part_name(obj):
    return re.sub(r'\.\d{3}$', '', obj.name.partition('__')[0])


def _wheel_bone(obj, rig):
    candidates = (_part_name(obj), obj.parent_bone, obj.get(BONE_KEY, ''))
    if rig:
        for name in candidates:
            if name in rig.data.bones and _WHEEL.fullmatch(name):
                return name
    return next((name for name in candidates if _WHEEL.fullmatch(name)), '')


def _side(name, pattern):
    match = pattern.fullmatch(name)
    return match[1][0].lower() if match else ''


def _axial(point, axis):
    # (vehicle forward, left, up), measured in the rest frame of the model.
    return point if axis == 'X' else Vector((point.y, -point.x, point.z))


def _from_axial(point, axis):
    x, y, z = point
    return (x, y, z) if axis == 'X' else (-y, x, z)


def _inputs(context, source):
    from .native_lod import is_lod
    active = context.active_object
    root = context.scene.gem2_native_parts.model if source == 'MODEL' else None
    if root is None and active:
        root = active if active.get('gem2_vehicle_root') else model_root(active)
    selected = [obj for obj in context.selected_objects if obj.type == 'MESH'
                and not is_collision_volume(obj) and not is_lod(obj)]
    rig = resolve_root_armature(root) if root else source_rig(active) or (active or {}).get(_WHEEL_RIG)
    if source in {'SELECTED', 'EXISTING'}:
        rigs = set()
        for obj in selected:
            owner = source_rig(obj)
            if source == 'EXISTING' and owner is None:
                owner = obj.parent if obj.parent and obj.parent.type == 'ARMATURE' else obj.get(ARMATURE_KEY)
            rigs.add(owner or obj.get(_WHEEL_RIG))
        rigs.discard(None)
        rigs.update(obj for obj in context.selected_objects if obj.type == 'ARMATURE')
        parents = {obj.parent for obj in selected}
        if not rigs and len(parents) == 1 and None not in parents:
            siblings = next(iter(parents)).children
            rigs.update(obj[_WHEEL_RIG] for obj in siblings if obj.get(_WHEEL_RIG))
            if source == 'EXISTING':
                rigs.update(obj for obj in siblings if obj.type == 'ARMATURE')
        if len(rigs) > 1:
            raise ValueError(_('parts.track.mixed'))
        rig = next(iter(rigs), None)
        if source == 'EXISTING' and rig is None:
            root = root or context.scene.gem2_native_parts.model
            rig = resolve_root_armature(root) if root else None
        root = model_root(rig) if rig else root
    if root:
        members = model_meshes(root)
    elif rig:
        members = [obj for obj in context.scene.objects if obj.type == 'MESH'
                   and (source_rig(obj) == rig or obj.get(_WHEEL_RIG) == rig)]
    else:
        members = selected
    members = [obj for obj in members if not is_collision_volume(obj) and not is_lod(obj)]
    wheels = selected if source in {'SELECTED', 'EXISTING'} else [
        obj for obj in members if _wheel_bone(obj, rig) or (rig and obj.get(_WHEEL_RIG) == rig)]
    if not wheels:
        raise ValueError(_('parts.track.no_mesh' if source == 'EXISTING' else 'parts.track.no_wheels'))
    parent = wheels[0].parent if all(obj.parent == wheels[0].parent for obj in wheels) else None
    if rig is None and parent is not None and root is None:
        members = [obj for obj in parent.children if obj.type == 'MESH'
                   and not is_collision_volume(obj) and not is_lod(obj)]
    frame = (rig.matrix_world.copy() if rig else
             parent.matrix_world.copy() if parent else Matrix.Identity(4))
    return rig, root or parent, members, wheels, frame


def _measure(context, objects, rig, frame, axis, side):
    inverse = frame.inverted()
    graph = context.evaluated_depsgraph_get()
    rows = []
    for obj in objects:
        name = _wheel_bone(obj, rig)
        label = _side(name, _WHEEL) or (obj.get(_WHEEL_SIDE, '') if rig and obj.get(_WHEEL_RIG) == rig else '')
        if side != 'BOTH' and label and label != side:
            continue
        ev = obj.evaluated_get(graph)
        transform = inverse @ ev.matrix_world
        points = [_axial(transform @ vertex.co, axis) for vertex in ev.data.vertices]
        if not points:
            continue
        lo, hi = (Vector([fn(p[i] for p in points) for i in range(3)]) for fn in (min, max))
        size = hi - lo
        radius = max(size.x, size.z) * 0.5
        if radius <= 1e-7:
            continue
        bone = rig.data.bones.get(name) if rig else None
        if not bone and rig:
            bone = rig.data.bones.get(obj.parent_bone or obj.get(BONE_KEY, ''))
            if bone is None:
                groups = [g.name for g in obj.vertex_groups if g.name in rig.data.bones]
                if len(groups) == 1:
                    bone = rig.data.bones[groups[0]]
        support = ''
        while bone is not None:
            if bone.name.lower().startswith(('susp', 'bogie', 'balancer', 'rocker')):
                support = bone.name
                break
            bone = bone.parent
        rows.append((label, Wheel((hi + lo) * 0.5, radius, size.y, support, obj)))
    sides = ('l', 'r') if side == 'BOTH' else (side,)
    result = {s: [] for s in sides}
    split = 0.
    high_side = 'l'
    if side == 'BOTH' and any(not s for s, _wheel in rows):
        lateral = sorted(wheel.center.y for _s, wheel in rows)
        if len(lateral) < 4:
            raise ValueError(_('parts.track.choose_sides'))
        index = max(range(1, len(lateral)), key=lambda i: lateral[i] - lateral[i - 1])
        if min(index, len(lateral) - index) < 2 or lateral[index] - lateral[index - 1] <= 1e-6:
            raise ValueError(_('parts.track.choose_sides'))
        split = (lateral[index] + lateral[index - 1]) * 0.5
        # A native rig may use the opposite lateral sign to a Blender vehicle.
        votes = [label if wheel.center.y > split else ('r' if label == 'l' else 'l')
                 for label, wheel in rows if label]
        if votes and votes.count('r') > votes.count('l'):
            high_side = 'r'
    low_side = 'r' if high_side == 'l' else 'l'
    for label, wheel in rows:
        dest = label or ((high_side if wheel.center.y > split else low_side) if side == 'BOTH' else side)
        result[dest].append(wheel)
    for s, wheels in result.items():
        if len(wheels) < 2 or max(w.center.x for w in wheels) - min(w.center.x for w in wheels) < 1e-6:
            raise ValueError(_('parts.track.two_wheels', side=_('parts.track.' + s)))
    return result


def _belt(wheels, axis, width, thickness, repeats, body, mount):
    width = width or max(wheel.width for wheel in wheels) or median(w.radius for w in wheels)
    thickness = thickness or median(w.radius for w in wheels) * 0.14
    mid = median(w.center.y for w in wheels)
    # Circumscribed circles keep even the straight chord between samples clear of a wheel.
    steps = 48
    points = []
    for wheel in wheels:
        outer = (wheel.radius + thickness * 0.6) / cos(pi / steps)
        points.extend(Vector((wheel.center.x + outer * cos(2*pi*i/steps),
                              wheel.center.z + outer * sin(2*pi*i/steps))) for i in range(steps))
    hull = [points[i] for i in geometry.convex_hull_2d(points)]
    if sum(p.x*q.y - q.x*p.y for p, q in zip(hull, hull[1:] + hull[:1])) < 0:
        hull.reverse()
    path, distances = [], []
    length = 0.
    step = median(w.radius for w in wheels) * 0.45
    for a, b in zip(hull, hull[1:] + hull[:1]):
        span = (b - a).length
        if span <= 1e-7:
            continue
        subdivisions = max(1, ceil(span / step))
        for i in range(subdivisions):
            path.append(a.lerp(b, i / subdivisions))
            distances.append(length + span * i / subdivisions)
        length += span
    distances.append(length)
    anchors = {w.center.x: w.support for w in wheels if w.support}
    fixed = body if anchors else mount
    anchors[min(w.center.x for w in wheels)] = fixed
    anchors[max(w.center.x for w in wheels)] = fixed
    xs = sorted(anchors)
    vertices, faces, uvs, weights = [], [], [], []
    for i, point in enumerate(path):
        next_i = (i + 1) % len(path)
        before = (point - path[i-1]).normalized()
        after = (path[next_i] - point).normalized()
        tangent = (before + after).normalized()
        normal = Vector((tangent.y, -tangent.x))
        amount = (thickness * 0.5) / tangent.dot(before)
        groups = {fixed: 1.}
        if normal.y < -0.35 and xs[0] < point.x < xs[-1]:
            j = bisect_right(xs, point.x) - 1
            a, b = xs[j:j+2]
            second = (point.x - a) / (b - a)
            groups = ({anchors[a]: 1.} if anchors[a] == anchors[b] else
                      {anchors[a]: 1. - second, anchors[b]: second})
        weights.append(groups)
        for radial, lateral in ((1, -1), (1, 1), (-1, 1), (-1, -1)):
            off = point + normal * (amount * radial)
            vertices.append(_from_axial((off.x, mid + lateral * width / 2, off.y), axis))
        v0, v1 = (d / length * repeats for d in distances[i:i+2])
        for edge in range(4):
            other = (edge + 1) % 4
            faces.append((4*i+edge, 4*i+other, 4*next_i+other, 4*next_i+edge))
            u = 1. if edge % 2 == 0 else min(1., thickness / width)
            uvs.extend(((0., v0), (u, v0), (u, v1), (0., v1)))
    return vertices, faces, uvs, weights


def _track_material(mat):
    if mat is None:
        mat = next((m for m in bpy.data.materials if m.get(_DEFAULT_MAT)), None)
    if mat:
        if mat.get(_DEFAULT_MAT) == 1:
            # 1.3.213 could pack the tread and then fail before connecting its color.
            tree = mat.node_tree
            if tree and len(tree.nodes) == 3 and len(tree.links) == 1:
                shader = tree.links[0].from_node
                image_node = next((n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image
                                   and n.image.name.startswith('GEM2_track_tread.png')), None)
                if (shader.type == 'BSDF_PRINCIPLED' and tree.links[0].to_node.type == 'OUTPUT_MATERIAL'
                        and image_node and image_node.image.packed_file):
                    tree.links.new(image_node.outputs['Color'], shader.inputs['Base Color'])
            mat[_DEFAULT_MAT] = 2
        return mat
    mat = bpy.data.materials.new('GEM2 Track')
    mat.use_nodes = True
    image = bpy.data.images.new('GEM2_track_tread.png', width=64, height=96, alpha=False)
    pixels = []
    for y in range(96):
        for x in range(64):
            bar = (y + int(abs(x-31.5) / 4)) % 24
            value = 0.5 if 2 <= bar <= 5 else 0.16
            if min(x, 63-x) < 5:
                value = 0.32 if y % 24 > 4 else 0.2
            pixels.extend((value, value, value, 1.))
    image.pixels.foreach_set(pixels)
    image.pack()
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    shader = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    tree.links.new(node.outputs['Color'], shader.inputs['Base Color'])
    mat[_DEFAULT_MAT] = 2
    return mat


def _mount(rig, side, configured):
    if side in configured:
        name = configured[side]
        return next((b.name for b in rig.data.bones if b.name.casefold() == name.casefold()), name)
    if rig:
        from .native_rig_contract import live_bone_name
        for bone in rig.data.bones:
            if _side(bone.name, _TRACK) == side:
                return bone.name
        original = live_bone_name(rig, 'track' + side)
        if original in rig.data.bones:
            return original
    return 'track' + side


def _new_rig(context, parent, frame):
    rig = bpy.data.objects.new('Track Rig', bpy.data.armatures.new('Track Rig'))
    (parent.users_collection[0] if parent else context.collection).objects.link(rig)
    rig.parent = parent
    rig.matrix_world = frame
    return rig


def _body(rig):
    if rig and rig.data.bones and 'body' not in rig.data.bones:
        return next(b.name for b in rig.data.bones if b.parent is None)
    return 'body'


def _ensure_bones(context, rig, body, mounts, anchors):
    missing = [s for s in mounts if mounts[s] not in rig.data.bones]
    if body not in rig.data.bones or missing:
        from .import_transaction import restore_selection
        selected, active = list(context.selected_objects), context.active_object
        try:
            for obj in selected:
                obj.select_set(False)
            rig.select_set(True)
            context.view_layer.objects.active = rig
            bpy.ops.object.mode_set(mode='EDIT')
            bones = rig.data.edit_bones
            if body not in bones:
                bone = bones.new(body)
                bone.tail = (0., 1., 0.)
            for s in missing:
                bone = bones.new(mounts[s])
                center, length = anchors[s]
                bone.head = center
                bone.tail = bone.head + Vector((0., length, 0.))
                bone.parent = bones.get('wheels'+s) or bones[body]
        finally:
            if rig.mode == 'EDIT':
                bpy.ops.object.mode_set(mode='OBJECT')
            restore_selection(selected, active)
    for s, name in mounts.items():
        set_bone_parameters(rig, name, role='trackleft' if s == 'l' else 'trackright')


def _existing(members, side):
    marked = [o for o in members if o.get(TRACK_SIDE) == side]
    candidates = marked or [o for o in members if
        (_side(_part_name(o), _TRACK) or _side(o.get(BONE_KEY, ''), _TRACK)) == side]
    if len(candidates) > 1:
        raise ValueError(_('parts.track.ambiguous', names=', '.join(o.name for o in candidates)))
    return candidates[0] if candidates else None


def _belt_uv(obj, transform, axis, repeats):
    """Only unwrap a belt that has no UVs. Put the seam on a polygon boundary."""
    points = [_axial(transform @ v.co, axis) for v in obj.data.vertices]
    lo, hi = (Vector([fn(p[i] for p in points) for i in range(3)]) for fn in (min, max))
    center, span = (lo + hi) * .5, hi - lo
    uv = [((p.y - lo.y) / max(span.y, 1e-8),
           atan2((p.z - center.z) / max(span.z, 1e-8),
                 (p.x - center.x) / max(span.x, 1e-8)) / (2 * pi) + .5) for p in points]
    layer = obj.data.uv_layers.new(name='UVMap')
    for face in obj.data.polygons:
        coords = [uv[i] for i in face.vertices]
        cross = max(v for u, v in coords) - min(v for u, v in coords) > .5
        for index, (u, v) in zip(face.loop_indices, coords):
            layer.uv[index].vector = (u, (v + (cross and v < .5)) * repeats)


def setup_existing(context, side='BOTH', axis='X', repeats=12, scroll_length=1.):
    from .vehicle_track_scroller import source_mounts
    rig, parent, _members, objects, frame = _inputs(context, 'EXISTING')
    objects = [obj for obj in objects if obj.data.polygons]
    if not objects:
        raise ValueError(_('parts.track.no_mesh'))
    inverse = frame.inverted_safe()
    transforms = {obj: inverse @ obj.matrix_world for obj in objects}
    centers = {obj: _axial(transforms[obj] @ (sum((Vector(p) for p in obj.bound_box), Vector()) / 8), axis)
               for obj in objects}
    configured = source_mounts(rig)
    mounts = {s: _mount(rig, s, configured) for s in 'lr'}
    labels = {}
    for obj in objects:
        names = (obj.get(BONE_KEY, ''), obj.parent_bone, _part_name(obj))
        labels[obj] = obj.get(TRACK_SIDE) or next((s for s, name in mounts.items()
            if any(n.casefold() == name.casefold() or _side(n, _TRACK) == s for n in names)), '')
    lateral = [c.y for c in centers.values()]
    split = (min(lateral) + max(lateral)) / 2 if not (rig or parent) and len(objects) > 1 else 0.
    left_sign = 1
    if rig and all(name in rig.data.bones for name in mounts.values()):
        left, right = (_axial(rig.data.bones[mounts[s]].head_local, axis).y for s in 'lr')
        if abs(left - right) > 1e-6:
            split, left_sign = (left + right) / 2, (1 if left > right else -1)
    sides = {}
    for obj, label in labels.items():
        s = side if side != 'BOTH' else label or ('l' if (centers[obj].y - split) * left_sign >= 0 else 'r')
        sides.setdefault(s, []).append(obj)
    rig = rig or _new_rig(context, parent, frame)
    root = model_root(rig)
    anchors = {s: (_from_axial(sum((centers[obj] for obj in group), Vector()) / len(group), axis), 1.)
               for s, group in sides.items()}
    _ensure_bones(context, rig, _body(rig), {s: mounts[s] for s in sides}, anchors)
    for s, group in sides.items():
        rig['gem2_track_length_' + s] = scroll_length
        for obj in group:
            if not obj.data.uv_layers or not all(slot.material for slot in obj.material_slots) or not obj.material_slots:
                if obj.data.users > 1:
                    obj.data = obj.data.copy()
                if not obj.data.uv_layers:
                    _belt_uv(obj, transforms[obj], axis, repeats)
                if not obj.material_slots:
                    obj.data.materials.append(_track_material(None))
                else:
                    for slot in obj.material_slots:
                        if slot.material is None:
                            slot.material = _track_material(None)
            bone_parent = obj.parent is rig and obj.parent_type == 'BONE'
            if (not obj.find_armature() and not bone_parent) or (bone_parent and obj.parent_bone != mounts[s]):
                # Loose meshes need a real Blender binding. Existing skins and
                # native rigid preview modifiers already drive their own pose.
                world = obj.matrix_world.copy()
                obj.parent = rig
                if not bone_parent and any(g.name in rig.data.bones for g in obj.vertex_groups):
                    obj.parent_type = 'OBJECT'
                    mod = obj.modifiers.new('Track suspension', 'ARMATURE')
                    mod.object = rig
                else:
                    obj.parent_type = 'BONE'
                    obj.parent_bone = mounts[s]
                context.view_layer.update()
                obj.matrix_world = world
            elif root and model_root(obj) is not root:
                world = obj.matrix_world.copy()
                obj.parent = root
                obj.parent_type = 'OBJECT'
                obj.matrix_parent_inverse = root.matrix_world.inverted_safe()
                obj.matrix_world = world
            obj[TRACK_SIDE], obj[BONE_KEY], obj[ARMATURE_KEY] = s, mounts[s], rig
    context.view_layer.update()
    return objects


def generate(context, source='MODEL', side='BOTH', axis='X', width=0., thickness=0.,
             repeats=12, material=None, *, use_builtin=False, scroll_length=1.):
    from .vehicle_track_scroller import source_mounts
    rig, parent, members, objects, frame = _inputs(context, source)
    pose = rig.data.pose_position if rig else None
    try:
        if rig and pose != 'REST':
            rig.data.pose_position = 'REST'
            context.view_layer.update()
        sides = _measure(context, objects, rig, frame, axis, side)
        targets = {s: _existing(members, s) for s in sides}
        configured = source_mounts(rig)
        mounts = {s: _mount(rig, s, configured) for s in sides}
        body = _body(rig)
        plans = {s: _belt(w, axis, width, thickness, repeats, body, mounts[s]) for s, w in sides.items()}
        materials = {}
        for s, obj in targets.items():
            preferred = material or (obj.active_material if obj else None)
            materials[s] = _track_material(None if use_builtin else preferred)
        if rig is None:
            rig = _new_rig(context, parent, frame)
        anchors = {s: (_from_axial(sum((w.center for w in wheels), Vector()) / len(wheels), axis),
                       max(w.radius for w in wheels)) for s, wheels in sides.items()}
        _ensure_bones(context, rig, body, mounts, anchors)
        for s, (vertices, faces, texcoords, weights) in plans.items():
            rig['gem2_track_length_' + s] = scroll_length
            obj = targets[s]
            mesh = bpy.data.meshes.new(mounts[s])
            mesh.from_pydata(vertices, [], faces)
            mesh.update()
            uv = mesh.uv_layers.new(name='UVMap')
            uv.uv.foreach_set('vector', [v for coord in texcoords for v in coord])
            mesh.materials.append(materials[s])
            if obj is None:
                obj = bpy.data.objects.new(mounts[s], mesh)
                rig.users_collection[0].objects.link(obj)
                targets[s] = obj
            else:
                previous = obj.data
                obj.data = mesh
                if previous.users == 0:
                    bpy.data.meshes.remove(previous)
            obj.material_slots[0].link = 'DATA'
            obj.active_material_index = 0
            # The vertices are in rig space. A bone-parent plus a skin modifier
            # would apply the mounting bone twice when the suspension moves.
            obj.parent = rig
            obj.parent_type = 'OBJECT'
            obj.parent_bone = ''
            obj.matrix_parent_inverse = Matrix.Identity(4)
            obj.matrix_basis = Matrix.Identity(4)
            obj.vertex_groups.clear()
            for i, pair in enumerate(weights):
                for name, w in pair.items():
                    if w > 1e-6:
                        group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
                        group.add(range(4*i, 4*i+4), w, 'REPLACE')
            modifier = next((m for m in obj.modifiers if m.type == 'ARMATURE'), None)
            if modifier is None:
                modifier = obj.modifiers.new('Track suspension', 'ARMATURE')
            modifier.object = rig
            modifier.use_vertex_groups = True
            modifier.use_bone_envelopes = False
            # The old vertex records, source slot and imported bone snapshot
            # describe the replaced mesh. Let the native writer author a new view.
            for key in list(obj.keys()):
                if key.startswith(('gem2_source_', 'gem2_ply_')) or key in {
                        'gem2_vehicle_ply_file', 'gem2_vehicle_instance', 'gem2_vertex_stride',
                        'gem2_skin_order', 'gem2_topology_hash', 'gem2_import_topology', MESH_KEY}:
                    del obj[key]
            obj[TRACK_SIDE], obj[BONE_KEY] = s, mounts[s]
            obj['gem2_has_skin'], obj[SKIN_MOD_KEY] = True, modifier.name
            obj['gem2_native_binding_armature'] = rig
            if RIGID_MOD_KEY in obj:
                del obj[RIGID_MOD_KEY]
        if source == 'SELECTED':
            for s, wheels in sides.items():
                for wheel in wheels:
                    if not _wheel_bone(wheel.obj, rig) or not source_rig(wheel.obj):
                        wheel.obj[_WHEEL_RIG] = rig
                        wheel.obj[_WHEEL_SIDE] = s
        context.view_layer.update()
        return list(targets.values())
    finally:
        if pose is not None and rig.data.pose_position != pose:
            rig.data.pose_position = pose
            context.view_layer.update()
