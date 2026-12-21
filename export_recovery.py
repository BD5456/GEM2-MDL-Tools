"""Recover missing export data on disposable meshes, keeping authored rows."""
from collections import Counter
from contextlib import contextmanager
import json

from mathutils.kdtree import KDTree


KEY = 'gem2_export_recovery'


def recovery_rows(obj):
    return json.loads(obj.get(KEY, '[]'))


def standalone_skin_recovery(obj, armature):
    from .native_rig_contract import ply_skin_placeholder
    if ply_skin_placeholder(armature, obj):
        return {'object': obj.name, 'route_recovery': 'standalone_skin'}


def missing_ply_recovery(obj):
    """Describe a native source replaced by the ordinary scene mesh writer."""
    import os
    from .export_files import filesystem_path
    source = obj.get('gem2_ply_source')
    if source and not os.path.isfile(filesystem_path(source)):
        return {'object': obj.name, 'resource_recovery': 'mesh_restored',
                'source_reference': source}


def material_slot_recovery(source):
    slots = [index for index, slot in enumerate(source.material_slots) if slot.material is None]
    if not source.material_slots:
        slots = [0]
    return {'object': source.name, 'material_slots': slots} if slots else None


def material_index_recovery(source):
    # A saved mesh can retain polygon indices beyond the end of its slot list.
    # An entirely unassigned mesh's implicit slot 0 is handled by the existing
    # default-material recovery, not reported again as a dangling reference.
    limit = max(1, len(source.material_slots))
    missing = Counter(int(face.material_index) for face in source.data.polygons
                      if face.material_index >= limit)
    if missing:
        return {'object': source.name, 'material_indices': sorted(missing),
                'material_faces': sum(missing.values())}


def recover_material_indices(source, obj):
    """Remap only dangling references on an owned export copy, never drop faces."""
    row = material_index_recovery(obj)
    if row is None:
        return
    available = [index for index, slot in enumerate(obj.material_slots)
                 if slot.material is not None] or [0]
    remap = {index: min(available, key=lambda target: (abs(target - index), target))
             for index in row['material_indices']}
    for face in obj.data.polygons:
        if face.material_index in remap:
            face.material_index = remap[face.material_index]
    row.update(object=source.name, material_slot_remap=remap)
    obj[KEY] = json.dumps(recovery_rows(obj) + [row])


def recover_material_slots(source, obj):
    """Fill empty slots in place on an export copy, retaining face assignments."""
    import bpy
    recover_material_indices(source, obj)
    row = material_slot_recovery(obj)
    if row is None:
        return []
    material = bpy.data.materials.new('default')
    material['gem2_export_mtl_name'] = 'default.mtl'
    if not obj.material_slots:
        obj.data.materials.append(material)
    else:
        for index in row['material_slots']:
            obj.material_slots[index].link = 'DATA'
            obj.data.materials[index] = material
    row['object'] = source.name
    obj[KEY] = json.dumps(recovery_rows(obj) + [row])
    return [material]


def _secondary_names(mesh):
    names = {str(material['gem2_ply_uv1_layer']) for material in mesh.materials
             if material and material.get('gem2_ply_uv1_layer')}
    if mesh.get('gem2_secondary_uv_layer'):
        names.add(str(mesh['gem2_secondary_uv_layer']))
    if any(material and material.get('gem2_sphere_uv1_verified') for material in mesh.materials):
        names.add('UV1')
    return names


def missing_uv(obj):
    mesh = obj.data
    secondary = _secondary_names(mesh)
    primary = obj.get('gem2_import_uv_layer')
    return (mesh.uv_layers.active is None
            or any(mesh.uv_layers.get(name) is None for name in secondary)
            or bool(primary and mesh.uv_layers.get(primary) is None
                    and mesh.uv_layers.active.name in secondary))


def _recover_uv(source, obj):
    from .native_ply import _attribute
    mesh = obj.data
    secondary = _secondary_names(mesh)
    primary_name = str(source.get('gem2_import_uv_layer') or 'UVMap')
    primary = mesh.uv_layers.active
    modes = []
    if primary is None or (primary.name in secondary and mesh.uv_layers.get(primary_name) is None):
        reference = _attribute(mesh, 'gem2_import_uv', 'CORNER')
        primary = mesh.uv_layers.new(name=primary_name)
        if reference is not None:
            for index, item in enumerate(primary.data):
                item.uv = reference.data[index].vector[:2]
            modes.append('restored')
        else:
            points = [vertex.co for vertex in mesh.vertices]
            low = [min((point[axis] for point in points), default=0.) for axis in range(3)]
            span = [max((point[axis] for point in points), default=0.) - low[axis] for axis in range(3)]
            # Box projection keeps vertical faces usable as well as flat parts.
            for polygon in mesh.polygons:
                drop = max(range(3), key=lambda axis: abs(polygon.normal[axis]))
                axes = [axis for axis in range(3) if axis != drop]
                for index in polygon.loop_indices:
                    point = mesh.vertices[mesh.loops[index].vertex_index].co
                    primary.data[index].uv = tuple((point[axis] - low[axis]) / span[axis]
                                                   if span[axis] else .5 for axis in axes)
            modes.append('generated')
    mesh.uv_layers.active = primary
    for name in sorted(secondary):
        if mesh.uv_layers.get(name) is not None:
            continue
        reference = _attribute(mesh, 'gem2_import_uv1', 'CORNER')
        layer = mesh.uv_layers.new(name=name)
        for index, item in enumerate(layer.data):
            item.uv = reference.data[index].vector[:2] if reference else primary.data[index].uv
        modes.append('restored' if reference else 'generated')
    mesh.uv_layers.active = primary
    return 'generated' if 'generated' in modes else 'restored' if modes else None


def recover_mesh(source, obj, armature):
    """Fill only rendered holes; retain deliberately opaque native SKIN records."""
    from .native_ply import NativeSkinState, export_has_skin
    report = {'object': source.name, 'vertices': 0, 'adjacent': 0,
              'nearest_vertex': 0, 'attachment': 0, 'nearest_bone': 0}
    uv = _recover_uv(source, obj)
    if uv:
        report['uv'] = uv
    mesh = obj.data
    from .vehicle_io import RIGID_MOD_KEY
    if obj.get(RIGID_MOD_KEY) and armature is not None:
        from .native_binding_contract import mesh_bone
        bone = mesh_bone(source, armature)
        if bone in armature.data.bones:
            groups = {group.index for group in obj.vertex_groups if group.name in armature.data.bones}
            missing = [index for index in {index for face in mesh.polygons for index in face.vertices}
                       if not any(item.weight > 1e-6 and item.group in groups
                                  for item in mesh.vertices[index].groups)]
            if missing:
                group = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
                group.add(missing, 1., 'REPLACE')
    if export_has_skin(obj, armature):
        from .native_human_weights import body_targets, remap_row
        human_helpers = body_targets(source, armature)
        skin = NativeSkinState(mesh)
        names = {group.index: group.name for group in obj.vertex_groups
                 if group.name in armature.data.bones}
        weights = [{names[item.group]: float(item.weight) for item in vertex.groups
                    if item.weight > 1e-6 and item.group in names} for vertex in mesh.vertices]
        used = {index for polygon in mesh.polygons for index in polygon.vertices}
        pending = {index for index in used if not weights[index] and skin.opaque_record(index) is None}
        missing = sorted(pending)
        report['vertices'] = len(pending)
        if not pending:
            if uv:
                print('[export-recovery]', report)
                return [report]
            return []
        if human_helpers:
            # A deliberately rigid part can share a merged export with the
            # body. Do not propagate its socket weights into skin holes.
            weights = [remap_row(row, human_helpers) for row in weights]
        neighbors = {index: set() for index in pending}
        for edge in mesh.edges:
            a, b = edge.vertices
            if a in neighbors:
                neighbors[a].add(b)
            if b in neighbors:
                neighbors[b].add(a)
        while pending:
            replacements = {}
            for index in sorted(pending):
                donors = [other for other in sorted(neighbors[index]) if weights[other]]
                if donors:
                    row = {}
                    for other in donors:
                        total = sum(weights[other].values())
                        for name, value in weights[other].items():
                            row[name] = row.get(name, 0.) + value / total / len(donors)
                    replacements[index] = row
            if not replacements:
                break
            for index, row in replacements.items():
                weights[index] = row
            pending.difference_update(replacements)
            report['adjacent'] += len(replacements)
        positions = ([vertex.co.copy() for vertex in mesh.vertices] if source.get('gem2_export_model_space')
                     else [source.matrix_world @ vertex.co for vertex in mesh.vertices])
        donors = [index for index in sorted(used) if weights[index]]
        if pending and donors:
            materials, pools, trees = {index: set() for index in pending}, {}, {}
            for polygon in mesh.polygons:
                pool = pools.setdefault(polygon.material_index, set())
                for index in polygon.vertices:
                    if weights[index]:
                        pool.add(index)
                    elif index in materials:
                        materials[index].add(polygon.material_index)
            for index in sorted(pending):
                key = tuple(sorted(materials[index]))
                if key not in trees:
                    pool = sorted({other for material in key for other in pools[material]}) or donors
                    tree = KDTree(len(pool))
                    for other in pool:
                        tree.insert(positions[other], other)
                    tree.balance()
                    trees[key] = tree
                _point, donor, _distance = trees[key].find(positions[index])
                weights[index] = weights[donor].copy()
            report['nearest_vertex'] = len(pending)
        elif pending:
            attachment = source.parent_bone if source.parent_type == 'BONE' else source.get('gem2_vehicle_bone')
            if attachment and attachment in armature.data.bones and attachment not in human_helpers:
                for index in pending:
                    weights[index] = {attachment: 1.}
                report['attachment'] = len(pending)
            else:
                bones = list(armature.data.bones)
                if human_helpers:
                    limbs = [bone for bone in bones if bone.name not in human_helpers]
                    bones = [bone for bone in limbs if bone.use_deform] or limbs or bones
                if source.get('gem2_export_model_space'):
                    from .native_rig_contract import export_frames
                    worlds = export_frames(armature)[0]
                    segments = [(bone.name, worlds[bone.name].translation,
                                 worlds[bone.name].translation + worlds[bone.name].col[1].xyz * bone.length)
                                for bone in bones]
                else:
                    segments = [(bone.name, armature.matrix_world @ bone.head_local,
                                 armature.matrix_world @ bone.tail_local) for bone in bones]

                def distance(point, segment):
                    _name, head, tail = segment
                    axis = tail - head
                    factor = max(0., min(1., (point - head).dot(axis) / max(axis.length_squared, 1e-20)))
                    return (point - head - factor * axis).length_squared

                for index in sorted(pending):
                    name, _head, _tail = min(segments, key=lambda segment: distance(positions[index], segment))
                    weights[index] = {name: 1.}
                report['nearest_bone'] = len(pending)
        groups = {group.name: group for group in obj.vertex_groups}
        for index in missing:
            row = weights[index]
            total = sum(row.values())
            for name, value in row.items():
                if name not in groups:
                    groups[name] = obj.vertex_groups.new(name=name)
                groups[name].add([index], value / total, 'REPLACE')
    if report['vertices'] or uv:
        print('[export-recovery]', report)
        return [report]
    return []


def unify_diffuse_uv(objects):
    """Join by layer name without letting one object's UV replace another's."""
    layers = [obj.data.uv_layers.active for obj in objects]
    if len({layer.name for layer in layers}) < 2:
        return
    names = {layer.name for obj in objects for layer in obj.data.uv_layers}
    name = '__GEM2_export_uv0'
    while name in names:
        name += '_'
    for layer in layers:
        layer.name = name


def material_recovery(material, kind, token):
    from .i18n import _
    row = {'object': material.name, 'material_recovery': kind, 'token': token}
    print(_('export_recovery.' + kind, count=1, names=material.name + ' -> ' + token))
    return row


def report_recovery(operator, rows):
    from .i18n import _
    from .export_orientation import messages
    for message in messages(rows):
        operator.report({'WARNING'}, message)
    normals = list({row['object']: row for row in rows
                    if row.get('normal_recovery') == 'current_corners'}.values())
    if normals:
        operator.report({'WARNING'}, _('export_recovery.normals_current',
            count=sum(row['normal_corners'] for row in normals),
            names=', '.join(row['object'] for row in normals))[:1024])
    for kind in ('root_selected', 'root_unique', 'definition_preserved', 'source_skipped', 'overlap_staged',
                 'animation_retained', 'animation_previous', 'collision_box', 'mesh_target_skipped',
                 'root_batch', 'model_skipped', 'mesh_parts_merged', 'source_model_opaque',
                 'source_mesh_opaque', 'source_definition_opaque', 'source_relinked', 'native_folder',
                 'standalone_skin', 'skin_draw_split', 'skin_draw_preserved'):
        matching = [row for row in rows if row.get('route_recovery') == kind]
        if matching:
            names = ', '.join(dict.fromkeys(row['object'] for row in matching))
            operator.report({'WARNING'}, _('export_recovery.' + kind, names=names)[:1024])
    transferred = list({row['object']: row for row in rows
                        if row.get('binding_recovery') == 'part_transferred'}.values())
    if transferred:
        names = ', '.join(row['object'] + ' -> ' + row['bone'] for row in transferred)
        operator.report({'WARNING'}, _('export_recovery.part_transferred', names=names)[:1024])
    skeletons = [row for row in rows if row.get('skeleton_recovery') == 'unused_foreign']
    if skeletons:
        bones = list(dict.fromkeys(name for row in skeletons for name in row['bones']))
        operator.report({'WARNING'}, _('export_recovery.unused_foreign',
            count=len(bones), names=', '.join(bones[:12]))[:1024])
    converted = list({row['object']: row for row in rows
                      if row.get('binding_recovery') == 'rigid_skin'}.values())
    if converted:
        names = ', '.join(row['object'] + ' -> ' + '/'.join(row['skin_bones']) for row in converted)
        operator.report({'WARNING'}, _('export_recovery.rigid_skin', names=names)[:1024])
    rigid = list({row['object']: row for row in rows
                  if row.get('binding_recovery') == 'rigid_weights'}.values())
    if rigid:
        names = ', '.join(row['object'] + ' -> ' + row['bone'] for row in rigid)
        operator.report({'WARNING'}, _('export_recovery.rigid_weights',
            count=sum(row['rigid_vertices'] for row in rigid), names=names)[:1024])
    human = [row for row in rows if row.get('binding_recovery') == 'human_weights']
    if human:
        names = ', '.join(dict.fromkeys(row['object'] for row in human))
        operator.report({'WARNING'}, _('export_recovery.human_weights',
            count=sum(row['human_vertices'] for row in human), names=names)[:1024])
    targets = [row for row in rows if row.get('binding_recovery') == 'armature_target']
    if targets:
        names = ', '.join(dict.fromkeys(row['object'] + ' -> ' + row['armature'] for row in targets))
        operator.report({'WARNING'}, _('export_recovery.armature_target', names=names)[:1024])
    bindings = [row for row in rows if row.get('binding_recovery') == 'modifier_settings']
    if bindings:
        names = ', '.join(dict.fromkeys(row['object'] for row in bindings))
        operator.report({'WARNING'}, _('export_recovery.modifier_settings', names=names)[:1024])
    for kind in ('mesh_restored', 'volume_restored', 'lod_reused', 'mesh_rebuilt', 'collapsed_transform'):
        matching = [row for row in rows if row.get('resource_recovery') == kind]
        if matching:
            names = ', '.join(dict.fromkeys(
                row['source_reference'] + ' -> ' + row['output_reference']
                if kind == 'lod_reused' else row['object'] for row in matching))
            operator.report({'WARNING'}, _('export_recovery.' + kind,
                count=len(matching), names=names)[:1024])
    for kind in ('weights', 'restored', 'generated'):
        matching = [row for row in rows if row.get('vertices', 0) > 0] if kind == 'weights' else [
            row for row in rows if row.get('uv') == kind]
        if matching:
            count = sum(row['vertices'] for row in matching) if kind == 'weights' else len(matching)
            names = ', '.join(dict.fromkeys(row['object'] for row in matching))
            operator.report({'WARNING'}, _('export_recovery.' + kind, count=count, names=names)[:1024])
    orders = [row for row in rows if row.get('skin_order')]
    if orders:
        names = ', '.join(dict.fromkeys(row['object'] for row in orders))
        operator.report({'WARNING'}, _('export_recovery.skin_order', names=names)[:1024])
    slots = [row for row in rows if row.get('material_slots')]
    if slots:
        names = ', '.join(dict.fromkeys(row['object'] for row in slots))
        operator.report({'WARNING'}, _('export_recovery.material_slots',
            count=sum(len(row['material_slots']) for row in slots), names=names)[:1024])
    indices = [row for row in rows if row.get('material_slot_remap')]
    if indices:
        names = ', '.join(dict.fromkeys(row['object'] + ' [' + ', '.join(
            str(old) + '->' + str(new) for old, new in row['material_slot_remap'].items()) + ']'
            for row in indices))
        operator.report({'WARNING'}, _('export_recovery.material_indices',
            count=sum(row['material_faces'] for row in indices), names=names)[:1024])
    for kind in ('texture_updated', 'texture_skipped', 'material_snapshot', 'texture_scene',
                 'material_renamed', 'material_restored', 'texture_native_reference', 'texture_unavailable'):
        matching = list({(row['object'], row['token']): row for row in rows
                         if row.get('material_recovery') == kind}.values())
        if matching:
            names = ', '.join(dict.fromkeys(row['object'] + ' -> ' + row['token'] for row in matching))
            operator.report({'WARNING'}, _('export_recovery.' + kind, count=len(matching), names=names)[:1024])


@contextmanager
def recovered_ply_mesh(source, armature):
    """Low-level PLY callers also recover without editing their source object."""
    import bpy
    from .native_human_weights import apply_weight_repairs, weight_repairs
    from .native_ply import NativeSkinState, export_has_skin
    skin = NativeSkinState(source.data)
    groups = {group.index for group in source.vertex_groups
              if armature is not None and group.name in armature.data.bones}
    holes = export_has_skin(source, armature) and any(
        not any(item.weight > 1e-6 and item.group in groups for item in source.data.vertices[index].groups)
        and skin.opaque_record(index) is None
        for index in {index for polygon in source.data.polygons for index in polygon.vertices})
    object_slots = any(slot.link == 'OBJECT' for slot in source.material_slots)
    human_changes = weight_repairs(source, source, armature)
    from .export_orientation import inspect_orientation
    orientation = None if source.get('gem2_export_model_space') else inspect_orientation(source, source.data)
    orientation_rows = orientation.rows(source.name) if orientation else []
    if (not orientation_rows and not human_changes and not holes and not missing_uv(source) and material_slot_recovery(source) is None
            and material_index_recovery(source) is None and not object_slots):
        yield source
        return
    copy = source.copy()
    copy.data = source.data.copy()
    mesh = copy.data
    materials = []
    try:
        if orientation_rows:
            orientation.apply(mesh)
        for index, slot in enumerate(source.material_slots):
            copy.material_slots[index].link = 'DATA'
            copy.data.materials[index] = slot.material
        materials = recover_material_slots(source, copy)
        rows = recovery_rows(copy) + orientation_rows
        if row := apply_weight_repairs(source, copy, human_changes):
            rows.append(row)
        rows.extend(recover_mesh(source, copy, armature))
        copy[KEY] = json.dumps(rows)
        yield copy
    finally:
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        for material in materials:
            bpy.data.materials.remove(material)
