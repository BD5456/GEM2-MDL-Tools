"""Edit native vehicle records while preserving untouched payloads."""
from contextlib import contextmanager
import json
import math
import os
import struct

from mathutils import Matrix, Vector

from .i18n import _
from .export_files import filesystem_path
from .native_ply import NativeRecordState, _attribute, normal_cache_state, transform_native_tangent
from .native_ply_layout import read_layout


class RebuildRequired(RuntimeError):
    """An ordinary edit needs a new PLY instead of a source-record patch."""


def instance_delta(obj, root, world_mats, volume=False):
    from .vehicle_io import MATRIX_EPS, RIGID_MOD_KEY, SKIN_MOD_KEY, _matrix_delta
    from .native_binding_contract import mesh_bone, model_root, resolve_root_armature
    if root is None or model_root(obj) is not root:
        raise RuntimeError(_('export_assets.err.missing_root'))
    home_raw = obj.get('gem2_vehicle_home_matrix')
    if not home_raw:
        raise RuntimeError(_('export_assets.err.metadata', file=obj.name))
    home = Matrix(json.loads(home_raw))
    armature = resolve_root_armature(root)
    bone = mesh_bone(obj, armature)
    expected = world_mats.get(bone) if bone else Matrix.Identity(4)
    if expected is None:
        raise RuntimeError(_('export_assets.err.metadata', file=obj.name))
    if volume:
        local = obj.get('gem2_vehicle_volume_local_matrix')
        if not local:
            raise RuntimeError(_('export_assets.err.metadata', file=obj.name))
        expected = expected @ Matrix(json.loads(local))
    if not volume:
        for modifier in obj.modifiers:
            # An unassigned Armature does not alter geometry. Keep the native
            # record/LOD path while binding recovery uses the known model rig.
            if modifier.type == 'ARMATURE' and modifier.object is None:
                continue
            # This helper is exclusively a preview of the MDL bone animation.
            if (modifier.type == 'ARMATURE' and
                    (obj.get(RIGID_MOD_KEY) or obj.get(SKIN_MOD_KEY)) and
                    modifier.object is not None and
                    modifier.object is armature):
                continue
            if modifier.show_viewport or modifier.show_render:
                raise RebuildRequired(_('export_assets.err.modifier', file=obj.name))
    active_constraints = any(not constraint.mute and constraint.influence
                             for constraint in obj.constraints)
    if active_constraints and not volume:
        raise RebuildRequired(_('export_assets.err.modifier', file=obj.name))
    keys = obj.data.shape_keys if not volume else None
    if keys and (not keys.use_relative or
                 (obj.show_only_shape_key and obj.active_shape_key_index > 0) or
                 any(not key.mute and abs(key.value) > 1e-8
                     for key in list(keys.key_blocks)[1:])):
        raise RebuildRequired(_('export_assets.err.shape_key', file=obj.name))
    imported = obj.get('gem2_vehicle_import_basis')
    current = root.matrix_world.inverted() @ obj.matrix_world
    if (imported and obj.parent is root and not active_constraints
            and obj.matrix_basis == Matrix(json.loads(imported))):
        if obj.matrix_parent_inverse != Matrix.Identity(4):
            raise RuntimeError(_('export_assets.err.metadata', file=obj.name))
        # Rest bones can move independently of the mesh. Compensate its local
        # vertices instead of moving the visible geometry on reimport.
        delta = (Matrix.Identity(4) if expected == home else expected.inverted() @ home)
    elif not imported and _matrix_delta(current, home) <= MATRIX_EPS:
        delta = (Matrix.Identity(4) if expected == home else expected.inverted() @ home)
    else:
        delta = expected.inverted() @ current
    determinant = delta.to_3x3().determinant()
    if not math.isfinite(determinant):
        raise RuntimeError(_('export_assets.err.mirror'))
    return delta


def _check_material_slots(obj, layout):
    from .mtl_source import material_stem
    from .mdl_resources import resolve_ply_material_path
    source_ply = obj.get('gem2_ply_source', '')
    material_mdl = obj.get('gem2_ply_material_mdl')
    for slot, section in enumerate(layout['meshes']):
        if not section['count']:
            continue
        material = obj.material_slots[slot].material if slot < len(obj.material_slots) else None
        expected_name = material_stem(section['material']) or 'default'
        expected = os.path.normcase(os.path.abspath(resolve_ply_material_path(
            source_ply, expected_name + '.mtl', material_mdl)))
        source = ((material.get('gem2_mtl_source') or material.get('gem2_ply_mtl_source'))
                  if material is not None else None)
        # Resolve against this PLY's current owning MDL. A material assigned
        # from another directory is a replacement even if its basename matches.
        if (not isinstance(source, str) or
                os.path.normcase(os.path.realpath(source)) != os.path.normcase(os.path.realpath(expected))):
            raise RebuildRequired(_('export_assets.err.material_slot', file=obj.name))
        # Material names and missing sidecars are handled by the resource plan
        # for the primary and every retained LOD; neither changes geometry.
        from .mtl_io import material_wants_bump
        imported_intent = material.get('gem2_ply_import_bump_intent',
                                       bool(section['flags'] & 0x100))
        imported_kind = str(material.get('gem2_ply_material_kind', '') or '').casefold()
        current_kind = str(material.get('gem2_material_kind', '') or '').casefold()
        if (material_wants_bump(material) != imported_intent
                or (imported_kind and current_kind != imported_kind)):
            raise RebuildRequired(_('export_assets.err.material_layout', file=obj.name))


def _check_skin_weights(raw, obj, layout, indices):
    from .native_binding_contract import model_root, resolve_root_armature
    armature = resolve_root_armature(model_root(obj))
    field = layout['layout'].get('SKIN')
    if not layout['skin'] or field is None:
        from .native_ply import export_has_skin
        if export_has_skin(obj, armature):
            raise RebuildRequired('Current weights need a skinned PLY: ' + obj.name)
        return
    if field[1] != 8:
        raise RuntimeError(_('export_assets.err.metadata', file=obj.name))
    from .native_rig_contract import renamed_bones
    names = renamed_bones(armature)
    # Use the source bytes and each face's local palette, not mutable import
    # attributes. Uniform weight scaling is harmless; changed influence ratios
    # or bone names cannot be represented by a raw template patch.
    current = []
    for vertex in obj.data.vertices:
        values = {obj.vertex_groups[entry.group].name: entry.weight
                  for entry in vertex.groups if entry.weight > 1e-6}
        total = sum(values.values())
        current.append({name: value / total for name, value in values.items()} if total else {})
    checked = set()
    for face in obj.data.polygons:
        palette = layout['meshes'][face.material_index]['palette']
        for vertex in face.vertices:
            key = (vertex, face.material_index)
            if key in checked:
                continue
            checked.add(key)
            start = layout['offset'] + indices[vertex] * layout['stride'] + field[0]
            weight, *slots = struct.unpack_from('<f4B', raw, start)
            slots = [slot for slot in slots if slot]
            values = ([1.] if len(slots) == 1 else
                      [weight] + [(1. - weight) / (len(slots) - 1)] * (len(slots) - 1)) if slots else []
            expected = {}
            for slot, value in zip(slots, values):
                bone = (palette[slot] if slot < len(palette) else 0) if palette else slot
                if 0 < bone <= len(layout['skin']) and value > 1e-6:
                    name = layout['skin'][bone - 1]
                    name = names.get(name, name)
                    expected[name] = expected.get(name, 0.) + value
            total = sum(expected.values())
            expected = {name: value / total for name, value in expected.items()} if total else {}
            actual = current[vertex]
            if actual.keys() != expected.keys() or any(abs(actual[name] - value) > 1e-6
                                                        for name, value in expected.items()):
                raise RebuildRequired(_('export_assets.err.skin_weights', file=obj.name))


def patch_ply(raw, obj, delta, *, recoveries=None):
    from .export_recovery import missing_uv
    if missing_uv(obj):
        raise RebuildRequired('Recover missing UV layers on the export copy: ' + obj.name)
    layout = read_layout(raw)
    mesh = obj.data
    # Template patches retain the native MESH table. Detect face reassignments
    # using the source table, including blends imported before this check.
    original_materials = [0] * (len(layout['indices']) // 3)
    for slot, section in enumerate(layout['meshes']):
        first, size = section['first'], section['count']
        original_materials[first:first + size] = [slot] * size
    if ([poly.material_index for poly in mesh.polygons] != original_materials):
        raise RebuildRequired(_('export_assets.err.material_assignment', file=obj.name))
    _check_material_slots(obj, layout)
    count, stride, offset = layout['count'], layout['stride'], layout['offset']
    indices = json.loads(obj.get('gem2_source_vertex_indices', '[]'))
    if (len(indices) != len(mesh.vertices) or
            int(obj.get('gem2_vertex_stride', 0)) != stride or
            any(not isinstance(i, int) or i < 0 or i >= count for i in indices)):
        raise RebuildRequired(_('export_assets.err.metadata', file=obj.name))
    # Read the current offset/count: changed material tokens or unused padding
    # do not invalidate the rendered records or their compatible lower LODs.
    # A source editor can reorder records/faces without changing their counts.
    # Those indices no longer describe this scene mesh: use its ordinary writer.
    faces = [mesh.attributes.get('gem2_source_triangle_i' + str(index)) for index in range(3)]
    if (len(layout['indices']) != 3 * len(mesh.polygons)
            or not all(attr is not None and attr.domain == 'FACE'
                       and len(attr.data) == len(mesh.polygons) for attr in faces)):
        raise RebuildRequired(_('export_assets.err.topology', file=obj.name))
    for index in range(len(mesh.polygons)):
        original = tuple(attr.data[index].value for attr in faces)
        current = tuple(layout['indices'][index * 3:index * 3 + 3])
        if not any(current == original[start:] + original[:start] for start in range(3)):
            raise RebuildRequired(_('export_assets.err.topology', file=obj.name))
    _check_skin_weights(raw, obj, layout, indices)
    positions = _attribute(mesh, 'gem2_import_position', 'POINT')
    normal_valid, _stale_normals = normal_cache_state(obj, mesh)
    normal_field = layout['layout'].get('NORMAL')
    tex_field = layout['layout'].get('TEX')
    channels = tex_field[1] // 8 if tex_field else 0
    if channels > 2:
        raise RuntimeError(_('export_assets.err.metadata', file=obj.name))
    layers = [mesh.uv_layers.active]
    from .sphere_uv import sphere_uv_layer, secondary_uv, secondary_uv_layers
    layers.append(sphere_uv_layer(mesh))
    if layers[1] is not None and channels < 2:
        raise RebuildRequired('Secondary UV needs a two-channel PLY: ' + obj.name)
    uv_refs = [_attribute(mesh, 'gem2_import_uv' + ('' if c == 0 else '1'), 'CORNER')
               for c in range(channels)]
    if any(layers[c] is None for c in range(channels)):
        raise RuntimeError(_('export_assets.err.metadata', file=obj.name))
    extra_layers = secondary_uv_layers(mesh, layers[1]) if channels == 2 else None
    loop_materials = [poly.material_index for poly in mesh.polygons for _ in poly.loop_indices]

    def uv_value(channel, index):
        if channel == 0:
            return layers[0].data[index].uv
        return secondary_uv(mesh, layers[1], index, loop_materials[index], extra_layers)

    linear_same = delta.to_3x3() == Matrix.Identity(3)
    geometry_same = bool(positions and all(tuple(vertex.co) == tuple(positions.data[i].vector)
                                         for i, vertex in enumerate(mesh.vertices)))
    uvs_same = all(uv_refs[c] is not None and all(
        tuple(uv_value(c, i)) == tuple(uv_refs[c].data[i].vector[:2])
        for i in range(len(mesh.loops))) for c in range(channels))
    local_same = geometry_same and all(normal_valid) and uvs_same
    tangent_same = local_same and linear_same
    tail = stride - layout['fvf_size']
    change_tail = tail > 0 and not tangent_same
    recalc = change_tail and not local_same
    if change_tail and (tail != 16 or not normal_field or not channels):
        raise RuntimeError(_('export_assets.err.tangent', file=obj.name))
    if recalc:
        try:
            mesh.calc_tangents(uvmap=layers[0].name)
        except Exception as error:
            raise RebuildRequired(_('export_assets.err.tangent', file=obj.name)) from error
    records = {}

    def accept(index, record, field):
        previous = records.get(index)
        if previous is not None and previous != record:
            raise RebuildRequired(_('export_assets.err.' + field, index=index,
                                 file=os.path.basename(obj.get('gem2_ply_source', obj.name))))
        records[index] = record

    native_records = NativeRecordState(obj, delta)
    diffuse_field = layout['layout'].get('DIFFUSE')
    diffuse = _attribute(mesh, 'gem2_diffuse', 'POINT') if diffuse_field else None
    diffuse_valid = _attribute(mesh, 'gem2_diffuse_valid', 'POINT') if diffuse_field else None
    try:
        for vertex, index in zip(mesh.vertices, indices):
            start = offset + index * stride
            record = bytearray(raw[start:start + stride])
            point = delta @ vertex.co
            record[:12] = (native_records.position_record(vertex.index, point)
                           or struct.pack('<fff', *point))
            if diffuse_field:
                value = 0xffffffff
                if diffuse and (diffuse_valid is None or diffuse_valid.data[vertex.index].value == 1):
                    value = int(diffuse.data[vertex.index].value) & 0xffffffff
                struct.pack_into('<I', record, diffuse_field[0], value)
            accept(index, bytes(record), 'position_conflict')
        corner_records = {}
        for loop in mesh.loops:
            index = indices[loop.vertex_index]
            record = bytearray(records[index])
            if normal_field:
                begin = normal_field[0]
                record[begin:begin + 12] = native_records.normal_record(loop.index)
            for channel in range(channels):
                uv = uv_value(channel, loop.index)
                begin = tex_field[0] + channel * 8
                record[begin:begin + 8] = native_records.uv_record(loop.index, uv, channel)
            if change_tail:
                normal = Vector(struct.unpack_from('<fff', record, normal_field[0])).normalized()
                tangent = (loop.tangent.copy() if recalc else
                           Vector(struct.unpack_from('<fff', record, layout['fvf_size'])))
                tangent = transform_native_tangent(tangent, normal, delta.to_3x3())
                struct.pack_into('<fff', record, layout['fvf_size'], *tangent)
                if recalc:
                    begin = normal_field[0]
                    sign = native_records.tangent_sign(
                        loop.index, loop.bitangent_sign or 1.0, record[begin:begin + 12])
                    struct.pack_into('<f', record, layout['fvf_size'] + 12, sign)
                elif native_records.transform_sign < 0:
                    begin = layout['fvf_size'] + 12
                    struct.pack_into('<f', record, begin, -struct.unpack_from('<f', record, begin)[0])
            previous = corner_records.get(index)
            if previous is not None and previous != bytes(record):
                if tex_field and previous[tex_field[0]:tex_field[0] + tex_field[1]] != record[tex_field[0]:tex_field[0] + tex_field[1]]:
                    key = 'uv_conflict'
                elif normal_field and previous[normal_field[0]:normal_field[0] + 12] != record[normal_field[0]:normal_field[0] + 12]:
                    key = 'normal_conflict'
                else:
                    key = 'tangent_conflict'
                raise RebuildRequired(_('export_assets.err.' + key, index=index))
            corner_records[index] = bytes(record)
        records.update(corner_records)
    finally:
        if recalc:
            mesh.free_tangents()
    data = bytearray(raw)
    from .native_material import template_mesh_flags
    for slot, section in enumerate(layout['meshes']):
        if section['count']:
            flags = template_mesh_flags(obj.material_slots[slot].material, section['flags'])
            struct.pack_into('<I', data, section['flags_offset'], flags)
    position_changed = False
    for index, record in records.items():
        start = offset + index * stride
        position_changed |= record[:12] != raw[start:start + 12]
        data[start:start + stride] = record
    if native_records.transform_sign < 0:
        index_offset = layout['end'] - 2 * len(layout['indices'])
        for index in range(0, len(layout['indices']), 3):
            a, b, c = layout['indices'][index:index + 3]
            struct.pack_into('<3H', data, index_offset + index * 2, a, c, b)
    if position_changed and layout['used']:
        points = [struct.unpack_from('<fff', data, offset + index * stride) for index in layout['used']]
        struct.pack_into('<6f', data, 8, *(min(point[a] for point in points) for a in range(3)),
                         *(max(point[a] for point in points) for a in range(3)))
    if recoveries is not None:
        recoveries.extend(native_records.recovery)
    return bytes(data)


def patch_vol(raw, obj, delta):
    from .multipart_export import _patch_vol_sidecar
    return _patch_vol_sidecar(raw, obj, delta)


@contextmanager
def evaluated_collision_mesh(obj):
    """Evaluate edited collision geometry on a copy, keeping animation in MDL."""
    keys = obj.data.shape_keys
    active_keys = keys and (not keys.use_relative or
        (obj.show_only_shape_key and obj.active_shape_key_index > 0) or
        any(not key.mute and abs(key.value) > 1e-8 for key in list(keys.key_blocks)[1:]))
    if not active_keys and not any(mod.type != 'ARMATURE' and mod.show_viewport for mod in obj.modifiers):
        yield obj
        return
    import bpy
    copied = obj.copy()
    data = None
    try:
        bpy.context.scene.collection.objects.link(copied)
        for modifier in copied.modifiers:
            if modifier.type == 'ARMATURE':
                modifier.show_viewport = False
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        data = bpy.data.meshes.new_from_object(copied.evaluated_get(graph),
            preserve_all_data_layers=True, depsgraph=graph)
        copied.data = data
        copied.modifiers.clear()
        yield copied
    finally:
        bpy.data.objects.remove(copied, do_unlink=True)
        if data is not None:
            bpy.data.meshes.remove(data)


def collision_payload(obj, transform, raw=None):
    """Patch retained VOL records or encode the current edited collision."""
    from .vehicle_io import _mesh_topology_hash
    with evaluated_collision_mesh(obj) as current:
        if (raw is not None
                and len(current.data.vertices) == obj.get('gem2_vol_vertex_count')
                and _mesh_topology_hash(current.data) == obj.get('gem2_vol_topology_hash')):
            return patch_vol(raw, current, transform)
        from .ply_io import vol_payload
        return vol_payload(current, transform=transform)


def template_payload(obj, world_mats, volume=False, *, recoveries=None):
    from .vehicle_io import _mesh_topology_hash
    source = obj.get('gem2_vol_source' if volume else 'gem2_ply_source')
    raw = None
    if source and os.path.isfile(filesystem_path(source)):
        with open(filesystem_path(source), 'rb') as handle:
            raw = handle.read()
    elif not volume:
        raise RebuildRequired(_('export_assets.err.metadata', file=obj.name))
    expected = obj.get('gem2_vol_topology_hash' if volume else 'gem2_topology_hash')
    if not volume and (not expected or _mesh_topology_hash(obj.data) != expected):
        raise RebuildRequired(_('export_assets.err.topology', file=os.path.basename(source)))
    from .native_binding_contract import model_root, resolve_root_armature
    root = model_root(obj)
    delta = instance_delta(obj, root, world_mats, volume)
    if volume:
        return collision_payload(obj, delta, raw)
    from .native_rig_contract import renamed_bones
    from .native_ply_layout import rewrite_skin_names
    return rewrite_skin_names(patch_ply(raw, obj, delta, recoveries=recoveries),
                              renamed_bones(resolve_root_armature(root)))


def export_template(filepath, instances, world_mats, volume=False):
    result = None
    for obj in instances:
        candidate = template_payload(obj, world_mats, volume)
        if result is not None and candidate != result:
            raise RuntimeError(_('export_assets.err.shared_conflict', file=os.path.basename(filepath)))
        result = candidate
    with open(filesystem_path(filepath), 'wb') as handle:
        handle.write(result)
