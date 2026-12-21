"""Bake shape geometry in the written PLY order while retaining skin bytes."""
from collections import defaultdict
import math
import os
import struct

import bpy

from . import anm_io
from .animation_tools import AnimationSnapshot
from .native_binding_contract import mesh_bone, model_meshes, resolve_root_armature
from .native_ply_layout import read_layout


def merge_groups(root, rig, meshes):
    from .authored_animation import clips
    from .vehicle_io import is_collision_volume
    try:
        selected = {item for row in clips(root) if row['kind'] == 'MESH' for item in row['objects']}
    except (ValueError, TypeError, KeyError):
        return {}
    groups, wanted = defaultdict(list), set()
    for obj in meshes:
        if obj.type != 'MESH' or is_collision_volume(obj):
            continue
        bone = mesh_bone(obj, rig)
        groups[bone].append(obj)
        if obj.get('gem2_animation_mesh_id') in selected:
            wanted.add(bone)
    return {bone: group for bone, group in groups.items() if bone in wanted and len(group) > 1}


def _weights(record, names, palette=None):
    if not names:
        return ()
    weight = struct.unpack_from('<f', record, 12)[0]
    result = defaultdict(float)
    slots = [slot for slot in record[16:20] if slot]
    values = ([1.] if len(slots) == 1 else
              [weight] + [(1. - weight) / (len(slots) - 1)] * (len(slots) - 1)) if slots else []
    for slot, value in zip(slots, values):
        index = palette[slot] if palette is not None and slot < len(palette) else slot
        if value > 1e-6 and index:
            result[names[index - 1]] += value
    return tuple(sorted((name, round(value, 4)) for name, value in result.items()))


def _native_weights(layout):
    result = defaultdict(set)
    for section in layout['meshes']:
        for index in set(layout['indices'][section['first'] * 3:(section['first'] + section['count']) * 3]):
            start = layout['offset'] + index * layout['stride']
            result[index].add(_weights(layout['raw'][start:start + layout['stride']],
                                      layout['skin'], section['palette']))
    return result


def _sample(root, rig, sources, frame):
    from .multipart_export import temporary_merged_model, build_export_data
    with temporary_merged_model(bpy.context, sources, 'mesh_clip', armature=rig, model_root=root) as (merged, arm, _m, _p):
        data = build_export_data(merged, arm, skin_world=frame, capture_loops=True)
        topology = (len(merged.data.vertices), tuple(loop.vertex_index for loop in merged.data.loops),
                    tuple(tuple(poly.vertices) for poly in merged.data.polygons))
        normal = 12 + (8 if data['has_skin'] else 0)
        uv = normal + 12 + (4 if data['native_diffuse'] else 0)
        fields = {'POSITION': (0, 12), 'NORMAL': (normal, 12), 'TEX': (uv, data['uv_count'] * 8)}
        tail = uv + data['uv_count'] * 8
        if data['bump_mats'] and data['stride'] >= tail + 16:
            fields['TANGENT'] = (tail, 16)
        materials = {loop: poly.material_index for poly in merged.data.polygons for loop in poly.loop_indices}
        palettes = data.get('palettes_by_material')
        data['sample_weights'] = {loop: _weights(record, data['skin_names'], palettes[materials[loop]] if palettes else None)
                                  for loop, record in data['loop_records'].items()}
        return data, fields, topology


def _signature(record, fields):
    values = []
    for name in ('POSITION', 'NORMAL', 'TEX'):
        if name not in fields:
            continue
        offset, size = fields[name]
        # UV1 and unknown tails stay in their original exported records.
        size = min(size, 8) if name == 'TEX' else size
        values.extend(round(value, 4) for value in struct.unpack_from('<%df' % (size // 4), record, offset))
    return tuple(values)


def _target_frames(root, rig, sources, path, bone_frame, start, end):
    from .export_files import filesystem_path
    with open(filesystem_path(path), 'rb') as handle:
        layout = read_layout(handle.read())
    if (layout['stride'] >= layout['fvf_size'] + 16
            and any(section['flags'] & 0x100 for section in layout['meshes'])):
        layout['layout']['TANGENT'] = (layout['fvf_size'], 16)
    raw_records = [layout['raw'][layout['offset'] + i * layout['stride']:layout['offset'] + (i + 1) * layout['stride']]
                   for i in range(layout['count'])]
    data, fields, topology = _sample(root, rig, sources, bone_frame)
    baseline = data['loop_records']
    native_weights = _native_weights(layout)
    lookup = defaultdict(list)
    for loop, record in baseline.items():
        lookup[(_signature(record, fields), data['sample_weights'][loop])].append(loop)
    mapping = []
    identical_order = (not layout['skin'] and len(data['records']) == len(raw_records) and all(
        _signature(record, fields) == _signature(raw, layout['layout'])
        for record, raw in zip(data['records'], raw_records)))
    by_record = defaultdict(list)
    for loop, index in data['loop_record_ids'].items():
        by_record[index].append(loop)
    for index, record in enumerate(raw_records):
        matches = by_record[index] if identical_order else list(dict.fromkeys(
            loop for weights in native_weights.get(index, {()})
            for loop in lookup.get((_signature(record, layout['layout']), weights), [])))
        if not matches and index in layout['used']:
            raise ValueError('cannot map exported PLY record %d to evaluated geometry' % index)
        mapping.append(matches)
    result = {}
    for frame in range(start, end + 1):
        bpy.context.scene.frame_set(frame, subframe=0.)
        current, current_fields, current_topology = _sample(root, rig, sources, bone_frame)
        records = current['loop_records']
        if current_topology != topology or current_fields != fields:
            raise ValueError('topology changes at frame %d; use shape keys or stable modifiers' % frame)
        stream, positions = bytearray(), []
        for original, loops in zip(raw_records, mapping):
            record = bytearray(original)
            if loops:
                for name in ('POSITION', 'NORMAL', 'TANGENT'):
                    if name not in layout['layout'] or name not in fields:
                        continue
                    offset, size = fields[name]
                    values = [records[loop][offset:offset + size] for loop in loops]
                    if any(value != values[0] for value in values[1:]):
                        raise ValueError('merged PLY record separates during animation; separate those vertices before export')
                    target_offset, _size = layout['layout'][name]
                    record[target_offset:target_offset + size] = values[0]
            position = struct.unpack_from('<3f', record)
            if not all(math.isfinite(value) for value in position):
                raise ValueError('non-finite mesh animation position')
            positions.append(position)
            stream.extend(record)
        bounds = tuple(min(p[axis] for p in positions) for axis in range(3)) + tuple(
            max(p[axis] for p in positions) for axis in range(3))
        # The outer codec writes the MESH byte length. Payload: range, stream,
        # native per-frame bounds, and two reserved floats.
        result[frame - start] = (struct.pack('<IHH', 0, layout['count'], 1) + stream
                                 + struct.pack('<6f2f', *bounds, 0., 0.))
    return result


def write_clip(path, mdl_path, root, clip, recoveries, meshes=None):
    from .vehicle_io import _primary_volumeview_map, is_collision_volume
    from .mdl_resources import read_resource_text, resource_read_path
    from .native_rig_contract import export_frames
    rig, scene = resolve_root_armature(root), bpy.context.scene
    selected = set(clip['objects'])
    groups, wanted = defaultdict(list), set()
    for obj in (model_meshes(root) if meshes is None else meshes):
        if is_collision_volume(obj):
            continue
        bone = mesh_bone(obj, rig)
        groups[bone].append(obj)
        if obj.get('gem2_animation_mesh_id') in selected:
            wanted.add(bone)
    views = _primary_volumeview_map(read_resource_text(mdl_path))
    worlds = export_frames(rig)[0]
    snapshot = AnimationSnapshot(rig, scene)
    values = [(key, key.value) for objects in groups.values() for obj in objects
              if obj.data.shape_keys for key in obj.data.shape_keys.key_blocks]
    tracks = {}
    try:
        for bone in sorted(wanted):
            try:
                refs = list(dict.fromkeys(views.get(bone, [])))
                if len(refs) != 1:
                    raise ValueError('new MESH tracks need one primary PLY on this bone; combine its parts first')
                # Match the stage geometry at the original scene frame each time.
                scene.frame_set(snapshot.timeline[2], subframe=snapshot.timeline[3])
                tracks[bone] = _target_frames(root, rig, groups[bone],
                    resource_read_path(os.path.dirname(mdl_path), refs[0]), worlds[bone], clip['start'], clip['end'])
            except (ValueError, RuntimeError, OSError) as error:
                recoveries.append({'route_recovery': 'mesh_target_skipped',
                                   'object': clip['sequence'] + '/' + bone + ': ' + str(error)})
    finally:
        snapshot.restore(rig, scene)
        for key, value in values:
            key.value = value
        bpy.context.view_layer.update()
    if not tracks:
        raise ValueError('no compatible mesh target; kept the original animation')
    per_frame = {frame: {} for frame in range(clip['end'] - clip['start'] + 1)}
    keys = {(frame, bone): anm_io.AnmKey(bone, anm_io.B_MESH, mesh=payload)
            for bone, samples in tracks.items() for frame, payload in samples.items()}
    raw = anm_io._encode_frm2(sorted(tracks), per_frame, preserved_keys=keys)
    anm_io._write_atomic(path, raw)
