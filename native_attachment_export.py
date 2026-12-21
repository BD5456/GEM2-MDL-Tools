"""Write current native attachment payloads, including lower LOD and instances."""
import hashlib
import os
import struct

from mathutils import Matrix, Vector

from .mdl_resources import normalized_read_reference, read_resource_text, resource_read_path
from .native_ply_layout import read_layout, rewrite_skin_names
from .native_ply import export_normal_matrix, transform_native_tangent


def transform_ply(raw, delta):
    """Compensate a copied LOD's frame while retaining its other native fields."""
    if delta == Matrix.Identity(4):
        return raw
    layout = read_layout(raw)
    result = bytearray(raw)
    linear = delta.to_3x3()
    reflected = linear.determinant() < 0
    normal_matrix = export_normal_matrix(delta)
    normal_field = layout['layout'].get('NORMAL')
    tail = layout['stride'] - layout['fvf_size']
    linear_changed = linear != Matrix.Identity(3)
    for index in layout['used']:
        start = layout['offset'] + index * layout['stride']
        point = delta @ Vector(struct.unpack_from('<3f', raw, start))
        struct.pack_into('<3f', result, start, *point)
        if normal_field and linear_changed:
            offset = start + normal_field[0]
            normal = (normal_matrix @ Vector(struct.unpack_from('<3f', raw, offset))).normalized()
            struct.pack_into('<3f', result, offset, *normal)
            if tail == 16:
                offset = start + layout['fvf_size']
                tangent = transform_native_tangent(Vector(struct.unpack_from('<3f', raw, offset)), normal, linear)
                struct.pack_into('<3f', result, offset, *tangent)
                if reflected:
                    struct.pack_into('<f', result, offset + 12, -struct.unpack_from('<f', raw, offset + 12)[0])
    if reflected:
        index_offset = layout['end'] - 2 * len(layout['indices'])
        for index in range(0, len(layout['indices']), 3):
            a, b, c = layout['indices'][index:index + 3]
            struct.pack_into('<3H', result, index_offset + index * 2, a, c, b)
    if layout['used']:
        points = [struct.unpack_from('<3f', result, layout['offset'] + index * layout['stride'])
                  for index in layout['used']]
        struct.pack_into('<6f', result, 8,
                         *(min(point[axis] for point in points) for axis in range(3)),
                         *(max(point[axis] for point in points) for axis in range(3)))
    return bytes(result)


def export_scene_resources(root, armature, plan, *, meshes=None, primary=True,
                           excluded=(), referenced_text=None, render_families=None,
                           record_limit=65535, material_mode='AUTO', copy_textures=True,
                           statistics=None):
    """Share identical instance payloads unless a part has an explicit filename."""
    from .mdl_structure import quoted_argument, render_view_instances
    from .native_rig_contract import export_frames, renamed_bones
    from .sidecar_files import referenced_sidecar_names
    from .native_binding_contract import (attachment_recovery, foreign_render_part, model_meshes, model_root,
                                          modifier_recovery, rigid_recovery)
    from .vehicle_io import VOL_KEY, PRIMITIVE_VOL_KEY
    from .vehicle_template import RebuildRequired, instance_delta, template_payload
    from .native_ply_layout import SkinDrawRecoveryError
    text = read_resource_text(plan.source_mdl)
    worlds = export_frames(armature)[0] if armature is not None else {}
    renames = renamed_bones(armature)
    meshes = list(meshes if meshes is not None else model_meshes(root))
    allowed = ({normalized_read_reference(value).casefold()
                for value in referenced_sidecar_names(referenced_text, include_external=True, include_engine=True)}
               if referenced_text is not None else None)
    requests = []
    renamed = {}
    references, written = {}, set()
    merged_targets = set()
    if primary and render_families is not None:
        from .mesh_animation import merge_groups
        from .native_part_export import rebuild_part
        from .vehicle_render_parts import merged_sources, reserve_renames, vehicle_rig
        animated = merge_groups(root, armature, meshes)
        animated_members = {o for group in animated.values() for o in group}
        combined = merged_sources(armature, [o for o in meshes if o not in animated_members], text)
        if vehicle_rig(armature):
            from collections import Counter
            reserved = Counter(
                str(o.get('gem2_vehicle_ply_file')).casefold() for o in meshes
                if o not in combined and o.get('gem2_vehicle_ply_file'))
            plan.vehicle_unique_parts = {name for name, count in reserved.items() if count == 1}
            plan.vehicle_part_names = set(reserved)
            from .vehicle_io import _primary_volumeview_map
            primaries = {name.casefold() for refs in _primary_volumeview_map(text).values() for name in refs}
            source_files = {name.casefold() for name in os.listdir(plan.source_dir)
                            if name.lower().endswith('.ply')}
            plan.vehicle_part_names.update(source_files - primaries)
            renamed = plan.vehicle_renames = reserve_renames(
                (o for o in meshes if o not in combined and o not in animated_members),
                plan.vehicle_part_names, source_files)
        if combined:
            anchor = combined[0]
            for obj in combined:
                render_families[obj] = []
            rebuild_part(anchor, root, armature, worlds, plan, sources=combined,
                record_limit=record_limit, material_mode=material_mode, copy_textures=copy_textures,
                statistics=statistics, vehicle_views=render_families)
            merged_targets.update(combined)
        for bone, group in animated.items():
            anchor = group[0]
            family = rebuild_part(anchor, root, armature, worlds, plan, sources=group,
                record_limit=record_limit, material_mode=material_mode, copy_textures=copy_textures,
                statistics=statistics, attachment_bone=bone)
            render_families[anchor] = family
            for consumed in group[1:]:
                render_families[consumed] = []
            merged_targets.update(group)
            plan.export_recovery.append({'route_recovery': 'mesh_parts_merged',
                'object': bone + ': ' + ', '.join(obj.name for obj in group)})
    for obj in meshes:
        if obj in merged_targets:
            continue
        if obj.get(PRIMITIVE_VOL_KEY):
            continue
        volume = bool(obj.get(VOL_KEY))
        if volume:
            reference = obj.get('gem2_vol_file')
            if reference and (allowed is None or normalized_read_reference(reference).casefold() in allowed):
                source = obj['gem2_vol_source']
                requests.append((obj, reference, source, template_payload(obj, worlds, True)))
                if not os.path.isfile(source):
                    plan.export_recovery.append({'object': obj.name, 'resource_recovery': 'volume_restored',
                                                 'source_reference': source})
            continue
        original = obj.get('gem2_vehicle_ply_file')
        slots = render_view_instances(text, original) if original else []
        instance = obj.get('gem2_vehicle_instance', 0)
        has_slot = 0 <= instance < len(slots)
        payload = None
        recoveries = []
        if primary and render_families is not None:
            transferred = foreign_render_part(obj, root, armature)
            if original and (transferred or not has_slot):
                plan.export_recovery.append({'object': obj.name,
                    'resource_recovery': 'mesh_rebuilt', 'reason': (
                        'Transferred from another native model' if transferred else
                        'Render view is absent from the current source MDL')})
            if original and model_root(obj) is root and not transferred and has_slot:
                try:
                    from .export_recovery import recovered_ply_mesh, recovery_rows
                    with recovered_ply_mesh(obj, armature) as current:
                        payload = template_payload(current, worlds, recoveries=recoveries)
                        recoveries.extend(recovery_rows(current))
                except RebuildRequired as error:
                    plan.export_recovery.append({'object': obj.name,
                        'resource_recovery': 'mesh_rebuilt', 'reason': str(error)})
            if original and model_root(obj) is root:
                # This is also needed when topology/modifiers select the
                # rebuild route instead of the fast native-record patch.
                delta = root.matrix_world.inverted() @ obj.matrix_world
                if delta.to_3x3().determinant() == 0:
                    plan.export_recovery.append({'object': obj.name,
                        'resource_recovery': 'collapsed_transform'})
            if payload is not None and (material_mode != 'AUTO'
                    or read_layout(payload)['count'] > record_limit):
                payload = None
            if payload is None:
                from .native_part_export import rebuild_part
                render_families[obj] = rebuild_part(obj, root, armature, worlds, plan,
                    record_limit=record_limit, material_mode=material_mode, copy_textures=copy_textures,
                    statistics=statistics)
                continue
            plan.export_recovery.extend(recoveries)
            if recovery := modifier_recovery(obj):
                plan.export_recovery.append(recovery)
            if recovery := rigid_recovery(obj, armature):
                plan.export_recovery.append(recovery)
            if recovery := attachment_recovery(obj, armature):
                plan.export_recovery.append(recovery)
            if statistics is not None:
                statistics[obj] = {'evaluated_vertices': len(obj.data.vertices),
                                   'total_records': read_layout(payload)['count'],
                                   'palette_groups': 0, 'truncated_influence_vertices': 0}
        if not original:
            continue
        family_views = []
        if has_slot:
            _owner, view, family = slots[instance]
            from .mdl_structure import lod_view_blocks
            family_views = [view] if family is view else lod_view_blocks(family)
        family_refs = [quoted_argument(text, view) for view in family_views] or [original]
        pending = []
        for index, reference in enumerate(family_refs):
            if not reference or reference.casefold() in excluded or (index == 0 and not primary):
                continue
            if allowed is not None and normalized_read_reference(reference).casefold() not in allowed:
                continue
            source = resource_read_path(plan.source_dir, reference)
            if not os.path.isfile(source):
                continue
            pending.append((index, reference, source))
        if not pending:
            continue
        delta = instance_delta(obj, root, worlds)
        for index, reference, source in pending:
            if index == 0:
                current_payload = payload if payload is not None else template_payload(obj, worlds)
            else:
                with open(source, 'rb') as handle:
                    current_payload = rewrite_skin_names(transform_ply(handle.read(), delta), renames)
            current_payload = plan.scene_material_payload(obj, source, current_payload,
                                                          copy_textures=copy_textures)
            try:
                current_payload = plan.fit_skin_draws(reference, current_payload,
                    record_limit=record_limit if index == 0 and primary and render_families is not None else None)
            except SkinDrawRecoveryError:
                # The exact native patch did not fit; the scene writer can
                # allocate additional VolumeViews on the same attachment.
                from .native_part_export import rebuild_part
                render_families[obj] = rebuild_part(obj, root, armature, worlds, plan,
                    record_limit=record_limit, material_mode=material_mode, copy_textures=copy_textures,
                    statistics=statistics)
                break
            if index == 0 and obj in renamed:
                # Keep the source slot for MDL lookup and materials, but do not
                # fold an explicitly renamed view back into a shared source PLY.
                relative = renamed[obj]
                plan.write_payload(source, relative, current_payload, materials_staged=True)
                references.setdefault(obj, {})[normalized_read_reference(reference).casefold()] = relative
                written.add(relative.casefold())
            else:
                requests.append((obj, reference, source, current_payload))
    grouped = {}
    for request in requests:
        grouped.setdefault(os.path.normcase(os.path.realpath(request[2])), []).append(request)
    for group in grouped.values():
        source = group[0][2]
        original = None
        if os.path.isfile(source):
            with open(source, 'rb') as handle:
                original = handle.read()
        baseline = next((payload for _obj, _ref, _src, payload in group if payload == original), group[0][3])
        paths = {}
        for obj, reference, source, payload in group:
            digest = hashlib.sha256(payload).hexdigest()[:12]
            if digest not in paths:
                if payload == baseline:
                    relative = plan.reference(reference) if original is not None else plan.output_path(source)
                else:
                    allocated = plan.allocation.output_path(source, variant=digest)
                    relative = os.path.relpath(os.path.join(plan.package_stage_dir, allocated), plan.stage_dir).replace('\\', '/')
                plan.write_payload(source, relative, payload, materials_staged=not bool(obj.get(VOL_KEY)))
                paths[digest] = relative
                written.add(relative.casefold())
            references.setdefault(obj, {})[normalized_read_reference(reference).casefold()] = paths[digest]
    if render_families is not None:
        written.update(reference.casefold() for values in render_families.values() for reference in values)
    return references, written
