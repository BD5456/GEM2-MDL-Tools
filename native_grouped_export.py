"""Selected native rigid parts retain separate PLYs and their attachment bones.

The 1.4.1 contributor archive's attachment grouping motivated this route.
Use the current native resource, LOD and collision writers for its payloads.
"""
import os
import shutil
import tempfile

from .export_files import filesystem_path
from .native_binding_contract import mesh_bone, model_meshes, model_root, resolve_root_armature
from .native_ply_layout import read_layout


def grouped_context(meshes):
    from .multipart_export import resolve_shared_armature
    from .native_ply import export_has_skin
    from .native_lod import lod_objects
    armature = resolve_shared_armature(meshes)
    authored_lod = any(lod_objects(obj) for obj in meshes)
    from .vehicle_tracks import TRACK_SIDE
    from .vehicle_render_parts import vehicle_rig
    has_track = any(obj.get(TRACK_SIDE) for obj in meshes)
    vehicle = vehicle_rig(armature)
    if armature is None or (not (authored_lod or has_track or vehicle) and any(export_has_skin(obj, armature) for obj in meshes)):
        return None
    roots = {model_root(obj) for obj in meshes}
    if len(roots) != 1 or None in roots:
        return None
    root = next(iter(roots))
    if resolve_root_armature(root) is not armature:
        return None
    groups = {}
    for obj in meshes:
        groups.setdefault(mesh_bone(obj, armature), []).append(obj)
    return (root, armature, groups) if len(groups) > 1 or authored_lod or vehicle else None


def analyze_groups(context, meshes, record_limit, classification, *, native_context=None):
    from . import multipart_export as writer
    from .native_ply import export_has_skin
    root, armature, groups = native_context or grouped_context(meshes)
    parts, vertices, records, palette, truncated = [], 0, 0, 0, 0
    recoveries = []
    from .vehicle_render_parts import merged_sources, split_data, vehicle_rig
    from .mdl_resources import read_resource_text
    combined = merged_sources(armature, meshes, read_resource_text(armature['gem2_mdl_path'])) if vehicle_rig(armature) else []
    batches = [([obj], bone) for bone, members in groups.items() for obj in members if obj not in combined]
    if combined:
        batches.append((combined, mesh_bone(combined[0], armature)))
    for members, bone in batches:
        with writer.temporary_merged_model(context, members, 'preflight',
                armature=armature, model_root=root) as (merged, rig, _materials, names):
            data = writer.build_export_data(merged, rig,
                skin_world=writer._preview_skin_world(armature, bone))
            partitions = split_data(data, rig, bone) if members is combined else [(bone, data)]
            for target, group in partitions:
                for payload in writer.partition_export_data(group, record_limit):
                    parts.append({'records': len(payload['records']), 'bone': target,
                                  'triangles': sum(len(values) for values in payload['tris_by_mat']),
                                  'materials': len(payload['active_material_indices'])})
                records += len(group['records'])
                palette += len(group['skin_names'])
            vertices += len(merged.data.vertices)
            truncated += data['truncated_influence_vertices']
            recoveries.extend(data['export_recovery'])
    return {'source_meshes': len(meshes), 'source_vertices': sum(len(obj.data.vertices) for obj in meshes),
            'evaluated_vertices': vertices, 'triangles': sum(part['triangles'] for part in parts),
            'total_records': records, 'record_limit': record_limit, 'required_parts': len(parts),
            'parts': parts, 'palette_groups': palette,
            'has_skin': any(export_has_skin(obj, armature) for obj in meshes),
            'truncated_influence_vertices': truncated, 'object_type_classification': classification,
            'attachment_groups': list(dict.fromkeys(p['bone'] for p in parts)), 'export_recovery': recoveries}


def _force_material_mode(plan, mode):
    """Apply the existing SIMPLE/BUMP control after localizing native textures."""
    if mode == 'AUTO':
        return
    from .mtl_io import export_mtl, native_material_document
    from .mtl_source import parse_mtl_bytes
    from .native_material import texture_references
    for relative, donors in plan.allocation.material_donors.items():
        path = os.path.join(plan.stage_dir, relative)
        if not donors or not os.path.isfile(filesystem_path(path)):
            continue
        with open(filesystem_path(path), 'rb') as handle:
            raw = handle.read()
        parsed = parse_mtl_bytes(raw)
        refs = {role: parsed[role] for role in ('diffuse', 'bump', 'specular') if parsed[role]}
        document = native_material_document(donors[0])
        if document:
            from .mtl_source import decode_mtl_bytes
            current = {}
            for role, token in texture_references(decode_mtl_bytes(raw)[0]):
                current.setdefault(role, []).append(token)
            positions, replacements = {}, {}
            for role, token in texture_references(document['text']):
                index = positions.get(role, 0)
                if index < len(current.get(role, [])):
                    replacements[role, token] = current[role][index]
                positions[role] = index + 1
            refs['_gem2_native_texture_tokens'] = replacements
        export_mtl(path, donors[0], mode, texture_names=refs, preserve_native=mode != 'SIMPLE')


def export_groups(context, filepath, meshes, volumes, *, record_limit, material_mode,
                  copy_textures, item_icon_settings, export_highest_lod_only, progress,
                  export_fix_headgear_root, target_game, export_object_type, classification):
    from . import multipart_export as writer, sidecar_files, vehicle_io
    from .export_options import object_mode, report_progress, rebase_output_paths
    from .mdl_resources import read_resource_document
    from .native_attachment_export import export_scene_resources
    from .native_part_export import allocate_material_variants
    from .native_rig_contract import (renamed_bones, rewrite_mdl, rewrite_mesh_attachments,
                                      rewrite_primitive_transforms)
    from .portable_resources import ModelResourcePlan
    from .native_lod import apply_authored_lods, with_lods

    root, armature, groups = grouped_context(meshes)
    entity, output_dir, mdl_path = writer.resolve_export_destination(filepath)
    os.makedirs(filesystem_path(os.path.dirname(output_dir)), exist_ok=True)
    stage = tempfile.mkdtemp(prefix='.' + entity + '_stage_', dir=os.path.dirname(output_dir))
    source_mdl = armature['gem2_mdl_path']
    source_dir = os.path.dirname(source_mdl)
    stage_mdl = os.path.join(stage, entity + '.mdl')
    stage_def = os.path.join(stage, entity + '.def')
    mode = str(material_mode or 'AUTO').upper()
    if mode not in {'AUTO', 'SIMPLE', 'BUMP'}:
        mode = 'AUTO'
    try:
        with object_mode(context):
            participants = list(meshes) + [obj for obj in model_meshes(root)
                                           if vehicle_io.is_collision_volume(obj)]
            scene_writers = sidecar_files.model_scene_writers(meshes)
            plan = ModelResourcePlan(stage, source_mdl, scene_writers, output_mdl=stage_mdl,
                                     bone_names=renamed_bones(armature))
            allocate_material_variants(with_lods(meshes), plan.allocation)
            source_text, encoding = read_resource_document(source_mdl)
            text = rewrite_mdl(armature, source_text, meshes=participants, recoveries=plan.export_recovery)
            lod = sidecar_files.lod_info(text)
            families, statistics = {}, {}
            references, _written = export_scene_resources(root, armature, plan,
                meshes=participants, render_families=families, record_limit=record_limit,
                material_mode=mode, copy_textures=copy_textures, statistics=statistics)
            text = rewrite_mesh_attachments(armature, text, participants, references,
                source_text=source_text, root=root, render_families=families)
            text = apply_authored_lods(text, root, armature, plan, meshes, references, families,
                record_limit=record_limit, material_mode=mode, copy_textures=copy_textures,
                highest_only=export_highest_lod_only)
            if export_highest_lod_only:
                text = sidecar_files.highest_detail_mdl(text)
            text = rewrite_primitive_transforms(armature, text, participants,
                output_dir=stage, source_text=source_text)
            text = plan.rewrite_mdl(text)
            with open(filesystem_path(stage_mdl), 'wb') as handle:
                handle.write(text.encode(encoding))
            source_def = writer._write_base_def(stage_def, armature, meshes[0],
                entity + '.mdl', export_object_type, track_meshes=meshes)
            from .equipment_mdl import repair_exported_headgear_mdl
            from .native_ply import export_has_skin
            headgear = repair_exported_headgear_mdl(stage_mdl, stage_def,
                is_rigid=not any(export_has_skin(obj, armature) for obj in meshes),
                enabled=export_fix_headgear_root, target_game=target_game,
                export_object_type=export_object_type)
            compatibility = None
            if target_game != 'PRESERVE':
                from .mdl_compat import convert_mdl_file
                compatibility = convert_mdl_file(stage_mdl, target_game)
            plan.stage(process_preexisting=True)
            texture_report = vehicle_io._export_vehicle_textures(stage, source_dir, meshes,
                material_outputs=plan.material_map(), include_local_materials=False,
                material_donors=plan.allocation.material_donors)
            plan.export_recovery.extend(texture_report['export_recovery'])
            _force_material_mode(plan, mode)
            animations = vehicle_io._export_vehicle_animations(stage, source_dir, source_mdl, plan)
            text = vehicle_io.read_resource_text(stage_mdl)
            standalone = [obj for obj in volumes if model_root(obj) is not root]
            writer._write_vol_sidecars(stage, standalone,
                reserved_names=vehicle_io._find_volume_map(text))
            copied, missing = sidecar_files.stage_referenced_sidecars(stage, text, source_dir,
                scene_writers, source_mdl=source_mdl)
            copied = list(dict.fromkeys(copied + plan.copied))
            missing = list(dict.fromkeys(missing + plan.missing + animations['missing_files']))
            icon = None
            if item_icon_settings is not None:
                from .item_icon import write_item_icon
                icon = write_item_icon(stage_mdl, item_icon_settings)
            from .native_preview import write_preview
            write_preview(stage_mdl, root)
            from .authored_animation import export_clips
            animations['authored'] = export_clips(stage_mdl, root, plan.export_recovery,
                                                 meshes=meshes, previous_dir=output_dir)
            report_progress(progress, .85)

            parts, group_rows, bump_materials, seen = [], [], set(), set()
            scene_triangles = 0
            for bone, refs in vehicle_io._primary_volumeview_map(text).items():
                rows = []
                for reference in refs:
                    path = os.path.join(stage, reference)
                    with open(filesystem_path(path), 'rb') as handle:
                        layout = read_layout(handle.read())
                    part = {'filename': reference, 'path': os.path.join(output_dir, reference),
                            'records': layout['count'], 'triangles': len(layout['indices']) // 3,
                            'stride': layout['stride'], 'bone': bone}
                    scene_triangles += part['triangles']
                    if reference not in seen:
                        parts.append(part)
                        seen.add(reference)
                    rows.append(reference)
                    bump_materials.update(section['material'] for section in layout['meshes']
                                          if section['flags'] & 0x100)
                group_rows.append({'bone': bone, 'ply_files': rows,
                                   'meshes': [obj.name for obj in groups.get(bone, [])]})
            records = sum(part['records'] for part in parts)
            total_records = sum(row['total_records'] for row in statistics.values())
            summary = {'output_dir': output_dir, 'entity_name': entity, 'mdl_path': mdl_path,
                'def_path': os.path.join(output_dir, entity + '.def'), 'source_def_path': source_def,
                'parts': parts, 'ply_paths': [part['path'] for part in parts], 'groups': group_rows,
                'source_meshes': len(meshes), 'source_vertices': sum(len(obj.data.vertices) for obj in meshes),
                'evaluated_vertices': sum(row['evaluated_vertices'] for row in statistics.values()),
                'triangles': scene_triangles, 'total_records': total_records, 'written_records': records,
                'duplicated_boundary_records': max(0, records - total_records),
                'record_limit': record_limit,
                'palette_groups': sum(row['palette_groups'] for row in statistics.values()),
                'truncated_influence_vertices': sum(row['truncated_influence_vertices'] for row in statistics.values()),
                'export_recovery': plan.export_recovery,
                'attachment_bone': next(iter(groups)), 'bump_mats': sorted(bump_materials),
                'stride': parts[0]['stride'] if parts else None, 'headgear_root_fix': headgear,
                'target_game': target_game, 'object_type_classification': classification,
                'mdl_compatibility': compatibility, 'animation_assets': animations, 'item_icon': icon,
                'copied_sidecars': copied, 'missing_sidecars': missing,
                'vol_paths': [os.path.join(output_dir, name) for name in writer._relative_files(stage)
                              if name.lower().endswith('.vol')],
                'lod': dict(lod, highest_only=bool(export_highest_lod_only)),
                'selfcheck': {'parts': [], 'warnings': []}}
            sidecar_files.write_metadata(stage, None, export_highest_lod_only)
            cleanup = sidecar_files.prepare_asset_commit(output_dir, stage)
            stale = {name.casefold() for name in cleanup['stale']}
            summary['retained_output_files'] = cleanup['retained']
            generated = {reference for values in families.values() for reference in values}

            def check_output(_destination):
                result = {'parts': [], 'warnings': []}
                for part in parts:
                    if part['filename'] in generated:
                        owner = next(obj for obj, paths in families.items() if part['filename'] in paths)
                        data = statistics[owner]
                        checked = writer._post_export_selfcheck([part], data, data.get('skin_names', []))
                        result['parts'].extend(checked['parts'])
                        result['warnings'].extend(checked['warnings'])
                    else:
                        with open(filesystem_path(part['path']), 'rb') as handle:
                            read_layout(handle.read())
                        result['parts'].append(dict(part, native_layout_preserved=True))
                return result

            summary['selfcheck'] = writer._commit_staged_files(stage, output_dir,
                lambda relative: relative.replace('\\', '/').casefold() in stale,
                validate_output=check_output)
            rebase_output_paths(summary, stage, output_dir)
            report_progress(progress, 1.)
            return summary
    except BaseException:
        shutil.rmtree(filesystem_path(stage, force=True), ignore_errors=True)
        raise
