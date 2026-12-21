"""Rebuild edited and authored native render parts with the ordinary writer."""
import hashlib
import os
import tempfile

import bpy
from mathutils import Matrix


def render_parts(root):
    from .native_binding_contract import model_meshes
    from .vehicle_io import is_collision_volume
    return [obj for obj in model_meshes(root) if not is_collision_volume(obj)]


def allocate_material_variants(meshes, allocation):
    """Give differently edited native copies independent package resources."""
    from . import multipart_export as writer
    from .mtl_io import native_material_document
    from .native_material import material_signature, source_settings
    from .vehicle_io import _material_texture_images, _resolved_image_path

    groups, seen, manual_materials = {}, set(), []
    for obj in meshes:
        for slot in obj.material_slots:
            material = slot.material
            if material is None or material.as_pointer() in seen:
                continue
            seen.add(material.as_pointer())
            source = material.get('gem2_mtl_source') or material.get('gem2_ply_mtl_source')
            native_name = writer._native_material_name(material)
            override = str(material.get('gem2_export_mtl_name') or
                           getattr(material, 'gem2_export_mtl_name', '') or '').strip()
            if override and not writer._same_mtl_name(override, native_name):
                manual_materials.append(material)
            if not source or (override and not writer._same_mtl_name(override, native_name)):
                continue
            document = native_material_document(material)
            if document is None:
                continue
            settings = material_signature(material, document['text'],
                legacy_import=document.get('legacy_import', False))
            original_mode, original_threshold = source_settings(document['text'])
            unchanged = settings == (original_mode, original_threshold if original_mode == 'test' else None)
            images, _all = _material_texture_images(material)
            bindings = []
            for role in ('diffuse', 'bump', 'specular'):
                image = images.get(role)
                path = _resolved_image_path(image) if image is not None else ''
                imported = document['images'].get(role, {})
                edited = bool(image is not None and (image.is_dirty or image.packed_file))
                identity = (('image', image.as_pointer()) if edited or (image is not None and not path)
                            else ('path', os.path.normcase(os.path.realpath(path))) if path else None)
                bindings.append((role, identity))
                expected = imported.get('path') or ''
                unchanged = unchanged and not edited and (
                    os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(expected))
                    if path and expected else not path and not expected)
            signature = (settings, tuple(bindings))
            groups.setdefault(os.path.normcase(os.path.realpath(source)), []).append(
                (material, signature, unchanged))
    for rows in groups.values():
        baseline = next((signature for _material, signature, unchanged in rows if unchanged), rows[0][1])
        variants = {}
        for material, signature, _unchanged in rows:
            if signature == baseline:
                continue
            variant = variants.setdefault(signature,
                'mtl_' + hashlib.sha256(material.name.encode('utf-8')).hexdigest()[:12])
            allocation.material_variants[material.as_pointer()] = variant
    # All parts in a package share this namespace. Allocating per part alone
    # would bind differently edited materials to the same manual filename.
    names, rows = writer._allocate_material_filenames(manual_materials)
    allocation.material_filenames.update(names)
    by_name = {row['object']: row for row in rows}
    allocation.material_name_recovery.update({material.as_pointer(): by_name[material.name]
        for material in manual_materials if material.name in by_name})


def rebuild_part(obj, root, armature, worlds, plan, *, record_limit=65535,
                 material_mode='AUTO', copy_textures=True, statistics=None, attachment_bone=None,
                 sources=None, vehicle_views=None):
    from . import multipart_export as writer
    from .mtl_io import export_mtl
    from .native_binding_contract import mesh_bone
    from .gem2_export import _stage_material_textures

    # Keep authored resource directories distinct after ASCII conversion,
    # truncation and Windows' case-insensitive filename lookup.
    label = (writer._ascii_component(obj.name, 'part', max_length=24) + '_' +
             hashlib.sha256(obj.name.encode('utf-8')).hexdigest()[:12])
    source = obj.get('gem2_ply_source') or os.path.join(plan.source_dir, '_gem2_parts', label + '.ply')
    frame = worlds.get(attachment_bone or mesh_bone(obj, armature), Matrix.Identity(4))
    references = []
    material_sources = {}
    with writer.temporary_merged_model(bpy.context, list(sources) if sources is not None else [obj], label,
            armature=armature, model_root=root,
            material_sources=material_sources) as (merged, rig, materials, _palette):
        name_recoveries = []
        for material in materials:
            original = material_sources[material.as_pointer()]
            if original is not None and original.as_pointer() in plan.allocation.material_filenames:
                key = original.as_pointer()
                material[writer._GENERATED_MTL_NAME_KEY] = plan.allocation.material_filenames[key]
                if key in plan.allocation.material_name_recovery:
                    name_recoveries.append(plan.allocation.material_name_recovery[key])
        name_recoveries.extend(writer._ensure_unique_material_filenames(materials))
        requested_bump = (set() if material_mode == 'SIMPLE' else
                          {material.name for material in materials if material}
                          if material_mode == 'BUMP' else None)
        data = writer.build_export_data(merged, rig, skin_world=frame, bump_mats=requested_bump)
        plan.export_recovery.extend(name_recoveries)
        if statistics is not None and vehicle_views is None:
            statistics[obj] = {'evaluated_vertices': len(merged.data.vertices),
                               'total_records': len(data['records']),
                               'palette_groups': len(_palette),
                               'has_skin': data['has_skin'], 'skin_names': data['skin_names'],
                               'truncated_influence_vertices': data['truncated_influence_vertices']}
        bump = set(data.get('bump_mats') or ())
        for material in materials:
            native_source = material.get('gem2_mtl_source') or material.get('gem2_ply_mtl_source')
            if native_source and os.path.isfile(writer._filesystem_path(native_source)):
                filename = writer._material_filename(material)
                renamed = not writer._same_mtl_name(filename, writer._native_material_name(material))
                allocated_material = (plan.allocation.output_path(os.path.join(
                    plan.source_dir, '_gem2_materials', filename)) if renamed else
                    plan.allocation.output_path(native_source, variant=
                        plan.allocation.material_variants.get(
                            material_sources[material.as_pointer()].as_pointer(), '')))
                relative = os.path.relpath(os.path.join(plan.package_stage_dir, allocated_material), plan.stage_dir)
                if renamed:
                    with open(writer._filesystem_path(native_source), 'rb') as handle:
                        plan.write_payload(native_source, relative, handle.read())
                else:
                    plan.reference(native_source)
                    plan._copy(native_source, relative)
                identity = os.path.normcase(os.path.realpath(native_source))
                plan.material_outputs.setdefault(identity, set()).add(relative)
                plan.allocation.material_outputs.setdefault(identity, set()).add(allocated_material)
                original = material_sources[material.as_pointer()]
                key = os.path.normcase(os.path.normpath(allocated_material))
                donors = plan.allocation.material_donors.setdefault(key, [])
                if original is not None and original not in donors:
                    donors.append(original)
            else:
                filename = writer._material_filename(material)
                material_source = os.path.join(plan.source_dir, '_gem2_parts', label, filename)
                allocated_material = plan.allocation.output_path(material_source)
                relative = os.path.relpath(os.path.join(plan.package_stage_dir, allocated_material), plan.stage_dir)
                destination = os.path.join(plan.stage_dir, relative)
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                textures = (_stage_material_textures(os.path.dirname(destination), [material], bump,
                            mesh=merged.data, preserve_native=material_mode != 'SIMPLE')
                            if copy_textures else {})
                refs = textures.get(writer._material_key(material), {})
                plan.export_recovery.extend(refs.get('_export_recovery', []))
                refs = writer._stage_flat_diffuse(os.path.dirname(destination), material, refs)
                export_mtl(destination, material, 'BUMP' if material.name in bump else 'SIMPLE',
                           texture_names=refs)
            # Material tokens are relative to the owning MDL, even when this
            # rebuilt PLY is emitted into a different _gem2_shared directory.
            material['gem2_export_mtl_name'] = ''
            if hasattr(material, 'gem2_export_mtl_name'):
                material.gem2_export_mtl_name = ''
            material[writer._GENERATED_MTL_NAME_KEY] = plan.material_reference(
                os.path.join(plan.stage_dir, relative))
        with tempfile.TemporaryDirectory(prefix='.native_part_',
                dir=writer._filesystem_path(plan.stage_dir, force=True)) as scratch:
            from .vehicle_render_parts import split_data, part_name, vehicle_rig, rebuilt_name
            from .native_attachment_export import transform_ply
            owner = attachment_bone or mesh_bone(obj, armature)
            if vehicle_views is not None:
                groups = split_data(data, rig, owner)
            else:
                groups = [(owner, data)]
            plan.export_recovery.extend(data['export_recovery'])
            for bone, group in groups:
                if vehicle_views is not None:
                    key = (obj, bone, group['has_skin'])
                    references = vehicle_views[key] = []
                    if statistics is not None:
                        statistics[key] = dict(evaluated_vertices=len(group['records']),
                            total_records=len(group['records']), palette_groups=len(group['skin_names']),
                            has_skin=group['has_skin'], skin_names=group['skin_names'],
                            truncated_influence_vertices=group['truncated_influence_vertices'])
                for index, payload in enumerate(writer.partition_export_data(group, record_limit)):
                    path = os.path.join(scratch, 'part.ply')
                    writer.write_ply_payload(path, payload, group['has_skin'], group['skin_names'])
                    with open(writer._filesystem_path(path), 'rb') as handle:
                        raw = handle.read()
                    if vehicle_views is not None:
                        if bone != owner:
                            raw = transform_ply(raw, worlds[bone].inverted() @ frame)
                        relative = part_name(bone, group['has_skin'], index, plan.vehicle_part_names)
                    elif vehicle_rig(rig) and hasattr(plan, 'vehicle_part_names'):
                        relative = rebuilt_name(obj, source, bone, index, plan)
                    else:
                        variant = 'part_' + hashlib.sha256((obj.name + '|' + str(index)).encode('utf-8')).hexdigest()[:12]
                        allocated_part = plan.allocate_ply(source, variant=variant)
                        relative = os.path.relpath(os.path.join(plan.package_stage_dir, allocated_part), plan.stage_dir).replace('\\', '/')
                    plan.write_payload(source, relative, raw, materials_staged=True)
                    references.append(relative)
    return references
