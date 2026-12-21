"""
GEM2 export orchestration.
Combines PLY + MDL + MTL export into a single workflow.
"""
from contextlib import contextmanager
import hashlib
import os
from os import path, makedirs
import shutil
import tempfile
import uuid
import bpy
from .i18n import _
from .texture_export import (
    TextureStager,
    convert_staged_to_tga,
    image_alpha_profile,
    image_reference_stem,
    material_uv_triangles,
    normal_staging_variant,
    resolve_material_image,
    resolved_image_path,
)


def _same_rna(left, right):
    if left is right:
        return True
    if left is None or right is None:
        return False
    try:
        return int(left.as_pointer()) == int(right.as_pointer())
    except (AttributeError, TypeError, ValueError, ReferenceError):
        return False


def _armature_for_mesh(mesh_obj):
    """Resolve the deforming armature from the mesh, never scene size."""
    modifiers = [modifier for modifier in mesh_obj.modifiers
                 if modifier.type == 'ARMATURE']
    if len(modifiers) > 1:
        raise RuntimeError(
            "Mesh %r has more than one Armature modifier" % mesh_obj.name)
    targets = [modifier.object for modifier in modifiers if modifier.object]
    if any(modifier.object is None for modifier in modifiers):
        raise RuntimeError(
            "Mesh %r has an Armature modifier without an armature object"
            % mesh_obj.name)
    unique = []
    for target in targets:
        if getattr(target, 'type', None) != 'ARMATURE':
            raise RuntimeError(
                "Mesh %r has an Armature modifier targeting a non-armature object"
                % mesh_obj.name)
        if not any(_same_rna(target, item) for item in unique):
            unique.append(target)
    parent = mesh_obj.parent if mesh_obj.parent and mesh_obj.parent.type == 'ARMATURE' else None
    if parent is not None and not any(_same_rna(parent, item) for item in unique):
        unique.append(parent)
    imported = mesh_obj.get('gem2_ply_armature')
    if not unique and imported is not None and getattr(imported, 'type', None) == 'ARMATURE':
        unique.append(imported)
    if len(unique) > 1:
        raise RuntimeError(
            "Mesh %r is bound to more than one armature" % mesh_obj.name)
    return unique[0] if unique else None


def _get_mesh_and_armature():
    from .vehicle_io import is_collision_volume

    all_meshes = [o for o in bpy.context.scene.objects
                  if o.type == 'MESH' and not is_collision_volume(o)]
    if not all_meshes:
        return None, None
    active = getattr(bpy.context.view_layer.objects, 'active', None)
    if (active is not None and active.type == 'MESH'
            and not is_collision_volume(active)):
        mesh_obj = active
    else:
        selected = [obj for obj in bpy.context.selected_objects
                    if obj.type == 'MESH' and not is_collision_volume(obj)]
        pool = selected or all_meshes
        mesh_obj = max(pool, key=lambda m: len(m.vertex_groups))
    return mesh_obj, _armature_for_mesh(mesh_obj)


def _material_key(material):
    try:
        return material.as_pointer()
    except (AttributeError, RuntimeError):
        return id(material)


def _material_semantic_name(material):
    value = material.get("mowas2_material_semantic_name")
    return str(value or getattr(material, "name", "material"))


def _material_source_mode(material, image, stem):
    text = " ".join((
        _material_semantic_name(material),
        getattr(material, "name", ""),
        getattr(image, "name", ""),
        stem,
    )).casefold()
    return "kk" if "cf_" in text or "cf_s_" in text else "mmd"


def _infer_material_alpha_mode(material, image, ref, uv_triangles=None):
    """Resolve generic alpha without persisting an automatic override."""
    # Imported PMX materials generally do not carry gem2_blend_mode yet. Keep
    # one classifier for all export routes so a pupil or transparent garment
    # cannot silently become ``blend none`` in the generic path.
    from . import mowas2_pipeline as pipeline

    semantic = _material_semantic_name(material)
    stem = str(ref.get("stem") or getattr(image, "name", ""))
    explicit = str(material.get("gem2_blend_mode", "") or "").lower()
    explicit_mode = explicit in {"none", "blend", "test"}
    profile = image_alpha_profile(
        image, uv_triangles=None if explicit_mode else uv_triangles)
    known = profile is not None
    if profile is None:
        profile = {
            "has_alpha": False,
            "partial_ratio": 0.0,
            "transparent_ratio": 0.0,
            "opaque_ratio": 1.0,
            "min_alpha": 1.0,
            "max_alpha": 1.0,
        }
    if explicit_mode:
        return explicit, profile, known
    has_alpha = bool(profile.get("has_alpha"))
    # A semantic pupil/overlay must preserve alpha even if Blender cannot
    # sample a lazily loaded buffer; conversion itself still keeps source data.
    if not known:
        probe = semantic + " " + stem
        if pipeline._is_pupil_layer(probe) or pipeline._is_eye_shadow_layer(probe):
            has_alpha = True
    texture_mode = pipeline._classify_mode(
        stem, has_alpha, mode=_material_source_mode(material, image, stem),
        alpha_profile=profile, material_names=(semantic,),
        preserve_hair_opacity=False, alpha_test=False)
    inferred = pipeline._material_alpha_mode(
        semantic, stem, texture_mode, has_alpha=has_alpha,
        preserve_hair_opacity=False, alpha_test=False)
    return inferred, profile, known


def _canonical_texture_source_path(value):
    """Compare physical source paths, including Windows long-path aliases."""
    value = os.path.realpath(os.path.abspath(value))
    if value[:8].casefold() == "\\\\?\\unc\\":
        value = "\\\\" + value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    return os.path.normcase(value)


def _native_texture_policy(material, image, role):
    """Recognize a native role only when its image matches the MTL source path.

    Native TGA/DDS imports retain role tokens and the originating MTL path.
    Resolve those tokens through the same locator used at import; a replacement
    image with the same basename in another directory must remain a fresh
    consumer. Missing external files are supported narrowly for packed/edited
    images whose full path still matches a local native resource candidate.
    """
    fresh = {"native": False, "preserve_native": False, "family_source": ""}
    if role not in {"diffuse", "bump", "specular"} or image is None:
        return fresh
    if str(getattr(image, "source", "FILE")).upper() != "FILE":
        return fresh
    token = str(material.get("gem2_%s_tex" % role) or "").strip()
    source_path = resolved_image_path(image)
    extension = os.path.splitext(source_path)[1].casefold()
    if not token or not source_path or extension not in {".tga", ".dds"}:
        return fresh

    mtl_path = ""
    for name in ("gem2_mtl_source", "gem2_ply_mtl_source"):
        raw = str(material.get(name) or "")
        if not raw:
            continue
        try:
            try:
                candidate = bpy.path.abspath(
                    raw, library=getattr(material, "library", None))
            except TypeError:
                candidate = bpy.path.abspath(raw)
        except (AttributeError, ValueError, RuntimeError):
            continue
        if os.path.splitext(candidate)[1].casefold() == ".mtl":
            mtl_path = os.path.abspath(candidate)
            break
    if not mtl_path:
        return fresh

    from .mtl_io import (
        _collect_search_dirs, _find_texture_root, _search_texture_file,
    )

    base_dir = os.path.dirname(mtl_path)
    search_dirs = _collect_search_dirs(mtl_path, base_dir)
    expected = _search_texture_file(
        token, search_dirs)
    actual = _canonical_texture_source_path(source_path)
    recovered_source = ''
    recovery = []
    if expected:
        if _canonical_texture_source_path(expected) != actual:
            from .pak_io import packed_cache_member
            member = packed_cache_member(source_path)
            if not member or packed_cache_member(expected) != member:
                return fresh
            from .mtl_io import native_material_document
            from .mtl_source import hash_file, parse_mtl_bytes
            document = native_material_document(material)
            original = document['images'].get(role) if document else None
            if (not isinstance(original, dict) or not original.get('path')
                    or _canonical_texture_source_path(original['path']) != actual
                    or parse_mtl_bytes(document['text'].encode(document['encoding']))[role] != token):
                return fresh
            digest = original['sha256']
            if hash_file(expected) != digest:
                from .export_recovery import material_recovery
                recovery.append(material_recovery(material, 'texture_scene', token))
                # The current scene owns its modeled primary, including packed
                # bytes and edits. Other shader slots resolve their latest files.
                from .pak_io import packed_texture_variants
                packed_texture_variants(token, search_dirs)
                return dict(native=True, preserve_native=not bool(image.is_dirty),
                            family_source=expected, scene_source=True, export_recovery=recovery)
            packed = getattr(image, 'packed_file', None)
            actual_digest = (hashlib.sha256(bytes(packed.data)).hexdigest() if packed
                             else hash_file(source_path) if os.path.isfile(source_path) else None)
            if not bool(getattr(image, 'is_dirty', False)):
                if actual_digest is None:
                    # An un-packed old scene may outlive its disposable disk
                    # cache. Recover only the exact verified imported revision,
                    # without changing the Image or its saved source metadata.
                    recovered_source = expected
                elif actual_digest != digest:
                    return fresh
    else:
        dirty = bool(getattr(image, "is_dirty", False))
        if not (getattr(image, "packed_file", None) or dirty):
            return fresh
        # With no external file to resolve, retain only exact local resource
        # candidates. Do not infer provenance from an arbitrary basename or
        # the remembered import directory of another model.
        relative = token.lstrip("$/\\").replace("\\", os.sep).replace("/", os.sep)
        token_extension = os.path.splitext(relative)[1].casefold()
        if token_extension:
            if token_extension not in {".tga", ".dds"}:
                return fresh
        else:
            relative += extension
        roots = [base_dir]
        texture_root, common_root = _find_texture_root(base_dir)
        roots.extend(root for root in (texture_root, common_root) if root)
        candidates = [os.path.join(root, relative) for root in roots]
        if not any(_canonical_texture_source_path(candidate) == actual
                   for candidate in candidates):
            return fresh
        expected = source_path
    # The primary role may already have a staged Image and bypass encoded-slot
    # completion below. Populate its packed family BEFORE TextureStager scans
    # the cache directory, not only for secondary shader bindings.
    from .pak_io import is_packed_cache_path, packed_texture_variants
    if is_packed_cache_path(expected):
        packed_texture_variants(token, search_dirs)
    return {
        "native": True,
        "preserve_native": not bool(getattr(image, "is_dirty", False)),
        # Edited primaries still retain their associated variant family;
        # TextureStager must serialize current pixels for the primary.
        "family_source": expected,
        "recovered_source": recovered_source,
        "export_recovery": recovery,
    }


def _stage_native_material_textures(stager, material, refs):
    """Retain exact shader-slot bindings and stage their encoded dependencies."""
    from .mtl_io import (validated_native_material_dependencies,
                         _collect_search_dirs, _search_texture_file)
    from .native_material import texture_references
    from .mtl_source import texture_read_token, parse_mtl_bytes
    source = validated_native_material_dependencies(material)
    if source is None:
        return
    refs.setdefault('_export_recovery', []).extend(source.get('export_recovery', []))
    source_path = material.get('gem2_mtl_source') or material.get('gem2_ply_mtl_source')
    from .export_files import filesystem_path
    if source_path and not os.path.isfile(filesystem_path(source_path)):
        from .export_recovery import material_recovery
        refs['_export_recovery'].append(material_recovery(
            material, 'material_restored', os.path.basename(source_path)))
    references = texture_references(source['text'])
    if not references:
        return
    primary = parse_mtl_bytes(source['text'].encode(source['encoding']))
    search_dirs = _collect_search_dirs(source_path, os.path.dirname(source_path)) if source_path else []
    dependencies = {(row['role'], row['token']): row
                    for row in source['images'].get('_native_dependencies', [])}
    replacements, missing, skipped = {}, [], []
    unavailable = refs.get('_gem2_native_unavailable_roles', ())
    disk_content = None
    if unavailable and source_path and os.path.isfile(filesystem_path(source_path)):
        from .mdl_resources import read_resource_text
        disk_content = read_resource_text(source_path)
    from .pak_io import is_packed_cache_path, packed_texture_variants
    for role, token in references:
        staged = refs.get(role)
        if role in {'diffuse', 'bump', 'specular'} and token == primary[role] and isinstance(staged, dict):
            replacements[(role, token)] = staged['stem']
            continue
        # Resolve explicitly authored reads exactly; do not replace a missing
        # qualified slot with an unrelated loose basename from another package.
        readable = texture_read_token(token)
        recorded = dependencies.get((role, token))
        if recorded and recorded.get('export_skipped'):
            skipped.append((role, token))
            continue
        if recorded is not None:
            candidate = recorded['path']
        else:
            candidate = _search_texture_file(token, search_dirs, exact=True) if readable else None
        if candidate:
            if is_packed_cache_path(candidate):
                packed_texture_variants(token, search_dirs)
            staged = stager.stage_native_file(candidate, role=role)
            replacements[(role, token)] = staged['stem']
        else:
            if role in unavailable and disk_content:
                from .native_material import matching_native_texture_token
                native = matching_native_texture_token(disk_content, role, token)
                if native:
                    replacements[(role, token)] = native
                    if native != token:
                        refs['_export_recovery'].append({'object': material.name,
                            'material_recovery': 'texture_native_reference',
                            'token': token + ' -> ' + native})
                    continue
            missing.append(token)
    if replacements:
        refs['_gem2_native_texture_tokens'] = replacements
    if skipped:
        refs['_gem2_native_skipped'] = skipped
    if missing:
        refs['_gem2_native_missing'] = list(dict.fromkeys(missing))
        for token in refs['_gem2_native_missing']:
            print(_('mtl.native_dependency_missing', name=material.name, token=token))


def _stage_material_textures(output_dir, materials, bump_materials=None, mesh=None,
                            preserve_native=True):
    """Stage role images and convert them to engine-readable TGA files.

    The returned mapping is keyed by material pointer and contains role refs
    (``diffuse``, ``bump``, ``specular``). It is intentionally shared by the
    generic and multipart exporters so MTL tokens cannot drift from files.
    Alpha mode is inferred from the same semantic classifier used by the PMX
    pipeline when an imported material has no explicit GEM2 mode.
    """
    stager = TextureStager(output_dir)
    refs_by_material = {}
    staged = {}
    seen_materials = set()
    uv_by_material = material_uv_triangles(mesh)
    for material in materials:
        if not material:
            continue
        key = _material_key(material)
        if key in seen_materials:
            continue
        seen_materials.add(key)
        refs = {}
        roles = ("diffuse", "bump", "specular")
        if bump_materials is not None and material.name not in bump_materials:
            roles = ("diffuse",)
        for role in roles:
            image = resolve_material_image(material, role)
            if image is None:
                if role == "diffuse" and material.get("gem2_diffuse_tex"):
                    # Native tokens may resolve from the game tree, not a local image.
                    refs[role] = material["gem2_diffuse_tex"]
                continue
            label = "%s:%s" % (material.name, role)
            source_info = None
            if role == "bump":
                from .source_materials import normal_source_info
                source_info = normal_source_info(material, image)
            variant = normal_staging_variant(image, source_info) if source_info else ""
            policy = _native_texture_policy(material, image, role)
            refs.setdefault('_export_recovery', []).extend(policy.get('export_recovery', []))
            from .export_files import filesystem_path
            image_source = policy.get('recovered_source') or policy.get('family_source') or resolved_image_path(image)
            if (not image.is_dirty and not image.packed_file and not image.has_data
                    and not (image_source and os.path.isfile(filesystem_path(image_source)))):
                from .mtl_io import native_material_document
                has_native_reference = preserve_native and native_material_document(material) is not None
                if has_native_reference or (image.source == 'FILE' and image.filepath):
                    if has_native_reference:
                        refs.setdefault('_gem2_native_unavailable_roles', []).append(role)
                    else:
                        # Match the MTL reference used when texture copying is off.
                        refs[role] = image_reference_stem(image)
                    refs['_export_recovery'].append({'object': material.name,
                        'material_recovery': 'texture_unavailable',
                        'token': image_source or image.filepath or image.name})
                    continue
            if policy["native"] and not policy["preserve_native"]:
                # Edited native and fresh consumers may use the same image,
                # but their automatic opaque RGB treatment differs.
                variant = "native-edited" + (":" + variant if variant else "")
            if policy.get('recovered_source'):
                ref = stager.stage_native_file(policy['recovered_source'], role=role)
            else:
                ref = stager.stage(
                    image, source_label=label, role=role, variant=variant,
                    preserve_native=policy["preserve_native"],
                    family_source=policy["family_source"])
            if policy["native"]:
                ref["_gem2_native_source"] = True
            if source_info:
                ref["source_normal_encoding"] = source_info["encoding"]
                ref["normal_confidence"] = source_info["confidence"]
            refs[role] = ref
            if role == "diffuse":
                blend_mode, profile, known = _infer_material_alpha_mode(
                    material, image, ref, uv_triangles=uv_by_material.get(key))
                refs["_gem2_blend_mode"] = blend_mode
                # Preserve alpha/RGB for blend and test consumers. If the
                # datablock could not be sampled, preserve it conservatively.
                ref["_gem2_preserve_alpha"] = bool(
                    ref.get("_gem2_preserve_alpha", False)
                    or blend_mode in {"blend", "test"}
                    or not known)
                ref["_gem2_diffuse_seen"] = True
                ref["_gem2_alpha_profile"] = profile
            else:
                # Bump/specular maps are not KK diffuse overlays; never run
                # black-RGB filling on them.
                ref["_gem2_non_diffuse_seen"] = True
            staged[id(ref)] = ref
        if preserve_native:
            _stage_native_material_textures(stager, material, refs)
        refs_by_material[key] = refs

    for ref in staged.values():
        if ref.get("_gem2_native_source"):
            # The original native RGB/alpha payload is meaningful even when
            # its material is opaque; PMX overlay filling must not alter it.
            ref["fill_black"] = False
        elif ref.get("_gem2_diffuse_seen") and not ref.get("_gem2_non_diffuse_seen"):
            ref["fill_black"] = not ref.get("_gem2_preserve_alpha", False)
        else:
            ref["fill_black"] = False
        ref.pop("_gem2_preserve_alpha", None)
        ref.pop("_gem2_diffuse_seen", None)
        ref.pop("_gem2_non_diffuse_seen", None)
        ref.pop("_gem2_alpha_profile", None)
    convert_staged_to_tga(list(staged.values()), fill_black_default=False)
    return refs_by_material


def _copy_textures(output_dir, mesh_obj, bump_materials=None, preserve_native=True):
    """Compatibility wrapper used by older callers.

    Only images that can be referenced by the exported MTL are staged. Toon
    and sphere helper nodes are deliberately not treated as diffuse textures.
    """
    materials = [slot.material for slot in mesh_obj.material_slots]
    return _stage_material_textures(
        output_dir, materials, bump_materials, mesh=mesh_obj.data,
        preserve_native=preserve_native)


def _require_active_export_object(obj, label):
    """Ensure an export input is evaluated by the active scene/view layer."""
    if obj is None:
        return
    scene = getattr(getattr(bpy, 'context', None), 'scene', None)
    if scene is None or not any(candidate is obj for candidate in scene.objects):
        raise RuntimeError(
            '%s is not linked to the active Blender scene' % label)
    view_layer = getattr(getattr(bpy.context, 'view_layer', None), 'objects', None)
    if view_layer is None or not any(candidate is obj for candidate in view_layer):
        raise RuntimeError(
            '%s is not available in the active Blender view layer' % label)


@contextmanager
def _temporary_material_mesh(source, arm_obj=None):
    """Isolate source-normal recovery and resolve effective object material slots."""
    # ``new_from_object`` below evaluates through the active depsgraph.  A
    # direct caller passing an object from another scene used to create a
    # duplicate in the active root and silently export the wrong evaluation.
    _require_active_export_object(source, 'Export mesh')
    _require_active_export_object(arm_obj, 'Export armature')
    token = uuid.uuid4().hex
    duplicate = source.copy()
    data = None
    copies = {}
    try:
        bpy.context.scene.collection.objects.link(duplicate)
        for modifier in duplicate.modifiers:
            if modifier.type == 'ARMATURE':
                modifier.show_viewport = False
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        data = bpy.data.meshes.new_from_object(
            duplicate.evaluated_get(depsgraph),
            preserve_all_data_layers=True, depsgraph=depsgraph)
        duplicate.data = data
        duplicate.modifiers.clear()
        from .native_ply import model_matrix, prepare_export_mesh
        from mathutils import Matrix
        transform = model_matrix(source, arm_obj)
        prepare_export_mesh(source, duplicate, arm_obj, transform)
        duplicate.data.transform(transform)
        duplicate.parent = None
        duplicate.matrix_world = Matrix.Identity(4)
        for index, slot in enumerate(source.material_slots):
            original = slot.material
            if original is None:
                continue
            key = _material_key(original)
            if key not in copies:
                copied = original.copy()
                copies[key] = (original, copied)
                if not copied.get("mowas2_material_semantic_name"):
                    copied["mowas2_material_semantic_name"] = original.name
            duplicate.material_slots[index].link = "DATA"
            duplicate.data.materials[index] = copies[key][1]
        from .export_recovery import recover_material_slots
        for material in recover_material_slots(source, duplicate):
            copies[None] = (None, material)
        yield duplicate, list(copies.values()), token
    finally:
        bpy.data.objects.remove(duplicate, do_unlink=True)
        if data is not None and data.users == 0:
            bpy.data.meshes.remove(data)
        for _original, copied in copies.values():
            if copied.users == 0:
                bpy.data.materials.remove(copied)
        for image in list(bpy.data.images):
            if image.get("gem2_multipart_export_token") == token and image.users == 0:
                bpy.data.images.remove(image)


def gem2_export(output_dir, operator):
    """Main export orchestrator."""
    stage_root = None
    try:
        mesh_obj, arm_obj = _get_mesh_and_armature()
        if not mesh_obj:
            raise Exception(_("export.no_mesh"))

        if bpy.data.filepath:
            basename = os.path.splitext(os.path.basename(bpy.data.filepath))[0]
        else:
            basename = "untitled"

        from .export_files import generated_device_stem, relative_path
        basename = generated_device_stem(basename, '_entity')
        relative_path(basename)

        output_dir = os.path.abspath(output_dir)
        final_export_dir = os.path.join(output_dir, basename)
        makedirs(output_dir, exist_ok=True)
        # Build the complete package away from the user's existing entity.
        # The old entry point wrote .def/.mdl/.ply/MTL files directly and a
        # late texture or collision failure left an unusable half-export.
        stage_root = tempfile.mkdtemp(prefix='.gem2_export_', dir=output_dir)
        export_dir = os.path.join(stage_root, basename)
        makedirs(export_dir, exist_ok=True)

        # .def
        def_file = os.path.join(export_dir, basename + ".def")
        existing_def = os.path.join(final_export_dir, basename + ".def")
        if os.path.isfile(existing_def):
            shutil.copy2(existing_def, def_file)
        if not os.path.isfile(def_file):
            with open(def_file, "w", encoding="utf-8") as f:
                f.write("{game_entity\n")
                f.write('\t{extension "' + basename + '.mdl"}\n')
                f.write("}\n")

        # .mdl
        ply_name = basename + ".ply"
        mdl_path = os.path.join(export_dir, basename + ".mdl")
        from .mdl_io import write_mdl_file
        if arm_obj is None:
            # The skeletal writer intentionally emits no bones for None.
            # A rigid model still needs the same explicit VolumeView used by
            # ordinary multipart export, or the engine never sees its PLY.
            from .multipart_export import _write_base_mdl
            skin_world, _attachment = _write_base_mdl(mdl_path, None, mesh_obj, ply_name)
        else:
            skin_world = write_mdl_file(mdl_path, arm_obj, mesh_obj, ply_name)
            if arm_obj.get('gem2_world_mats') and arm_obj.get('gem2_parents'):
                from .multipart_export import _preview_skin_world
                from .native_binding_contract import mesh_bone
                skin_world = _preview_skin_world(arm_obj, mesh_bone(mesh_obj, arm_obj))

        # .ply: encode below the VolumeView attachment, not with its raw MDL
        # world frame (the latter would apply the basis mirror twice).
        ply_path = os.path.join(export_dir, ply_name)
        from .mtl_io import export_mtl, material_wants_bump, material_blend_mode
        material_mode = str(
            getattr(operator, 'material_mode', 'AUTO') or 'AUTO').upper()
        if material_mode not in {'AUTO', 'SIMPLE', 'BUMP'}:
            material_mode = 'AUTO'
        slot_materials = [
            slot.material for slot in mesh_obj.material_slots if slot.material]
        if material_mode == 'SIMPLE':
            bump_mats = set()
        elif material_mode == 'BUMP':
            bump_mats = {mat.name for mat in slot_materials}
        else:
            bump_mats = {
                mat.name for mat in slot_materials if material_wants_bump(mat)}
        from .multipart_export import _material_filename, _ensure_unique_material_filenames, _stage_flat_diffuse
        with _temporary_material_mesh(mesh_obj, arm_obj) as (export_mesh, material_pairs, token):
            export_bump_mats = {
                copied.name for original, copied in material_pairs
                if original and original.name in bump_mats}
            export_materials = [copied for _original, copied in material_pairs]
            # Keep regular legacy filenames; Blender suffixes only identify
            # temporary datablocks and must not become resource names.
            for original, copied in material_pairs:
                if original and not (copied.get('gem2_export_mtl_name') or
                                    getattr(copied, 'gem2_export_mtl_name', '')):
                    copied['gem2_export_mtl_name'] = _material_filename(original)
            name_recoveries = _ensure_unique_material_filenames(export_materials)
            material_names = {
                _material_key(copied): _material_filename(copied)
                for original, copied in material_pairs}
            from .source_materials import prepare_source_normals, write_material_metadata
            prepare_source_normals(
                export_mesh, owners=(mesh_obj, arm_obj),
                eligible_materials=export_bump_mats, temporary_token=token)
            alpha_uvs = material_uv_triangles(export_mesh.data)
            alpha_modes = {}
            for _original, material in material_pairs:
                image = resolve_material_image(material, 'diffuse')
                inferred = None
                if image is not None:
                    inferred, _profile, _known = _infer_material_alpha_mode(
                        material, image, {},
                        uv_triangles=alpha_uvs.get(_material_key(material)))
                alpha_modes[_material_key(material)] = material_blend_mode(material, inferred)
            from .ply_io import export_ply
            written = export_ply(
                ply_path, export_mesh, arm_obj,
                skin_world=skin_world,
                bump_mats=export_bump_mats, alpha_modes=alpha_modes,
                material_filenames=material_names)
            from .export_recovery import report_recovery
            report_recovery(operator, written['export_recovery'] + name_recoveries)
            if written.get('truncated_influence_vertices'):
                operator.report({'WARNING'}, _(
                    'operator.export_multipart.top2_warning',
                    count=written['truncated_influence_vertices']))
            export_bump_mats = set(written.get("bump_mats") or ())
            material_refs = _copy_textures(export_dir, export_mesh, export_bump_mats,
                                          preserve_native=material_mode != 'SIMPLE')
            report_recovery(operator, [row for refs in material_refs.values()
                                       for row in refs.get('_export_recovery', [])])
            for original, copied in material_pairs:
                filename = material_names[_material_key(copied)]
                per_mode = 'BUMP' if copied.name in export_bump_mats else 'SIMPLE'
                refs = _stage_flat_diffuse(export_dir, copied,
                    material_refs.get(_material_key(copied), {}))
                export_mtl(
                    os.path.join(export_dir, filename), copied, per_mode,
                    texture_names=refs,
                    alpha_mode=alpha_modes[_material_key(copied)],
                    preserve_native=material_mode != 'SIMPLE')
            write_material_metadata(
                export_dir, [copied for _original, copied in material_pairs],
                (mesh_obj, arm_obj),
                mtl_filename=lambda mat: material_names[_material_key(mat)])

        # .vol — collision geometry for meshes ending in .vol or with 'volume' property
        from .ply_io import export_vol
        from .multipart_export import _ascii_component
        volume_names = set()
        for obj in bpy.context.scene.objects:
            if obj.type == 'MESH' and obj.name.endswith('.vol'):
                stem = _ascii_component(obj.data.name, 'volume')
                name = generated_device_stem(stem, '_vol') + '.vol'
                relative_path(name)
                if name.casefold() in volume_names:
                    raise RuntimeError(_('multipart.vol.same_filename', file=name))
                volume_names.add(name.casefold())
                vol_path = os.path.join(export_dir, name)
                export_vol(vol_path, obj)

        # Generic export has no stale-file deletion contract; preserve any
        # unrelated files already in the entity while replacing only the
        # files generated by this staged run.
        from .multipart_export import _commit_staged_files
        _commit_staged_files(
            export_dir, final_export_dir, lambda _relative: False)
        print(_("export.success", dir=final_export_dir))
        return {"FINISHED"}

    except Exception as e:
        import traceback
        traceback.print_exc()
        operator.report({"ERROR"}, str(e))
        return {"CANCELLED"}
    finally:
        if stage_root:
            shutil.rmtree(stage_root, ignore_errors=True)
