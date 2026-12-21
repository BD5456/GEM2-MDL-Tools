"""Source-format-independent multipart GEM2 model export.

The exporter works on Blender mesh objects after import. It does not retarget an
arbitrary source rig; existing vertex groups must already name bones on the bound
armature. Final encoded records are partitioned without changing source geometry.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import heapq
import json
import math
import os
import re
import shutil
import struct
import tempfile
import uuid

import bpy
from mathutils import Matrix, Vector

from .i18n import _
from .texture_export import resolve_material_image

from .core import (
    D3DFVF_DIFFUSE,
    D3DFVF_LASTBETA_UBYTE4,
    D3DFVF_NORMAL,
    D3DFVF_TEX1,
    D3DFVF_XYZ,
    D3DFVF_XYZB2,
    MESH_FLAG_BUMP,
    MESH_FLAG_ALPHA,
    MESH_FLAG_LIGHT,
    MESH_FLAG_MIRRORED,
    MESH_FLAG_MATERIAL,
    MESH_FLAG_SKINNED,
    MESH_FLAG_SUBSKIN,
    MESH_FLAG_TWO_SIDED,
    pack_B,
    pack_BBBB,
    pack_f,
    pack_ff,
    pack_fff,
    pack_H,
    pack_HHH,
    pack_I,
)


GAME_VERTEX_LIMIT = 0xFFFF
GAME_SKIN_STRIDE = 40
GAME_SKIN_BUMP_STRIDE = 56
_TEMP_TOKEN_KEY = "gem2_multipart_export_token"
_AUTO_MTL_NAME_KEY = "gem2_multipart_vehicle_mtl_name"
_NATIVE_MTL_NAME_KEY = "gem2_ply_native_mtl_name"
_GENERATED_MTL_NAME_KEY = "gem2_multipart_generated_mtl_name"


from .export_files import (filesystem_path as _filesystem_path,
                           generated_device_stem)


def _mode_set(mode):
    return bpy.ops.object.mode_set(mode=mode)


def _ascii_component(value, fallback, max_length=120):
    value = str(value or "")
    value = value.encode("ascii", errors="ignore").decode("ascii")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    value = value or fallback
    return value[:max_length].rstrip("._") or fallback


def _material_key(material):
    try:
        return material.as_pointer()
    except (AttributeError, RuntimeError):
        return id(material)


def _native_material_name(material):
    source = (material.get('gem2_ply_mtl_source')
              or material.get('gem2_mtl_source'))
    if not isinstance(source, str) or not source:
        return ''
    return str(material.get(_NATIVE_MTL_NAME_KEY) or
               os.path.basename(source.replace('\\', '/'))).strip()


def _same_mtl_name(first, second):
    def stem(value):
        return value[:-4].casefold() if value.lower().endswith('.mtl') else value.casefold()
    return bool(first and second and stem(first) == stem(second))


def _material_override(material):
    return str(material.get('gem2_export_mtl_name') or
               getattr(material, 'gem2_export_mtl_name', '') or '').strip()


def _normalized_material_filename(value, max_length=251):
    chosen = os.path.basename(str(value).replace('\\', '/'))
    stem = chosen[:-4] if chosen.lower().endswith('.mtl') else chosen
    stem = _ascii_component(stem, 'material', max_length=max_length)
    if not re.match(r'[A-Za-z0-9_]', stem):
        stem = 'material_' + stem
    stem = generated_device_stem(stem, '_mat')[:max_length].rstrip('._')
    return stem + '.mtl'


def _preferred_material_filename(material):
    chosen = (material.get(_GENERATED_MTL_NAME_KEY) or _material_override(material)
              or material.get(_AUTO_MTL_NAME_KEY) or material.name)
    chosen = str(chosen)
    return chosen if chosen.lower().endswith('.mtl') else chosen + '.mtl'


def _material_filename(material):
    # Generated names belong to disposable export materials. They may also
    # contain a package-relative path allocated by the native resource plan.
    generated = str(material.get(_GENERATED_MTL_NAME_KEY) or '').strip()
    if generated:
        return generated
    override = _material_override(material)
    limit = 251 if override and not _same_mtl_name(override, _native_material_name(material)) else 64
    return _normalized_material_filename(_preferred_material_filename(material), limit)


def _allocate_material_filenames(materials, preferred=None, requested=None):
    """Choose unique filenames without modifying the supplied materials."""
    materials = list({_material_key(material): material for material in materials}.values())
    candidates = {_material_key(material): (preferred[_material_key(material)]
                   if preferred is not None else _material_filename(material)) for material in materials}
    reserved = {filename.casefold() for filename in candidates.values()}
    used, names, rows = set(), {}, []
    for material in materials:
        key = _material_key(material)
        filename = candidates[key]
        candidate, ordinal = filename, 2
        while (candidate.casefold() in used or
               (candidate != filename and candidate.casefold() in reserved)):
            suffix = '_%d.mtl' % ordinal
            candidate = filename[:-4][:255 - len(suffix)] + suffix
            ordinal += 1
        used.add(candidate.casefold())
        names[key] = candidate
        original_name = (requested[key] if requested is not None else
                         material.name + '.mtl' if preferred is not None else
                         _preferred_material_filename(material))
        if candidate != original_name:
            rows.append({'object': material.name, 'material_recovery': 'material_renamed',
                         'token': candidate, 'previous_name': original_name})
    return names, rows


def _ensure_unique_material_filenames(materials):
    """Apply allocated names only to the caller's disposable export copies."""
    names, rows = _allocate_material_filenames(materials)
    for material in materials:
        material[_GENERATED_MTL_NAME_KEY] = names[_material_key(material)]
    return rows


def collect_mesh_objects(context, use_selection=True):
    from .vehicle_io import is_collision_volume
    from .native_lod import is_lod, lod_source

    if use_selection:
        meshes = [obj for obj in context.selected_objects if obj.type == "MESH"]
    else:
        meshes = [obj for obj in context.scene.objects if obj.type == "MESH"]
    meshes = [lod_source(obj) if is_lod(obj) else obj for obj in meshes]
    meshes = sorted({obj for obj in meshes if obj is not None and not obj.get('gem2_native_helper_shape')},
                    key=lambda obj: obj.name.casefold())
    if not meshes:
        raise RuntimeError("Select at least one mesh object to export")
    render = [obj for obj in meshes if not is_collision_volume(obj)]
    if not render:
        raise RuntimeError(
            "No render mesh selected. Collision .vol objects cannot be exported "
            "as a visible PLY; select the model mesh, or use vehicle folder export.")
    skipped = len(meshes) - len(render)
    if skipped:
        print("[multipart] skipped %d collision volume(s); they stay .vol, not PLY"
              % skipped)
    return render


def collect_vol_sidecars(context, use_selection=True):
    from .vehicle_io import is_vol_sidecar

    if use_selection:
        meshes = [obj for obj in context.selected_objects if obj.type == "MESH"]
    else:
        meshes = [obj for obj in context.scene.objects if obj.type == "MESH"]
    return sorted(
        (obj for obj in meshes if is_vol_sidecar(obj)),
        key=lambda obj: obj.name.casefold())


def _patch_vol_sidecar(raw, obj, transform):
    """Patch an original EVLM without discarding native collision sidecars.

    The source may contain chunks we cannot regenerate.  Require the same
    triangle/vertex layout before editing its positions or SIDE bytes, even
    for .blend files imported before topology metadata was recorded.
    """
    mesh = obj.data
    mesh.calc_loop_triangles()
    if raw[:4] != b'EVLM':
        raise RuntimeError(_('multipart.vol.invalid_source',
                             file=obj.name, block='EVLM'))
    vert = raw.find(b'VERT', 4)
    if vert < 0 or vert + 8 > len(raw):
        raise RuntimeError(_('multipart.vol.invalid_source',
                             file=obj.name, block='VERT'))
    count = struct.unpack_from('<I', raw, vert + 4)[0]
    offset = vert + 8
    if count != len(mesh.vertices) or offset + count * 12 > len(raw):
        raise RuntimeError(_('multipart.vol.topology', file=obj.name))
    indx = raw.find(b'INDX', offset + count * 12)
    if indx < 0 or indx + 8 > len(raw):
        raise RuntimeError(_('multipart.vol.invalid_source',
                             file=obj.name, block='INDX'))
    indices = struct.unpack_from('<I', raw, indx + 4)[0]
    index_data = indx + 8
    if (indices != len(mesh.loop_triangles) * 3 or
            index_data + indices * 2 > len(raw)):
        raise RuntimeError(_('multipart.vol.topology', file=obj.name))
    for index, tri in enumerate(mesh.loop_triangles):
        source = struct.unpack_from('<3H', raw, index_data + index * 6)
        current = (tri.vertices[0], tri.vertices[2], tri.vertices[1])
        if source != current:
            raise RuntimeError(_('multipart.vol.topology', file=obj.name))
    side = raw.find(b'SIDE', index_data + indices * 2)
    side_data = None
    if side >= 0:
        if side + 8 > len(raw):
            raise RuntimeError(_('multipart.vol.invalid_source',
                                 file=obj.name, block='SIDE'))
        side_count = struct.unpack_from('<I', raw, side + 4)[0]
        side_data = side + 8
        if side_count != len(mesh.loop_triangles) or side_data + side_count > len(raw):
            raise RuntimeError(_('multipart.vol.invalid_source',
                                 file=obj.name, block='SIDE'))

    patched = bytearray(raw)
    for vertex in mesh.vertices:
        point = transform @ vertex.co
        if not all(math.isfinite(value) for value in point):
            raise RuntimeError(_('multipart.vol.nonfinite', file=obj.name))
        struct.pack_into('<3f', patched, offset + vertex.index * 12, *point)
    if transform.to_3x3().determinant() < 0:
        for start in range(index_data, index_data + indices * 2, 6):
            a, b, c = struct.unpack_from('<3H', raw, start)
            struct.pack_into('<3H', patched, start, a, c, b)
    sides = []
    for index, tri in enumerate(mesh.loop_triangles):
        current = tri.material_index + 1
        original = raw[side_data + index] if side_data is not None else 1
        if original == 0 and tri.material_index == 0:
            current = 0
        if not 0 <= current <= 255:
            raise RuntimeError(_('ply.vol_side_limit', file=obj.name))
        sides.append(current)
        if side_data is not None:
            patched[side_data + index] = current
    if side_data is None and any(value != 1 for value in sides):
        start = index_data + indices * 2
        patched[start:start] = b'SIDE' + struct.pack('<I', len(sides)) + bytes(sides)
    return bytes(patched)


def _write_vol_sidecars(output_dir, vol_objects, *, reserved_names=()):
    """Write selected collision edits, keeping unrelated source VOL bytes."""
    from .vehicle_io import native_world_matrix
    from .vehicle_template import collision_payload
    written = []
    requests = []
    for obj in vol_objects:
        source = obj.get('gem2_vol_source')
        has_source = bool(source and os.path.isfile(_filesystem_path(source)))
        if has_source:
            name = os.path.basename(source)
        else:
            stem = _ascii_component(os.path.splitext(obj.name)[0], "volume")
            name = generated_device_stem(stem, '_vol') + '.vol'
        requests.append((obj, source if has_source else None, name))
    used = {name.casefold() for name in os.listdir(_filesystem_path(output_dir))}
    used.update(os.path.basename(name.replace('\\', '/')).casefold() for name in reserved_names)
    reserved = used | {name.casefold() for _obj, _source, name in requests}
    for obj, source, name in requests:
        if name.casefold() in used:
            stem = _ascii_component(os.path.splitext(name)[0], 'volume')
            ordinal = 2
            while (candidate := '%s_%d.vol' % (stem, ordinal)).casefold() in reserved:
                ordinal += 1
            name = candidate
        dest = os.path.join(output_dir, name)
        transform = native_world_matrix(obj)
        determinant = transform.to_3x3().determinant()
        if not math.isfinite(determinant) or abs(determinant) <= 1e-12:
            raise RuntimeError(_('multipart.vol.transform', file=obj.name))
        raw = None
        if source:
            with open(_filesystem_path(source), 'rb') as handle:
                raw = handle.read()
        payload = collision_payload(obj, transform, raw)
        with open(_filesystem_path(dest), 'wb') as handle:
            handle.write(payload)
        used.add(name.casefold())
        reserved.add(name.casefold())
        written.append(dest)
    if written:
        print("[multipart] wrote %d collision .vol sidecar(s)" % len(written))
    return written


def _bound_armatures(mesh_obj):
    from .native_binding_contract import ARMATURE_KEY

    result = set()
    if mesh_obj.parent and mesh_obj.parent.type == "ARMATURE":
        result.add(mesh_obj.parent)
    for modifier in mesh_obj.modifiers:
        if (modifier.type == "ARMATURE" and modifier.object
                and (modifier.show_viewport or modifier.show_render)):
            result.add(modifier.object)
    imported = mesh_obj.get(ARMATURE_KEY) or mesh_obj.get('gem2_ply_armature')
    if not result and imported is not None and getattr(imported, 'type', None) == 'ARMATURE':
        result.add(imported)
    return result


def resolve_shared_armature(mesh_objects):
    armatures = set()
    unbound = []
    for mesh_obj in mesh_objects:
        bound = _bound_armatures(mesh_obj)
        if len(bound) > 1:
            raise RuntimeError(
                "Mesh %r is bound to more than one armature" % mesh_obj.name)
        if bound:
            armatures.update(bound)
        else:
            unbound.append(mesh_obj.name)
    if len(armatures) > 1:
        names = ", ".join(sorted(arm.name for arm in armatures))
        raise RuntimeError(
            "Selected meshes must share one armature; found: " + names)
    if armatures and unbound:
        raise RuntimeError(
            "Do not mix armature-bound and unbound meshes in one export: "
            + ", ".join(sorted(unbound, key=str.casefold)))
    return next(iter(armatures), None)


def _vehicle_source_directory(source_meshes):
    """Only a complete selection from one imported vehicle enables source MTL names."""
    from .vehicle_io import FOLDER_KEY

    root = None
    directory = None
    for source in source_meshes:
        parent = source.parent
        while parent and not parent.get("gem2_vehicle_root"):
            parent = parent.parent
        if parent is None or not source.get("gem2_vehicle_ply_file"):
            return None
        if root is not None and parent != root:
            return None
        root = parent
        folder = parent.get(FOLDER_KEY)
        if not isinstance(folder, str) or not os.path.isdir(_filesystem_path(folder)):
            return None
        folder = os.path.normcase(os.path.realpath(folder))
        filename = source.get("gem2_vehicle_ply_file")
        source_ply = source.get("gem2_ply_source")
        source_folder = source.get(FOLDER_KEY)
        if (not isinstance(filename, str) or os.path.basename(filename) != filename
                or not filename.lower().endswith(".ply")
                or not isinstance(source_ply, str)
                or not isinstance(source_folder, str) or not source_folder):
            return None
        ply_path = os.path.join(folder, filename)
        if (not os.path.isfile(_filesystem_path(ply_path))
                or os.path.normcase(os.path.realpath(ply_path)) !=
                os.path.normcase(os.path.realpath(source_ply))
                or os.path.normcase(os.path.realpath(source_folder)) != folder):
            return None
        directory = folder
    return directory


def _vehicle_material_filename(material, source_directory):
    if material is None or not source_directory:
        return None
    source = material.get("gem2_mtl_source", "")
    if not isinstance(source, str) or not os.path.isfile(_filesystem_path(source)):
        return None
    if os.path.normcase(os.path.realpath(os.path.dirname(source))) != source_directory:
        return None
    filename = os.path.basename(source)
    if not filename.lower().endswith(".mtl"):
        return None
    return filename


def _copy_export_material(original, entity_name, ordinal, token,
                          vehicle_source_dir=None):
    # Preserve the slot ordinal within the generated filename's length limit.
    # A long entity prefix previously truncated it off every material name.
    prefix = "%s_mat_%03d_" % (_ascii_component(entity_name, "model", max_length=24), ordinal)
    base = _ascii_component(
        original.name if original else "default", "material", max_length=64 - len(prefix))
    name = prefix + base
    material = original.copy() if original else bpy.data.materials.new(name)
    material.name = name
    # Keep the source semantic name available after the temporary export copy
    # is prefixed. Alpha classification must still recognize names such as
    # Japanese ``目`` and original PMX clothing labels.
    if original and not material.get("mowas2_material_semantic_name"):
        material["mowas2_material_semantic_name"] = original.name
    if original and not getattr(original, "gem2_export_mtl_name", ""):
        filename = _vehicle_material_filename(original, vehicle_source_dir)
        if filename:
            material[_AUTO_MTL_NAME_KEY] = filename
    material[_TEMP_TOKEN_KEY] = token
    return material


def _normalize_vertex_groups(mesh_obj, arm_obj, preferred_order=None,
                             preserve_unweighted=False):
    """Normalize only an owned, disposable temporary mesh; groups are rebuilt."""
    weighted_names = set()
    for vertex in mesh_obj.data.vertices:
        for element in vertex.groups:
            if element.weight > 1e-6 and element.group < len(mesh_obj.vertex_groups):
                weighted_names.add(mesh_obj.vertex_groups[element.group].name)

    if arm_obj is None:
        return []

    bone_names = [bone.name for bone in arm_obj.data.bones]
    unknown = sorted(weighted_names - set(bone_names), key=str.casefold)
    if unknown:
        preview = ", ".join(unknown[:12])
        if len(unknown) > 12:
            preview += ", ..."
        print(_('skin.warn.ignored_orphan_groups', count=len(unknown), names=preview))
    weighted_names &= set(bone_names)

    configured = list(preferred_order or ())
    if preserve_unweighted:
        # A native PLY SKIN list is authoritative. An MDL may add an
        # unweighted attachment root (usually ``skin``), which must stay in
        # the MDL armature but must not leak into the next PLY SKIN chunk.
        candidates = configured + [
            name for name in bone_names
            if name in weighted_names and name not in configured]
    else:
        candidates = configured + bone_names
    ordered_names = []
    for name in candidates:
        if ((preserve_unweighted or name in weighted_names)
                and name in bone_names and name not in ordered_names):
            ordered_names.append(name)
    if len(ordered_names) > 254:
        raise RuntimeError(
            "GEM2 PLY supports at most 254 weighted bone groups; found %d"
            % len(ordered_names))

    weights = []
    for vertex in mesh_obj.data.vertices:
        per_vertex = []
        for element in vertex.groups:
            if element.weight <= 1e-6 or element.group >= len(mesh_obj.vertex_groups):
                continue
            name = mesh_obj.vertex_groups[element.group].name
            if name in weighted_names:
                per_vertex.append((name, float(element.weight)))
        weights.append(per_vertex)

    for group in list(mesh_obj.vertex_groups)[::-1]:
        mesh_obj.vertex_groups.remove(group)
    rebuilt = {name: mesh_obj.vertex_groups.new(name=name) for name in ordered_names}
    for vertex_index, entries in enumerate(weights):
        for name, weight in entries:
            rebuilt[name].add([vertex_index], weight, "REPLACE")
    return ordered_names


def _skin_order_hint(mesh_obj):
    value = mesh_obj.get('gem2_skin_order')
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    if not isinstance(value, (list, tuple)):
        return None
    result = []
    for name in value:
        name = str(name)
        if name not in result:
            result.append(name)
    return result or None


def _source_mesh_flags(mesh_obj):
    values = mesh_obj.get('gem2_ply_mesh_flags_by_material')
    if isinstance(values, str):
        try:
            values = json.loads(values)
        except (TypeError, ValueError):
            values = None
    if isinstance(values, (list, tuple)):
        try:
            values = [int(value) for value in values]
        except (TypeError, ValueError):
            values = None
    if not isinstance(values, list):
        try:
            values = [int(mesh_obj.get('gem2_ply_mesh_flags', 0) or 0)]
        except (TypeError, ValueError):
            values = []
    # Object slot indices become stale after Join or material-slot edits.
    for index, material in enumerate(mesh_obj.data.materials):
        if material and 'gem2_ply_mesh_flags' in material:
            values.extend([0] * (index + 1 - len(values)))
            values[index] = int(material['gem2_ply_mesh_flags'])
    return values


@contextmanager
def temporary_merged_model(context, source_meshes, entity_name, *, armature=None, model_root=None,
                           material_sources=None, shared_materials=None):
    token = uuid.uuid4().hex
    from .native_ply import validate_export_layout
    for source in source_meshes:
        validate_export_layout(source)
    vehicle_source_dir = _vehicle_source_directory(source_meshes)
    original_active = context.view_layer.objects.active
    original_selected = [obj for obj in context.selected_objects]
    original_mode = original_active.mode if original_active else "OBJECT"
    arm_obj = armature if armature is not None else resolve_shared_armature(source_meshes)
    original_pose = arm_obj.data.pose_position if arm_obj is not None else None
    order_hints = [_skin_order_hint(source) for source in source_meshes]
    nonempty_hints = [tuple(hint) for hint in order_hints if hint]
    palette_hint = []
    palette_recoveries = []
    if nonempty_hints:
        for source, hint in zip(source_meshes, order_hints):
            if not hint:
                continue
            common = [name for name in palette_hint if name in hint]
            hint_common = [name for name in hint if name in palette_hint]
            if common != hint_common:
                # Palettes are remapped by bone name. Retain the first mesh's
                # order and append new names instead of refusing a normal Join.
                palette_recoveries.append({'object': source.name, 'vertices': 0, 'skin_order': True})
            palette_hint.extend(name for name in hint if name not in palette_hint)
    if not palette_hint:
        palette_hint = None
    material_map = {} if shared_materials is None else shared_materials
    mirrored_material_keys = set()
    source_mror = False
    for source in source_meshes:
        source_mror = source_mror or source.get('gem2_ply_mror') is True
        source_flags = _source_mesh_flags(source)
        for index, original in enumerate(source.data.materials):
            if (original is not None and index < len(source_flags)
                    and source_flags[index] & MESH_FLAG_MIRRORED):
                mirrored_material_keys.add(original.as_pointer())
    duplicates = []
    failed = False
    operation_error = None

    try:
        if context.object and context.object.mode != "OBJECT":
            result = _mode_set("OBJECT")
            if "FINISHED" not in result:
                raise RuntimeError("Blender could not enter Object Mode for export")
        if arm_obj is not None:
            arm_obj.data.pose_position = 'REST'
            context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")

        for source in source_meshes:
            duplicate = source.copy()
            duplicate[_TEMP_TOKEN_KEY] = token
            context.scene.collection.objects.link(duplicate)
            duplicates.append(duplicate)

            # A rest-pose Armature is an identity operation, but evaluating it
            # introduces float and custom-normal drift. Skip it on the copy;
            # other modifiers still evaluate in their original order.
            for modifier in duplicate.modifiers:
                if modifier.type == "ARMATURE":
                    modifier.show_viewport = False
            context.view_layer.update()
            depsgraph = context.evaluated_depsgraph_get()
            evaluated = duplicate.evaluated_get(depsgraph)
            evaluated_mesh = bpy.data.meshes.new_from_object(
                evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
            if evaluated_mesh is None:
                raise RuntimeError(
                    "Blender could not evaluate mesh %r" % source.name)
            evaluated_mesh[_TEMP_TOKEN_KEY] = token
            duplicate.data = evaluated_mesh
            duplicate.modifiers.clear()

            from .vehicle_io import native_world_matrix
            native_source = (model_root.matrix_world.inverted() @ source.matrix_world
                             if model_root is not None else native_world_matrix(source))
            if model_root is None and arm_obj is not None and (
                    not _preserve_native_contract(arm_obj, source)
                    or arm_obj.get('gem2_human_rest_display_rest')
                    or arm_obj.get('mowas2_frame0_rest')):
                transform = native_world_matrix(arm_obj).inverted() @ native_source
            else:
                transform = native_source
            from .native_ply import prepare_export_mesh
            prepare_export_mesh(source, duplicate, arm_obj, transform)
            duplicate.data.transform(transform)
            # Keep baked handedness per face: Join may combine objects whose
            # transforms have different signs. The writer combines it with the
            # attachment determinant instead of reversing every face alike.
            duplicate.matrix_world = Matrix.Identity(4)
            duplicate.parent = None

            # CRITICAL: do NOT call duplicate.data.materials.clear() here.
            # In Blender clearing the slot list resets every polygon's
            # material_index to 0, collapsing the whole mesh onto slot 0. That
            # made every face export under the first material (e.g. a hair
            # {blend test} alpha-clip material) -> a single MESH block and a
            # white/transparent model on re-import. Replace each slot IN PLACE
            # so per-face material_index is preserved.
            original_materials = [slot.material for slot in duplicate.material_slots]
            if not original_materials:
                key = None
                material = material_map.get(key)
                if material is None:
                    material = _copy_export_material(
                        None, entity_name, len(material_map), token,
                        vehicle_source_dir)
                    material_map[key] = material
                    if material_sources is not None:
                        material_sources[material.as_pointer()] = None
                if key in mirrored_material_keys:
                    material['gem2_ply_mirrored'] = True
                duplicate.data.materials.append(material)
            else:
                for slot_index, original in enumerate(original_materials):
                    key = original.as_pointer() if original else None
                    material = material_map.get(key)
                    if material is None:
                        material = _copy_export_material(
                            original, entity_name, len(material_map), token,
                            vehicle_source_dir)
                        material_map[key] = material
                        if material_sources is not None:
                            material_sources[material.as_pointer()] = original
                    if key in mirrored_material_keys:
                        material['gem2_ply_mirrored'] = True
                    duplicate.material_slots[slot_index].link = "DATA"
                    duplicate.data.materials[slot_index] = material

        from .export_recovery import KEY, recovery_rows, recover_mesh, unify_diffuse_uv
        from .native_ply import export_has_skin
        from .export_recovery import material_slot_recovery, missing_ply_recovery, standalone_skin_recovery
        from .native_binding_contract import attachment_recovery, modifier_recovery, rigid_recovery
        recoveries = palette_recoveries + [row for duplicate in duplicates for row in recovery_rows(duplicate)]
        recoveries.extend(row for source in source_meshes if (row := modifier_recovery(source)))
        recoveries.extend(row for source in source_meshes if (row := rigid_recovery(source, arm_obj)))
        recoveries.extend(row for source in source_meshes if (row := attachment_recovery(source, arm_obj)))
        recoveries.extend(row for source in source_meshes if (row := material_slot_recovery(source)))
        recoveries.extend(row for source in source_meshes if (row := missing_ply_recovery(source)))
        recoveries.extend(row for source in source_meshes if (row := standalone_skin_recovery(source, arm_obj)))
        from .native_human_weights import apply_weight_repairs, helper_targets, weight_repairs
        human_targets = helper_targets(arm_obj)
        if human_targets:
            # Repair the authored body parts before Join inherits metadata from
            # the active object and loses the distinction from rigid hardware.
            for source, duplicate in zip(source_meshes, duplicates):
                changes = weight_repairs(source, duplicate, arm_obj, human_targets)
                if row := apply_weight_repairs(source, duplicate, changes):
                    recoveries.append(row)
        duplicate_has_skin = any(export_has_skin(duplicate, arm_obj) for duplicate in duplicates)
        unify_diffuse_uv(duplicates)
        active = max(
            duplicates,
            key=lambda obj: (len(obj.vertex_groups), len(obj.data.vertices),
                             obj.name.casefold()),
        )
        for duplicate in duplicates:
            duplicate.select_set(True)
        context.view_layer.objects.active = active
        if len(duplicates) > 1:
            result = bpy.ops.object.join()
            if "FINISHED" not in result:
                raise RuntimeError("Blender could not merge the selected export meshes")
        merged = active
        merged.name = "__GEM2_Multipart_%s" % token[:8]
        merged.data.name = merged.name + "_Mesh"
        merged['gem2_ply_mror'] = bool(source_mror)
        from .vehicle_io import RIGID_MOD_KEY
        if duplicate_has_skin or any(export_has_skin(source, arm_obj) for source in source_meshes):
            # Join inherits the active object's metadata. A larger rigid part
            # must not turn a mixed skinned export into an unskinned PLY.
            merged['gem2_has_skin'] = True
            if RIGID_MOD_KEY in merged:
                del merged[RIGID_MOD_KEY]
        elif source_meshes and all(
                src.get("gem2_has_skin") is False or src.get(RIGID_MOD_KEY)
                for src in source_meshes):
            merged["gem2_has_skin"] = False
        recoveries.extend(recover_mesh(merged, merged, arm_obj))
        merged[KEY] = json.dumps(recoveries)
        preserve_native_skin = bool(
            palette_hint and any(
                source.get('gem2_ply_native_skin_order') is True
                for source in source_meshes))
        palette_names = _normalize_vertex_groups(
            merged, arm_obj, preferred_order=palette_hint,
            preserve_unweighted=preserve_native_skin)
        merged.data.update()
        yield merged, arm_obj, list(material_map.values()), palette_names
    except BaseException as exc:
        failed = True
        operation_error = exc
        raise
    finally:
        cleanup_errors = []

        def cleanup_datablocks(collection_name, remove):
            try:
                collection = getattr(bpy.data, collection_name)
                for datablock in list(collection):
                    try:
                        if datablock.get(_TEMP_TOKEN_KEY) == token:
                            remove(collection, datablock)
                    except Exception as error:
                        cleanup_errors.append(error)
            except Exception as error:
                cleanup_errors.append(error)

        cleanup_datablocks(
            'objects', lambda collection, datablock: collection.remove(
                datablock, do_unlink=True))
        cleanup_datablocks(
            'meshes', lambda collection, datablock: (
                collection.remove(datablock) if datablock.users == 0 else None))
        cleanup_datablocks(
            'armatures', lambda collection, datablock: (
                collection.remove(datablock) if datablock.users == 0 else None))
        cleanup_datablocks(
            'materials', lambda collection, datablock: (
                collection.remove(datablock) if datablock.users == 0 else None))
        cleanup_datablocks(
            'images', lambda collection, datablock: (
                collection.remove(datablock) if datablock.users == 0 else None))

        restore_error = None
        try:
            if arm_obj is not None:
                arm_obj.data.pose_position = original_pose
                context.view_layer.update()
            for obj in context.view_layer.objects:
                if obj is not None:
                    obj.select_set(False)
            for obj in original_selected:
                if obj.name in context.view_layer.objects:
                    obj.select_set(True)
            if original_active and original_active.name in context.view_layer.objects:
                context.view_layer.objects.active = original_active
                if original_mode != "OBJECT":
                    result = _mode_set(original_mode)
                    if "FINISHED" not in result:
                        raise RuntimeError(
                            "Blender rejected mode restoration to " + original_mode)
        except (RuntimeError, TypeError) as exc:
            restore_error = exc
        state_error = None
        if restore_error is not None:
            state_error = RuntimeError(
                "Could not restore the original Blender mode %s: %s"
                % (original_mode, restore_error))
        if cleanup_errors or state_error is not None:
            errors = ([operation_error] if failed and operation_error is not None
                      else [])
            errors.extend(cleanup_errors)
            if state_error is not None:
                errors.append(state_error)
            group_type = (ExceptionGroup
                          if all(isinstance(error, Exception) for error in errors)
                          else BaseExceptionGroup)
            raise group_type(
                "Multipart cleanup or Blender state restoration failed", errors)


@dataclass
class _RenderFamily:
    sources: list
    mesh: object
    palette: list
    suffix: str
    bone: str = ''
    frame: object = None
    data: dict = field(default_factory=dict)
    filenames: list = field(default_factory=list)
    written: list = field(default_factory=list)


@contextmanager
def _render_families(context, meshes, entity, material_sources=None):
    """Each generated belt has its own attachment frame and skin palette."""
    from .vehicle_tracks import TRACK_SIDE
    grouped = {}
    for obj in meshes:
        grouped.setdefault(obj.get(TRACK_SIDE, ''), []).append(obj)
    materials, families = {}, []
    with ExitStack() as stack:
        for side, sources in sorted(grouped.items()):
            merged, rig, _materials, palette = stack.enter_context(temporary_merged_model(
                context, sources, entity, material_sources=material_sources, shared_materials=materials))
            suffix = '_track' + side if families else ''
            families.append(_RenderFamily(sources, merged, palette, suffix))
        yield families, rig, list(materials.values())


def _encode_ascii(value, kind, max_length=255):
    try:
        encoded = str(value).encode("ascii")
    except UnicodeEncodeError as exc:
        raise RuntimeError("%s must be ASCII: %s" % (kind, value)) from exc
    if not encoded or len(encoded) > max_length:
        raise RuntimeError(
            "%s must contain 1-%d ASCII bytes: %s" % (kind, max_length, value))
    return encoded


def build_export_data(mesh_obj, arm_obj, skin_world=None, bump_mats=None, capture_loops=False):
    mesh = mesh_obj.data
    from .export_recovery import recovery_rows
    from .native_ply import validate_export_layout, native_vert_flags
    validate_export_layout(mesh_obj)
    from .sphere_uv import sphere_uv_layer, secondary_uv, secondary_uv_layers
    extra_uv = sphere_uv_layer(mesh)
    extra_uv_layers = secondary_uv_layers(mesh, extra_uv) if extra_uv is not None else None
    mesh.update()
    mesh.calc_loop_triangles()
    if mesh.uv_layers.active is None:
        raise RuntimeError("Mesh %r has no active UV map" % mesh_obj.name)
    if not mesh.materials:
        raise RuntimeError("Mesh %r has no materials" % mesh_obj.name)

    from .native_ply import (NativeRecordState, NativeSkinState, export_has_skin, validate_skin_groups,
                             native_mror, native_palettes, triangle_record_order)
    skin_inverse = skin_world.inverted() if skin_world is not None else Matrix.Identity(4)
    native_state = NativeRecordState(mesh_obj, skin_inverse)
    skin_state = NativeSkinState(mesh)

    from .mtl_io import material_wants_bump
    if bump_mats is None:
        bump_mats = {
            material.name for material in mesh.materials
            if material and material_wants_bump(material)
        }
    else:
        bump_mats = set(bump_mats)
    write_tangents = bool(bump_mats)
    native_fvf = int(mesh_obj.get('gem2_ply_fvf', 0) or 0)
    native_diffuse = bool(native_fvf & D3DFVF_DIFFUSE or any(
        material and int(material.get('gem2_ply_fvf', 0)) & D3DFVF_DIFFUSE
        for material in mesh.materials))
    diffuse_attr = mesh.attributes.get('gem2_diffuse') if native_diffuse else None
    diffuse_valid = mesh.attributes.get('gem2_diffuse_valid') if native_diffuse else None
    tail_attr = mesh.attributes.get('gem2_tail') if write_tangents else None
    tail_w_attr = mesh.attributes.get('gem2_tail_w') if write_tangents else None
    native_tail = bool(
        tail_attr and tail_w_attr
        and len(tail_attr.data) == len(mesh.vertices)
        and len(tail_w_attr.data) == len(mesh.vertices)
        and int(mesh_obj.get('gem2_vertex_stride', 0) or 0) >= 48
        and native_state.tangents_transformable)
    if write_tangents:
        if not native_tail:
            try:
                mesh.calc_tangents(uvmap=mesh.uv_layers.active.name)
            except Exception as exc:
                print('[multipart] calc_tangents failed; keep simple geometry:', exc)
                write_tangents = False
                bump_mats = set()

    invalid_slots = sorted({
        int(triangle.material_index)
        for triangle in mesh.loop_triangles
        if (triangle.material_index >= len(mesh.materials)
            or mesh.materials[triangle.material_index] is None)
    })
    if invalid_slots:
        raise RuntimeError(
            "Triangles use null material slots: "
            + ", ".join(map(str, invalid_slots)))

    has_skin = export_has_skin(mesh_obj, arm_obj)
    if has_skin:
        validate_skin_groups(mesh_obj, arm_obj)
    skin_names = [group.name for group in mesh_obj.vertex_groups] if has_skin else []
    for name in skin_names:
        _encode_ascii(name, "Bone group")
    if len(skin_names) > 254:
        raise RuntimeError("GEM2 PLY supports at most 254 bone groups")

    palettes = native_palettes(mesh_obj, skin_names, arm_obj) if has_skin else None
    source_vertex_index_attr = mesh.attributes.get('gem2_source_vertex_index')
    source_vertex_indices = None
    if (source_vertex_index_attr
            and len(source_vertex_index_attr.data) == len(mesh.vertices)):
        source_vertex_indices = [
            int(item.value) for item in source_vertex_index_attr.data]
    else:
        stored_source_indices = mesh_obj.get('gem2_source_vertex_indices')
        if isinstance(stored_source_indices, str):
            try:
                stored_source_indices = json.loads(stored_source_indices)
            except (TypeError, ValueError):
                stored_source_indices = None
        if (isinstance(stored_source_indices, (list, tuple))
                and len(stored_source_indices) == len(mesh.vertices)):
            try:
                source_vertex_indices = [int(value)
                                         for value in stored_source_indices]
            except (TypeError, ValueError):
                source_vertex_indices = None
    raw_triangle_attrs = tuple(
        mesh.attributes.get(name)
        for name in ('gem2_source_triangle_i0',
                     'gem2_source_triangle_i1',
                     'gem2_source_triangle_i2'))
    native_raw_triangles = bool(
        all(raw_triangle_attrs)
        and all(len(attribute.data) == len(mesh.polygons)
                for attribute in raw_triangle_attrs))

    try:
        source_count = int(mesh_obj.get('gem2_source_vertex_count', 0) or 0)
    except (TypeError, ValueError):
        source_count = 0
    native_record_identity = bool(
        source_vertex_indices is not None
        and source_count == len(mesh.vertices)
        and len(source_vertex_indices) == source_count
        and sorted(source_vertex_indices) == list(range(source_count)))
    native_source_ids = bool(
        source_vertex_indices is not None
        and source_count > 0
        and all(0 <= value < source_count for value in source_vertex_indices))

    # Rigid equipment still lives in the VolumeView bone's local space even
    # when the PLY has no SKIN chunk. Gating this on has_skin baked the bone
    # Y-mirror into vertices while the rewritten MDL kept that orientation,
    # which turned vests inside-out.
    tangent_matrix = skin_inverse.to_3x3()
    linear_determinant = float(skin_inverse.to_3x3().determinant())
    if abs(linear_determinant) <= 1.0e-8:
        raise RuntimeError('Mesh-to-PLY transform is singular during export')
    # GEM reverses Blender winding for proper transforms. A reflected
    # VolumeView/display transform already flips handedness, so reversing it
    # again makes rigid equipment render inside-out and disagrees with normals.
    reverse_winding = linear_determinant > 0.0
    positions = [skin_inverse @ vertex.co for vertex in mesh.vertices]
    uvs = mesh.uv_layers.active.data

    weights = []
    all_weights = []
    influence_counts = []
    if has_skin:
        for vertex in mesh.vertices:
            influences = sorted(
                ((float(element.weight), int(element.group))
                 for element in vertex.groups
                 if element.weight > 1e-6
                 and element.group < len(mesh_obj.vertex_groups)),
                key=lambda item: (-item[0], item[1]),
            )
            influence_counts.append(len(influences))
            all_weights.append(influences)
            weights.append(influences[:2])
        used_vertices = {
            int(mesh.loops[loop_index].vertex_index)
            for triangle in mesh.loop_triangles
            for loop_index in triangle.loops
        }
        unweighted = sorted(
            vertex_index for vertex_index in used_vertices
            if not weights[vertex_index] and skin_state.opaque_record(vertex_index) is None)
        if unweighted:
            preview = ", ".join(map(str, unweighted[:12]))
            if len(unweighted) > 12:
                preview += ", ..."
            raise RuntimeError(
                "Skinned export contains triangle vertices without a valid "
                "armature weight: " + preview)

    def raw_skin_record(vertex_index, palette):
        if not has_skin:
            return None
        return skin_state.record(vertex_index, all_weights[vertex_index], palette, allow_edit=bool(palettes))

    # Generic export preserves authored layers, including opposite-winding
    # interior faces and distinct UVs. Only identical vertex records are shared.
    records = []
    record_positions = []
    record_source_indices = []
    record_lookup = {}
    loop_records = {}
    loop_record_ids = {}
    tris_by_mat = [[] for _ in mesh.materials]
    truncated_vertices = set()

    loop_materials = {i: poly.material_index for poly in mesh.polygons for i in poly.loop_indices}

    def record_index(loop_index):
        loop = mesh.loops[loop_index]
        vertex_index = int(loop.vertex_index)
        position = positions[vertex_index]
        raw_position = native_state.position_record(vertex_index, position)
        record = bytearray(
            raw_position if raw_position is not None else
            pack_fff(position.x, position.y, position.z))
        if has_skin:
            influences = weights[vertex_index]
            palette = (palettes[loop_materials[loop_index]]
                       if palettes else None)
            raw_skin = raw_skin_record(vertex_index, palette)
            if raw_skin is not None:
                record.extend(raw_skin[0])
                record.extend(raw_skin[1])
            else:
                if influence_counts[vertex_index] > 2:
                    truncated_vertices.add(vertex_index)
                total = sum(weight for weight, _group in influences)
                first_weight = (influences[0][0] / total
                                if total > 1e-20 else 1.0)
                global_to_local = ({global_index: local_index
                                    for local_index, global_index in enumerate(palette)}
                                   if palette else None)
                slots = [global_to_local[group + 1]
                         for _weight, group in influences] \
                    if global_to_local else [group + 1
                                             for _weight, group in influences]
                slots.extend([0] * (4 - len(slots)))
                record.extend(pack_f(first_weight))
                record.extend(pack_BBBB(*slots[:4]))
        normal_record = native_state.normal_record(loop_index)
        record.extend(normal_record)
        if native_diffuse:
            value = 0xFFFFFFFF
            material = mesh.materials[loop_materials[loop_index]]
            valid = (diffuse_valid.data[vertex_index].value == 1 if diffuse_valid else
                     bool(int(material.get('gem2_ply_fvf', native_fvf)) & D3DFVF_DIFFUSE))
            if diffuse_attr and vertex_index < len(diffuse_attr.data) and valid:
                value = int(diffuse_attr.data[vertex_index].value) & 0xFFFFFFFF
            record.extend(pack_I(value))
        # Native files may carry a DIFFUSE dword before UVs. Generated files
        # keep the compact 40-byte skin record unless that field was imported.
        uv = uvs[loop_index].uv
        record.extend(native_state.uv_record(loop_index, uv))
        if extra_uv is not None:
            second = secondary_uv(mesh, extra_uv, loop_index, loop_materials[loop_index], extra_uv_layers)
            record.extend(native_state.uv_record(loop_index, second, 1))
        if write_tangents:
            if native_tail:
                record.extend(native_state.tangent_record(vertex_index, normal_record))
            else:
                tangent = mesh.loops[loop_index].tangent.copy()
                tangent = tangent_matrix @ tangent
                if tangent.length_squared > 1e-20:
                    tangent.normalize()
                else:
                    tangent = Vector((1.0, 0.0, 0.0))
                sign = float(mesh.loops[loop_index].bitangent_sign)
                if abs(sign) < 1e-6:
                    sign = 1.0
                sign = native_state.tangent_sign(loop_index, sign, normal_record)
                record.extend(pack_fff(tangent.x, tangent.y, tangent.z))
                record.extend(pack_f(sign))
        source_index = (source_vertex_indices[vertex_index]
                        if native_source_ids else None)
        key = ((source_index, bytes(record))
               if native_source_ids and source_index is not None
               else bytes(record))
        index = record_lookup.get(key)
        if index is None:
            index = len(records)
            record_lookup[key] = index
            records.append(bytes(record))
            if raw_position is not None:
                record_positions.append(Vector(struct.unpack('<fff', raw_position)))
            else:
                record_positions.append(position.copy())
            record_source_indices.append(
                source_vertex_indices[vertex_index]
                if source_vertex_indices is not None
                and vertex_index < len(source_vertex_indices) else None)
        if capture_loops:
            loop_records[loop_index] = bytes(record)
            loop_record_ids[loop_index] = index
        return index

    baked_winding = mesh.attributes.get('gem2_export_flip_winding')
    for triangle in mesh.loop_triangles:
        loops = triangle.loops
        indices = tuple(record_index(loop_index)
                        for loop_index in loops)
        raw_values = None
        current_sources = tuple(
            source_vertex_indices[mesh.loops[i].vertex_index] for i in loops
        ) if source_vertex_indices is not None else None
        if native_raw_triangles and (native_record_identity or
                mesh_obj.get('gem2_source_triangle_index_space') == 'SOURCE'):
            polygon = mesh.polygons[triangle.polygon_index]
            raw_values = tuple(
                int(attribute.data[polygon.index].value)
                for attribute in raw_triangle_attrs)
        baked_reflection = bool(baked_winding and
            baked_winding.data[triangle.polygon_index].value == 1)
        indices = triangle_record_order(
            indices, current_sources, raw_values, reverse_winding ^ baked_reflection)
        tris_by_mat[triangle.material_index].append(indices)

    if (source_count == len(records)
            and len(record_source_indices) == source_count
            and all(isinstance(value, int) for value in record_source_indices)
            and sorted(record_source_indices) == list(range(source_count))):
        order = sorted(range(source_count),
                       key=lambda index: record_source_indices[index])
        if order != list(range(source_count)):
            remap = {old: new for new, old in enumerate(order)}
            records = [records[index] for index in order]
            record_positions = [record_positions[index] for index in order]
            if capture_loops:
                loop_record_ids = {loop: remap[index] for loop, index in loop_record_ids.items()}
            for material_index, triangles in enumerate(tris_by_mat):
                tris_by_mat[material_index] = [
                    tuple(remap[index] for index in triangle)
                    for triangle in triangles]

    active_material_indices = [
        index for index, triangles in enumerate(tris_by_mat) if triangles
    ]
    if not records or not active_material_indices:
        raise RuntimeError("No triangles remain for GEM2 export")
    source_flags = _source_mesh_flags(mesh_obj)
    mirrored_material_indices = [
        index for index, material in enumerate(mesh.materials)
        if material and (
            material.get('gem2_ply_mirrored') is True
            or (index < len(source_flags)
                and source_flags[index] & MESH_FLAG_MIRRORED))
    ]
    if write_tangents:
        try:
            mesh.free_tangents()
        except Exception:
            pass
    return {
        "mesh": mesh,
        "mesh_to_ply": skin_inverse,
        "linear_determinant": linear_determinant,
        "reverse_winding": reverse_winding,
        "parent_name": "skin",
        "skip_indices": set(),
        "records": records,
        "loop_records": loop_records,
        "loop_record_ids": loop_record_ids,
        "positions": record_positions,
        "tris_by_mat": tris_by_mat,
        "active_material_indices": active_material_indices,
        "has_skin": has_skin,
        "skin_names": skin_names,
        "bump_mats": sorted(bump_mats),
        "stride": len(records[0]),
        "uv_count": 2 if extra_uv is not None else 1,
        "native_diffuse": native_diffuse,
        "palettes_by_material": palettes,
        "mror": native_mror(mesh_obj),
        "vert_flags": native_vert_flags(mesh_obj),
        "mirrored_material_indices": mirrored_material_indices,
        "truncated_influence_vertices": len(truncated_vertices),
        "export_recovery": recovery_rows(mesh_obj) + native_state.recovery,
    }


def _make_export_part(export_data, assignment):
    source_records = export_data["records"]
    source_positions = export_data["positions"]
    mesh = export_data["mesh"]
    used_records = set()
    ordered_by_material = {}
    for material_index, items in assignment.items():
        ordered = sorted(items, key=lambda item: item[0])
        triangles = [tuple(item[1]) for item in ordered]
        if not triangles:
            continue
        ordered_by_material[material_index] = triangles
        for triangle in triangles:
            used_records.update(triangle)
    if not used_records:
        raise RuntimeError("Multipart split produced an empty PLY part")

    global_indices = sorted(used_records)
    local_indices = {global_index: index
                     for index, global_index in enumerate(global_indices)}
    tris_by_mat = [[] for _draw in export_data["tris_by_mat"]]
    for material_index, triangles in ordered_by_material.items():
        tris_by_mat[material_index] = [
            tuple(local_indices[index] for index in triangle)
            for triangle in triangles
        ]
    active_indices = [index for index, triangles in enumerate(tris_by_mat)
                      if triangles]
    return {
        "mesh": mesh,
        "mesh_to_ply": export_data["mesh_to_ply"],
        "parent_name": export_data["parent_name"],
        "skip_indices": set(export_data.get("skip_indices", ())),
        "records": [source_records[index] for index in global_indices],
        "positions": [source_positions[index] for index in global_indices],
        "tris_by_mat": tris_by_mat,
        "active_material_indices": active_indices,
        "global_record_indices": global_indices,
        "bump_mats": list(export_data.get("bump_mats") or ()),
        "alpha_modes": dict(export_data.get("alpha_modes") or {}),
        "stride": export_data.get("stride"),
        "uv_count": export_data.get("uv_count", 1),
        "native_diffuse": bool(export_data.get("native_diffuse")),
        "palettes_by_material": export_data.get("palettes_by_material"),
        "draw_material_indices": export_data.get("draw_material_indices"),
        "mror": bool(export_data.get("mror")),
        "vert_flags": export_data.get("vert_flags", 7),
        "mirrored_material_indices": list(
            export_data.get("mirrored_material_indices") or ()),
    }


def _partition_export_data(export_data, limit):
    records = export_data["records"]
    mesh = export_data["mesh"]
    active_indices = list(export_data["active_material_indices"])
    if not records or not active_indices:
        raise RuntimeError("Multipart split has no finalized geometry")

    material_items = {}
    material_records = {}
    for material_index in active_indices:
        items = [
            (ordinal, tuple(triangle))
            for ordinal, triangle in enumerate(
                export_data["tris_by_mat"][material_index])
        ]
        material_items[material_index] = items
        used = set()
        for _ordinal, triangle in items:
            used.update(triangle)
        material_records[material_index] = used
    ordered_materials = sorted(
        active_indices,
        key=lambda index: (-len(material_records[index]), index),
    )

    parts = []

    def new_part():
        if len(parts) >= 100:
            raise RuntimeError(
                "Multipart split needs more than 100 PLY files")
        parts.append({"records": set(), "assignment": {}})
        return len(parts) - 1

    def place_items(part_index, material_index, items, record_set):
        part = parts[part_index]
        part["records"].update(record_set)
        part["assignment"].setdefault(material_index, []).extend(items)

    new_part()
    for material_index in ordered_materials:
        items = material_items[material_index]
        record_set = material_records[material_index]
        if len(record_set) <= limit:
            candidates = []
            for part_index, part in enumerate(parts):
                added = len(record_set - part["records"])
                new_count = len(part["records"]) + added
                if new_count <= limit:
                    candidates.append(((added, limit - new_count, part_index),
                                       part_index))
            part_index = new_part() if not candidates else min(candidates)[1]
            place_items(part_index, material_index, items, record_set)
            continue

        item_by_ordinal = {
            ordinal: (ordinal, triangle) for ordinal, triangle in items}
        triangle_records = {
            ordinal: set(triangle) for ordinal, triangle in items}
        record_to_ordinals = {}
        for ordinal, record_ids in triangle_records.items():
            for record_id in record_ids:
                record_to_ordinals.setdefault(record_id, []).append(ordinal)
        remaining = set(item_by_ordinal)

        def fill_part(part_index):
            part = parts[part_index]
            missing = {
                ordinal: len(triangle_records[ordinal] - part["records"])
                for ordinal in remaining
            }
            heaps = [[] for _cost in range(4)]
            for ordinal, cost in missing.items():
                heapq.heappush(heaps[cost], ordinal)
            placed = 0
            while remaining:
                capacity = limit - len(part["records"])
                chosen = None
                for cost in range(min(3, capacity) + 1):
                    heap = heaps[cost]
                    while heap and (heap[0] not in remaining
                                    or missing.get(heap[0]) != cost):
                        heapq.heappop(heap)
                    if heap:
                        chosen = heapq.heappop(heap)
                        break
                if chosen is None:
                    break
                new_records = triangle_records[chosen] - part["records"]
                if len(new_records) > capacity:
                    raise RuntimeError(
                        "Multipart incremental record cost exceeded capacity")
                remaining.remove(chosen)
                part["assignment"].setdefault(material_index, []).append(
                    item_by_ordinal[chosen])
                part["records"].update(new_records)
                placed += 1
                for record_id in new_records:
                    for neighbor in record_to_ordinals.get(record_id, ()):
                        if neighbor not in remaining:
                            continue
                        old_cost = missing[neighbor]
                        if old_cost <= 0:
                            continue
                        new_cost = old_cost - 1
                        missing[neighbor] = new_cost
                        heapq.heappush(heaps[new_cost], neighbor)
            return placed

        for part_index in range(len(parts)):
            if not remaining:
                break
            fill_part(part_index)
        while remaining:
            part_index = new_part()
            if not fill_part(part_index):
                raise RuntimeError(
                    "Multipart split could not place an atomic triangle")

    parts = [part for part in parts if part["assignment"]]
    if not parts:
        raise RuntimeError("Multipart split did not assign any triangles")
    for material_index in active_indices:
        assigned = sorted(
            ordinal
            for part in parts
            for ordinal, _triangle in part["assignment"].get(
                material_index, ()))
        expected = list(range(len(material_items[material_index])))
        if assigned != expected:
            materials = export_data.get("draw_material_indices")
            raise RuntimeError(
                "Multipart split lost or duplicated triangles for material %s"
                % mesh.materials[materials[material_index] if materials is not None else material_index].name)

    payloads = [
        _make_export_part(export_data, part["assignment"])
        for part in parts
    ]
    if any(not payload["records"] or len(payload["records"]) > limit
           for payload in payloads):
        raise RuntimeError("Multipart split emitted an invalid record count")
    return payloads


def _limit_export_palettes(data):
    from .native_ply_layout import limit_skin_draws, skin_draws_need_repair
    if not data.get("has_skin"):
        return data
    default = list(range(len(data["skin_names"]) + 1))
    palettes = data.get("palettes_by_material")
    active = data["active_material_indices"]
    draw_materials = data.get("draw_material_indices")
    materials = [draw_materials[index] if draw_materials is not None else index for index in active]
    draws = [((palettes[index] or default) if palettes else default,
              data["tris_by_mat"][index]) for index in active]
    if not skin_draws_need_repair(draws):
        return data
    records, sources, groups = limit_skin_draws(data["records"], draws)
    names = dict.fromkeys(_material_filename(data["mesh"].materials[index]) for index in materials)
    row = {"route_recovery": "skin_draw_split", "object": ", ".join(names)}
    recoveries = data["export_recovery"]
    if row not in recoveries:
        recoveries.append(row)
    return dict(data, records=records, positions=[data["positions"][index] for index in sources],
                draw_material_indices=[materials[index] for index, _, _ in groups],
                active_material_indices=list(range(len(groups))),
                tris_by_mat=[triangles for _, _, triangles in groups],
                palettes_by_material=[palette for _, palette, _ in groups])


def partition_export_data(export_data, record_limit=GAME_VERTEX_LIMIT):
    record_limit = int(record_limit)
    if record_limit < 3 or record_limit > GAME_VERTEX_LIMIT:
        raise ValueError("Record limit must be between 3 and 65535")
    export_data = _limit_export_palettes(export_data)
    if len(export_data["records"]) <= record_limit:
        return [export_data]
    return _partition_export_data(export_data, limit=record_limit)


def write_ply_payload(filepath, payload, has_skin, skin_names):
    records = payload["records"]
    positions = payload["positions"]
    mesh = payload["mesh"]
    active_indices = payload["active_material_indices"]
    draw_materials = payload.get("draw_material_indices")
    if not records or len(records) > GAME_VERTEX_LIMIT:
        raise RuntimeError("Invalid GEM2 PLY record count: %d" % len(records))
    if any(len(record) != len(records[0]) for record in records):
        raise RuntimeError("GEM2 PLY payload has mixed vertex strides")

    skin_bytes = [_encode_ascii(name, "Bone group") for name in skin_names]
    material_bytes = {}
    for draw_index in active_indices:
        material_index = draw_materials[draw_index] if draw_materials is not None else draw_index
        material = mesh.materials[material_index]
        material_bytes[material_index] = _encode_ascii(
            _material_filename(material), "Material filename")

    minimum = [min(float(position[axis]) for position in positions)
               for axis in range(3)]
    maximum = [max(float(position[axis]) for position in positions)
               for axis in range(3)]
    os.makedirs(_filesystem_path(os.path.dirname(os.path.abspath(filepath))), exist_ok=True)
    with open(_filesystem_path(filepath), "wb") as handle:
        handle.write(b"EPLY")
        handle.write(b"BNDS")
        handle.write(pack_fff(*minimum))
        handle.write(pack_fff(*maximum))

        if has_skin:
            handle.write(b"SKIN")
            handle.write(pack_I(len(skin_bytes)))
            for encoded in skin_bytes:
                handle.write(pack_B(len(encoded)))
                handle.write(encoded)

        triangle_start = 0
        for draw_index in active_indices:
            material_index = draw_materials[draw_index] if draw_materials is not None else draw_index
            triangles = payload["tris_by_mat"][draw_index]
            handle.write(b"MESH")
            # Vanilla humanskin FVF: no DIFFUSE (records are stride 40 / 0x1118).
            fvf = D3DFVF_NORMAL | (int(payload.get("uv_count", 1)) << 8)
            if payload.get("native_diffuse"):
                fvf |= D3DFVF_DIFFUSE
            if has_skin:
                fvf |= D3DFVF_XYZB2 | D3DFVF_LASTBETA_UBYTE4
            else:
                fvf |= D3DFVF_XYZ
            handle.write(pack_I(fvf))
            handle.write(pack_I(triangle_start))
            handle.write(pack_I(len(triangles)))
            triangle_start += len(triangles)

            flags = MESH_FLAG_LIGHT | MESH_FLAG_MATERIAL
            if has_skin:
                flags |= MESH_FLAG_SKINNED | MESH_FLAG_SUBSKIN
            material = mesh.materials[material_index]
            if material:
                from .mtl_io import material_blend_mode
                inferred = (payload.get("alpha_modes") or {}).get(_material_key(material))
                if material_blend_mode(material, inferred) == "blend":
                    flags |= MESH_FLAG_ALPHA
            if material and material.get("gem2_two_sided") is True:
                flags |= MESH_FLAG_TWO_SIDED
            bump_mats = set(payload.get("bump_mats") or ())
            if material and material.name in bump_mats:
                flags |= MESH_FLAG_BUMP
            mirrored_materials = set(
                payload.get("mirrored_material_indices") or ())
            if (material_index in mirrored_materials
                    or (material and material.get('gem2_ply_mirrored') is True)):
                flags |= MESH_FLAG_MIRRORED
            from .native_ply import native_mesh_flags
            flags = native_mesh_flags(material, flags)
            handle.write(pack_I(flags))
            if flags & 0x200:
                handle.write(pack_I(int(material['gem2_ply_mesh_specular']) & 0xffffffff))
            encoded = material_bytes[material_index]
            handle.write(pack_B(len(encoded)))
            handle.write(encoded)
            if has_skin:
                palettes = payload.get("palettes_by_material") or []
                palette = (palettes[draw_index]
                           if draw_index < len(palettes)
                           and palettes[draw_index] else
                           [0] + list(range(1, len(skin_names) + 1)))
                if len(palette) > 255 or any(
                        int(index) < 0 or int(index) > 255 for index in palette):
                    raise RuntimeError("Invalid native GEM2 bone palette")
                handle.write(pack_B(len(palette)))
                handle.write(bytes(int(index) for index in palette))

        handle.write(b"VERT")
        handle.write(pack_I(len(records)))
        handle.write(pack_H(len(records[0])))
        handle.write(pack_H(int(payload.get('vert_flags', 7))))
        for record in records:
            handle.write(record)

        handle.write(b"INDX")
        triangle_count = sum(
            len(payload["tris_by_mat"][index]) for index in active_indices)
        handle.write(pack_I(triangle_count * 3))
        for material_index in active_indices:
            for triangle in payload["tris_by_mat"][material_index]:
                if max(triangle) >= len(records):
                    raise RuntimeError("PLY part contains an out-of-range index")
                handle.write(pack_HHH(*triangle))
        if payload.get("mror"):
            handle.write(b"MROR")

    from .sphere_uv import record_export
    record_export(filepath, mesh, payload.get("uv_count", 1) == 2)
    return {
        "path": filepath,
        "records": len(records),
        "triangles": triangle_count,
        "materials": len(active_indices),
        "stride": len(records[0]),
    }


def _direct_volume_view_matches(content, bone_name):
    from .mdl_io import direct_volume_view_spans
    return direct_volume_view_spans(content, bone_name)


def _append_direct_volume_view(content, bone_name, ply_filename):
    from .mdl_io import append_direct_volume_view
    return append_direct_volume_view(content, bone_name, ply_filename)


def _preserve_imported_mdl(filepath, arm_obj, ply_name,
                            cleanup_unselected_views=False, mesh_obj=None, source_meshes=(),
                            recoveries=None):
    """Copy the imported MDL so LODView, {volume}/{polyhedron}, and extender blocks survive.

    File > Export previously rewrote only {Skeleton} and dropped equipment
    collision volumes and LODs. Keep the original file, retarget the selected
    mesh parent. The export workflow can request removal of unrelated direct
    views when it writes one generated PLY family; the low-level preservation
    helper keeps its historical owner-only behavior by default.
    """
    source = str(arm_obj.get("gem2_mdl_path") or "")
    if not source or not os.path.isfile(_filesystem_path(source)):
        return False
    from .mdl_resources import read_resource_document
    content, encoding = read_resource_document(source)
    source_content = content
    from .native_rig_contract import export_frames, live_bone_name, rewrite_mdl, rewrite_mesh_attachments
    scope_meshes = list(source_meshes) if source_meshes else None
    if scope_meshes is not None and mesh_obj is not None:
        scope_meshes.append(mesh_obj)  # Include weights recovered on the export copy.
    content = rewrite_mdl(arm_obj, content, meshes=scope_meshes, recoveries=recoveries)
    source_references = []
    rebuild_selected = False
    if mesh_obj is not None:
        meshes = [mesh_obj]
        native_root = None
        from .native_binding_contract import model_meshes, model_root, resolve_root_armature
        for root in (obj for obj in bpy.context.scene.objects if obj.get('gem2_vehicle_root')):
            if resolve_root_armature(root) is arm_obj:
                meshes = model_meshes(root)
                native_root = root
                break
        # Identify selected occurrences before several same-file instances
        # meet on one bone. These temporary references exist only in memory.
        selected_views = {}
        for index, obj in enumerate(source_meshes or [mesh_obj]):
            original = obj.get('gem2_vehicle_ply_file')
            if original:
                from .mdl_resources import normalized_read_reference
                marker = '__gem2_selected_' + str(index) + '__.ply'
                selected_views[obj] = {normalized_read_reference(original).casefold(): marker}
                source_references.append(marker)
        if native_root is not None and cleanup_unselected_views:
            from .vehicle_template import RebuildRequired, template_payload
            from .native_binding_contract import foreign_render_part
            from .mdl_structure import render_view_instances
            worlds = export_frames(arm_obj)[0]
            for obj in source_meshes or [mesh_obj]:
                if (not obj.get('gem2_vehicle_ply_file') or model_root(obj) is not native_root
                        or foreign_render_part(obj, native_root, arm_obj)
                        or not render_view_instances(source_content, obj['gem2_vehicle_ply_file'])):
                    rebuild_selected = True
                    break
                try:
                    template_payload(obj, worlds)
                except RebuildRequired:
                    rebuild_selected = True
                    break
        content = rewrite_mesh_attachments(arm_obj, content, meshes, selected_views,
                                           source_text=source_content, root=native_root)
        from .native_rig_contract import rewrite_primitive_transforms
        content = rewrite_primitive_transforms(arm_obj, content, meshes,
                                               output_dir=os.path.dirname(os.path.abspath(filepath)),
                                               source_text=source_content)
    from .native_binding_contract import mesh_bone
    mesh_parent = (mesh_bone(mesh_obj, arm_obj) if mesh_obj is not None else
                   live_bone_name(arm_obj, str(arm_obj.get("gem2_mesh_parent") or "")))
    if mesh_parent:
        from .sidecar_files import retarget_render_views
        from .mdl_io import direct_volume_views, find_named_bone_span
        if not direct_volume_views(content, mesh_parent):
            # A newly bound accessory can use an existing socket that never
            # owned a source PLY. Author its view instead of requiring an old
            # render declaration on the user's chosen attachment.
            _start, closing = find_named_bone_span(content, mesh_parent)
            content = (content[:closing] + ' {VolumeView "' + ply_name + '"} '
                       + content[closing:])
        content = retarget_render_views(content, mesh_parent, ply_name,
                                       cleanup=cleanup_unselected_views,
                                       source_references=source_references)
        if rebuild_selected:
            # The rebuilt selected geometry is already written by this path.
            # A lower LOD of the old whole part cannot represent that edit.
            from .sidecar_files import promote_bone_lod
            content = promote_bone_lod(content, mesh_parent)
    os.makedirs(_filesystem_path(os.path.dirname(os.path.abspath(filepath))), exist_ok=True)
    with open(_filesystem_path(filepath), "wb") as handle:
        handle.write(content.encode(encoding))
    return True


def _native_entity_contract(arm_obj):
    source = str((arm_obj or {}).get('gem2_mdl_path') or '')
    if not source or not os.path.isfile(_filesystem_path(source)):
        return None
    from .entity_resources import source_entity_contract
    # Shared DEF variants are preserved together by the complete-folder route;
    # they are not an error and must not select an arbitrary gameplay identity.
    return source_entity_contract(source, definition=arm_obj.get('gem2_entity_def_path'),
                                  allow_ambiguous=True)


def _preserve_native_contract(arm_obj, mesh_obj, export_object_type='AUTO'):
    """A SKIN chunk describes vertex weights, not the human entity category."""
    if mesh_obj.get('gem2_has_skin') is False:
        return True
    if (arm_obj or {}).get('gem2_human_rest_display_rest'):
        return False
    contract = _native_entity_contract(arm_obj)
    from .export_policy import normalize_object_type
    if (normalize_object_type(export_object_type) not in {'AUTO', 'HUMAN'}
            and contract and contract['root'] in {'actor', 'game_entity', 'human', 'entity'}):
        return True
    return bool(contract and (contract['root'] in {'actor', 'game_entity', 'human', 'entity'}
                              and contract['category'] != 'human'
                              or (contract['category'] == 'human'
                                  and arm_obj.get('gem2_vehicle_dir'))))


def _validate_native_merge(source_meshes, export_object_type='AUTO', allow_unclassified=False):
    """Do not silently flatten independent moving rigid gun/equipment parts."""
    from .native_binding_contract import validate_mesh
    from .native_ply import export_has_skin
    verified = [validate_mesh(source) for source in source_meshes]
    arm_obj = resolve_shared_armature(source_meshes)
    from .export_policy import normalize_object_type
    object_type = normalize_object_type(export_object_type)
    if (arm_obj and arm_obj.get('gem2_human_rest_display_rest')
            and object_type not in {'AUTO', 'HUMAN'}):
        raise RuntimeError(_('export_type.err.human_display'))
    if arm_obj is None:
        for source in source_meshes:
            # The owning MDL is recorded on the mesh independently of the
            # armature ID. Deleting that ID must not turn a native item into
            # a generic skin/game_entity and silently discard its sockets.
            if source.get('gem2_ply_material_mdl'):
                raise RuntimeError(_('export_assets.err.native_rig_unverified', file=source.name))
    native_contract = _native_entity_contract(arm_obj)
    if (arm_obj and arm_obj.get('gem2_mdl_path')
            and (any(record and record['preserve_rig'] for record in verified)
                 or any(_preserve_native_contract(arm_obj, source, object_type) for source in source_meshes))):
        from .native_rig_contract import validate
        validate(arm_obj)
    if allow_unclassified:
        # The caller selected complete-folder preservation, not a destructive
        # merge. Missing/legacy/shared DEFs do not prevent that writer working.
        return
    if (len(source_meshes) < 2 or any(export_has_skin(obj, arm_obj) for obj in source_meshes)
            or not all(obj.get('gem2_has_skin') is False for obj in source_meshes)):
        return
    from .native_binding_contract import mesh_bone
    owners = {mesh_bone(obj, arm_obj) for obj in source_meshes}
    owners.discard('')
    if len(owners) < 2:
        return
    from .native_grouped_export import grouped_context
    if grouped_context(source_meshes) is not None:
        return
    contract = native_contract
    if contract and contract['category'] == 'human' and object_type in {'AUTO', 'HUMAN'}:
        return
    if contract and contract['root'] in {'actor', 'game_entity', 'human', 'entity'}:
        # Gameplay (turrets, weapon links, destruction) can drive rigid bones
        # without any ANM sequence. A paired native DEF is not permission to
        # flatten those independently owned parts onto one attachment bone.
        raise RuntimeError(_('export_assets.err.native_rigid_merge'))
    source = str((arm_obj or {}).get('gem2_mdl_path') or '')
    if not source or not os.path.isfile(_filesystem_path(source)):
        return
    from .engine_text import blocks, command, walk
    from .mdl_resources import read_resource_text
    content = read_resource_text(source)
    if any(command(node) == 'sequence' for node in walk(blocks(content))):
        raise RuntimeError(_('export_assets.err.animated_rigid_merge'))


def _copy_source_lod_ply(stage_dir, arm_obj, primary_ply_name):
    source = str((arm_obj or {}).get("gem2_mdl_path") or "")
    if not source or not os.path.isdir(_filesystem_path(os.path.dirname(source))):
        return []
    src_dir = os.path.dirname(source)
    primary = os.path.splitext(primary_ply_name)[0].casefold()
    copied = []
    for name in os.listdir(src_dir):
        if not name.lower().endswith(".ply"):
            continue
        stem = os.path.splitext(name)[0].casefold()
        if stem == primary:
            continue
        if "_lod" not in stem and not stem.endswith("lod"):
            continue
        dest = os.path.join(stage_dir, name)
        shutil.copy2(_filesystem_path(os.path.join(src_dir, name)),
                     _filesystem_path(dest))
        copied.append(dest)
    return copied


def _write_base_mdl(filepath, arm_obj, mesh_obj, ply_name, export_object_type='AUTO',
                    *, source_meshes=(), recoveries=None):
    if arm_obj is None:
        content = (
            "{Skeleton\n"
            "\t{bone \"skin\"\n"
            "\t\t{Position 0\t0\t0}\n"
            "\t\t{VolumeView \"%s\"}\n"
            "\t}\n"
            "}\n" % ply_name)
        with open(_filesystem_path(filepath), "w", encoding="utf-8") as handle:
            handle.write(content)
        return Matrix.Identity(4), "skin"

    from .mdl_io import write_mdl_file
    # Keep native non-human contracts even when their moving parts use SKIN.
    # PMX/human rest conversion remains on the existing skeletal writer.
    native_preserved = False
    if (_preserve_native_contract(arm_obj, mesh_obj, export_object_type)
            and _preserve_imported_mdl(
                filepath, arm_obj, ply_name, cleanup_unselected_views=True,
                mesh_obj=mesh_obj, source_meshes=source_meshes, recoveries=recoveries)):
        native_preserved = True
    else:
        written_world = write_mdl_file(filepath, arm_obj, mesh_obj, ply_name)
    from .native_binding_contract import mesh_bone
    mesh_parent = mesh_bone(mesh_obj, arm_obj)
    from .native_rig_contract import ply_skin_placeholder
    if ply_skin_placeholder(arm_obj, mesh_obj):
        mesh_parent = 'skin'
    if not native_preserved and not arm_obj.get('gem2_world_mats'):
        # The fallback writer and PLY encoder must use the same authored
        # attachment, including one selected on the mesh rather than the rig.
        skin_world = written_world
    else:
        skin_world = _preview_skin_world(arm_obj, mesh_parent)
    attachment = mesh_parent if mesh_parent in arm_obj.data.bones else 'skin'
    return skin_world, attachment


def _write_base_def(filepath, arm_obj, mesh_obj, mdl_filename, export_object_type='AUTO', *, track_meshes=()):
    """Preserve native Actor/Stuff and vehicle behavior independently of SKIN."""
    from .vehicle_track_scroller import track_settings, with_scrollers
    tracks = track_settings(track_meshes, arm_obj)
    source_mdl = str((arm_obj or {}).get("gem2_mdl_path") or "")
    if os.path.isfile(_filesystem_path(source_mdl)) and _preserve_native_contract(arm_obj, mesh_obj, export_object_type):
        from .entity_resources import (
            find_source_entity_def, retarget_entity_definition,
        )
        source_def = find_source_entity_def(
            os.path.dirname(source_mdl), source_mdl,
            definition=arm_obj.get('gem2_entity_def_path'))
        if source_def:
            # Decode losslessly: only the selected MDL reference changes.
            # Keep legacy comment encodings, BOMs and line endings intact.
            content = retarget_entity_definition(source_def, source_mdl, mdl_filename)
            from .entity_resources import decode_def_bytes
            from .native_rig_contract import renamed_bones, rewrite_bone_references
            text, encoding = decode_def_bytes(content)
            text = rewrite_bone_references(text, renamed_bones(arm_obj))
            content = with_scrollers(text, tracks, os.path.dirname(source_def)).encode(encoding)
            with open(_filesystem_path(filepath), "wb") as handle:
                handle.write(content)
            return source_def

    with open(_filesystem_path(filepath), "w", encoding="utf-8") as handle:
        handle.write(with_scrollers('{game_entity\n\t{extension "%s"}\n}\n' % mdl_filename, tracks))
    return None


def _material_diffuse_image(material):
    """Resolve diffuse through MMD groups and ordinary node chains."""
    return resolve_material_image(material, "diffuse")


def _write_flat_tga(filepath, material):
    color = tuple(float(value) for value in material.diffuse_color)
    red, green, blue = [max(0, min(255, int(round(value * 255.0))))
                        for value in color[:3]]
    alpha = max(0, min(255, int(round(color[3] * 255.0))))
    header = bytes((
        0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 1, 0, 32, 0x08,
    ))
    with open(_filesystem_path(filepath), "wb") as handle:
        handle.write(header)
        handle.write(bytes((blue, green, red, alpha)))


def _stage_flat_diffuse(output_dir, material, refs):
    """Allocate a flat-colour texture and pass its actual stem to the MTL."""
    if ("diffuse" in (refs or {}) or _material_diffuse_image(material) is not None
            or material.get("gem2_diffuse_tex")):
        return refs
    from .texture_export import TextureStager
    stem = _ascii_component(os.path.splitext(os.path.basename(
        _material_filename(material)))[0], "material", max_length=64)
    with tempfile.TemporaryDirectory(prefix='gem2_flat_') as scratch:
        path = os.path.join(scratch, stem + '.tga')
        _write_flat_tga(path, material)
        refs = dict(refs or {})
        refs['diffuse'] = TextureStager(output_dir).stage_native_file(path, role='diffuse')
    return refs


def _preview_skin_world(arm_obj, attachment=None):
    """Return the attachment-local matrix used to encode PLY positions.

    The historical name is kept for API compatibility.  Raw MDL world frames
    are converted to ``inverse(ancestor) * W_skin`` for baked human imports;
    raw complete-folder meshes instead use ``W_skin`` in their native frame.
    """
    from .mdl_io import mesh_parent_local_matrix
    if arm_obj and arm_obj.get('gem2_world_mats') and arm_obj.get('gem2_parents'):
        from .native_rig_contract import animation_rest_frames, live_bone_name
        worlds, parents, _meta = animation_rest_frames(arm_obj)
        mesh_parent = live_bone_name(arm_obj, str(arm_obj.get('gem2_mesh_parent') or ''))
        name = attachment or mesh_parent
        if name in worlds:
            if arm_obj.get('gem2_vehicle_dir') or arm_obj.get('gem2_ply_rigid_attachment'):
                return worlds[name]
            # Human vertices were normalized by the original skin's ancestor.
            # A body/ik_updown accessory still uses that same model space,
            # irrespective of its own parent or whether its PLY has SKIN.
            ancestor = parents.get(mesh_parent)
            bridge = worlds[ancestor] if ancestor else Matrix.Identity(4)
            return bridge.inverted() @ worlds[name]
    return mesh_parent_local_matrix(arm_obj)


def _family_frame(armature, bone):
    # A hand-built track rig has no cached MDL bind or default mesh parent.
    if bone and armature and not armature.get('gem2_world_mats') and bone in armature.data.bones:
        return armature.data.bones[bone].matrix_local.copy()
    return _preview_skin_world(armature, bone)


def _relative_files(root):
    from .export_files import relative_files
    return relative_files(root)


def _commit_staged_files(stage_dir, output_dir, stale_predicate, *, validate_output=None):
    from .export_files import ExportPathError, commit_staged_files
    try:
        return commit_staged_files(stage_dir, output_dir, stale_predicate,
                                   validate_output=validate_output)
    except ExportPathError as error:
        key = ('export_assets.err.staging_overlap' if error.overlap
               else 'export_assets.err.destination_path')
        raise RuntimeError(_(key, path=error.path)) from error


def analyze_selected_model(context, use_selection=True,
                           record_limit=GAME_VERTEX_LIMIT, export_object_type='AUTO'):
    from .export_policy import normalize_object_type, classify_export_object
    export_object_type = normalize_object_type(export_object_type)
    record_limit = int(record_limit)
    if record_limit < 3 or record_limit > GAME_VERTEX_LIMIT:
        raise ValueError("Record limit must be between 3 and 65535")
    source_meshes = collect_mesh_objects(context, use_selection=use_selection)
    from .native_export_recovery import selected_native_route, analyze_native_folder
    native_root, native_contract, route_recoveries = selected_native_route(context, source_meshes)
    _validate_native_merge(source_meshes, export_object_type, allow_unclassified=native_root is not None)
    classification = classify_export_object(native_contract, export_object_type)
    from .export_options import flush_edit_mode
    flush_edit_mode(source_meshes)
    source_vertices = sum(len(obj.data.vertices) for obj in source_meshes)

    if native_root is not None:
        summary = analyze_native_folder(context, native_root, record_limit, classification)
        summary['export_recovery'].extend(route_recoveries)
        return summary

    from .native_grouped_export import grouped_context, analyze_groups
    if grouped_context(source_meshes) is not None:
        summary = analyze_groups(context, source_meshes, record_limit, classification)
        summary['export_recovery'].extend(route_recoveries)
        return summary

    with _render_families(context, source_meshes, "preflight") as (families, arm_obj, _materials):
        from .native_binding_contract import mesh_bone
        parts = []
        for family in families:
            from .vehicle_render_parts import standalone_parts
            bone = mesh_bone(family.mesh, arm_obj) if arm_obj else ''
            family.bone = bone
            family.data = build_export_data(family.mesh, arm_obj, skin_world=_family_frame(arm_obj, bone))
            groups = standalone_parts(family, arm_obj) or [(bone, family.data)]
            for target, group in groups:
                for payload in partition_export_data(group, record_limit=record_limit):
                    parts.append({
                        "records": len(payload["records"]), "bone": target,
                        "triangles": sum(len(tris) for tris in payload["tris_by_mat"]),
                        "materials": len(payload["active_material_indices"]),
                    })
        evaluated_triangles = sum(part["triangles"] for part in parts)
        return {
            "source_meshes": len(source_meshes),
            "source_vertices": source_vertices,
            "evaluated_vertices": sum(len(f.mesh.data.vertices) for f in families),
            "triangles": evaluated_triangles,
            "total_records": sum(len(f.data["records"]) for f in families),
            "record_limit": record_limit,
            "required_parts": len(parts),
            "parts": parts,
            "palette_groups": sum(len(f.palette) for f in families),
            "has_skin": any(f.data["has_skin"] for f in families),
            "object_type_classification": classification,
            "truncated_influence_vertices": sum(f.data["truncated_influence_vertices"] for f in families),
            "export_recovery": route_recoveries + [row for f in families for row in f.data['export_recovery']],
        }


def _post_export_selfcheck(written_parts, export_data, palette_names):
    """Read back material blocks, triangle ranges, and the native vertex layout.

    Shared index triples in different MESH blocks are valid authored layers.
    """
    from .native_ply_layout import validate_generated_payload

    per_part = []
    warnings = []
    for part in written_parts:
        path = part.get("path")
        info = {
            "filename": part.get("filename"),
            "records": part.get("records"),
            "triangles": part.get("triangles"),
            "stride": part.get("stride"),
        }
        try:
            with open(_filesystem_path(path), "rb") as handle:
                data = handle.read()
            expected_skin = export_data.get('skin_names') if export_data.get('has_skin') else []
            parsed = validate_generated_payload(data, part, skin_names=expected_skin)
            idxs = parsed['indices']
            indx_tris = len(idxs) // 3
            unique = sum(len({tuple(idxs[i:i + 3])
                              for i in range(block['first'] * 3,
                                             (block['first'] + block['count']) * 3, 3)})
                         for block in parsed['meshes'])
            info['mesh_blocks'] = len(parsed['meshes'])
            info['indx_tris'] = indx_tris
            info['unique_tris'] = unique
            if unique < indx_tris:
                warnings.append(_(
                    "operator.export_multipart.selfcheck.dup_tris",
                    file=part.get("filename"), dup=indx_tris - unique,
                    unique=unique, total=indx_tris))
        except Exception as exc:
            raise RuntimeError(_(
                'operator.export_multipart.selfcheck.failed',
                file=part.get('filename') or str(path), error=str(exc))) from exc
        per_part.append(info)

    stride = {p.get("stride") for p in written_parts}
    allowed_stride = {32, 36, 40, 44, 48, 52, 56, 60, 64, 68}
    if all(key in export_data for key in ('has_skin', 'uv_count', 'native_diffuse')):
        expected_stride = (24 + (8 if export_data['has_skin'] else 0)
                           + 8 * export_data['uv_count']
                           + (4 if export_data['native_diffuse'] else 0)
                           + (16 if export_data.get('bump_mats') else 0))
        allowed_stride = {expected_stride}
    if stride and not stride.issubset(allowed_stride):
        warnings.append(_(
            "operator.export_multipart.selfcheck.stride",
            stride=sorted(stride)))
    if len(palette_names) != len(export_data.get("skin_names", ())) and \
            export_data.get("skin_names"):
        warnings.append(_("operator.export_multipart.selfcheck.palette"))
    return {"parts": per_part, "warnings": warnings}


def resolve_export_destination(filepath):
    # Win32 GetFullPathName can collapse even an absolute CON.part.mdl to
    # \\.\CON. Normalize the generated basename before resolving only its
    # parent directory; otherwise the user's ordinary export folder is lost.
    parent, filename = os.path.split(os.fspath(filepath))
    chosen_dir = os.path.abspath(parent or os.curdir)
    entity_name = _ascii_component(os.path.splitext(filename)[0], "model")
    entity_name = generated_device_stem(entity_name, '_entity')
    output_dir = (chosen_dir if os.path.basename(chosen_dir).casefold() == entity_name.casefold()
                  else os.path.join(chosen_dir, entity_name))
    return entity_name, output_dir, os.path.join(output_dir, entity_name + '.mdl')


from .support_diagnostics import trace_operation as _trace_operation


@_trace_operation('export_scene.gem2_multipart')
def export_selected_model(context, filepath, use_selection=True,
                          record_limit=GAME_VERTEX_LIMIT,
                          material_mode="AUTO", copy_textures=True,
                          item_icon_settings=None, export_highest_lod_only=False,
                          progress=None, export_fix_headgear_root=True, target_game=None,
                          export_object_type='AUTO'):
    from .export_options import flush_edit_mode, report_progress
    from .export_policy import normalize_target, normalize_object_type, classify_export_object
    target_game = normalize_target(target_game)
    export_object_type = normalize_object_type(export_object_type)
    from . import sidecar_files
    if item_icon_settings is not None:
        from .item_icon import normalize_settings
        item_icon_settings = normalize_settings(item_icon_settings)
    record_limit = int(record_limit)
    if record_limit < 3 or record_limit > GAME_VERTEX_LIMIT:
        raise ValueError("Record limit must be between 3 and 65535")

    source_meshes = collect_mesh_objects(context, use_selection=use_selection)
    vol_sidecars = collect_vol_sidecars(context, use_selection=use_selection)
    flush_edit_mode(source_meshes + vol_sidecars)
    from .native_binding_contract import model_root
    roots = list(dict.fromkeys(model_root(obj) for obj in source_meshes))
    if len(roots) > 1 and None not in roots:
        from .native_batch_export import export_models
        summary = {}
        export_models(os.path.dirname(os.path.abspath(filepath)), roots, summary=summary,
            target_game=target_game, item_icon_settings=item_icon_settings,
            export_highest_lod_only=export_highest_lod_only, progress=progress,
            export_fix_headgear_root=export_fix_headgear_root, export_object_type=export_object_type)
        return summary
    from .native_export_recovery import selected_native_route, selected_native_fallback
    native_root, native_contract, route_recoveries = selected_native_route(context, source_meshes)
    _validate_native_merge(source_meshes, export_object_type, allow_unclassified=native_root is not None)
    if native_root is not None:
        return selected_native_fallback(context, filepath, source_meshes, target_game=target_game,
            item_icon_settings=item_icon_settings, export_highest_lod_only=export_highest_lod_only,
            progress=progress, export_fix_headgear_root=export_fix_headgear_root,
            export_object_type=export_object_type, recoveries=route_recoveries)
    classification = classify_export_object(native_contract, export_object_type)
    from .native_grouped_export import grouped_context, export_groups
    if grouped_context(source_meshes) is not None:
        summary = export_groups(context, filepath, source_meshes, vol_sidecars,
            record_limit=record_limit, material_mode=material_mode, copy_textures=copy_textures,
            item_icon_settings=item_icon_settings, export_highest_lod_only=export_highest_lod_only,
            progress=progress, export_fix_headgear_root=export_fix_headgear_root,
            target_game=target_game, export_object_type=export_object_type,
            classification=classification)
        summary['export_recovery'].extend(route_recoveries)
        return summary
    scene_writers = sidecar_files.model_scene_writers(source_meshes)
    report_progress(progress, 0.05)
    source_vertices = sum(len(obj.data.vertices) for obj in source_meshes)
    # GOH/MOWAS2 humanskin convention: every entity owns its own
    # <root>/humanskin/<entity>/ folder holding <entity>.mdl/.ply/.def/.mtl and
    # the textures. The export dialog only yields one filepath, so nest into
    # <entity>/ here — otherwise the files were dumped flat into the chosen
    # directory (mixing many entities and breaking the def→mdl→ply lookup).
    # Skip nesting if the user already picked a folder named after the entity,
    # to avoid <entity>/<entity>/ on re-export.
    entity_name, output_dir, mdl_path = resolve_export_destination(filepath)
    parent_dir = os.path.dirname(output_dir)
    os.makedirs(parent_dir, exist_ok=True)
    stage_dir = tempfile.mkdtemp(
        prefix=".%s_stage_" % entity_name, dir=parent_dir)
    mdl_path = os.path.join(output_dir, entity_name + ".mdl")
    def_path = os.path.join(output_dir, entity_name + ".def")
    base_ply_name = entity_name + ".ply"

    try:
        material_sources = {}
        with _render_families(context, source_meshes, entity_name, material_sources) as (
                families, arm_obj, export_materials):
            base = families[0]
            merged = base.mesh
            name_recoveries = _ensure_unique_material_filenames(export_materials)
            stage_mdl = os.path.join(stage_dir, entity_name + ".mdl")
            skeleton_recoveries = []
            base.frame, attachment_bone = _write_base_mdl(
                stage_mdl, arm_obj, merged, base_ply_name, export_object_type,
                source_meshes=base.sources, recoveries=skeleton_recoveries)
            base.bone = attachment_bone
            from .native_binding_contract import mesh_bone
            for family in families[1:]:
                family.bone = mesh_bone(family.mesh, arm_obj)
                family.frame = _family_frame(arm_obj, family.bone)
            from .mtl_io import material_wants_bump
            mode = str(material_mode or "AUTO").upper()
            if mode not in {"AUTO", "SIMPLE", "BUMP"}:
                mode = "AUTO"
            if mode == "SIMPLE":
                requested_bump = set()
            elif mode == "BUMP":
                requested_bump = {
                    material.name for material in export_materials if material}
            else:
                requested_bump = {
                    material.name for material in export_materials
                    if material and material_wants_bump(material)}
            for family in families:
                eligible = (requested_bump if len(families) == 1 else
                            requested_bump.intersection(m.name for m in family.mesh.data.materials))
                if copy_textures:
                    from .source_materials import prepare_source_normals
                    prepare_source_normals(family.mesh, owners=family.sources, eligible_materials=eligible,
                                           temporary_token=merged[_TEMP_TOKEN_KEY])
                family.data = build_export_data(family.mesh, arm_obj, skin_world=family.frame, bump_mats=eligible)
            export_data = base.data
            export_data['export_recovery'].extend(name_recoveries)
            export_data['export_recovery'].extend(skeleton_recoveries)
            report_progress(progress, 0.35)
            bump_mats = {name for f in families for name in f.data["bump_mats"]}
            render_meshes = [f.mesh.data for f in families] if len(families) > 1 else merged.data
            material_texture_refs = {}
            if copy_textures:
                from .gem2_export import _stage_material_textures
                material_texture_refs = _stage_material_textures(
                    stage_dir, export_materials, bump_mats, mesh=render_meshes,
                    preserve_native=mode != 'SIMPLE')
                for material in export_materials:
                    original = material_sources.get(_material_key(material)) or material
                    refs = material_texture_refs.get(_material_key(material), {})
                    export_data['export_recovery'].extend(dict(row, object=original.name)
                        for row in refs.get('_export_recovery', []))

            unstaged_uvs = {}
            if not copy_textures:
                from .texture_export import material_uv_triangles
                unstaged_uvs = material_uv_triangles(render_meshes)
            from .mtl_io import material_blend_mode
            alpha_modes = {}
            for material in export_materials:
                key = _material_key(material)
                inferred = material_texture_refs.get(key, {}).get("_gem2_blend_mode")
                if not copy_textures:
                    image = _material_diffuse_image(material)
                    if image is not None:
                        from .gem2_export import _infer_material_alpha_mode
                        inferred, _profile, _known = _infer_material_alpha_mode(
                            material, image, {}, uv_triangles=unstaged_uvs.get(key))
                alpha_modes[key] = material_blend_mode(material, inferred)
            # Freeze the MTL decision before partitioning so every PLY part
            # carries ALPHA only for blend, never for none or alpha-test.
            from .mdl_resources import read_resource_document, read_resource_text
            from .mdl_io import find_named_bone_span
            mdl_content, mdl_encoding = read_resource_document(stage_mdl)
            lod = sidecar_files.lod_info(mdl_content)
            written_parts = []
            from .vehicle_render_parts import standalone_parts, part_name
            from .mdl_structure import render_view_instances
            emitted = families
            split = standalone_parts(base, arm_obj)
            occupied = set()
            if split:
                slots = render_view_instances(mdl_content, base_ply_name)
                if len(slots) == 1 and slots[0][1] is slots[0][2]:
                    marker = slots[0][1]
                    mdl_content = mdl_content[:marker['start']] + mdl_content[marker['end']:]
                    emitted = [_RenderFamily(base.sources, base.mesh, data['skin_names'], '',
                               bone=bone, frame=_family_frame(arm_obj, bone), data=data)
                               for bone, data in split] + families[1:]
            for family_index, family in enumerate(emitted):
                data = family.data
                data["alpha_modes"] = alpha_modes
                payloads = partition_export_data(data, record_limit=record_limit)
                stem = entity_name + family.suffix
                for index, payload in enumerate(payloads):
                    recovered = emitted is not families and not family.suffix
                    filename = (part_name(family.bone, data['has_skin'], index, occupied) if recovered
                                else stem + ('_split%02d' % index if index else '') + '.ply')
                    family.filenames.append(filename)
                    if family is not base and index == 0:
                        # The base writer already pruned unselected render views.
                        _start, closing = find_named_bone_span(mdl_content, family.bone)
                        mdl_content = (mdl_content[:closing] + ' {VolumeView "' + filename + '"} '
                                       + mdl_content[closing:])
                    elif index:
                        if index == 1 and not _direct_volume_view_matches(mdl_content, family.bone)[2]:
                            mdl_content = sidecar_files.promote_bone_lod(mdl_content, family.bone)
                            lod['promoted_for_split'] = True
                        mdl_content = _append_direct_volume_view(mdl_content, family.bone, filename)
                    result = write_ply_payload(os.path.join(stage_dir, filename), payload,
                                               data["has_skin"], data["skin_names"])
                    if recovered and family.frame != base.frame:
                        from .native_attachment_export import transform_ply
                        with open(_filesystem_path(os.path.join(stage_dir, filename)), 'r+b') as handle:
                            raw = transform_ply(handle.read(), family.frame.inverted() @ base.frame)
                            handle.seek(0)
                            handle.write(raw)
                    result.update(filename=filename, path=os.path.join(output_dir, filename))
                    family.written.append(result)
                    written_parts.append(result)
                    report_progress(progress, 0.50 + 0.20 * (family_index + (index+1)/len(payloads)) / len(emitted))
                if data['export_recovery'] is not export_data['export_recovery']:
                    export_data['export_recovery'].extend(data['export_recovery'])
            lod['highest_only'] = bool(export_highest_lod_only)
            if export_highest_lod_only:
                mdl_content = sidecar_files.highest_detail_mdl(mdl_content, [p['filename'] for p in written_parts])
            with open(_filesystem_path(stage_mdl), "wb") as handle:
                handle.write(mdl_content.encode(mdl_encoding))

            stage_def = os.path.join(stage_dir, entity_name + ".def")
            source_def = _write_base_def(
                stage_def, arm_obj, merged, entity_name + ".mdl", export_object_type, track_meshes=source_meshes)
            from .equipment_mdl import repair_exported_headgear_mdl
            headgear_root_fix = repair_exported_headgear_mdl(
                stage_mdl, stage_def, is_rigid=not any(f.data['has_skin'] for f in families),
                enabled=export_fix_headgear_root, target_game=target_game,
                export_object_type=export_object_type)
            if (headgear_root_fix['changed']
                    and attachment_bone.casefold() == headgear_root_fix['old_name'].casefold()):
                attachment_bone = headgear_root_fix['new_name']
            mdl_compatibility = None
            if target_game != 'PRESERVE':
                from .mdl_compat import convert_mdl_file
                mdl_compatibility = convert_mdl_file(stage_mdl, target_game)

            # Imported volumes are written by their own selected hierarchy,
            # including edits, rather than copying their old source bytes first.
            source_mdl = (arm_obj or {}).get('gem2_mdl_path', '')
            source_dir = os.path.dirname(source_mdl) if source_mdl else None
            from .native_binding_contract import model_root
            from .vehicle_io import _find_volume_map
            selected_roots = {model_root(obj) for obj in source_meshes} - {None}
            standalone_vols = [obj for obj in vol_sidecars
                               if model_root(obj) not in selected_roots]
            vol_paths = _write_vol_sidecars(stage_dir, standalone_vols,
                reserved_names=_find_volume_map(read_resource_text(stage_mdl)))

            item_icon = None

            from .mtl_io import export_mtl
            for material in export_materials:
                refs = (material_texture_refs.get(_material_key(material), {})
                        if copy_textures else None)
                refs = _stage_flat_diffuse(stage_dir, material, refs)
                per_mode = (
                    "BUMP" if material and material.name in bump_mats
                    else "SIMPLE")
                export_mtl(
                    os.path.join(stage_dir, _material_filename(material)),
                    material,
                    per_mode,
                    texture_names=refs,
                    alpha_mode=alpha_modes[_material_key(material)],
                    preserve_native=mode != 'SIMPLE',
                )

            from .source_materials import write_material_metadata
            write_material_metadata(
                stage_dir, export_materials, source_meshes,
                mtl_filename=_material_filename)
            if not export_highest_lod_only:
                from .native_lod import export_generic_lods
                lod['authored_files'] = []
                for family in families:
                    lod['authored_files'].extend(export_generic_lods(context, stage_mdl, family.sources,
                        entity_name + family.suffix, arm_obj, family.frame, family.filenames,
                        record_limit=record_limit, material_mode=mode, copy_textures=copy_textures,
                        recoveries=export_data['export_recovery']))
            animation_assets = None
            final_mdl = read_resource_text(stage_mdl)
            shared_resources = None
            if source_mdl:
                from .portable_resources import ModelResourcePlan
                from .native_rig_contract import renamed_bones
                shared_resources = ModelResourcePlan(stage_dir, source_mdl, scene_writers,
                    output_mdl=stage_mdl, bone_names=renamed_bones(arm_obj),
                    written_plys=[obj.get('gem2_ply_source') for obj in source_meshes])
                from .native_binding_contract import model_meshes, resolve_root_armature
                from .native_attachment_export import export_scene_resources
                from .native_rig_contract import rewrite_mesh_attachments
                from .vehicle_io import VOL_KEY, PRIMITIVE_VOL_KEY
                for root in sidecar_files.validate_model_scene_bindings(source_meshes):
                    if resolve_root_armature(root) is not arm_obj:
                        continue
                    participants = [obj for obj in model_meshes(root) if obj in source_meshes
                                    or obj.get(VOL_KEY) or obj.get(PRIMITIVE_VOL_KEY)]
                    references, _written = export_scene_resources(root, arm_obj, shared_resources,
                        meshes=participants, primary=False, referenced_text=final_mdl,
                        copy_textures=copy_textures)
                    final_mdl = rewrite_mesh_attachments(arm_obj, final_mdl, participants,
                                                        references, resources_only=True,
                                                        source_text=read_resource_text(source_mdl))
                localized = shared_resources.rewrite_mdl(final_mdl)
                if localized != read_resource_text(stage_mdl):
                    _document, encoding = read_resource_document(stage_mdl)
                    with open(_filesystem_path(stage_mdl), 'wb') as handle:
                        handle.write(localized.encode(encoding))
                    final_mdl = localized
                shared_resources.stage(process_preexisting=True)
                material_outputs = shared_resources.material_map()
                if material_outputs:
                    from .vehicle_io import _export_vehicle_textures
                    material_donors = {
                        os.path.normcase(os.path.normpath(_material_filename(material))): [original]
                        for material in export_materials
                        if (original := material_sources.get(material.as_pointer())) is not None}
                    texture_report = _export_vehicle_textures(stage_dir, source_dir, source_meshes,
                        material_outputs=material_outputs, include_local_materials=False,
                        material_donors=material_donors)
                    export_data['export_recovery'].extend(texture_report['export_recovery'])
            if source_dir and _preserve_native_contract(arm_obj, merged, export_object_type):
                # Audit localized references after allocating independent clips
                # for this rig's renamed bones, including conventional names.
                from .vehicle_io import _export_vehicle_animations
                animation_assets = _export_vehicle_animations(
                    stage_dir, source_dir, source_mdl, shared_resources)
            copied, missing = sidecar_files.stage_referenced_sidecars(
                stage_dir, final_mdl, source_dir,
                scene_writers, source_mdl=source_mdl or None)
            if shared_resources:
                copied = list(dict.fromkeys(copied + shared_resources.copied))
                missing = list(dict.fromkeys(missing + shared_resources.missing))
                export_data['export_recovery'].extend(shared_resources.export_recovery)
            if animation_assets:
                missing = list(dict.fromkeys(missing + animation_assets['missing_files']))
            if item_icon_settings is not None:
                from .item_icon import write_item_icon
                item_icon = write_item_icon(stage_mdl, item_icon_settings)
            from .native_preview import owner_for, write_preview
            preview_owners = list(dict.fromkeys(owner_for(obj) for obj in source_meshes))
            for preview_owner in preview_owners:
                frame = None if preview_owner.get('gem2_vehicle_root') else (
                    arm_obj.matrix_world if arm_obj is not None else Matrix.Identity(4))
                write_preview(stage_mdl, preview_owner, frame=frame)
                from .authored_animation import export_clips
                export_clips(stage_mdl, preview_owner, export_data['export_recovery'],
                             meshes=source_meshes, previous_dir=output_dir)
            report_progress(progress, 0.90)

            evaluated_triangles = sum(len(tris) for f in families for tris in f.data["tris_by_mat"])
            total_records = sum(len(f.data["records"]) for f in families)
            written_records = sum(part["records"] for part in written_parts)
            written_triangles = sum(part["triangles"] for part in written_parts)
            if written_triangles != evaluated_triangles:
                raise RuntimeError(
                    "Multipart export triangle total changed: %d != %d"
                    % (written_triangles, evaluated_triangles))
            summary = {
                "output_dir": output_dir,
                "entity_name": entity_name,
                "mdl_path": mdl_path,
                "def_path": def_path,
                "source_def_path": source_def,
                "headgear_root_fix": headgear_root_fix,
                "target_game": target_game,
                "object_type_classification": classification,
                "mdl_compatibility": mdl_compatibility,
                "ply_paths": [part["path"] for part in written_parts],
                "parts": written_parts,
                "source_meshes": len(source_meshes),
                "source_vertices": source_vertices,
                "evaluated_vertices": sum(len(f.mesh.data.vertices) for f in families),
                "triangles": evaluated_triangles,
                "total_records": total_records,
                "written_records": written_records,
                "duplicated_boundary_records": written_records - total_records,
                "record_limit": record_limit,
                "palette_groups": sum(len(f.palette) for f in families),
                "truncated_influence_vertices": sum(f.data["truncated_influence_vertices"] for f in families),
                "export_recovery": route_recoveries + export_data['export_recovery'],
                "attachment_bone": attachment_bone,
                "bump_mats": sorted(bump_mats),
                "stride": export_data.get("stride"),
                "vol_paths": [
                    os.path.join(output_dir, os.path.basename(path))
                    for path in vol_paths],
                "selfcheck": None,
                "item_icon": item_icon,
                "copied_sidecars": copied,
                "missing_sidecars": missing,
                "animation_assets": animation_assets,
                "lod": lod,
            }

        # Track the actual staged output, including MDL/DEF/ANM/materials and
        # icons. A filename prefix is never evidence of add-on ownership.
        sidecar_files.write_metadata(stage_dir, None, export_highest_lod_only)
        # Do not commit if source/binding contracts changed during staging.
        # The temporary merged objects are gone; verify the user's originals.
        _validate_native_merge(source_meshes, export_object_type)
        # Referenced native collision/LOD writers can consume unselected
        # siblings. A late edit to their binding must not pass the render-only
        # preflight and silently commit a different attachment contract.
        sidecar_files.validate_model_scene_bindings(source_meshes)
        cleanup = sidecar_files.prepare_asset_commit(output_dir, stage_dir)
        stale_owned = {name.casefold() for name in cleanup['stale']}
        summary['retained_output_files'] = cleanup['retained']
        from .export_options import rebase_output_paths

        def validate_output(_destination):
            # Read exactly the committed files, while their previous versions
            # are still recoverable. Even a late progress/cancellation failure
            # must not leave a failed operator's new files in the final folder.
            selfcheck = {"parts": [], "warnings": []}
            for family in emitted:
                checked = _post_export_selfcheck(family.written, family.data, family.palette)
                selfcheck["parts"].extend(checked["parts"])
                selfcheck["warnings"].extend(checked["warnings"])
            rebase_output_paths(summary, stage_dir, output_dir)
            if selfcheck['warnings']:
                print('[multipart-selfcheck] warnings:')
                for warn in selfcheck['warnings']:
                    print('  -', warn)
            report_progress(progress, 1.0)
            return selfcheck

        summary['selfcheck'] = _commit_staged_files(stage_dir, output_dir,
            lambda relative: relative.replace('\\', '/').casefold() in stale_owned,
            validate_output=validate_output)
        return summary
    except BaseException:
        shutil.rmtree(_filesystem_path(stage_dir, force=True), ignore_errors=True)
        raise
