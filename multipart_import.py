"""Complete GEM2 PLY model discovery and multipart import."""

import glob
import json
import os
import re
import struct

import bpy

from .mdl_io import parse_mdl
from .ply_io import (
    import_ply,
    _read_name_auto,
    _normalize_native_human_display,
    _NATIVE_HUMAN_DISPLAY_BONES,
)
from .core import resolve_link_collection
from .export_files import filesystem_path
from .export_options import object_mode
from .import_transaction import (
    snapshot_datablocks as _snapshot_datablocks,
    remove_new_datablocks as _remove_new_datablocks,
    restore_selection as _restore_selection,
)
from .mdl_resources import (
    deduplicate_paths as _deduplicate_paths,
    mdl_owner_groups as _mdl_owner_groups,
    mdl_candidates as _mdl_candidates,
    read_ply_reference_map as _read_direct_map,
    read_resource_text as _read_text_file,
    reference_matches_path as _reference_matches_path,
    safe_reference_path as _safe_reference_path,
    resource_read_path as _resource_read_path,
    single_ply_mdl_owner as _single_ply_mdl_owner,
    split_identity as _split_identity,
)


def _split_sort_key(filepath):
    base, index = _split_identity(filepath)
    return (base.casefold(), index >= 0, index, os.path.basename(filepath).casefold())


def _ply_skin_names(filepath):
    """Read validated SKIN names, not an arbitrary ``SKIN`` byte sequence."""
    with open(filesystem_path(filepath), "rb") as handle:
        data = handle.read()
    if not data.startswith(b"EPLY"):
        return []
    # In bounded native EPLY the optional SKIN must immediately follow BNDS;
    # a later material/vertex payload containing plausible SKIN bytes is not
    # an armature.  Only legacy unbounded/BSKIN variants require a scan.
    header = 32 if data[4:8] == b"BNDS" else 31
    bounded = data[header:header + 4] in (b"SKIN", b"MESH")
    cursor = header
    while True:
        marker = (header if data[header:header + 4] == b"SKIN" else -1
                  ) if bounded else data.find(b"SKIN", cursor)
        if marker < 0 or marker + 8 > len(data):
            return []
        try:
            count = struct.unpack_from("<I", data, marker + 4)[0]
        except struct.error:
            return []
        if 0 < count < 4096:
            pos = marker + 8
            valid = True
            names = []
            for _index in range(count):
                decoded, end = _read_name_auto(data, pos)
                if (not decoded or end <= pos or end - pos > 256
                        or not all(char.isprintable() for char in decoded)):
                    valid = False
                    break
                names.append(decoded)
                pos = end
            if valid:
                return names
        if bounded:
            return []
        cursor = marker + 1


def _ply_has_skin(filepath):
    return bool(_ply_skin_names(filepath))


def _extend_synthetic_skin_armature(armature, names):
    """Share distinct SKIN tables across MDL-less parts without losing bones."""
    if (armature is None or armature.get("gem2_mdl_path")
            or armature.get("gem2_world_mats")):
        return
    missing = list(dict.fromkeys(
        name for name in names if name not in armature.data.bones))
    if not missing:
        return
    previous_selected = list(bpy.context.selected_objects)
    previous_active = bpy.context.view_layer.objects.active
    previous_mode = previous_active.mode if previous_active is not None else 'OBJECT'
    previous_edit_armatures = [
        obj for obj in bpy.context.view_layer.objects
        if obj.type == 'ARMATURE' and obj.mode == 'EDIT']
    try:
        with object_mode(bpy.context):
            try:
                for obj in list(bpy.context.selected_objects):
                    obj.select_set(False)
                armature.select_set(True)
                bpy.context.view_layer.objects.active = armature
                bpy.ops.object.mode_set(mode="EDIT")
                try:
                    for name in missing:
                        bone = armature.data.edit_bones.new(name)
                        bone.head = (0, 0, 0)
                        bone.tail = (0.5, 0, 0)
                finally:
                    bpy.ops.object.mode_set(mode="OBJECT")
            except BaseException:
                _restore_selection(previous_selected, previous_active, 'OBJECT')
                raise
            else:
                success_selected = list(bpy.context.selected_objects)
                success_active = bpy.context.view_layer.objects.active
                if previous_mode != 'OBJECT':
                    _restore_selection(previous_selected, previous_active, 'OBJECT')
    except BaseException:
        # Editing another rig can also end an inactive armature's Edit session.
        missing_edit = next((obj for obj in previous_edit_armatures
                             if obj.mode != 'EDIT'), None)
        if missing_edit is not None:
            _restore_selection(previous_edit_armatures, missing_edit)
            _restore_selection(previous_edit_armatures, missing_edit, 'EDIT')
        _restore_selection(previous_selected, previous_active)
        raise
    else:
        missing_edit = next((obj for obj in previous_edit_armatures
                             if obj.mode != 'EDIT'), None)
        if missing_edit is not None:
            _restore_selection(previous_edit_armatures, missing_edit)
            _restore_selection(previous_edit_armatures, missing_edit, 'EDIT')
        # Success keeps the operation's selection, not the original edit group.
        _restore_selection(success_selected, success_active)


def _plan_is_human(plan, has_skin=None):
    """Return true for a likely human skin import.

    An explicit DEF contract takes priority over the attachment name. Only
    models without a recognized native contract may use ``skin`` or a renamed
    attachment on the complete native human skeleton.
    A filename fallback is accepted only for conventional ``skin*.ply`` plans;
    the armature-level normalizer still requires the complete human bone set
    and raw MDL metadata before it can mutate anything.  Vehicle plans are
    excluded before either heuristic is considered.
    """
    if str(plan.get("mode") or "").casefold() == "vehicle":
        return False
    paths = tuple(plan.get("ply_paths") or ())
    if has_skin is None:
        has_skin = any(_ply_has_skin(path) for path in paths)
    if not has_skin:
        return False
    from .entity_resources import source_entity_contract
    contract = source_entity_contract(plan.get('mdl_path'), for_import=True,
                                      definition=plan.get('def_path'))
    if contract and contract.get('classification_error'):
        return False
    if (contract and contract['root'] in {'actor', 'game_entity', 'human', 'entity'}
            and contract['category'] != 'human' and not contract['plain_model']):
        return False
    if contract and contract['category'] == 'human':
        return True
    attachment = str(plan.get("attachment_bone") or "").casefold()
    if attachment:
        return _looks_like_human_skin({attachment: paths}, has_skin, plan.get('mdl_path'))
    return all(
        _split_identity(path)[0].casefold() == "skin"
        for path in paths)


def _attachment_names(direct_map):
    return {str(name).casefold() for name in (direct_map or ())}


def _looks_like_human_skin(direct_map, has_skin, mdl_path=None):
    if not has_skin:
        return False
    if "skin" in _attachment_names(direct_map):
        return True
    if mdl_path and len(direct_map) == 1:
        from .mdl_io import flatten_bones
        bones = set(flatten_bones(parse_mdl(_read_text_file(mdl_path))[0]))
        return (_NATIVE_HUMAN_DISPLAY_BONES - {'skin'}).issubset(bones)
    return False


def _should_import_as_vehicle(mdl_path, direct_map, has_skin, def_path=None):
    """Route rigid multi-bone / collision MDLs through vehicle folder import.

    Human skins stay on the skinned PLY path. Vehicles, weapons, and other
    models with multiple VolumeViews or ``{Volume}`` collision blocks need
    the vehicle importer so per-bone parts and volumes survive. Rigid meshes
    can contain coincidental ``SKIN`` bytes, so a SKIN hit only keeps the
    human path when the MDL has a human attachment/skeleton.
    """
    from .entity_resources import source_entity_contract
    contract = source_entity_contract(mdl_path, for_import=True, definition=def_path)
    if contract and contract.get('classification_error'):
        return True
    if (contract and contract['root'] in {'actor', 'game_entity', 'human', 'entity'}
            and contract['category'] != 'human'
            and not (has_skin and contract['plain_model']
                     and _looks_like_human_skin(direct_map, has_skin, mdl_path))):
        return True
    if len(direct_map) > 1:
        return True  # Complete native import preserves every SKIN/rigid attachment.
    if _looks_like_human_skin(direct_map, has_skin, mdl_path):
        return False
    try:
        content = _read_text_file(mdl_path)
    except OSError:
        return False
    from .mdl_structure import volume_blocks
    return bool(volume_blocks(content))


def _vehicle_plan(directory, mdl_path, direct_map):
    resolved = _resolve_map(directory, direct_map, require_all=True)
    all_paths = _deduplicate_paths(
        path for paths in resolved.values() for path in paths)
    return {
        "mode": "vehicle",
        "source": "mdl",
        "directory": directory,
        "mdl_path": mdl_path,
        "attachment_bone": None,
        "ply_paths": all_paths,
    }


def _resolve_map(directory, references_by_bone, require_all):
    resolved = {}
    missing = []
    for bone, references in references_by_bone.items():
        paths = []
        for reference in references:
            path = _resource_read_path(directory, reference)
            if os.path.isfile(filesystem_path(path)):
                paths.append(path)
            else:
                missing.append(reference)
        if paths:
            resolved[bone] = _deduplicate_paths(paths)
    if require_all and missing:
        raise FileNotFoundError(
            "MDL references missing PLY parts: " + ", ".join(missing))
    return resolved


def _fallback_file_plan(filepath):
    directory = os.path.dirname(os.path.abspath(filepath))
    base_stem, _selected_index = _split_identity(filepath)
    paths = []
    for candidate in glob.glob(os.path.join(directory, "*.ply")):
        if os.path.islink(candidate):
            continue
        candidate_base, _index = _split_identity(candidate)
        if candidate_base.casefold() == base_stem.casefold():
            paths.append(candidate)
    paths = sorted(_deduplicate_paths(paths), key=_split_sort_key)
    return {
        "mode": "multipart" if len(paths) > 1 else "single",
        "source": "filename" if len(paths) > 1 else "single",
        "directory": directory,
        "mdl_path": None,
        "attachment_bone": None,
        "ply_paths": paths or [os.path.abspath(filepath)],
    }


def discover_ply_model(filepath, *, _excluded=None, _warnings=None):
    """Plan a complete import from one selected PLY without touching Blender data."""
    filepath = os.path.abspath(filepath)
    if not os.path.isfile(filesystem_path(filepath)):
        raise FileNotFoundError("PLY file does not exist: " + filepath)
    if os.path.splitext(filepath)[1].casefold() != ".ply":
        raise ValueError("Expected a .ply file: " + filepath)

    directory = os.path.dirname(filepath)
    warnings = [] if _warnings is None else _warnings
    excluded = set() if _excluded is None else _excluded
    from .import_recovery import path_key, try_mdl_candidates
    owners = _mdl_owner_groups(filepath, include_lods=True, warnings=warnings)
    owners = [item for item in owners if path_key(item[0]) not in excluded]
    if owners:
        from .mdl_resources import preferred_ply_mdl_owner
        return try_mdl_candidates(owners,
            lambda rows: preferred_ply_mdl_owner(filepath, rows, warnings=warnings),
            lambda row: _ply_owner_plan(filepath, row, warnings), excluded, warnings)
    if excluded:
        raise RuntimeError('No remaining MDL owner for selected PLY: ' + filepath)
    return dict(_fallback_file_plan(filepath), import_warnings=warnings)


def _ply_owner_plan(filepath, owner, warnings):
    mdl_path, attachments, direct_map = owner
    direct_map = _read_direct_map(mdl_path)  # Validate the chosen rig.
    directory = os.path.dirname(mdl_path)  # A part may live in a subfolder.
    if len(attachments) > 1:
        # Complete import supports linked native instances of one render file.
        return dict(_vehicle_plan(directory, mdl_path, direct_map), import_warnings=warnings)
    attachment_bone = attachments[0]
    selected_resolved = _resolve_map(
        directory, {attachment_bone: direct_map.get(attachment_bone, [])}, require_all=True)
    selected_parts = selected_resolved.get(attachment_bone, [])
    if not selected_parts:
        raise RuntimeError("Selected PLY belongs to an MDL bone with no active PLY primary; "
                           "select the MDL explicitly or disable complete-model import")
    # Classify the whole attachment, including a SKIN following a rigid part.
    if _should_import_as_vehicle(mdl_path, direct_map,
                                 any(_ply_has_skin(path) for path in selected_parts)):
        return dict(_vehicle_plan(directory, mdl_path, direct_map), import_warnings=warnings)
    return {
        "mode": "multipart" if len(selected_parts) > 1 else "single",
        "source": "mdl",
        "directory": directory,
        "mdl_path": mdl_path,
        "attachment_bone": attachment_bone,
        "ply_paths": selected_parts,
        "import_warnings": warnings,
    }


def _child_entity_directories(directory):
    children = []
    for entry in sorted(os.listdir(directory)):
        path = os.path.join(directory, entry)
        if not os.path.isdir(path) or os.path.islink(path):
            continue
        # A nested construction can be a locator-only MDL whose render
        # leaves live deeper in its own structure. Do not require a top PLY.
        if glob.glob(os.path.join(path, "*.mdl")):
            children.append(os.path.abspath(path))
    return children


def _assembly_plan(directory, children, mdl_path=None, parent_plan=None):
    ply_paths = list((parent_plan or {}).get("ply_paths") or [])
    return {
        "mode": "assembly",
        "source": "structure",
        "directory": os.path.abspath(directory),
        "mdl_path": mdl_path,
        "attachment_bone": None,
        "ply_paths": ply_paths,
        "child_directories": list(children),
        "parent_plan": parent_plan,
    }


def _structure_placements(directory, mdl_path=None, def_path=None):
    """Read only live places in this model's own structure contract."""
    from .entity_resources import find_source_entity_def
    from .engine_text import blocks, command, walk
    definition = find_source_entity_def(directory, mdl_path, for_import=True,
                                         definition=def_path) if mdl_path else None
    if definition:
        definitions = [definition]
    elif mdl_path:
        return []
    else:
        definitions = sorted(glob.glob(os.path.join(directory, '*.def')))
        if len(definitions) != 1:
            return []
    places = []
    for path in definitions:
        try:
            nodes = blocks(_read_text_file(path))
        except ValueError:
            # Unknown source definitions can still be copied opaquely. Never
            # invent construction placements from their malformed text.
            return []
        for node in walk(nodes):
            if (command(node) != 'extender' or len(node['values']) < 2
                    or node['values'][1][0].casefold() != 'structure'):
                continue
            for place in node['children']:
                if command(place) == 'place' and len(place['values']) >= 3:
                    places.append((place['values'][1][0], place['values'][2][0]))
    return places


def _structure_places(directory, mdl_path=None):
    return {entity.casefold(): bone for bone, entity in _structure_placements(directory, mdl_path)}


def _local_structure_directory(directory, entity):
    """Resolve an authored entity read, including shared and absolute folders.

    Importing an explicitly referenced model is not an output-path operation.
    The assembly writer allocates its independent destination inside the
    exported package; it never writes back through this reference.
    """
    try:
        path = _resource_read_path(directory, entity)
    except (RuntimeError, ValueError):
        return None
    if os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(directory)):
        from .i18n import _
        raise RuntimeError(_('export_assets.err.assembly_changed'))
    if (not os.path.isdir(path) or not glob.glob(os.path.join(path, '*.mdl'))):
        return None
    return path


def _ranked_mdl_basenames(directory, warnings=None):
    folder = os.path.basename(directory).casefold()
    ranked = []
    from .entity_resources import read_entity_model_matches
    from .mdl_resources import resource_read_path
    for path in sorted(glob.glob(os.path.join(directory, "*.def"))):
        stem = os.path.splitext(os.path.basename(path))[0].casefold()
        for match in read_entity_model_matches(path, warnings=warnings):
            try:
                resolved = resource_read_path(os.path.dirname(path), match.group('filename'))
            except (RuntimeError, ValueError):
                continue
            if (os.path.normcase(os.path.realpath(os.path.dirname(resolved)))
                    != os.path.normcase(os.path.realpath(directory))):
                continue
            filename = os.path.basename(resolved)
            ranked.append((0 if stem == folder else 1, filename.casefold()))
    ranked.sort()
    return ranked


def _preferred_mdl_basenames(directory):
    """Compatibility list; model selection checks tied evidence separately."""
    return [name for _score, name in _ranked_mdl_basenames(directory)] + [
        os.path.basename(directory).casefold() + '.mdl']


def _choose_mdl_candidate(directory, candidates, *, warnings=None):
    if len(candidates) == 1:
        return candidates[0]
    def chosen(candidate, reason):
        if warnings is not None:
            from .import_recovery import mdl_choice
            warnings.append(mdl_choice(candidate[0], candidates, reason=reason))
        return candidate
    by_base = {
        os.path.basename(path).casefold(): (path, mapping)
        for path, mapping in candidates
    }
    ranked = _ranked_mdl_basenames(directory, warnings)
    folder_model = os.path.basename(directory).casefold() + '.mdl'
    for rank in (0, 1):
        names = {name for score, name in ranked if score == rank and name in by_base}
        if len(names) == 1:
            return chosen(by_base[next(iter(names))], 'definition')
        if names:
            # Folder identity is a useful tie-break for ordinary alternative
            # DEFs, but not for a canonical DEF declaring several MDLs.
            if rank == 1 and folder_model in names:
                return chosen(by_base[folder_model], 'folder')
            from .import_recovery import nearest_mdl
            return chosen(nearest_mdl(directory, [by_base[name] for name in names]), 'nearest')
    if folder_model in by_base:
        return chosen(by_base[folder_model], 'folder')
    from .import_recovery import nearest_mdl
    return chosen(nearest_mdl(directory, candidates), 'nearest')


def _locator_local_matrix(info):
    from mathutils import Matrix, Vector

    from .core import ori_to_blender, row34_to_blender

    if info.get("matrix"):
        return row34_to_blender(info["matrix"])
    matrix = Matrix.Identity(4)
    if info.get("orientation"):
        matrix = ori_to_blender(info["orientation"])
    if info.get("position"):
        matrix.translation = Vector(info["position"])
    return matrix


def _bone_world_matrices(mdl_path):
    if not mdl_path or not os.path.isfile(filesystem_path(mdl_path)):
        return {}
    try:
        roots, _mesh_parent = parse_mdl(_read_text_file(mdl_path))
    except Exception:
        return {}
    worlds = {}

    def walk(node, parent):
        local = _locator_local_matrix(node)
        world = parent @ local if parent is not None else local
        worlds[str(node.get("name") or "").casefold()] = world
        for child in node.get("children") or []:
            walk(child, world)

    for root in roots:
        walk(root, None)
    return worlds


def _leaf_folder_plan(directory, mdl_path, direct_map, def_path=None):
    _read_direct_map(mdl_path)  # Other candidate rigs must not block this chosen model.
    resolved = _resolve_map(directory, direct_map, require_all=True)
    if not resolved:
        return None
    all_paths = _deduplicate_paths(
        path for paths in resolved.values() for path in paths)
    has_skin = any(_ply_has_skin(path) for path in all_paths)
    from .entity_resources import source_entity_contract
    # Body/head/equipment SKIN parts on separate bones are normal native
    # characters. The complete-folder importer keeps all those bindings.
    if _should_import_as_vehicle(mdl_path, resolved, has_skin, def_path=def_path):
        return {
            "mode": "vehicle",
            "source": "mdl",
            "directory": directory,
            "mdl_path": mdl_path,
            "attachment_bone": None,
            "ply_paths": all_paths,
        }
    attachment_bone, paths = next(iter(resolved.items()))
    return {
        "mode": "multipart" if len(paths) > 1 else "single",
        "source": "mdl",
        "directory": directory,
        "mdl_path": mdl_path,
        "attachment_bone": attachment_bone,
        "ply_paths": paths,
    }


def _fallback_folder_plan(directory):
    paths = sorted((path for path in glob.glob(os.path.join(directory, "*.ply"))
                   if not os.path.islink(path)),
                   key=_split_sort_key)
    if not paths:
        raise FileNotFoundError("Folder contains no PLY files: " + directory)
    groups = {}
    for path in paths:
        base, _index = _split_identity(path)
        groups.setdefault(base.casefold(), []).append(path)
    if len(groups) != 1:
        raise RuntimeError(
            "Folder contains multiple PLY model groups and no unambiguous MDL: "
            + ", ".join(sorted(groups)))
    parts = _deduplicate_paths(next(iter(groups.values())))
    return {
        "mode": "multipart" if len(parts) > 1 else "single",
        "source": "filename",
        "directory": directory,
        "mdl_path": None,
        "attachment_bone": None,
        "ply_paths": parts,
    }


def discover_ply_folder(directory, mdl_path=None, def_path=None, *, _excluded=None, _warnings=None):
    """Plan a complete model-folder import without creating Blender data.

    ``mdl_path`` is optional so a dropped MDL can select its owning model when
    the directory also contains more than one MDL candidate.  The ordinary
    folder picker keeps the previous candidate-selection policy when it is not
    provided.
    """
    directory = os.path.abspath(directory)
    if not os.path.isdir(filesystem_path(directory)):
        raise NotADirectoryError("Model folder does not exist: " + directory)

    candidates = []
    warnings = [] if _warnings is None else _warnings
    excluded = set() if _excluded is None else _excluded
    from .import_recovery import path_key, try_mdl_candidates
    selected_mdl = None
    if mdl_path:
        selected_mdl = os.path.abspath(mdl_path)
        if (not os.path.isfile(filesystem_path(selected_mdl))
                or os.path.islink(selected_mdl)
                or os.path.dirname(selected_mdl) != directory
                or os.path.splitext(selected_mdl)[1].casefold() != ".mdl"):
            raise ValueError("Selected MDL must be a file in its model folder: "
                             + selected_mdl)
        mdl_candidates = [selected_mdl]
    else:
        mdl_candidates = sorted(
            path for path in glob.glob(os.path.join(directory, "*.mdl"))
            if not os.path.islink(path) and path_key(path) not in excluded)
        if excluded and not mdl_candidates:
            raise RuntimeError('No remaining MDL candidate in folder: ' + directory)
    if selected_mdl:
        scanned = [(selected_mdl, _read_direct_map(selected_mdl))]
    else:
        from .import_recovery import read_mdl_candidates
        scanned = read_mdl_candidates(mdl_candidates, warnings)
    mdl_candidates = [path for path, _mapping in scanned]
    candidates = [item for item in scanned if item[1]]
    children = _child_entity_directories(directory)
    parent_plan = None
    if candidates:
        if selected_mdl:
            parent_plan = _leaf_folder_plan(directory, selected_mdl, candidates[0][1], def_path=def_path)
        else:
            parent_plan = try_mdl_candidates(candidates,
                lambda rows: _choose_mdl_candidate(directory, rows, warnings=warnings),
                lambda row: _leaf_folder_plan(directory, row[0], row[1], def_path=def_path), excluded, warnings)
    elif selected_mdl:
        # A locator/collision-only MDL has no visible PLY members. Unreferenced
        # sidecars can remain after deleting its last render part.
        parent_plan = _vehicle_plan(directory, selected_mdl, {})
    owner_mdl = (parent_plan or {}).get('mdl_path') or selected_mdl
    if not owner_mdl and mdl_candidates:
        owner_mdl = _choose_mdl_candidate(directory, scanned, warnings=warnings)[0]
    if owner_mdl and parent_plan is None:
        # Native locator/collision-only entities are valid complete-folder
        # resources; an existing PLY sidecar does not make it a render member.
        parent_plan = _vehicle_plan(directory, owner_mdl, {})
    if parent_plan and def_path:
        parent_plan['def_path'] = os.path.abspath(def_path)
    placements = _structure_placements(directory, owner_mdl, def_path=def_path)
    if placements:
        children = _deduplicate_paths(path for _bone, entity in placements
                                      if (path := _local_structure_directory(directory, entity)))
    if children and (placements or parent_plan is None):
        plan = _assembly_plan(directory, children, owner_mdl, parent_plan=parent_plan)
        if def_path:
            plan['def_path'] = os.path.abspath(def_path)
        plan['import_warnings'] = warnings
        return plan
    if parent_plan:
        # Model subfolders alone do not make a tank/animal/prop an assembly.
        # Unplaced states and variants remain native source sidecars.
        if def_path:
            parent_plan['def_path'] = os.path.abspath(def_path)
        parent_plan['import_warnings'] = warnings
        return parent_plan
    return dict(_fallback_folder_plan(directory), import_warnings=warnings)


def _select_imported(objects, armature):
    for obj in bpy.context.view_layer.objects:
        try:
            obj.select_set(False)
        except ReferenceError:
            pass
    for obj in objects:
        obj.select_set(True)
    if armature is not None:
        armature.select_set(True)
    if objects:
        bpy.context.view_layer.objects.active = objects[0]


def _imported_volume_sources(root):
    """Report only VOL files actually represented beneath an imported root."""
    if root is None:
        return []
    paths = []
    for obj in (root, *root.children_recursive):
        source = obj.get("gem2_vol_source")
        if source:
            paths.append(str(source))
    return _deduplicate_paths(paths)


def merge_imported_model(result, name=None):
    """Merge all imported mesh parts while preserving the imported rig.

    ``import_model_from_ply`` deliberately returns one mesh object per direct
    VolumeView so ordinary multipart/vehicle workflows can still inspect and
    edit their parts independently.  Gore preprocessing needs the opposite
    view: one logical surface before any bone or plane cut is evaluated.  This
    helper joins only the mesh objects from that result; the shared armature,
    parent group, material slots, UV layers, vertex groups, and world-space
    placement remain owned by the active primary mesh.  When a rigid piece
    precedes the first skinned piece, choose the skinned piece as primary so
    Blender Join retains its Armature modifier and skin metadata.
    """
    mode = str(result.get("mode") or "")
    if mode not in {"single", "multipart"}:
        raise ValueError(
            "Only direct multipart character imports can be merged; "
            + (mode or "unknown")
            + " imports contain separate engine parts")
    if result.get("mergeable") is False and mode == "multipart":
        raise ValueError(
            "Only skinned multipart character imports can be merged; "
            "rigid engine parts must remain separate")

    objects = [obj for obj in (result.get("objects") or [])
               if obj is not None and obj.type == "MESH"]
    if not objects:
        raise RuntimeError("Imported model contains no mesh objects to merge")

    group = result.get("group")
    if mode == "multipart" and group is not None:
        group_name = str(getattr(group, "name", ""))
        foreign_parts = [obj.name for obj in objects
                         if str(obj.get("gem2_multipart_group") or "")
                         != group_name]
        if foreign_parts:
            raise ValueError(
                "Multipart result contains meshes from another import group: "
                + ", ".join(foreign_parts))

    armature = result.get("armature")
    bound_armatures = set()
    if armature is not None:
        for obj in objects:
            for modifier in obj.modifiers:
                if modifier.type != "ARMATURE" or modifier.object is None:
                    continue
                bound_armatures.add(modifier.object.as_pointer())
                if modifier.object is not armature:
                    raise RuntimeError(
                        "Multipart mesh parts use different armatures; refusing "
                        "to merge them into one skinned gore source")
    else:
        for obj in objects:
            for modifier in obj.modifiers:
                if modifier.type == "ARMATURE" and modifier.object is not None:
                    bound_armatures.add(modifier.object.as_pointer())
        if len(bound_armatures) > 1:
            raise RuntimeError(
                "Multipart mesh parts use different armatures; refusing to merge")

    def bound_to_result(obj):
        return any(modifier.type == "ARMATURE" and modifier.object is not None
                   and (armature is None or modifier.object is armature)
                   for modifier in obj.modifiers)

    primary = next((obj for obj in objects
                    if obj.get("gem2_has_skin") is True
                    and bound_to_result(obj)), None)
    if primary is None:
        primary = next((obj for obj in objects if bound_to_result(obj)),
                       objects[0])
    had_skin = any(obj.get("gem2_has_skin") is True for obj in objects)
    rigid_unweighted = []
    if had_skin and len(objects) > 1:
        for obj in objects:
            if obj.get("gem2_has_skin") is True:
                continue
            vertices = [vertex.index for vertex in obj.data.vertices
                        if not any(group.weight > 1e-6
                                   for group in vertex.groups)]
            if vertices:
                rigid_unweighted.append((obj, vertices))
    if rigid_unweighted:
        # A rigid VolumeView on this MDL attachment follows that bone.  Once
        # joined to skinned geometry it needs an equivalent weight; otherwise
        # the merged surface stays behind in animation or cannot be exported.
        attachment = str(result.get("attachment_bone") or (
            armature.get("gem2_mesh_parent") if armature else "") or "")
        if armature is None or attachment not in armature.data.bones:
            raise RuntimeError(
                "Cannot merge rigid/skinned PLY parts without their shared "
                "MDL attachment bone")
        for obj, vertices in rigid_unweighted:
            group = (obj.vertex_groups.get(attachment)
                     or obj.vertex_groups.new(name=attachment))
            group.add(vertices, 1.0, "REPLACE")
    source_names = [str(obj.get("gem2_ply_source") or obj.name)
                    for obj in objects]
    original_mode = primary.mode
    if original_mode != "OBJECT":
        bpy.context.view_layer.objects.active = primary
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = primary
    try:
        if len(objects) > 1:
            joined = bpy.ops.object.join()
            if "FINISHED" not in joined:
                raise RuntimeError("Blender could not merge imported VolumeViews")
    finally:
        # Joining temporarily enters Object mode.  Restore the caller's mode
        # when the primary object still exists; this keeps the helper safe for
        # scripted edit-mode imports as well as the file-drop operator.
        if (original_mode != "OBJECT" and primary.name in bpy.data.objects
                and primary.mode == "OBJECT"):
            try:
                bpy.context.view_layer.objects.active = primary
                bpy.ops.object.mode_set(mode=original_mode)
            except (RuntimeError, TypeError):
                pass

    if had_skin:
        primary["gem2_has_skin"] = True
    primary["gem2_multipart_merged"] = len(objects) > 1
    primary["gem2_multipart_source_count"] = len(objects)
    primary["gem2_multipart_source_files"] = json.dumps(source_names)
    if name:
        primary.name = str(name)
    merged = dict(result)
    merged["objects"] = [primary]
    merged["mesh"] = primary
    merged["merged_mesh"] = len(objects) > 1
    merged["source_part_count"] = len(objects)
    return merged


def _import_ply_batch(plan, normalize_human_display=True, target_collection=None,
                      human_skin=False):
    target_collection = resolve_link_collection(target_collection)
    if target_collection is None:
        raise RuntimeError("No scene collection is available for multipart import")
    paths = list(plan["ply_paths"])
    if not paths:
        raise RuntimeError("Multipart import plan contains no PLY files")
    skin_names_by_index = [_ply_skin_names(path) for path in paths]
    is_human = bool(human_skin and any(skin_names_by_index)) or _plan_is_human(
        plan, has_skin=any(skin_names_by_index))
    normalize_human = bool(normalize_human_display and is_human)
    mergeable = bool(is_human)

    before = _snapshot_datablocks()
    original_selected = list(bpy.context.selected_objects)
    original_active = bpy.context.view_layer.objects.active
    original_mode = original_active.mode if original_active else "OBJECT"
    # A multipart plan may start with a rigid PLY and put its first SKIN
    # chunk in a later part.  Import that skinned part first so it creates the
    # shared armature; restore source order for the returned objects/metadata.
    anchor_index = next((index for index, names in enumerate(
        skin_names_by_index) if names), 0)
    imported_by_index = {}
    try:
        primary, armature, group = import_ply(
            paths[anchor_index], mdl_path_override=plan.get("mdl_path"),
            mesh_parent_override=plan.get("attachment_bone"),
            auto_find_mdl=False,
            normalize_human_display=False,
            target_collection=target_collection)
        imported_by_index[anchor_index] = primary
        if plan.get('def_path'):
            group['gem2_entity_def_path'] = plan['def_path']
            if armature is not None:
                armature['gem2_entity_def_path'] = plan['def_path']

        # The anchor carries SKIN whenever the plan has it. Normalize the
        # shared MDL rig once before importing the remaining parts.
        normalization_report = None
        if normalize_human:
            raw_metadata = bool(
                armature and armature.get("gem2_world_mats")
                and armature.get("gem2_parents"))
            human_bones = bool(
                armature and ((_NATIVE_HUMAN_DISPLAY_BONES - {'skin'})
                             | {str(plan.get('attachment_bone') or armature.get('gem2_mesh_parent'))}).issubset(
                    {bone.name for bone in armature.data.bones}))
            normalization_report = _normalize_native_human_display(
                armature,
                plan.get("attachment_bone")
                or (armature.get("gem2_mesh_parent") if armature else ""),
                True,
                False,
                strict=raw_metadata and human_bones)
            if (normalization_report is None and raw_metadata
                    and human_bones):
                raise RuntimeError(
                    "Human display-rest normalization did not produce a "
                    "poseable armature: " + str(armature.name))
            if (normalization_report is None and raw_metadata
                    and not human_bones):
                print('[human] candidate plan has no complete human bone set; '
                      'keeping raw display:', armature.name)
        for index, path in enumerate(paths):
            if index == anchor_index:
                continue
            _extend_synthetic_skin_armature(
                armature, skin_names_by_index[index])
            obj, _armature, _group = import_ply(
                path,
                skip_armature=armature is None,
                create_helpers=False,
                existing_armature=armature,
                existing_group=group,
                reference_object=primary,
                mdl_path_override=plan.get("mdl_path"),
                mesh_parent_override=plan.get("attachment_bone"),
                auto_find_mdl=False,
                normalize_human_display=False,
                target_collection=target_collection,
            )
            imported_by_index[index] = obj

        imported = [imported_by_index[index] for index in range(len(paths))]
        if len(imported) > 1:
            from .native_human_weights import configure_imported_deform
            configure_imported_deform(armature, imported)
        attachment_bone = plan.get("attachment_bone")
        if (not attachment_bone and not plan.get("mdl_path")
                and armature is not None and "skin" in armature.data.bones
                and is_human):
            # With no MDL, a conventional skin/split PLY set and a real skin
            # bone provide enough evidence to bind rigid pieces on merge.
            attachment_bone = "skin"
        part_names = [os.path.basename(path) for path in paths]
        group["gem2_multipart_model"] = len(paths) > 1
        group["gem2_multipart_parts"] = json.dumps(part_names)
        group["gem2_multipart_mdl"] = str(plan.get("mdl_path") or "")
        group["gem2_multipart_attachment_bone"] = str(attachment_bone or "")
        for index, obj in enumerate(imported):
            obj["gem2_multipart_index"] = index
            obj["gem2_multipart_count"] = len(imported)
            obj["gem2_multipart_group"] = group.name
        _select_imported(imported, armature)
        return {
            **plan,
            "attachment_bone": attachment_bone,
            "objects": imported,
            "armature": armature,
            "group": group,
            "part_count": len(imported),
            "mergeable": mergeable,
            "human_display_normalized": normalization_report is not None,
            "human_display_normalization_report": normalization_report,
        }
    except Exception:
        try:
            current = bpy.context.view_layer.objects.active
            if (current is not None and current.mode != "OBJECT"
                    and not (current is original_active
                             and current.mode == original_mode)):
                bpy.ops.object.mode_set(mode="OBJECT")
        except (AttributeError, RuntimeError):
            pass
        _remove_new_datablocks(before)
        _restore_selection(original_selected, original_active, original_mode)
        raise


def _import_assembly(plan, normalize_human_display=True, target_collection=None):
    target_collection = resolve_link_collection(target_collection)
    if target_collection is None:
        raise RuntimeError("No scene collection is available for assembly import")
    snapshot = _snapshot_datablocks()
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    original_mode = active.mode if active else "OBJECT"
    try:
        return _import_assembly_parts(
            plan, normalize_human_display, target_collection=target_collection)
    except Exception:
        _remove_new_datablocks(snapshot)
        _restore_selection(selected, active, original_mode)
        raise


def _import_assembly_parts(plan, normalize_human_display=True,
                           target_collection=None):
    target_collection = resolve_link_collection(target_collection)
    if target_collection is None:
        raise RuntimeError("No scene collection is available for assembly import")
    directory = plan["directory"]
    parent_plan = plan.get("parent_plan")
    imported = []
    armatures = []
    ply_paths = []
    part_count = 0
    if parent_plan:
        if parent_plan.get("mdl_path"):
            parent_result = _import_vehicle(
                parent_plan, target_collection=target_collection)
        else:
            parent_result = _import_ply_batch(
                parent_plan, normalize_human_display=normalize_human_display,
                target_collection=target_collection)
        root = parent_result.get("group")
        imported.extend(parent_result.get("objects") or [])
        if parent_result.get("armature") is not None:
            armatures.append(parent_result["armature"])
        part_count += int(parent_result.get("part_count") or 0)
        ply_paths.extend(parent_result.get("ply_paths") or [])
        if root is None:
            root = bpy.data.objects.new(
                os.path.basename(directory) or "construction", None)
            target_collection.objects.link(root)
            imported.insert(0, root)
    else:
        root = bpy.data.objects.new(
            os.path.basename(directory) or "construction", None)
        target_collection.objects.link(root)
        imported.append(root)
        from .vehicle_io import _apply_vehicle_display_basis
        _apply_vehicle_display_basis(root, _bone_world_matrices(plan.get("mdl_path")))
    locators = _bone_world_matrices(plan.get("mdl_path"))
    placements = _structure_placements(directory, plan.get('mdl_path'), def_path=plan.get('def_path'))
    child_jobs = []
    if placements:
        # Keep the DEF's command order, including repeated source entities.
        # Each scene instance retains the exact live place it represents.
        for index, (bone, reference) in enumerate(placements):
            child_dir = _local_structure_directory(directory, reference)
            if child_dir:
                child_jobs.append((child_dir, bone, {
                    'place_index': index, 'bone': bone, 'reference': reference}))
    else:
        child_jobs = [(path, os.path.basename(path), {})
                      for path in plan.get('child_directories') or []]
    owned_children = []
    for child_dir, bone, placement in child_jobs:
        result = import_model_folder(child_dir, normalize_human_display=normalize_human_display,
                                     target_collection=target_collection, native_root=True)
        child_root = result.get("group")
        if child_root is not None:
            from .vehicle_io import (
                ancestor_has_display_unmirror,
                has_display_unmirror,
                strip_display_unmirror_to_native,
            )
            # Parent already presents GEM basis Y-mirror. A nested vehicle
            # root would apply the same display unmirror again and flip the
            # building piece on Y in Blender (game files stay correct).
            if (has_display_unmirror(child_root)
                    and ancestor_has_display_unmirror(root)):
                strip_display_unmirror_to_native(child_root)
                bpy.context.view_layer.update()
            child_root.parent = root
            extra = locators.get(str(bone).casefold())
            if extra is not None:
                child_root.matrix_local = extra @ child_root.matrix_local
            owned_children.append((child_root, child_dir, placement))
        imported.extend(result.get("objects") or [])
        if result.get("armature") is not None:
            armatures.append(result["armature"])
        part_count += int(result.get("part_count") or 0)
        ply_paths.extend(result.get("ply_paths") or [])
    bpy.context.view_layer.update()
    from .native_assembly import mark_assembly
    mark_assembly(root, plan, owned_children)
    return {
        **plan,
        "objects": imported,
        "armature": armatures[0] if len(armatures) == 1 else None,
        "group": root,
        "part_count": part_count,
        "ply_paths": ply_paths,
        "owned_volume_paths": _imported_volume_sources(root),
    }


def _import_vehicle(plan, target_collection=None):
    from .vehicle_io import import_vehicle_folder
    root = import_vehicle_folder(
        plan["directory"], mdl_path=plan["mdl_path"],
        target_collection=target_collection, def_path=plan.get('def_path'))
    return {
        **plan,
        "objects": [root],
        "armature": bpy.data.objects.get(
            str(root.get("gem2_vehicle_armature") or "")),
        "group": root,
        "part_count": int(root.get("gem2_vehicle_part_count", 0)),
        "owned_volume_paths": _imported_volume_sources(root),
    }


def import_model_from_ply(filepath, auto_multipart=True,
                           normalize_human_display=True, target_collection=None):
    """Import one PLY or its complete MDL/split sibling model.

    Complete human models are normalized by default; pass ``False`` only for
    low-level raw-space inspection.
    """
    if auto_multipart:
        from .import_recovery import import_with_recovery
        return import_with_recovery(
            lambda excluded, warnings: discover_ply_model(filepath, _excluded=excluded, _warnings=warnings),
            lambda plan: _import_model_plan(plan, normalize_human_display, target_collection))
    else:
        absolute = os.path.abspath(filepath)
        warnings = []
        mdl_path, attachment_bone = _single_ply_mdl_owner(absolute, warnings=warnings)
        plan = {
            "mode": "single",
            "source": "single",
            "directory": os.path.dirname(absolute),
            "mdl_path": mdl_path,
            "attachment_bone": attachment_bone,
            "ply_paths": [absolute],
            "import_warnings": warnings,
        }
        # A user may intentionally disable sibling/multipart discovery while
        # importing a conventional human ``skin.ply``.  Preserve the same
        # display-rest repair when the file itself proves it is skinned; the
        # low-level importer still remains raw unless this high-level option is
        # enabled.
        if (not plan["attachment_bone"]
                and _split_identity(absolute)[0].casefold() == "skin"
                and _ply_has_skin(absolute)):
            plan["attachment_bone"] = "skin"
    from .import_recovery import record
    return record(_import_model_plan(plan, normalize_human_display, target_collection))


def _import_model_plan(plan, normalize_human_display, target_collection, native_root=False):
    if plan['mode'] == 'assembly':
        return _import_assembly(plan, normalize_human_display=normalize_human_display,
                                target_collection=target_collection)
    if plan['mode'] == 'vehicle' or (native_root and plan.get('mdl_path')):
        return _import_vehicle(plan, target_collection=target_collection)
    if native_root:
        raise RuntimeError('Native complete-folder import needs an MDL')
    return _import_ply_batch(plan, normalize_human_display=normalize_human_display,
                             target_collection=target_collection)


def import_model_folder(directory, normalize_human_display=True,
                        target_collection=None, mdl_path=None, def_path=None, native_root=False):
    """Import a complete GEM2 model folder using MDL ownership when available.

    Complete human models are normalized by default; vehicle, rigid, and
    construction-assembly plans never enter the human display-rest path.
    """
    from .import_recovery import import_with_recovery
    return import_with_recovery(
        lambda excluded, warnings: discover_ply_folder(directory, mdl_path=mdl_path, def_path=def_path,
                                                       _excluded=excluded, _warnings=warnings),
        lambda plan: _import_model_plan(plan, normalize_human_display, target_collection, native_root),
        automatic=mdl_path is None)


def import_model_resource(filepath, auto_multipart=True,
                          normalize_human_display=True, target_collection=None):
    """Import one supported GEM2 resource by its extension or directory.

    MDL files identify a model folder rather than a standalone mesh; the
    explicit path is passed through discovery so a sibling MDL cannot be
    selected accidentally.  VOL files stay independent collision meshes.
    """
    absolute = os.path.abspath(filepath)
    if os.path.isdir(filesystem_path(absolute)):
        return import_model_folder(
            absolute, normalize_human_display=normalize_human_display,
            target_collection=target_collection)
    if not os.path.isfile(filesystem_path(absolute)):
        raise FileNotFoundError("GEM2 resource does not exist: " + absolute)
    extension = os.path.splitext(absolute)[1].casefold()
    if extension == ".ply":
        return import_model_from_ply(
            absolute, auto_multipart=auto_multipart,
            normalize_human_display=normalize_human_display,
            target_collection=target_collection)
    if extension == ".mdl":
        return import_model_folder(
            os.path.dirname(absolute),
            normalize_human_display=normalize_human_display,
            target_collection=target_collection, mdl_path=absolute)
    if extension == ".def":
        from .entity_resources import resolve_entity_model
        from .import_recovery import record
        warnings = []
        model = resolve_entity_model(absolute, warnings=warnings)
        result = import_model_folder(
            os.path.dirname(model), normalize_human_display=normalize_human_display,
            target_collection=target_collection, mdl_path=model, def_path=absolute)
        result['import_warnings'] = result.get('import_warnings', []) + warnings
        return record(result)
    if extension == ".vol":
        from .ply_io import import_vol
        obj = import_vol(absolute, target_collection=target_collection)
        return {
            "mode": "volume",
            "source": "vol",
            "directory": os.path.dirname(absolute),
            "mdl_path": None,
            "attachment_bone": None,
            "ply_paths": [],
            "objects": [obj],
            "armature": None,
            "group": None,
            "part_count": 1,
        }
    raise ValueError(
        "Unsupported GEM2 resource extension (expected .ply, .mdl, .def, or .vol): "
        + absolute)
