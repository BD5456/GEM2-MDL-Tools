"""Guarded KKPMX Workbench primary-normal import, not a KKS shader emulator.

PMX has no normal texture slot. Workbench 1.3.5 already records the finalized
PMX hash in report.json and the exact targets in its normal manifest. Only a
matching pair is trusted. Source files, mesh UVs, colour/alpha wiring and shared
MMD groups are never edited. Images are packed so .blend retains the binding.
"""

import hashlib
import functools
import json
import math
import ntpath
import os
from pathlib import Path
import re


MANIFEST_RELATIVE = "extra/kkwb_normals/manifest.json"
REPORT_KEY = "gem2_kkwb_normals_report"
BINDING_KEY = "gem2_kkwb_normal_binding"
_HASH = re.compile(r"^[0-9a-fA-F]{64}$")
_SHADERS = frozenset({
    "Shader Forge/main_item", "Shader Forge/main_opaque",
    "Shader Forge/main_clothes", "Shader Forge/main_clothes_opaque",
    "Koikano/main_clothes_item", "Koikano/main_clothes_opaque",
})
_PROTECTED = re.compile(
    r"stocking|panst|pantyhose|stoking|socks?|bodytights?|thighhigh|hosiery|"
    r"legging|legwear|nylon|丝袜|連褲襪|连裤袜|"
    r"(?:^|[_\s])(?:tang|tongue|tooth|teeth|fang|kuchi)(?:$|[_\s])", re.I)
_SEEN = set()
_PENDING = {}
_ACTIVE_TIMER = globals().get("_ACTIVE_TIMER")
_INITIALIZE_TIMER = globals().get("_INITIALIZE_TIMER")
_NEEDS_SCENE_SEED = False
_IMPORT_SEED_HOOKS = globals().get("_IMPORT_SEED_HOOKS", [])
_BINDING = False


class NormalPackageError(ValueError):
    pass


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    if os.path.getsize(path) > 16 * 1024 * 1024:
        raise NormalPackageError("normal-metadata-too-large")
    def reject_constant(value):
        raise NormalPackageError("non-finite-normal-metadata: " + value)
    with open(path, encoding="utf-8-sig") as handle:
        value = json.load(handle, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise NormalPackageError("normal-metadata-not-object")
    return value


def _contained_file(root, relative):
    if not isinstance(relative, str) or not relative or "\0" in relative:
        raise NormalPackageError("invalid-normal-path")
    relative = relative.replace("\\", "/")
    if (ntpath.splitdrive(relative)[0] or relative.startswith("/")
            or ".." in relative.split("/")):
        raise NormalPackageError("normal-path-outside-package")
    lexical = os.path.abspath(os.path.join(root, relative))
    actual = os.path.realpath(lexical)
    root = os.path.realpath(root)
    try:
        if os.path.commonpath((root, actual)) != root or actual == root:
            raise NormalPackageError("normal-path-outside-package")
    except ValueError as error:
        raise NormalPackageError("normal-path-outside-package") from error
    return actual


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _vector2(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(not _finite_number(item) for item in value)):
        raise NormalPackageError("invalid-normal-ST")
    return value


def _normal_row(row, root):
    if not isinstance(row, dict):
        raise NormalPackageError("invalid-normal-row")
    if row.get("shader") not in _SHADERS:
        raise NormalPackageError("protected-or-unverified-shader")
    if (row.get("input_profile") != "kkcf-linear-rendertexture"
            or row.get("primary_texture_only") is not True
            or row.get("blender_colorspace") != "Non-Color"
            or row.get("blender_alpha") != "opaque"):
        raise NormalPackageError("unverified-normal-encoding")
    scale, offset = _vector2(row.get("source_scale")), _vector2(row.get("source_offset"))
    if (any(abs(a - b) > 1e-6 for a, b in zip(scale, (1, 1)))
            or any(abs(value) > 1e-6 for value in offset)
            or row.get("mapping_state") != "source_uv0_ST_recorded_not_applied"):
        # A Mapping node would look right in Blender but is not serialized to
        # the game's UV0 sampler. Never pretend such a binding is portable.
        raise NormalPackageError("nonidentity-normal-ST-needs-texture-bake")
    parameters = row.get("source_parameters")
    if not isinstance(parameters, dict):
        raise NormalPackageError("invalid-normal-strength")
    suppression = parameters.get("_FaceNormalG1", 0)
    if not _finite_number(suppression) or not 0 <= suppression <= 1:
        raise NormalPackageError("invalid-normal-strength")
    strength = 1.0 - suppression
    if strength == 0:
        raise NormalPackageError("source-primary-normal-disabled")
    size = row.get("size")
    if (not isinstance(size, list) or len(size) != 2
            or any(type(item) is not int or not 0 < item <= 8192 for item in size)):
        raise NormalPackageError("invalid-normal-size")
    expected = row.get("rgb_sha256")
    if not isinstance(expected, str) or not _HASH.fullmatch(expected):
        raise NormalPackageError("missing-normal-image-hash")
    relative = row.get("rgb_opengl")
    if (not isinstance(relative, str)
            or not relative.replace("\\", "/").startswith("extra/kkwb_normals/")
            or not relative.lower().endswith(".png")):
        raise NormalPackageError("invalid-RGB-normal-path")
    path = _contained_file(root, relative)
    if not os.path.isfile(path) or _sha256(path) != expected.lower():
        raise NormalPackageError("normal-image-missing-or-hash-mismatch")
    return {"path": path, "sha256": expected.lower(), "strength": strength,
            "size": size, "shader": row["shader"], "source": row}


def load_normal_package(pmx_path, snapshot=None):
    """Validate report/manifest/PMX identity before planning any Blender edits."""
    from .source_materials import read_pmx_materials
    pmx_path = os.path.abspath(os.fspath(pmx_path))
    root = os.path.dirname(pmx_path)
    manifest_path = _contained_file(root, MANIFEST_RELATIVE)
    if not os.path.isfile(manifest_path):
        return None
    report_path = _contained_file(root, "report.json")
    if not os.path.isfile(report_path):
        raise NormalPackageError("missing-finalized-workbench-report")
    manifest, report = _read_json(manifest_path), _read_json(report_path)
    if (manifest.get("schema") != "kkwb-source-normals"
            or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1 or manifest.get("status") != "converted"):
        raise NormalPackageError("unsupported-normal-manifest")
    finalized = report.get("pmx_sha256")
    declared = report.get("pmx")
    if (report.get("status") not in ("completed", "completed_with_notes")
            or report.get("source_files_unchanged") is not True
            or not isinstance(finalized, str) or not _HASH.fullmatch(finalized)
            or not isinstance(declared, str)
            or ntpath.basename(declared).casefold() != os.path.basename(pmx_path).casefold()
            or _sha256(pmx_path) != finalized.lower()):
        raise NormalPackageError("finalized-PMX-hash-mismatch")
    recorded = report.get("source_normals")
    converted = manifest.get("converted")
    if (not isinstance(recorded, dict) or not isinstance(converted, list)
            or len(converted) > 4096 or recorded.get("schema") != manifest["schema"]
            or type(recorded.get("schema_version")) is not int
            or recorded.get("schema_version") != manifest["schema_version"]
            or recorded.get("status") != "converted"
            or recorded.get("converted") != converted
            or recorded.get("manifest") != MANIFEST_RELATIVE):
        raise NormalPackageError("manifest-does-not-match-finalized-report")
    snapshot = snapshot or read_pmx_materials(pmx_path)
    if (snapshot["source"].get("sha256") != finalized.lower()
            or snapshot["source"].get("kind") != "kk"):
        raise NormalPackageError("normal-PMX-provenance-mismatch")
    from .material_semantic import classify_material
    plans, skipped, conflicts = {}, [], set()
    for row in converted:
        label = row.get("material", "unknown") if isinstance(row, dict) else "unknown"
        try:
            entry = _normal_row(row, root)
            targets = row.get("targets")
            if not isinstance(targets, list) or not targets:
                raise NormalPackageError("missing-normal-material-target")
            row_plans, row_skips = [], []
            for target in targets:
                if (not isinstance(target, dict) or type(target.get("index")) is not int
                        or not 0 <= target["index"] < len(snapshot["materials"])):
                    raise NormalPackageError("invalid-normal-material-index")
                source = snapshot["materials"][target["index"]]
                if target.get("name") != source["name"]:
                    raise NormalPackageError("normal-material-name-mismatch")
                semantic = " ".join((source["name"], source.get("name_en") or "",
                                     ntpath.basename(source.get("diffuse") or "")))
                if (classify_material(source["name"], semantic) in ("body", "face", "eye_skip")
                        or _PROTECTED.search(semantic)):
                    row_skips.append({"material": source["name"], "index": target["index"],
                                      "reason": "protected-material"})
                    continue
                index = target["index"]
                plan = dict(entry, index=index, name=source["name"], source_id=source["source_id"])
                row_plans.append(plan)
            skipped.extend(row_skips)
            for plan in row_plans:
                index = plan["index"]
                previous = plans.get(index)
                if previous and (previous["sha256"], previous["strength"]) != (plan["sha256"], plan["strength"]):
                    conflicts.add(index)
                plans[index] = plan
        except (NormalPackageError, OSError, TypeError, KeyError, ValueError) as error:
            skipped.append({"material": label, "reason": str(error)})
    for index in conflicts:
        skipped.append({"material": plans[index]["name"], "index": index,
                        "reason": "ambiguous-normal-material-target"})
        del plans[index]
    return {"pmx": pmx_path, "pmx_sha256": finalized.lower(), "snapshot": snapshot,
            "manifest": manifest_path, "manifest_sha256": _sha256(manifest_path),
            "plans": list(plans.values()), "skipped": skipped}


def _enabled(scene):
    # No new persistent preference or user-preset mutation is required.
    return bool(scene.get("gem2_kkwb_auto_normals", True)) if scene else True


def _surface_nodes(tree):
    """Top-level shader nodes that actually reach an active Surface output."""
    seen, pending = set(), []
    for node in tree.nodes:
        if node.type == "OUTPUT_MATERIAL" and node.is_active_output:
            pending.extend(link.from_node for link in node.inputs["Surface"].links)
    while pending:
        node = pending.pop()
        if node.as_pointer() in seen:
            continue
        seen.add(node.as_pointer())
        yield node
        if node.type in ("MIX_SHADER", "ADD_SHADER", "REROUTE"):
            for socket in node.inputs:
                if socket.type == "SHADER" or node.type == "REROUTE":
                    pending.extend(link.from_node for link in socket.links)


def _normal_input_used(socket):
    return socket.is_linked or any(not math.isfinite(value) or abs(value) > 1e-8
                                   for value in socket.default_value)


def _shader_destinations(material):
    from .source_materials import _iter_node_trees
    from .texture_export import resolve_material_image
    if not material.use_nodes or material.node_tree is None:
        raise NormalPackageError("material-has-no-preservable-node-graph")
    if material.library is not None:
        raise NormalPackageError("linked-material-is-read-only")
    if resolve_material_image(material, "bump") is not None:
        raise NormalPackageError("existing-normal-preserved")
    if any(node.type in ("NORMAL_MAP", "BUMP")
           for tree in _iter_node_trees(material.node_tree) for node in tree.nodes):
        raise NormalPackageError("existing-normal-graph-preserved")
    surface_nodes = list(_surface_nodes(material.node_tree))
    mmd = material.node_tree.nodes.get("mmd_shader")
    if mmd and mmd.type == "GROUP" and mmd.node_tree:
        group = mmd.node_tree
        if mmd not in surface_nodes or not group.name.startswith("MMDShaderDev"):
            raise NormalPackageError("unverified-MMD-shader-group")
        targets = [node for node in group.nodes if node.type in (
            "BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_ANISOTROPIC") and node.inputs.get("Normal")]
        if (not targets or mmd.inputs.get("Normal") is not None
                or any(_normal_input_used(node.inputs["Normal"]) for node in targets)):
            raise NormalPackageError("MMD-existing-normal-input-preserved")
        return [], mmd, targets
    direct = [node.inputs["Normal"] for node in surface_nodes
              if node.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_ANISOTROPIC")
              and node.inputs.get("Normal")]
    if not direct or any(_normal_input_used(socket) for socket in direct):
        raise NormalPackageError("unverified-or-linked-normal-destination")
    return direct, None, []


def _require_opaque_material(material, mesh, plan, group_node, diffuse):
    from .texture_export import image_alpha_profile, material_uv_triangles
    if str(material.get("gem2_blend_mode", "")).casefold() == "blend":
        raise NormalPackageError("transparent-material-preserved")
    if group_node:
        for name in ("Alpha", "Base Alpha", "Toon Alpha", "Sphere Alpha"):
            socket = group_node.inputs.get(name)
            if socket is None:
                raise NormalPackageError("unverified-MMD-opacity-preserved")
            if not socket.is_linked:
                if socket.default_value < .999:
                    raise NormalPackageError("transparent-material-preserved")
            elif (name != "Base Alpha" or len(socket.links) != 1
                  or socket.links[0].from_node.type != "TEX_IMAGE"
                  or socket.links[0].from_node.image != diffuse
                  or socket.links[0].from_socket.name != "Alpha"):
                raise NormalPackageError("custom-alpha-graph-preserved")
    else:
        for node in _surface_nodes(material.node_tree):
            if node.type in ("BSDF_TRANSPARENT", "HOLDOUT"):
                raise NormalPackageError("transparent-graph-preserved")
            alpha = node.inputs.get("Alpha") if node.type == "BSDF_PRINCIPLED" else None
            if alpha and (alpha.is_linked or alpha.default_value < .999):
                raise NormalPackageError("transparent-or-custom-alpha-graph-preserved")
    if diffuse is not None:
        profile = image_alpha_profile(diffuse)
        if profile is None:
            raise NormalPackageError("unknown-diffuse-opacity-preserved")
        if profile["has_alpha"]:
            # Atlas padding can be transparent without the actual garment being
            # transparent. Inspect only the source slot's UV0-covered texels.
            slot = mesh.data.materials[plan["index"]]
            triangles = material_uv_triangles(mesh.data).get(slot.as_pointer())
            profile = image_alpha_profile(diffuse, uv_triangles=triangles)
            if profile is None or profile["has_alpha"]:
                raise NormalPackageError("transparent-diffuse-material-preserved")


def _packed_normal(plan, package, uid):
    import bpy
    import numpy as np
    for image in bpy.data.images:
        if (image.get("gem2_kkwb_normal_uid") == uid
                and image.colorspace_settings.name == "Non-Color" and image.packed_file
                and list(image.size) == plan["size"]):
            return image, False
    image = bpy.data.images.load(plan["path"], check_existing=False)
    derived = None
    try:
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "CHANNEL_PACKED"
        if list(image.size) != plan["size"] or image.channels != 4:
            raise NormalPackageError("loaded-normal-size-or-channel-mismatch")
        values = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(values)
        values = values.reshape(-1, 4)
        if not np.isfinite(values).all() or np.min(values[:, 3]) < 0.999:
            raise NormalPackageError("RGB-normal-alpha-is-not-opaque")
        strength = plan["strength"]
        if strength != 1:
            xy = (values[:, :2] * 2 - 1) * strength
            values[:, :2] = xy * .5 + .5
            values[:, 2] = np.sqrt(np.maximum(0, 1 - np.minimum(1, (xy * xy).sum(axis=1)))) * .5 + .5
            derived = bpy.data.images.new("kkwb_normal_" + uid[:20] + "_rgb.png", *plan["size"], alpha=True)
            derived.colorspace_settings.name = "Non-Color"
            derived.alpha_mode = "CHANNEL_PACKED"
            derived.pixels.foreach_set(values.ravel())
            bpy.data.images.remove(image)
            image = derived
        image["gem2_kkwb_normal_uid"] = uid
        image["gem2_recovered_normal_encoding"] = "rgb-opengl"
        image["gem2_recovered_normal_source"] = json.dumps({
            "path": plan["path"] if strength == 1 else None,
            "encoding": "rgb-opengl", "confidence": "explicit-gem2-metadata",
            "evidence": "kkwb-finalized-PMX-and-image-hashes",
            "primary_texture_only": True, "source_path": plan["path"],
            "source_sha256": plan["sha256"], "source_pmx_sha256": package["pmx_sha256"],
            "source_strength": strength, "strength_baked": True,
            "mapping": "source_uv0_identity", "manifest_sha256": package["manifest_sha256"],
            "packed_image": image.name,
        })
        image.pack()
        return image, True
    except Exception:
        for orphan in (image, derived):
            try:
                if orphan is not None and orphan.users == 0:
                    bpy.data.images.remove(orphan)
            except ReferenceError:
                pass  # The source or derived image was already removed.
        raise


def _bind_material(material, mesh, plan, package):
    import bpy
    from .texture_export import resolve_material_image
    from .mtl_io import material_wants_bump
    uv = mesh.data.uv_layers
    if not uv or uv.active != uv[0]:
        raise NormalPackageError("normal-UV0-missing-or-not-active")
    if material.get("gem2_alpha_ref", material.get("gem2_alpharef", 0)) not in (0, 127, 255):
        raise NormalPackageError("special-FlatFace-material-preserved")
    mmd = getattr(material, "mmd_material", None)
    if mmd and mmd.alpha < .999:
        raise NormalPackageError("transparent-material-preserved")
    direct, group_node, internal = _shader_destinations(material)
    diffuse = resolve_material_image(material, "diffuse")
    _require_opaque_material(material, mesh, plan, group_node, diffuse)
    uid = hashlib.sha256((package["pmx_sha256"] + ":" + plan["sha256"] + ":" +
                          repr(plan["strength"])).encode("ascii")).hexdigest()
    image, created_image = _packed_normal(plan, package, uid)
    tree, created_nodes, copied_group, original_group = material.node_tree, [], None, None
    try:
        if group_node:
            original_group = group_node.node_tree
            copied_group = original_group.copy()
            copied_group.name = "KKWB_PrimaryNormal_" + material.name
            copied_group["gem2_kkwb_normal_uid"] = uid
            copied_group.interface.new_socket(name="Normal", in_out="INPUT", socket_type="NodeSocketVector")
            input_node = next(node for node in copied_group.nodes if node.type == "GROUP_INPUT")
            for old in internal:
                copied_group.links.new(input_node.outputs["Normal"], copied_group.nodes[old.name].inputs["Normal"])
            group_node.node_tree = copied_group
            direct = [group_node.inputs["Normal"]]
        texture = tree.nodes.new("ShaderNodeTexImage")
        created_nodes.append(texture)
        texture.name = "gem2_kkwb_primary_normal"
        texture.label = "KKWB 主法线 / Primary Normal"
        texture.image = image
        texture.location = (-600, -450)
        normal = tree.nodes.new("ShaderNodeNormalMap")
        created_nodes.append(normal)
        normal.name = "gem2_kkwb_normal_map"
        normal.space = "TANGENT"
        normal.uv_map = uv[0].name
        normal.inputs["Strength"].default_value = 1
        normal.location = (-280, -450)
        coords = tree.nodes.new("ShaderNodeUVMap")
        created_nodes.append(coords)
        coords.name = "gem2_kkwb_normal_uv0"
        coords.uv_map = uv[0].name
        coords.location = (-850, -450)
        tree.links.new(coords.outputs["UV"], texture.inputs["Vector"])
        tree.links.new(texture.outputs["Color"], normal.inputs["Color"])
        for socket in direct:
            tree.links.new(normal.outputs["Normal"], socket)
        if resolve_material_image(material, "diffuse") != diffuse or not material_wants_bump(material):
            raise NormalPackageError("normal-binding-role-contract-failed")
        record = {"source_id": plan["source_id"], "pmx_sha256": package["pmx_sha256"],
                  "rgb_sha256": plan["sha256"], "image_uid": uid, "image": image.name,
                  "source_strength": plan["strength"], "strength_baked": True,
                  "uv_layer": uv[0].name, "encoding": "rgb-opengl", "primary_texture_only": True}
        material[BINDING_KEY] = json.dumps(record, ensure_ascii=True)
        return record
    except Exception:
        for node in created_nodes:
            tree.nodes.remove(node)
        if original_group:
            group_node.node_tree = original_group
        if copied_group and copied_group.users == 0:
            bpy.data.node_groups.remove(copied_group)
        if created_image and image.users == 0:
            bpy.data.images.remove(image)
        raise


def bind_workbench_normals(mesh, armature=None, pmx_path=None, scene=None):
    """Add verified normal graphs, preserving all pre-existing material work."""
    import bpy
    from .source_materials import capture_blender_provenance
    from .texture_export import resolve_material_image
    scene = scene or bpy.context.scene
    key = _object_key(mesh)
    _SEEN.add(key)
    _PENDING.pop(key, None)
    if not _enabled(scene):
        return {"status": "disabled", "bound": [], "preserved": [], "skipped": []}
    result = {"status": "no_normal_package", "bound": [], "preserved": [], "skipped": []}
    pmx_path = pmx_path or mesh.get("gem2_pmx_path") or _discover_pmx(mesh)
    if not pmx_path:
        return result
    try:
        package = load_normal_package(pmx_path)
        if package is None:
            return result
        result.update(status="checked", pmx=package["pmx"], pmx_sha256=package["pmx_sha256"],
                      manifest=package["manifest"], skipped=list(package["skipped"]))
        provenance = capture_blender_provenance(mesh, armature, pmx_path)
        if not provenance.get("captured"):
            raise NormalPackageError("imported-material-provenance-mismatch")
        mesh["gem2_pmx_path"] = package["pmx"]
        if armature:
            armature["gem2_pmx_path"] = package["pmx"]
        for plan in package["plans"]:
            material = mesh.data.materials[plan["index"]]
            if material.get("gem2_source_material_id") != plan["source_id"]:
                result["skipped"].append({"material": material.name, "reason": "material-source-id-mismatch"})
                continue
            if material.get(BINDING_KEY) and resolve_material_image(material, "bump") is not None:
                result["preserved"].append({"material": material.name, "reason": "existing-normal-preserved"})
                continue
            try:
                record = _bind_material(material, mesh, plan, package)
                result["bound"].append(dict(record, material=material.name, index=plan["index"]))
            except (ValueError, RuntimeError, KeyError, TypeError) as error:
                result["skipped"].append({"material": material.name, "index": plan["index"], "reason": str(error)})
        result["status"] = "bound" if result["bound"] else "checked_no_new_bindings"
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.update(status="rejected", reason=str(error))
    mesh[REPORT_KEY] = json.dumps(result, ensure_ascii=True)
    print("[kkwb-normal]", json.dumps({"status": result["status"], "bound": len(result["bound"]),
                                     "preserved": len(result["preserved"]), "skipped": result["skipped"],
                                     "reason": result.get("reason")}, ensure_ascii=True))
    return result


def _discover_pmx(mesh):
    """Direct MMD import has no path property: use only local image directories.

    The imported material sequence establishes the association. Ordinary KK
    exports need no Workbench report to preserve their renderer metadata.
    """
    from .texture_export import resolve_material_image, resolved_image_path
    candidates = set()
    for material in mesh.data.materials:
        if not material:
            continue
        path = resolved_image_path(resolve_material_image(material, "diffuse"))
        if not path:
            continue
        folder = os.path.dirname(os.path.abspath(path))
        for _ in range(3):
            local = {str(item.resolve()) for item in Path(folder).glob('*.pmx')}
            report = os.path.join(folder, "report.json")
            manifest = os.path.join(folder, MANIFEST_RELATIVE)
            if os.path.isfile(report):
                try:
                    metadata = _read_json(report)
                    declared = metadata.get("pmx")
                    # Baked-colour preview is independent of normal capture.
                    # Discovery is only a candidate; each consumer checks the
                    # finalized PMX hash and exact imported material sequence.
                    opted_in = (os.path.isfile(manifest)
                                or isinstance(metadata.get("blender_appearance"), dict))
                    if opted_in and isinstance(declared, str):
                        candidate = _contained_file(folder, ntpath.basename(declared))
                        if os.path.isfile(candidate):
                            local = {candidate}
                except (OSError, ValueError):
                    pass
            if local:
                # Stop at the model's own directory. An unrelated PMX in a
                # parent directory must not disable its colour/normal import.
                # A finalized package identifies its output among backups;
                # each consumer still validates the exact import and hashes.
                candidates.update(local)
                break
            parent = os.path.dirname(folder)
            if parent == folder:
                break
            folder = parent
    return next(iter(candidates)) if len(candidates) == 1 else None


def process_workbench_materials(mesh, armature=None, pmx_path=None, scene=None):
    """Shared new-import entry for the independent normal and colour features."""
    from .kkwb_appearance import apply_workbench_appearance
    from .source_materials import capture_blender_provenance
    path = pmx_path or mesh.get("gem2_pmx_path") or _discover_pmx(mesh)
    # Source identity is independent of both optional preview features.
    if path and not mesh.get("gem2_source_materials_snapshot"):
        provenance = capture_blender_provenance(mesh, armature, path)
        if provenance.get('captured'):
            mesh['gem2_pmx_path'] = path
            if armature:
                armature['gem2_pmx_path'] = path
    result = bind_workbench_normals(mesh, armature, path, scene=scene)
    result["appearance"] = apply_workbench_appearance(mesh, armature, path, scene=scene)
    from .kkwb_source_textures import archive_source_textures
    try:
        result["source_textures"] = archive_source_textures(mesh, armature, path)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        result["source_textures"] = {"status": "rejected", "reason": str(error)}
        mesh["gem2_kkwb_source_textures"] = json.dumps(result["source_textures"])
    return result


def _mmd_root(mesh):
    parent, seen = mesh.parent, set()
    while parent and parent.as_pointer() not in seen:
        seen.add(parent.as_pointer())
        if getattr(parent, "mmd_type", None) == "ROOT":
            return parent
        parent = parent.parent
    return None


def _object_key(obj):
    # RNA pointers can be reused after a model is deleted. Blender's session
    # UID distinguishes fresh imports from an already-checked deleted object.
    return (obj.as_pointer(), getattr(obj, "session_uid", None))


def _import_seed_fence(original, token):
    @functools.wraps(original)
    def fenced(self, context, *args, **kwargs):
        if token["active"] and _NEEDS_SCENE_SEED:
            _ensure_scene_seeded()
        return original(self, context, *args, **kwargs)
    return fenced


def _install_import_seed_hooks():
    """Fence an already loaded MMD operator before it creates new scene IDs.

    A zero-delay timer cannot run during a synchronous scripted PMX import.
    Seeding at its first depsgraph update would incorrectly adopt that new
    mesh as pre-existing. Wrap only the public execute method, never import
    or enable another add-on, and leave its original arguments/result intact.
    """
    import sys
    for name, module in tuple(sys.modules.items()):
        if name != "mmd_tools.operators.fileio" and not name.endswith(".mmd_tools.operators.fileio"):
            continue
        operator = getattr(module, "ImportPmx", None)
        original = getattr(operator, "execute", None)
        if (operator is None or getattr(operator, "bl_idname", None) != "mmd_tools.import_model"
                or not callable(original)
                or any(row[0] is operator for row in _IMPORT_SEED_HOOKS)):
            continue
        token = {"active": True}
        fenced = _import_seed_fence(original, token)
        try:
            operator.execute = fenced
        except (AttributeError, TypeError):
            continue  # Unsupported third-party operator: retain handler fallback.
        _IMPORT_SEED_HOOKS.append((operator, original, fenced, token))


def _remove_import_seed_hooks():
    for operator, original, fenced, token in _IMPORT_SEED_HOOKS:
        token["active"] = False
        # Do not overwrite a wrapper installed subsequently by another add-on.
        # Our inner callback becomes inert if that wrapper must remain intact.
        if getattr(operator, "execute", None) is fenced:
            operator.execute = original
    _IMPORT_SEED_HOOKS.clear()


def _seed_existing_meshes():
    """Wait for a usable scene; addon_utils.register restricts bpy.data."""
    import bpy
    global _NEEDS_SCENE_SEED
    objects = getattr(bpy.data, "objects", None)
    if objects is None:
        return False
    _SEEN.update(_object_key(obj) for obj in objects if obj.type == "MESH")
    _NEEDS_SCENE_SEED = False
    return True


def _initialize_timer():
    global _INITIALIZE_TIMER
    _install_import_seed_hooks()
    if not _seed_existing_meshes():
        return .05
    _INITIALIZE_TIMER = None
    return None


def _ensure_scene_seeded():
    import bpy
    global _INITIALIZE_TIMER
    if not _NEEDS_SCENE_SEED:
        return True
    if not _seed_existing_meshes():
        return False
    if _INITIALIZE_TIMER is not None and bpy.app.timers.is_registered(_INITIALIZE_TIMER):
        bpy.app.timers.unregister(_INITIALIZE_TIMER)
    _INITIALIZE_TIMER = None
    return True


def process_pending(scene=None):
    """Flush new direct-MMD imports; also callable by background diagnostics."""
    import bpy
    global _BINDING
    if _BINDING:
        return []
    if not _ensure_scene_seeded():
        return []
    scene = scene or bpy.context.scene
    for obj in scene.objects:
        if obj.type == "MESH" and _object_key(obj) not in _SEEN and _mmd_root(obj):
            _PENDING[_object_key(obj)] = (obj, scene)
    results = []
    _BINDING = True
    try:
        for key, (mesh, owner_scene) in list(_PENDING.items()):
            _PENDING.pop(key, None)
            try:
                if _object_key(mesh) != key or not mesh.data.materials or not mesh.data.polygons:
                    continue
                _SEEN.add(key)
                armature = next((mod.object for mod in mesh.modifiers
                                 if mod.type == "ARMATURE" and mod.object), None)
                results.append(process_workbench_materials(mesh, armature, scene=owner_scene))
            except ReferenceError:
                pass  # An import was deleted before its deferred callback.
            except Exception as error:
                print("[kkwb-normal] deferred import skipped:", error)
    finally:
        _BINDING = False
    return results


def _timer_flush():
    global _ACTIVE_TIMER
    try:
        process_pending()
    finally:
        _ACTIVE_TIMER = None
    return None


def _on_depsgraph_update(scene, depsgraph):
    import bpy
    global _ACTIVE_TIMER
    if _BINDING:
        return
    if not _ensure_scene_seeded():
        return
    for update in depsgraph.updates:
        obj = getattr(update.id, "original", update.id)
        if (isinstance(obj, bpy.types.Object) and obj.type == "MESH"
                and _object_key(obj) not in _SEEN and _mmd_root(obj)):
            _PENDING[_object_key(obj)] = (obj, scene)
    if _PENDING and (_ACTIVE_TIMER is None or not bpy.app.timers.is_registered(_ACTIVE_TIMER)):
        _ACTIVE_TIMER = _timer_flush
        bpy.app.timers.register(_ACTIVE_TIMER, first_interval=.15)


def _on_load_post(_unused):
    import bpy
    _ensure_scene_seeded()
    _SEEN.clear()
    _SEEN.update(_object_key(obj) for obj in bpy.data.objects if obj.type == "MESH")
    _PENDING.clear()


def register():
    import bpy
    global _INITIALIZE_TIMER, _NEEDS_SCENE_SEED
    unregister()
    _NEEDS_SCENE_SEED = True
    if not _seed_existing_meshes():
        # Do not touch scene data under _RestrictData or treat existing PMX
        # meshes as new imports just because the user enabled the add-on.
        _INITIALIZE_TIMER = _initialize_timer
        bpy.app.timers.register(_INITIALIZE_TIMER, first_interval=0)
    _install_import_seed_hooks()
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)
    bpy.app.handlers.load_post.append(_on_load_post)


def unregister():
    import bpy
    global _ACTIVE_TIMER, _INITIALIZE_TIMER, _NEEDS_SCENE_SEED
    if _ACTIVE_TIMER is not None and bpy.app.timers.is_registered(_ACTIVE_TIMER):
        bpy.app.timers.unregister(_ACTIVE_TIMER)
    _ACTIVE_TIMER = None
    if _INITIALIZE_TIMER is not None and bpy.app.timers.is_registered(_INITIALIZE_TIMER):
        bpy.app.timers.unregister(_INITIALIZE_TIMER)
    _INITIALIZE_TIMER = None
    _NEEDS_SCENE_SEED = False
    _remove_import_seed_hooks()
    for handlers, name in ((bpy.app.handlers.depsgraph_update_post, "_on_depsgraph_update"),
                           (bpy.app.handlers.load_post, "_on_load_post")):
        for callback in list(handlers):
            if callback.__module__ == __name__ and callback.__name__ == name:
                handlers.remove(callback)
    _SEEN.clear()
    _PENDING.clear()


try:
    from bpy.app.handlers import persistent
except ImportError:
    pass
else:
    _on_depsgraph_update = persistent(_on_depsgraph_update)
    _on_load_post = persistent(_on_load_post)


unregister_runtime = unregister
