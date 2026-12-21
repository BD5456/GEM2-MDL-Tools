"""Keep captured KKS shader inputs in .blend without changing render graphs.

Source masks, ramps and packed normals are archival inputs. Connecting those
nodes would change both preview and GEM2's texture-role discovery. Only the
separately verified normal/appearance features may change those connections.
"""
import json
import os


REPORT_KEY = "gem2_kkwb_source_textures"
HASH_KEY = "gem2_kkcf_source_sha256"


def archive_source_textures(mesh, armature=None, pmx_path=None):
    import bpy
    from .kkwb_normals import _contained_file, _read_json, _sha256
    from .source_materials import _iter_node_trees, _snapshot_from_owner

    result = {"status": "no_source_maps", "maps": [], "issues": [],
              "packed_material_images": 0}
    snapshot = _snapshot_from_owner(mesh)
    if not snapshot or not pmx_path:
        return result
    source = snapshot["source"]
    path = os.path.abspath(pmx_path)
    if (os.path.normcase(path) != os.path.normcase(source["pmx"])
            or _sha256(path) != source["sha256"]):
        return dict(result, status="rejected", reason="source-PMX-mismatch")
    root = os.path.dirname(path)
    audit_path = os.path.join(root, "extra", "kkcf_material_audit.json")
    if not os.path.isfile(audit_path):
        return result
    audit = _read_json(audit_path)
    rows = audit.get("maps", [])
    if not isinstance(rows, list):
        return dict(result, status="rejected", reason="invalid-source-map-records")
    result.update(pmx_sha256=source["sha256"], audit_sha256=_sha256(audit_path))

    # Pack the actual imported main/Sphere/toon/verified normal images too.
    # pack() preserves dirty in-memory edits; never reload user image data.
    packed = set()
    associations = {}
    for material, record in zip(mesh.data.materials, snapshot["materials"]):
        if not material or material.get("gem2_source_material_id") != record["source_id"]:
            continue
        associations.setdefault(record.get("kkcf_material_id"), []).append(material)
        for tree in _iter_node_trees(material.node_tree):
            for node in tree.nodes:
                image = getattr(node, "image", None)
                if image is None or image.as_pointer() in packed:
                    continue
                packed.add(image.as_pointer())
                try:
                    if not image.packed_file:
                        image.pack()
                    result["packed_material_images"] += 1
                except (OSError, RuntimeError, ValueError) as error:
                    result["issues"].append({"image": image.name, "reason": str(error)})

    images = {(image.get(HASH_KEY), image.colorspace_settings.name): image
              for image in bpy.data.images if image.get(HASH_KEY) and not image.is_dirty}
    hashes = {}
    per_material = {}
    for row in rows:
        relative = row.get("file") if isinstance(row, dict) else None
        try:
            if not isinstance(row, dict) or row.get("captureStatus") != "captured":
                raise ValueError("source-map-not-captured")
            encoding = row.get("storedEncoding")
            if encoding not in ("sRGB", "linear"):
                raise ValueError("unknown-source-map-encoding")
            absolute = _contained_file(root, relative)
            if absolute not in hashes:
                hashes[absolute] = _sha256(absolute)
            digest = hashes[absolute]
            if digest != str(row.get("sha256", "")).lower():
                raise ValueError("source-map-hash-mismatch")
            colorspace = "sRGB" if encoding == "sRGB" else "Non-Color"
            key = (digest, colorspace)
            image = images.get(key)
            if image is None:
                image = bpy.data.images.load(absolute, check_existing=False)
                image.name = "KKCF Source " + digest[:16] + " " + str(row.get("property", ""))
                image.colorspace_settings.name = colorspace
                image[HASH_KEY] = digest
                image["gem2_kkcf_stored_encoding"] = encoding
                images[key] = image
            if not image.packed_file:
                image.pack()
            image.use_fake_user = True
            entry = dict(row, packed_image=image.name, blender_colorspace=colorspace)
            result["maps"].append(entry)
            for material in associations.get(row.get("materialId"), []):
                per_material.setdefault(material.name, []).append(entry)
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            result["issues"].append({"file": relative, "reason": str(error)})
    for material in mesh.data.materials:
        if material and material.name in per_material:
            material[REPORT_KEY] = json.dumps(per_material[material.name], ensure_ascii=True)
    # Missing/non-2D inputs are visible diagnostics, never a reason to skip
    # the independent eye, normal or colour processing.
    result["capture_issues"] = [row for row in audit.get("mapCaptureIssues", [])
                                if row.get("captureStatus") not in
                                ("missing_texture", "property_not_present")]
    result["status"] = "archived_with_notes" if result["issues"] or result["capture_issues"] else "archived"
    encoded = json.dumps(result, ensure_ascii=True)
    for owner in (mesh, armature):
        if owner is not None:
            owner[REPORT_KEY] = encoded
    print("[kkwb-source-textures]", result["status"], "maps=" + str(len(result["maps"])),
          "issues=" + str(len(result["issues"])))
    return result
