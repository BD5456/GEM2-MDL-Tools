"""PMX source-material provenance for Blender imports and GEM2 exports.

The PMX reader deliberately has no Blender or image-library dependencies. It
reads only far enough to recover the standard PMX texture and material tables;
PMX has no standard normal-map material slot.
"""

import hashlib
import json
import os
import re
import struct


SCHEMA = "gem2-source-materials"
VERSION = 1
METADATA_FILENAME = ".gem2_source_materials.json"

_SNAPSHOT_KEY = "gem2_source_materials_snapshot"
_SOURCE_ID_KEY = "gem2_source_material_id"
_SOURCE_INDEX_KEY = "gem2_source_material_index"
_SOURCE_SHA_KEY = "gem2_source_pmx_sha256"
_MAX_COUNT = 100_000_000
_MAX_TEXT_BYTES = 64 * 1024 * 1024


class PMXParseError(ValueError):
    """Raised when a PMX cannot be read without guessing its layout."""


class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.offset = 0
        self.encoding = "utf-16-le"
        self.additional_uvs = 0
        self.vertex_index_size = 0
        self.texture_index_size = 0
        self.bone_index_size = 0

    def remaining(self):
        return len(self.data) - self.offset

    def take(self, size, label="data"):
        if not isinstance(size, int) or size < 0 or size > self.remaining():
            raise PMXParseError(
                "PMX %s exceeds file bounds at byte %d" % (label, self.offset))
        start = self.offset
        self.offset += size
        return self.data[start:self.offset]

    def unpack(self, fmt, label="value"):
        parser = struct.Struct("<" + fmt)
        return parser.unpack(self.take(parser.size, label))[0]

    def u8(self, label="byte"):
        return self.unpack("B", label)

    def i32(self, label="count"):
        return self.unpack("i", label)

    def count(self, label):
        value = self.i32(label)
        if value < 0 or value > _MAX_COUNT:
            raise PMXParseError("Invalid PMX %s: %d" % (label, value))
        return value

    def text(self, label="text"):
        size = self.i32(label + " length")
        if size < 0 or size > _MAX_TEXT_BYTES:
            raise PMXParseError("Invalid PMX %s byte length: %d" % (label, size))
        raw = self.take(size, label)
        try:
            return raw.tobytes().decode(self.encoding)
        except UnicodeDecodeError as exc:
            raise PMXParseError("Invalid PMX %s encoding" % label) from exc

    def index(self, size, signed, label="index"):
        formats = {
            (1, False): "B", (2, False): "H", (4, False): "I",
            (1, True): "b", (2, True): "h", (4, True): "i",
        }
        fmt = formats.get((size, signed))
        if fmt is None:
            raise PMXParseError("Invalid PMX %s size: %r" % (label, size))
        return self.unpack(fmt, label)

    def skip_vertices(self):
        count = self.count("vertex count")
        for vertex_index in range(count):
            label = "vertex %d" % vertex_index
            self.take(12 + 12 + 8 + self.additional_uvs * 16,
                      label + " geometry")
            deform = self.u8(label + " deform")
            if deform == 0:
                self.take(self.bone_index_size, label + " BDEF1")
            elif deform == 1:
                self.take(self.bone_index_size * 2 + 4, label + " BDEF2")
            elif deform in (2, 4):
                self.take(self.bone_index_size * 4 + 16,
                          label + (" QDEF" if deform == 4 else " BDEF4"))
            elif deform == 3:
                self.take(self.bone_index_size * 2 + 4 + 36,
                          label + " SDEF")
            else:
                raise PMXParseError(
                    "Invalid PMX deform type %d at vertex %d" %
                    (deform, vertex_index))
            self.take(4, label + " edge scale")


def _absolute_texture(pmx_path, value):
    value = str(value or "").strip().replace("/", os.sep).replace("\\", os.sep)
    if not value:
        return None
    if not os.path.isabs(value):
        value = os.path.join(os.path.dirname(pmx_path), value)
    return os.path.abspath(os.path.normpath(value))


def _source_kind(path, model_strings, texture_strings, material_strings):
    probe = "\n".join(
        [str(path)] + list(model_strings) + list(texture_strings)
        + list(material_strings)).casefold()
    kk_markers = (
        r"(?:^|[\s\\/_. -])cf_[mos]", r"koikatu", r"koikatsu",
        r"(?:^|[\\/_. -])kks(?:[\\/_. -]|$)",
    )
    return "kk" if any(re.search(pattern, probe) for pattern in kk_markers) else "mmd"


def read_pmx_materials(path):
    """Return stable source/material records from a PMX 2.0/2.1 file."""
    pmx_path = os.path.abspath(os.fspath(path))
    with open(pmx_path, "rb") as handle:
        data = handle.read()
    reader = _Reader(data)
    if reader.take(4, "magic").tobytes() != b"PMX ":
        raise PMXParseError("Not a PMX file: %s" % pmx_path)
    version = reader.unpack("f", "version")
    if not (1.99 <= version <= 2.11):
        raise PMXParseError("Unsupported PMX version: %.6g" % version)
    header_size = reader.u8("header size")
    if header_size < 8:
        raise PMXParseError("PMX global header is shorter than 8 bytes")
    globals_data = reader.take(header_size, "global header")
    encoding = int(globals_data[0])
    if encoding not in (0, 1):
        raise PMXParseError("Invalid PMX text encoding: %d" % encoding)
    reader.encoding = "utf-16-le" if encoding == 0 else "utf-8"
    reader.additional_uvs = int(globals_data[1])
    if not 0 <= reader.additional_uvs <= 4:
        raise PMXParseError("Invalid PMX additional UV count: %d" % reader.additional_uvs)
    sizes = [int(value) for value in globals_data[2:8]]
    if any(value not in (1, 2, 4) for value in sizes):
        raise PMXParseError("Invalid PMX index sizes: %r" % sizes)
    (reader.vertex_index_size, reader.texture_index_size, _material_size,
     reader.bone_index_size, _morph_size, _rigid_size) = sizes

    model_strings = [reader.text(label) for label in (
        "model name", "model English name", "model comment",
        "model English comment")]
    reader.skip_vertices()
    face_index_count = reader.count("face vertex index count")
    if face_index_count % 3:
        raise PMXParseError("PMX face vertex index count is not divisible by 3")
    reader.take(face_index_count * reader.vertex_index_size, "face indices")

    texture_count = reader.count("texture count")
    texture_strings = [reader.text("texture %d" % index)
                       for index in range(texture_count)]
    textures = [_absolute_texture(pmx_path, value) for value in texture_strings]

    sha256 = hashlib.sha256(data).hexdigest()
    material_count = reader.count("material count")
    materials = []
    material_strings = []
    total_surface_count = 0

    def texture_at(index, label):
        if index == -1:
            return None
        if index < 0 or index >= len(textures):
            raise PMXParseError("Invalid PMX %s texture index: %d" % (label, index))
        return textures[index]

    for source_index in range(material_count):
        name = reader.text("material %d name" % source_index)
        name_en = reader.text("material %d English name" % source_index)
        material_strings.extend((name, name_en))
        reader.take(16 + 12 + 4 + 12 + 1 + 16 + 4,
                    "material %d shading" % source_index)
        diffuse_index = reader.index(
            reader.texture_index_size, True, "material diffuse index")
        sphere_index = reader.index(
            reader.texture_index_size, True, "material sphere index")
        sphere_mode = reader.u8("material sphere mode")
        if sphere_mode not in (0, 1, 2, 3):
            raise PMXParseError("Invalid PMX sphere mode: %d" % sphere_mode)
        shared_toon = reader.u8("material shared toon flag")
        if shared_toon == 0:
            reader.index(reader.texture_index_size, True,
                         "material toon texture index")
        elif shared_toon == 1:
            shared_index = reader.u8("material shared toon index")
            if shared_index > 9:
                raise PMXParseError("Invalid PMX shared toon index: %d" % shared_index)
        else:
            raise PMXParseError("Invalid PMX shared toon flag: %d" % shared_toon)
        comment = reader.text("material %d comment" % source_index)
        surface_count = reader.i32("material surface index count")
        if surface_count < 0 or surface_count % 3:
            raise PMXParseError(
                "Invalid PMX material surface index count: %d" % surface_count)
        total_surface_count += surface_count
        materials.append({
            "source_index": source_index,
            "name": name,
            "name_en": name_en,
            "diffuse": texture_at(diffuse_index, "diffuse"),
            "sphere": texture_at(sphere_index, "sphere"),
            "sphere_mode": sphere_mode,
            "source_id": "%s:%d" % (sha256, source_index),
        })
        instance = re.search(r"\[MatId\]:\s*(-?\d+)\b", comment)
        if instance:
            materials[-1]["kkcf_material_id"] = int(instance[1])
        # This opt-in PMX has a neutral albedo and a fully separated native
        # Matcap. Ordinary KK bakes must keep Sphere recovery disabled.
        if "[KKCF MatcapSphere]: vertex_plain_v1" in comment and sphere_mode == 1:
            marker = re.search(r"\[KKCF MatcapSphereSHA256\]:\s*([0-9a-f]{64})\b", comment)
            sphere_path = materials[-1]["sphere"]
            if marker and sphere_path and os.path.isfile(sphere_path):
                with open(sphere_path, "rb") as sphere_file:
                    sphere_hash = hashlib.sha256(sphere_file.read()).hexdigest()
                if sphere_hash == marker[1]:
                    materials[-1]["kkcf_matcap"] = {"schema_version": 1, "recipe": "vertex_plain_v1",
                        "sphere_sha256": marker[1], "reflection_in_diffuse": False,
                        "recommended_strength": 1.0}

    if total_surface_count != face_index_count:
        raise PMXParseError(
            "PMX material surface total %d does not match face index count %d"
            % (total_surface_count, face_index_count))

    snapshot = {
        "source": {
            "pmx": pmx_path,
            "sha256": sha256,
            "additional_uvs": reader.additional_uvs,
            "kind": _source_kind(
                pmx_path, model_strings, texture_strings, material_strings),
        },
        "textures": textures,
        "materials": materials,
    }
    # KK/KKS accessory slots frequently hold entire front/side hair meshes.
    # Capture their exact renderer/shader identities with the PMX snapshot.
    try:
        from .kks_material_context import attach_kks_render_context
    except ImportError:
        from kks_material_context import attach_kks_render_context
    return attach_kks_render_context(snapshot)


def _norm_path(value):
    return os.path.normcase(os.path.abspath(os.path.normpath(str(value))))


def _mmd_material_matches(material, row, pmx_path):
    mmd = getattr(material, "mmd_material", None)
    if mmd is None:
        return False
    imported_name = str(getattr(mmd, "name_j", ""))
    duplicate_match = re.fullmatch(
        re.escape(row["name"]) + r"\.\d{3}", imported_name)
    if imported_name != row["name"] and duplicate_match is None:
        return False
    if str(getattr(mmd, "name_e", "")) != row["name_en"]:
        return False
    try:
        if int(getattr(mmd, "sphere_texture_type", -1)) != row["sphere_mode"]:
            return False
    except (TypeError, ValueError):
        return False
    relative = str(getattr(mmd, "texture_rel_path", "") or "")
    if bool(row["diffuse"]) != bool(relative):
        return False
    if row["diffuse"]:
        imported_path = _absolute_texture(pmx_path, relative)
        if _norm_path(imported_path) != _norm_path(row["diffuse"]):
            return False
    sphere_relative = str(
        getattr(mmd, "sphere_texture_rel_path", "") or "")
    if bool(row["sphere"]) != bool(sphere_relative):
        return False
    if row["sphere"]:
        imported_sphere = _absolute_texture(pmx_path, sphere_relative)
        if _norm_path(imported_sphere) != _norm_path(row["sphere"]):
            return False
    return True


def capture_blender_provenance(mesh, armature, pmx_path):
    """Attach exact PMX indices immediately after MMD Tools import."""
    snapshot = read_pmx_materials(pmx_path)
    blender_materials = list(getattr(getattr(mesh, "data", None), "materials", ()))
    rows = snapshot["materials"]
    if len(blender_materials) != len(rows):
        return {"captured": 0, "reason": "material-count-mismatch"}
    if any(material is None or not _mmd_material_matches(
            material, row, snapshot["source"]["pmx"])
            for material, row in zip(blender_materials, rows)):
        return {"captured": 0, "reason": "material-contract-mismatch"}

    encoded = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    for owner in (mesh, armature):
        if owner is not None:
            owner[_SNAPSHOT_KEY] = encoded
    for material, row in zip(blender_materials, rows):
        material[_SOURCE_ID_KEY] = row["source_id"]
        material[_SOURCE_INDEX_KEY] = row["source_index"]
        material[_SOURCE_SHA_KEY] = snapshot["source"]["sha256"]
        # MMD Tools imports PMX ADD UV1 as UV1 (with Blender V flip).
        if (row["sphere_mode"] == 3 and snapshot["source"].get("additional_uvs", 0) >= 1
                and mesh.data.uv_layers.get("UV1") is not None):
            material["gem2_sphere_uv1_verified"] = True
        material["gem2_source_material_record"] = json.dumps(
            {"source": snapshot["source"], "material": row}, ensure_ascii=False)
    return {
        "captured": len(rows),
        "source": snapshot["source"],
        "reason": "exact-import-contract",
    }


def _snapshot_from_owner(owner):
    if owner is None:
        return None
    try:
        raw = owner.get(_SNAPSHOT_KEY)
    except (AttributeError, ReferenceError, RuntimeError):
        return None
    if not raw:
        return None
    try:
        value = json.loads(str(raw))
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("source"), dict):
        return None
    if not isinstance(value.get("materials"), list):
        return None
    return value


def _same_blender_data(left, right):
    if left is right:
        return True
    try:
        return int(left.as_pointer()) == int(right.as_pointer())
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _iter_node_trees(tree, seen=None):
    if tree is None:
        return
    seen = set(seen or ())
    try:
        key = int(tree.as_pointer())
    except (AttributeError, ReferenceError, RuntimeError):
        key = id(tree)
    if key in seen:
        return
    seen.add(key)
    yield tree
    for node in getattr(tree, "nodes", ()):
        nested = getattr(node, "node_tree", None)
        if nested is not None:
            yield from _iter_node_trees(nested, seen)


def normal_source_info(material, image=None):
    """Describe a normal source only as precisely as the Blender graph proves."""
    from .texture_export import resolve_material_image, resolved_image_path

    image = image or resolve_material_image(material, "bump")
    if image is None:
        return None
    recovered = image.get("gem2_recovered_normal_encoding")
    if recovered:
        return {"encoding": str(recovered), "confidence": "explicit-gem2-metadata"}
    aliases = {
        "rgb-opengl": "rgb-opengl",
        "opengl": "rgb-opengl",
        "goh-ag-directx": "goh-ag-directx",
        "ag-directx": "goh-ag-directx",
        "ati2": "ati2",
    }
    for owner in (material, image):
        try:
            explicit = aliases.get(str(owner.get("gem2_normal_encoding", "")).casefold())
        except (AttributeError, ReferenceError, RuntimeError):
            explicit = None
        if explicit:
            return {
                "encoding": explicit,
                "confidence": "explicit-gem2-metadata",
            }

    try:
        imported_bump = bool(material.get("gem2_bump_tex"))
    except (AttributeError, ReferenceError, RuntimeError):
        imported_bump = False
    if imported_bump:
        source_path = resolved_image_path(image)
        extension = os.path.splitext(source_path)[1].casefold()
        if extension != ".dds":
            return {
                "encoding": "goh-ag-directx",
                "confidence": "imported-gem2-material",
            }
        try:
            with open(source_path, "rb") as handle:
                header = handle.read(128)
            fourcc = header[84:88] if len(header) >= 88 else b""
        except OSError:
            fourcc = b""
        if fourcc in {b"ATI2", b"BC5U", b"BC5S"}:
            return {
                "encoding": "ati2",
                "confidence": "imported-gem2-dds-fourcc",
            }
        if fourcc == b"DXT5":
            return {
                "encoding": "goh-ag-directx",
                "confidence": "imported-gem2-dds-fourcc",
            }
        return {"encoding": "unknown", "confidence": "imported-gem2-dds"}

    tree = getattr(material, "node_tree", None)
    for owner_tree in _iter_node_trees(tree):
        links = list(getattr(owner_tree, "links", ()))
        for link in links:
            source_node = getattr(link, "from_node", None)
            normal_node = getattr(link, "to_node", None)
            if (getattr(source_node, "type", "") != "TEX_IMAGE"
                    or not _same_blender_data(getattr(source_node, "image", None), image)
                    or getattr(normal_node, "type", "") != "NORMAL_MAP"
                    or str(getattr(getattr(link, "to_socket", None), "name", "")) != "Color"
                    or str(getattr(normal_node, "space", "TANGENT")) != "TANGENT"):
                continue
            reaches_principled = any(
                _same_blender_data(getattr(next_link, "from_node", None), normal_node)
                and getattr(getattr(next_link, "to_node", None), "type", "")
                == "BSDF_PRINCIPLED"
                and str(getattr(getattr(next_link, "to_socket", None), "name", ""))
                == "Normal"
                for next_link in links)
            if reaches_principled:
                return {
                    "encoding": "rgb-opengl",
                    "confidence": "blender-tangent-normal-map-node",
                }
    return {"encoding": "unknown", "confidence": "candidate-only"}


def _explicit_normal(material):
    from .texture_export import resolve_material_image, resolved_image_path

    image = resolve_material_image(material, "bump")
    path = resolved_image_path(image)
    if image is not None and image.get("gem2_recovered_normal_source"):
        return json.loads(image["gem2_recovered_normal_source"])
    if image is None or not path:
        return None
    source_info = normal_source_info(material, image)
    recovered = image.get("gem2_recovered_normal_source")
    if recovered:
        return json.loads(recovered)
    return {
        "path": os.path.abspath(path),
        "encoding": source_info["encoding"],
        "confidence": source_info["confidence"],
    }


def build_export_metadata(mesh, exported_diffuse, generated_bumps=None, output_dir=None):
    """Build schema v1 mappings for MTLs actually exported."""
    snapshot = _snapshot_from_owner(mesh)
    if snapshot is None:
        return None
    source = snapshot["source"]
    rows_by_id = {
        row.get("source_id"): row for row in snapshot["materials"]
        if isinstance(row, dict) and row.get("source_id")
    }
    output_rows = []
    seen_exports = set()
    for material in getattr(getattr(mesh, "data", None), "materials", ()):
        if material is None or material.name not in exported_diffuse:
            continue
        try:
            source_id = str(material.get(_SOURCE_ID_KEY) or "")
            source_index = int(material.get(_SOURCE_INDEX_KEY, -1))
            source_sha = str(material.get(_SOURCE_SHA_KEY) or "")
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            continue
        row = rows_by_id.get(source_id)
        if (row is None or source_sha != source.get("sha256")
                or source_index != row.get("source_index")
                or source_id != row.get("source_id")):
            continue
        export_key = (source_id, material.name.casefold())
        if export_key in seen_exports:
            continue
        seen_exports.add(export_key)
        exported = dict(row)
        exported["mtl"] = material.name + ".mtl"
        exported["exported_diffuse"] = str(exported_diffuse[material.name])
        placeholder_stem = (generated_bumps or {}).get(material.name)
        if placeholder_stem and output_dir:
            for extension in (".dds", ".tga", ".png"):
                filename = placeholder_stem + extension
                path = os.path.join(output_dir, filename)
                if os.path.isfile(path):
                    with open(path, "rb") as handle:
                        digest = hashlib.sha256(handle.read()).hexdigest()
                    exported["exported_bump"] = {
                        "ref": placeholder_stem, "file": filename,
                        "sha256": digest, "generated_placeholder": True}
                    break
        normal = _explicit_normal(material)
        if normal is not None:
            exported["normal"] = normal
        output_rows.append(exported)
    if not output_rows:
        return None
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "source": dict(source),
        "materials": output_rows,
    }


def write_export_metadata(output_dir, mesh, exported_diffuse, generated_bumps=None):
    payload = build_export_metadata(mesh, exported_diffuse, generated_bumps, output_dir)
    if payload is None:
        return write_material_metadata(
            output_dir, getattr(mesh.data, "materials", ()), (mesh,))
    path = os.path.join(output_dir, METADATA_FILENAME)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)
        handle.write("\n")
    return path


def write_material_metadata(output_dir, materials, owners=(), mtl_filename=None):
    """Record final MTL names even after generic/multipart material copies.

    Multiple PMX sources are separate verified v1 groups in a v2 envelope.
    Unknown materials never inherit the active mesh's source by slot order.
    """
    from types import SimpleNamespace
    snapshots = {}
    for owner in owners:
        snapshot = _snapshot_from_owner(owner)
        if snapshot:
            for row in snapshot["materials"]:
                snapshots[row.get("source_id")] = (snapshot["source"], row)
    groups = {}
    seen_exports = set()
    for material in materials:
        if material is None:
            continue
        source_id = material.get(_SOURCE_ID_KEY)
        record = snapshots.get(source_id)
        if record is None:
            try:
                stored = json.loads(material.get("gem2_source_material_record", "{}"))
                record = (stored["source"], stored["material"])
            except (KeyError, TypeError, ValueError):
                continue
        source, row = record
        export_key = (source_id, material.name.casefold())
        if row.get("source_id") != source_id or export_key in seen_exports:
            continue
        seen_exports.add(export_key)
        filename = (mtl_filename(material) if mtl_filename is not None
                    else material.name + ".mtl")
        path = os.path.join(output_dir, filename)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            match = re.search(r'\{diffuse\s+"([^"]+)"', handle.read())
        if not match:
            continue
        owner = SimpleNamespace(data=SimpleNamespace(materials=[material]))
        owner.get = lambda key, snapshot={"source": source, "materials": [row]}: (
            json.dumps(snapshot) if key == _SNAPSHOT_KEY else None)
        payload = build_export_metadata(owner, {material.name: match.group(1)})
        if payload:
            for exported in payload["materials"]:
                exported["mtl"] = filename
            group = groups.setdefault(source["sha256"], dict(payload, materials=[]))
            group["materials"].extend(payload["materials"])
    values = list(groups.values())
    if not values:
        # Remove only our previous sidecar so an unrelated re-export cannot inherit it.
        old = os.path.join(output_dir, METADATA_FILENAME)
        if os.path.isfile(old):
            with open(old, "r", encoding="utf-8") as handle:
                previous = json.load(handle)
            if previous.get("schema") == SCHEMA:
                os.remove(old)
        return None
    elif len(values) == 1:
        payload = values[0]
    else:
        payload = {"schema": SCHEMA, "version": 2, "sources": values}
    path = os.path.join(output_dir, METADATA_FILENAME)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)
        handle.write("\n")
    return path


NORMAL_ENCODING_ITEMS = (
    ("auto", "Auto (proven only)", "Skip candidates without a known encoding"),
    ("rgb-opengl", "OpenGL RGB", "Use for unknown source normals only"),
    ("rgb-directx", "DirectX RGB", "Use for unknown source normals only"),
    ("unity-ag", "Unity AG", "Use for unknown source normals only"),
    ("goh-ag", "GOH AG", "Use for unknown source normals only"),
)


def prepare_source_normals(mesh, requested_encoding="auto", owners=(),
                           eligible_materials=(), temporary_token=None):
    """Fill normals only for the caller's pre-existing bump material set.

    Empty/default eligibility never upgrades Simple geometry. Callers freeze
    their native or explicitly selected BUMP set before invoking recovery.
    Temporary exports tag recovered images for their own cleanup; the PMX
    pipeline's default recovery remains persistent.
    """
    import bpy
    from .texture_export import resolve_material_image
    from .material_semantic import classify_material
    import numpy as np

    snapshots = {}
    for owner in (mesh,) + tuple(owners):
        snapshot = _snapshot_from_owner(owner)
        if snapshot:
            for row in snapshot["materials"]:
                snapshots[row.get("source_id")] = (snapshot["source"], row)
    aliases = {"opengl": "rgb-opengl", "directx": "rgb-directx",
               "goh-ag-directx": "goh-ag", "unity_ag": "unity-ag"}
    hashes, indices, results = {}, {}, []
    eligible_materials = set(eligible_materials)
    for material in getattr(mesh.data, "materials", ()):
        if material is None or material.name not in eligible_materials:
            continue
        if resolve_material_image(material, "bump") is not None:
            continue
        record = snapshots.get(material.get(_SOURCE_ID_KEY))
        if record is None:
            try:
                stored = json.loads(material.get("gem2_source_material_record", "{}"))
                record = stored["source"], stored["material"]
            except (ValueError, TypeError, KeyError):
                continue
        source, row = record
        if (source.get("kind") != "mmd"
                or row.get("source_id") != material.get(_SOURCE_ID_KEY)
                or row.get("source_index") != material.get(_SOURCE_INDEX_KEY)
                or source.get("sha256") != material.get(_SOURCE_SHA_KEY)):
            continue
        semantic = " ".join(str(v or "") for v in
                            (material.name, row.get("name"), row.get("name_en"), row.get("diffuse")))
        if (classify_material(material.name, row.get("diffuse"), semantic)
                in ("face", "body", "eye_skip") or re.search(
                    r"stocking|panst|pantyhose|stoking|socks?|bodytights?|thighhigh|hosiery|legging|legwear|nylon|丝袜|連褲襪|连裤袜",
                    semantic, re.I)):
            continue
        alpha = material.get("gem2_alpha_ref", material.get("gem2_alpharef", 0))
        if alpha not in (0, 127, 255):
            continue
        result = {"material": material.name, "status": "skip"}
        results.append(result)
        pmx = source.get("pmx")
        if pmx not in hashes:
            try:
                with open(pmx, "rb") as handle:
                    hashes[pmx] = hashlib.sha256(handle.read()).hexdigest()
            except (OSError, TypeError):
                hashes[pmx] = None
        if hashes[pmx] != source.get("sha256"):
            result["reason"] = "source-hash-mismatch"
            continue
        encoding = str(material.get("gem2_normal_encoding") or requested_encoding).casefold()
        encoding = aliases.get(encoding, encoding)
        if encoding not in {item[0] for item in NORMAL_ENCODING_ITEMS if item[0] != "auto"} | {"ati2"}:
            result["reason"] = "normal-encoding-unknown"
            continue
        def canon(path):
            stem = os.path.splitext(os.path.basename(path))[0].replace("-", "_")
            return re.sub(r"_(da|d|n|nm|norm|normal|nmap|nml)$", "", stem, flags=re.I).casefold()
        folder = os.path.dirname(pmx)
        if folder not in indices:
            index = {}
            for base, _dirs, filenames in os.walk(folder):
                for name in filenames:
                    stem, ext = os.path.splitext(name)
                    if ext.casefold() not in (".png", ".tga", ".dds", ".bmp"):
                        continue
                    if not re.search(r"_(n|nm|norm|normal|nmap|nml)$", stem, re.I):
                        continue
                    path = os.path.join(base, name)
                    index.setdefault(canon(path), set()).add(path)
            indices[folder] = index
        candidates = indices[folder].get(canon(row.get("diffuse") or ""), set())
        if len(candidates) != 1:
            result["reason"] = "normal-missing-or-ambiguous"
            continue
        path = next(iter(candidates))
        if encoding == "ati2" and os.path.splitext(path)[1].lower() != ".dds":
            result["reason"] = "ati2-requires-dds"
            continue
        # A procedural normal graph also wins over folder-based recovery.
        tree = material.node_tree
        if tree and any(node.type in ("BUMP", "NORMAL_MAP") for node in tree.nodes):
            result["reason"] = "existing-normal-graph"
            continue
        try:
            image = bpy.data.images.load(path, check_existing=False)
            if temporary_token:
                image["gem2_multipart_export_token"] = temporary_token
            image.colorspace_settings.name = "Non-Color"
            output_encoding = encoding
            if encoding in ("rgb-directx", "unity-ag") or (
                    encoding == "rgb-opengl" and path.lower().endswith(".dds")):
                pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(-1, 4).copy()
                if encoding == "rgb-directx":
                    pixels[:, 1] = 1.0 - pixels[:, 1]
                elif encoding == "unity-ag":
                    pixels[:, 0] = pixels[:, 3]
                    xy = pixels[:, :2] * 2.0 - 1.0
                    pixels[:, 2] = (np.sqrt(np.maximum(0.0, 1.0 - (xy * xy).sum(axis=1))) + 1.0) * 0.5
                    pixels[:, 3] = 1.0
                converted = bpy.data.images.new("gem2_recovered_normal", *image.size, alpha=True)
                if temporary_token:
                    converted["gem2_multipart_export_token"] = temporary_token
                converted.colorspace_settings.name = "Non-Color"
                converted.pixels.foreach_set(pixels.ravel())
                converted.pack()
                bpy.data.images.remove(image)
                image = converted
                output_encoding = "rgb-opengl"
            image["gem2_recovered_normal_encoding"] = output_encoding
            image["gem2_recovered_normal_source"] = json.dumps({
                "path": path, "encoding": encoding,
                "confidence": "explicit-gem2-metadata"})
            material.use_nodes = True
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.name = "gem2_source_normal"
            node["gem2_source_recovery"] = True
            node.label = "Normal (source recovery)"
            node.image = image
            result.update(status="ready", path=path, encoding=encoding)
        except Exception as exc:
            result["reason"] = "normal-load-failed: %s" % exc
    for result in results:
        print("[source-normal]", json.dumps(result, ensure_ascii=True))
    return results


def bind_legacy_source(meshes, pmx_path):
    """Explicitly bind uniquely matching MMD metadata, never current slot order."""
    snapshot = read_pmx_materials(pmx_path)
    source = snapshot["source"]
    report = {"bound": 0, "skipped": [], "source": source}
    seen = set()
    for mesh in meshes:
        for material in getattr(getattr(mesh, "data", None), "materials", ()):
            if material is None or material.as_pointer() in seen:
                continue
            seen.add(material.as_pointer())
            existing = material.get(_SOURCE_ID_KEY)
            if existing:
                report["skipped"].append({"material": material.name, "reason": "existing-source-preserved"})
                continue
            matches = [row for row in snapshot["materials"]
                       if _mmd_material_matches(material, row, source["pmx"])]
            if len(matches) != 1:
                report["skipped"].append({"material": material.name,
                                          "reason": "ambiguous-source" if matches else "no-source-match"})
                continue
            row = matches[0]
            material[_SOURCE_ID_KEY] = row["source_id"]
            material[_SOURCE_INDEX_KEY] = row["source_index"]
            material[_SOURCE_SHA_KEY] = source["sha256"]
            material["gem2_source_material_record"] = json.dumps(
                {"source": source, "material": row}, ensure_ascii=False)
            report["bound"] += 1
    return report
