"""Shared Blender image discovery and collision-safe export helpers.

The GEM2 material files reference extensionless texture stems.  This module
keeps that reference separate from Blender's image datablock name and provides
one staging path for loose, packed, and generated images.
"""

import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path

import bpy

from .texture_alpha import dilate_opaque_alpha, transparent_is_border_padding
from .export_files import filesystem_path


SOURCE_EXTENSIONS = (
    ".png", ".tga", ".bmp", ".jpg", ".jpeg", ".dds",
    ".tif", ".tiff", ".webp", ".gif",
)
NATIVE_RESOURCE_EXTENSIONS = ('.ctm', '.ebm', '.tex')

_FORMAT_EXTENSIONS = {
    "BMP": ".bmp",
    "DDS": ".dds",
    "HDR": ".hdr",
    "JPEG": ".jpg",
    "JPEG2000": ".jp2",
    "PNG": ".png",
    "TARGA": ".tga",
    "TARGA_RAW": ".tga",
    "TIFF": ".tif",
    "WEBP": ".webp",
}

_ROLE_INPUTS = {
    # Exact normalized socket names. In particular, do not let Emission Color
    # or Coat Normal masquerade as the material's diffuse/normal input.
    "diffuse": {
        "base color", "base tex", "base texture", "diffuse", "albedo",
        "color", "texture",
    },
    "bump": {"normal", "normal map", "bump", "height"},
    "specular": {
        "specular", "specular ior level", "roughness", "gloss",
    },
}

_ROLE_POSITIVE = {
    "diffuse": (
        "mmd_base_tex", "mmd base tex", "base_tex", "base tex",
        "base_color", "base color", "diffuse", "albedo", "main tex",
        "main texture", "color tex", "color texture",
    ),
    "bump": ("normal", "bump", "nrm", "height"),
    "specular": ("specular", "spec", "gloss", "rough"),
}

_ROLE_NEGATIVE = {
    "diffuse": (
        "toon", "sphere", "sph", "spa", "bump", "specular",
        "roughness", "envmap", "environment",
    ),
    "bump": ("toon", "sphere", "diffuse", "albedo", "base tex",
              "base_tex", "mmd_base_tex"),
    "specular": ("toon", "sphere", "diffuse", "albedo", "base tex",
                  "base_tex", "mmd_base_tex"),
}


class TextureStageError(RuntimeError):
    """Raised when a selected Blender image has no exportable payload."""


def _pointer(value):
    try:
        return value.as_pointer()
    except (AttributeError, RuntimeError, ReferenceError):
        return id(value)


def resolved_image_path(image):
    """Resolve a Blender image path, including ``//`` and linked libraries."""
    if image is None:
        return ""
    raw = getattr(image, "filepath_raw", "") or getattr(image, "filepath", "")
    if not raw:
        return ""
    try:
        resolved = bpy.path.abspath(raw, library=getattr(image, "library", None))
    except TypeError:
        resolved = bpy.path.abspath(raw)
    except (AttributeError, ValueError, RuntimeError):
        return ""
    return os.path.abspath(resolved) if resolved else ""


def _normalized_basename(value):
    value = str(value or "").replace("\\", "/")
    return os.path.basename(value)


def image_export_filename(image, source_path=""):
    """Return a safe, stable encoded-source filename for an image datablock."""
    raw = getattr(image, "filepath_raw", "") or getattr(image, "filepath", "")
    filename = (_normalized_basename(source_path)
                or _normalized_basename(raw)
                or _normalized_basename(getattr(image, "name", "")))

    # Blender appends .001 to duplicate datablock names after the real suffix.
    duplicate = re.match(
        r"^(.*\.(?:dds|tga|png|bmp|jpe?g|tiff?|webp|gif))\.\d{3}$",
        filename, re.IGNORECASE)
    if duplicate:
        filename = duplicate.group(1)

    stem, extension = os.path.splitext(filename)
    if extension.casefold() not in SOURCE_EXTENSIONS:
        file_format = str(getattr(image, "file_format", "") or "").upper()
        extension = _FORMAT_EXTENSIONS.get(file_format, ".png")

    # Keep GEM2 texture punctuation, including the # variant delimiter, while
    # preventing path traversal, control characters, and Unicode-only names.
    # CJK body/face tokens (体/肌/顔) become Body/Skin/Face before stripping,
    # otherwise 体.png collapses to _.png and the body auto-filter misses it.
    try:
        from .material_semantic import apply_cjk_aliases
        stem = apply_cjk_aliases(stem)
    except Exception:
        pass
    stem = re.sub(r"[^A-Za-z0-9_.@+#\-]", "_", stem)
    stem = stem.strip(" .") or "texture"
    from .export_files import generated_device_stem
    stem = generated_device_stem(stem, '_tex')
    return stem + extension.lower()


def image_reference_stem(image):
    """Return the extensionless GEM2 token for a Blender image."""
    return os.path.splitext(image_export_filename(image))[0]


def _node_text(node, image=None):
    parts = [getattr(node, "name", ""), getattr(node, "label", "")]
    if image is not None:
        parts.append(getattr(image, "name", ""))
    return " ".join(str(part or "") for part in parts).casefold()


def _normalize_socket_name(name):
    value = str(name or "").replace("_", " ").replace("-", " ")
    return " ".join(value.casefold().split())


def _socket_matches(name, role):
    value = _normalize_socket_name(name)
    return value in _ROLE_INPUTS.get(role, set())


def _walk_upstream(socket, depth=0, visited=None, role="diffuse"):
    """Yield image nodes feeding a socket through node chains and groups."""
    if socket is None or not getattr(socket, "is_linked", False):
        return
    if depth > 32:
        return
    visited = set(visited or ())
    for link in getattr(socket, "links", ()):
        node = getattr(link, "from_node", None)
        if node is None:
            continue
        key = _pointer(node)
        if key in visited:
            continue
        next_visited = visited | {key}
        node_type = getattr(node, "type", "")
        if node_type == "TEX_IMAGE":
            image = getattr(node, "image", None)
            if image is not None:
                yield image, depth, getattr(link.to_socket, "name", ""), node
            continue

        if node_type == "GROUP" and getattr(node, "node_tree", None):
            # First follow the group's output socket into its internal graph.
            output_name = getattr(link.from_socket, "name", "")
            output_socket = getattr(node.node_tree.nodes.get("Group Output"),
                                    "inputs", {}).get(output_name)
            if output_socket is None:
                for output_node in getattr(node.node_tree, "nodes", ()):
                    if getattr(output_node, "type", "") != "GROUP_OUTPUT":
                        continue
                    output_socket = output_node.inputs.get(output_name)
                    if output_socket is not None:
                        break
            if output_socket is not None:
                yield from _walk_upstream(
                    output_socket, depth + 1, next_visited, role)

            # MMD shader groups also expose the source texture as an external
            # input (usually Base Tex). Follow only role-matching inputs so a
            # linked Toon Tex/Sphere Tex cannot become the diffuse candidate.
            for input_socket in getattr(node, "inputs", ()):
                if (_socket_matches(getattr(input_socket, "name", ""), role)
                        and getattr(input_socket, "is_linked", False)):
                    yield from _walk_upstream(
                        input_socket, depth + 1, next_visited, role)
            continue

        for input_socket in getattr(node, "inputs", ()):
            if getattr(input_socket, "is_linked", False):
                yield from _walk_upstream(
                    input_socket, depth + 1, next_visited, role)


def _iter_image_nodes(node_tree, seen_trees=None):
    """Yield ``(node, image, owner_tree)`` through nested node groups."""
    if node_tree is None:
        return
    seen_trees = set(seen_trees or ())
    tree_key = _pointer(node_tree)
    if tree_key in seen_trees:
        return
    seen_trees.add(tree_key)
    for node in getattr(node_tree, "nodes", ()):
        if getattr(node, "type", "") == "TEX_IMAGE":
            image = getattr(node, "image", None)
            if image is not None:
                yield node, image, node_tree
        nested = getattr(node, "node_tree", None)
        if nested is not None:
            yield from _iter_image_nodes(nested, seen_trees)


def _iter_node_trees(node_tree, seen_trees=None):
    """Yield a material tree and every nested group tree exactly once."""
    if node_tree is None:
        return
    seen_trees = set(seen_trees or ())
    tree_key = _pointer(node_tree)
    if tree_key in seen_trees:
        return
    seen_trees.add(tree_key)
    yield node_tree
    for node in getattr(node_tree, "nodes", ()):
        nested = getattr(node, "node_tree", None)
        if nested is not None:
            yield from _iter_node_trees(nested, seen_trees)


def _semantic_score(node, image, role, material_name=""):
    text = _node_text(node, image)
    material_text = str(material_name or "").casefold()
    score = 0
    for token in _ROLE_POSITIVE.get(role, ()):
        if token in text:
            score += 120 if token.startswith("mmd_") else 70
    for token in _ROLE_NEGATIVE.get(role, ()):
        if token in text:
            score -= 180
    # Material names are only a weak tie breaker; a node's own role wins.
    if role == "diffuse":
        if any(token in material_text for token in ("base", "body", "cloth", "face")):
            score += 8
    return score


def material_image_candidates(material, role="diffuse"):
    """Return scored image candidates for a material role.

    The result is a list of dictionaries sorted from most to least likely.
    Traversal follows Mix/RGB/NormalMap-style inputs and also inspects nested
    groups. MMD's top-level ``mmd_base_tex``/``mmd_toon_tex`` convention is
    handled by semantic scoring when the shader group hides the final socket.
    """
    if (not material or not getattr(material, "use_nodes", False)
            or not getattr(material, "node_tree", None)):
        return []
    role = role if role in _ROLE_INPUTS else "diffuse"
    tree = material.node_tree
    candidates = {}
    order = 0

    def add(image, score, node, depth=99, path_socket="",
            role_evidence=False, nonrole_evidence=False):
        if image is None:
            return
        if node.get('gem2_hs2_surface_preview_only'):
            # These retain Principled reflectance for Blender inspection;
            # roughness/metallic must never enter GOH's Phong/Toon specular.
            return
        # Unconnected source-recovery normals are never diffuse/specular
        # fallbacks, even if the material has no color texture.
        if role != "bump" and image.get("gem2_recovered_normal_source") and not role_evidence:
            return
        key = _pointer(image)
        row = candidates.get(key)
        if row is None:
            row = {
                "image": image,
                "score": 0,
                "depth": depth,
                "order": order,
                "node": node,
                "role_evidence": False,
                "nonrole_evidence": False,
            }
            candidates[key] = row
        row["score"] += int(score)
        row["depth"] = min(row["depth"], depth)
        row["role_evidence"] |= bool(role_evidence)
        row["nonrole_evidence"] |= bool(nonrole_evidence)
        if path_socket:
            path = _normalize_socket_name(path_socket)
            if _socket_matches(path, role):
                row["score"] += 80
                row["role_evidence"] = True
            if path in {"toon tex", "sphere tex", "normal", "normal map",
                        "emission color", "coat normal", "specular",
                        "roughness"}:
                row["score"] -= 120
                row["nonrole_evidence"] = True

    def scan_group_inputs(owner_tree, seen_trees=None):
        seen_trees = set(seen_trees or ())
        tree_key = _pointer(owner_tree)
        if tree_key in seen_trees:
            return
        seen_trees.add(tree_key)
        for group_node in getattr(owner_tree, "nodes", ()):
            if getattr(group_node, "type", "") != "GROUP":
                continue
            # The external link into a named group input is the most reliable
            # representation of MMD's mmd_base_tex/mmd_toon_tex shader setup.
            for input_socket in getattr(group_node, "inputs", ()):
                if not (_socket_matches(getattr(input_socket, "name", ""), role)
                        and getattr(input_socket, "is_linked", False)):
                    continue
                for image, depth, path_socket, source_node in _walk_upstream(
                        input_socket, role=role):
                    add(image, 700 - depth * 35, source_node,
                        depth, path_socket, role_evidence=True)
            nested = getattr(group_node, "node_tree", None)
            if nested is not None:
                scan_group_inputs(nested, seen_trees)

    scan_group_inputs(tree)

    principled_nodes = []
    for owner_tree in _iter_node_trees(tree):
        principled_nodes.extend(
            (node, owner_tree) for node in getattr(owner_tree, "nodes", ())
            if getattr(node, "type", "") == "BSDF_PRINCIPLED")
    for principled, _owner_tree in principled_nodes:
        for socket in getattr(principled, "inputs", ()):
            if not _socket_matches(getattr(socket, "name", ""), role):
                other_role = next((name for name in _ROLE_INPUTS if name != role
                                   and _socket_matches(getattr(socket, "name", ""), name)), None)
                if other_role is not None:
                    # Filenames are weaker evidence than actual shader use.
                    # This also follows diffuse mixes/alpha helpers and groups.
                    for image, depth, path_socket, source_node in _walk_upstream(
                            socket, role=other_role):
                        add(image, 0, source_node, depth, path_socket,
                            nonrole_evidence=True)
                continue
            for image, depth, path_socket, source_node in _walk_upstream(
                    socket, role=role):
                direct_bonus = 240 if depth == 0 else 0
                add(image, 560 - depth * 35 + direct_bonus,
                    source_node, depth, path_socket, role_evidence=True)

    all_nodes = list(_iter_image_nodes(tree))
    for node, image, owner_tree in all_nodes:
        semantic = _semantic_score(
            node, image, role, getattr(material, "name", ""))
        outgoing_role = 0
        outgoing_penalty = 0
        role_link = False
        nonrole_link = False
        for link in getattr(owner_tree, "links", ()):
            if _pointer(getattr(link, "from_node", None)) != _pointer(node):
                continue
            socket_name = getattr(link.to_socket, "name", "")
            normalized_socket = _normalize_socket_name(socket_name)
            target_type = getattr(link.to_node, "type", "")
            normal_color = target_type == "NORMAL_MAP" and normalized_socket == "color"
            if normal_color:
                if role == "bump":
                    outgoing_role = max(outgoing_role, 220)
                    role_link = True
                else:
                    outgoing_penalty = max(outgoing_penalty, 100)
                    nonrole_link = True
            elif _socket_matches(socket_name, role):
                outgoing_role = max(outgoing_role, 220)
                role_link = True
            elif any(_socket_matches(socket_name, name) for name in _ROLE_INPUTS) or normalized_socket in {
                    "toon tex", "sphere tex", "normal", "normal map",
                    "emission color", "coat normal", "specular",
                    "roughness"}:
                outgoing_penalty = max(outgoing_penalty, 100)
                nonrole_link = True
            if (getattr(link.to_node, "type", "") == "GROUP"
                    and _socket_matches(socket_name, role)):
                outgoing_role = max(outgoing_role, 180)
        add(image, semantic + outgoing_role - outgoing_penalty,
            node, 99, "", role_evidence=role_link,
            nonrole_evidence=nonrole_link)
        order += 1

    result = list(candidates.values())
    result.sort(key=lambda row: (row["score"], -row["depth"], -row["order"]),
                reverse=True)
    return result


def resolve_material_image(material, role="diffuse"):
    """Return the best image for a material role, or ``None``."""
    if material is not None and role == 'specular' and (
            material.get('hs2_shader') or material.get('hs2_source_metadata')):
        # Principled roughness has the opposite meaning to GOH's Phong
        # reflectance. A known HS2 surface is converted by hs2_native_surface;
        # an unverified shader must not export its roughness as a white spec map.
        tree = material.node_tree
        if tree is not None:
            roughness_images = set()
            explicit_images = set()
            for node in tree.nodes:
                if node.type != 'BSDF_PRINCIPLED':
                    continue
                for socket_name, images in (
                        ('Roughness', roughness_images),
                        ('Specular IOR Level', explicit_images)):
                    socket = node.inputs.get(socket_name)
                    if socket is not None and socket.is_linked:
                        origin = socket.links[0].from_node
                        if origin.type == 'TEX_IMAGE' and origin.image:
                            images.add(origin.image.as_pointer())
            if roughness_images and not explicit_images:
                candidates = material_image_candidates(material, role)
                if candidates and candidates[0]['image'].as_pointer() in roughness_images:
                    return None
    if (material is not None and material.get('hs2_shader') == 'Shader Forge/hair_07'
            and material.get('hs2_hair_surface_recipe') in {
                'hair07-substrate-view-Fresnel-ring-v1',
                'hair07-portable-reflectance-source-reference-v2'}):
        # The source MainTex is a control map, not diffuse. A deep live shader
        # graph must not make the normal/material search export that raw map.
        if role == 'specular':
            return None  # Custom view metal/Fresnel != GOH native Phong/Toon.
        if role == 'diffuse':
            wanted = material.get('gem2_diffuse_source')
            if wanted and material.node_tree:
                for node in material.node_tree.nodes:
                    if (node.type == 'TEX_IMAGE' and node.image
                            and Path(bpy.path.abspath(node.image.filepath, library=node.image.library)).resolve()
                            == Path(bpy.path.abspath(wanted, library=material.library)).resolve()):
                        return node.image
                # FBX copies portable albedo into .fbm while custom properties
                # still name its original location. Accept that relocated map
                # only when it feeds the active Principled Base Color directly
                # (or through reroutes) and retains the recorded filename. Do
                # not search the deep hair07 graph: MainTex is a control map.
                tree = material.node_tree
                output = next((n for n in tree.nodes
                               if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)

                def direct_node(socket):
                    seen = set()
                    while socket is not None and socket.is_linked:
                        node = socket.links[0].from_node
                        if node.type != 'REROUTE':
                            return node
                        key = _pointer(node)
                        if key in seen:
                            break
                        seen.add(key)
                        socket = node.inputs[0]
                    return None

                shader = direct_node(output.inputs.get('Surface')) if output else None
                node = (direct_node(shader.inputs.get('Base Color'))
                        if shader and shader.type == 'BSDF_PRINCIPLED' else None)
                if (node and node.type == 'TEX_IMAGE' and node.image
                        and Path(node.image.filepath).name.casefold() == Path(wanted).name.casefold()):
                    return node.image
            return None
    # This opt-in, exact HS2 skin contract retains Principled metallic/roughness
    # for Blender/FBX preview, NOT GOH's incompatible specular slot. Stock GOH
    # reads Phong specular; the user's Toon mod interprets it differently again.
    # Do not accidentally export roughness, a data alpha or raw DetailGloss as
    # specular. KKS, native materials and unmarked HS2 exports are unaffected.
    if (material is not None and role == 'specular'
            and material.get('gem2_hs2_surface_contract') == 'HS2-skin-surface-1'
            and material.get('hs2_shader') in {'AIT/Skin True', 'AIT/Skin True Face'}):
        return None
    if material is not None and role == 'specular' and material.get('gem2_nz_surface') == 'nz-ue3-pbr-1':
        return None  # NZ RMO is PBR data, not a native Phong specular texture.
    candidates = material_image_candidates(material, role)
    if not candidates:
        return None
    best = candidates[0]
    # A lone toon/sphere node is not a diffuse texture. An unlabelled image
    # remains valid as a fallback (score 0), preserving simple legacy graphs.
    if best["score"] < 0:
        return None
    # An image linked only to an unrelated socket (Emission, Coat, Toon, ...)
    # is not a valid role fallback. Explicit MMD base naming is strong enough
    # to survive unusual custom shaders, while generic unrelated links fail
    # closed instead of exporting the wrong bitmap.
    if (best.get("nonrole_evidence") and not best.get("role_evidence")
            and not (role == "diffuse" and "mmd_base_tex" in _node_text(
                best["node"], best["image"]))):
        return None
    # Non-diffuse roles must be linked or semantically named; otherwise the
    # ordinary diffuse fallback would be emitted as a bump/specular texture.
    if role != "diffuse" and best["score"] == 0:
        return None
    return best["image"]


def iter_material_images(material):
    """Return unique image datablocks used anywhere in a material tree."""
    if (not material or not getattr(material, "use_nodes", False)
            or not getattr(material, "node_tree", None)):
        return []
    result = []
    seen = set()
    for _node, image, _owner_tree in _iter_image_nodes(material.node_tree):
        key = _pointer(image)
        if key in seen:
            continue
        seen.add(key)
        result.append(image)
    return result


def _sha256_file(filepath):
    digest = hashlib.sha256()
    with open(filesystem_path(filepath), "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _image_size(image):
    try:
        width, height = image.size
        return int(width), int(height)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return 0, 0


def material_uv_triangles(mesh):
    """Group final export UV triangles by material, including shared slots."""
    import numpy as np

    if isinstance(mesh, (list, tuple)):
        groups = {}
        for part in mesh:
            for key, triangles in material_uv_triangles(part).items():
                groups.setdefault(key, []).append(triangles)
        return {key: np.concatenate(rows) for key, rows in groups.items()}
    if mesh is None or mesh.uv_layers.active is None:
        return {}
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    if not count:
        return {}
    uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers.active.data.foreach_get('uv', uvs)
    loops = np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get('loops', loops)
    slots = np.empty(count, dtype=np.int32)
    mesh.loop_triangles.foreach_get('material_index', slots)
    triangles = uvs.reshape(-1, 2)[loops.reshape(-1, 3)]
    groups = {}
    for index, material in enumerate(mesh.materials):
        if material is not None:
            groups.setdefault(_pointer(material), []).append(index)
    return {key: triangles[np.isin(slots, indices)]
            for key, indices in groups.items()}


def _uv_alpha_samples(alpha, width, height, uv_triangles):
    """Conservative repeat-wrapped texel coverage with a filtering margin."""
    import numpy as np

    triangles = np.asarray(uv_triangles, dtype=np.float64)
    if (triangles.ndim != 3 or triangles.shape[1:] != (3, 2)
            or not len(triangles) or not np.isfinite(triangles).all()
            or len(triangles) > 500000 or width * height > 16777216):
        return None
    covered = np.zeros((height, width), dtype=bool)
    size = np.array((width, height), dtype=np.float64)
    work = 0
    for uv in triangles:
        if np.abs(uv).max() > 1000000:
            return None
        low = np.floor(uv.min(axis=0) - 1.0 / size).astype(np.int64)
        high = np.floor(uv.max(axis=0) + 1.0 / size).astype(np.int64)
        if (high - low + 1).prod() > 16:
            return None
        points = uv * size
        edges = np.roll(points, -1, axis=0) - points
        area = (edges[0, 0] * -edges[2, 1]
                - edges[0, 1] * -edges[2, 0])
        orientation = 1.0 if area >= 0.0 else -1.0
        for tile_u in range(int(low[0]), int(high[0]) + 1):
            for tile_v in range(int(low[1]), int(high[1]) + 1):
                local = points - np.array((tile_u, tile_v)) * size
                minimum = np.maximum(0, np.floor(local.min(axis=0) - 1)).astype(int)
                maximum = np.minimum(size, np.ceil(local.max(axis=0) + 1)).astype(int)
                x0, y0 = minimum
                x1, y1 = maximum
                if x0 >= x1 or y0 >= y1:
                    continue
                if (x1 - x0) * (y1 - y0) > 4194304:
                    return None
                work += (x1 - x0) * (y1 - y0)
                if work > 134217728:
                    return None
                xs = np.arange(x0, x1, dtype=np.float64)[None, :] + 0.5
                ys = np.arange(y0, y1, dtype=np.float64)[:, None] + 0.5
                inside = np.ones((y1 - y0, x1 - x0), dtype=bool)
                # Expanded half-planes include tiny/degenerate faces and the
                # neighboring texels used by bilinear filtering at UV edges.
                for point, edge in zip(local, edges):
                    side = orientation * (edge[0] * (ys - point[1])
                                          - edge[1] * (xs - point[0]))
                    inside &= side >= -(abs(edge[0]) + abs(edge[1]))
                covered[y0:y1, x0:x1] |= inside
    return alpha.reshape(height, width)[covered] if covered.any() else None


def image_alpha_profile(image, sample_limit=4096, uv_triangles=None):
    """Sample a Blender image's alpha channel before staging/conversion.

    The generic and multipart exporters need the same semantic alpha decision as
    the PMX pipeline, but their source image may be packed and pathless. Reading
    the datablock keeps that decision independent of the external filepath.
    When final UV triangles are supplied, ignore unused atlas transparency.
    Unsupported or excessively large coverage falls back to the whole image.
    Returns ``None`` only when Blender cannot expose a usable pixel buffer.
    """
    import numpy as np

    width, height = _image_size(image)
    if width <= 0 or height <= 0:
        return None
    pixel_count = width * height
    try:
        if hasattr(image.pixels, 'foreach_get'):
            raw = np.empty(len(image.pixels), dtype=np.float32)
            image.pixels.foreach_get(raw)
        else:
            raw = np.asarray(image.pixels, dtype=np.float32)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None
    if raw.size == pixel_count * 3 or raw.size == pixel_count:
        return {
            "known": True,
            "has_alpha": False,
            "partial_ratio": 0.0,
            "transparent_ratio": 0.0,
            "opaque_ratio": 1.0,
            "min_alpha": 1.0,
            "max_alpha": 1.0,
            "coverage": "image",
        }
    if raw.size != pixel_count * 4:
        return None
    alpha = raw[3::4]
    if alpha.size != pixel_count or not np.isfinite(alpha).all():
        return None
    coverage = 'image'
    if uv_triangles is not None:
        used = _uv_alpha_samples(alpha, width, height, uv_triangles)
        if used is not None:
            alpha = used
            coverage = 'uv'
    sample_limit = max(1, int(sample_limit))
    if alpha.size > sample_limit and coverage != 'uv':
        step = max(1, (alpha.size + sample_limit - 1) // sample_limit)
        sample = alpha[::step]
        sample = np.concatenate((sample, alpha[:1], alpha[-1:]))
    else:
        sample = alpha
    return {
        "known": True,
        "has_alpha": bool((alpha < (250.0 / 255.0)).any()),
        "partial_ratio": float(((sample > (2.0 / 255.0))
                                 & (sample < (253.0 / 255.0))).mean()),
        "transparent_ratio": float((sample <= (2.0 / 255.0)).mean()),
        "opaque_ratio": float((sample >= (253.0 / 255.0)).mean()),
        "min_alpha": float(alpha.min()),
        "max_alpha": float(alpha.max()),
        "coverage": coverage,
        "covered_texels": int(alpha.size),
    }


def _save_image_as_png(image, filepath):
    """Serialize current pixels without saving or changing the source image."""
    import numpy as np

    width, height = _image_size(image)
    if width <= 0 or height <= 0:
        raise TextureStageError(
            "Image %r has no pixel buffer" % getattr(image, "name", "<unnamed>"))
    raw = np.empty(len(image.pixels), dtype=np.float32)
    if hasattr(image.pixels, "foreach_get"):
        image.pixels.foreach_get(raw)
    else:
        raw[:] = image.pixels[:]
    pixel_count = width * height
    if raw.size == pixel_count * 4:
        pixels = raw
    elif raw.size in {pixel_count, pixel_count * 3}:
        pixels = np.ones((pixel_count, 4), dtype=np.float32)
        if raw.size == pixel_count:
            pixels[:, :3] = raw[:, None]
        else:
            pixels[:, :3] = raw.reshape(pixel_count, 3)
        pixels = pixels.ravel()
    else:
        raise TextureStageError(
            "Image %r has unsupported %d-value pixel buffer" %
            (getattr(image, "name", "<unnamed>"), raw.size))

    snapshot = bpy.data.images.new(
        ".__gem2_export_pixels", width=width, height=height, alpha=True,
        float_buffer=bool(getattr(image, "is_float", False)))
    try:
        snapshot.colorspace_settings.name = image.colorspace_settings.name
        snapshot.alpha_mode = image.alpha_mode
        snapshot.pixels.foreach_set(pixels)
        snapshot.file_format = "PNG"
        try:
            snapshot.save(filepath=filepath)
        except TypeError:
            snapshot.save(filepath)
    finally:
        bpy.data.images.remove(snapshot)
    if (not os.path.isfile(filesystem_path(filepath))
            or os.path.getsize(filesystem_path(filepath)) <= 0):
        raise TextureStageError(
            "Blender could not serialize image %r" % getattr(image, "name", "<unnamed>"))


def fill_black_alpha(pixels, thresh=0.5, max_iter=48, only_black=False,
                     black_luma=0.06):
    """Fill transparent RGB from neighbouring solid pixels in-place.

    Alpha is never changed. ``only_black`` limits the fill to near-black RGB
    (KK overlay fringe: transparent pixels store RGB=0, which otherwise
    composites as a dark halo under ``{blend blend}``). Sheer fabrics that
    already have real colour in low alpha are left alone.
    """
    import numpy as np

    alpha = pixels[:, :, 3]
    mask = alpha < thresh
    if only_black:
        luma = (pixels[:, :, 0] * 0.2126
                + pixels[:, :, 1] * 0.7152
                + pixels[:, :, 2] * 0.0722)
        mask = mask & (luma < float(black_luma))
    if not mask.any():
        return
    rgb = pixels[:, :, :3].copy()
    solid = ~mask
    if not solid.any():
        pixels[:, :, :3] = 0.5
        return
    pending = mask.copy()
    iterations = 0
    while pending.any() and iterations < max_iter:
        accumulated = np.zeros_like(rgb)
        count = np.zeros(rgb.shape[:2], dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)):
            neighbour_rgb = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            neighbour_solid = np.roll(
                np.roll(solid, dy, axis=0), dx, axis=1)
            accumulated += neighbour_rgb * neighbour_solid[:, :, None]
            count += neighbour_solid
        writable = pending & (count > 0)
        if not writable.any():
            break
        rgb[writable] = accumulated[writable] / count[writable][:, None]
        solid[writable] = True
        pending[writable] = False
        iterations += 1
    if pending.any():
        fallback = (rgb[solid].mean(axis=0)
                    if solid.any() else np.array([0.5, 0.5, 0.5]))
        rgb[pending] = fallback
    pixels[:, :, :3] = rgb


def _load_conversion_image(source_path):
    """Keep long Win32 prefixes out of Blender's image codec paths.

    Python can copy a deeply nested source with its extended path. Blender's
    image codec is given a disposable, ordinary temporary filename instead;
    neither the source image nor the references written into MTL are changed.
    """
    source_path = os.fspath(source_path)
    codec_copy = None
    if os.name == 'nt' and (len(os.path.abspath(source_path)) >= 240
                           or source_path.startswith(('\\\\?\\', '\\\\.\\'))):
        fd, codec_copy = tempfile.mkstemp(
            prefix='.__gem2_decode_', suffix=os.path.splitext(source_path)[1])
        os.close(fd)
    try:
        if codec_copy:
            shutil.copyfile(filesystem_path(source_path), codec_copy)
        return bpy.data.images.load(codec_copy or source_path, check_existing=False), codec_copy
    except BaseException:
        if codec_copy and os.path.isfile(codec_copy):
            os.remove(codec_copy)
        raise


def image_file_to_tga(source_path, target_path, soften=False,
                      fill_black=False, return_profile=False,
                      alpha_scale=1.0, alpha_lift=0.0, flip_green=False,
                      fill_fringe=False, dilate_alpha=0,
                      pack_normal_ag=False):
    """Decode an image with Blender and write GEM2 type-2 BGRA32 TGA.

    Blender may expose RGB, RGBA, grayscale, or malformed channel counts
    depending on the source file. Normalize every decoded buffer to RGBA before
    analysis and output so JPEG/BMP/TGA sources follow the same contract.
    """
    import numpy as np

    target_parent = os.path.dirname(os.path.abspath(target_path))
    if target_parent:
        os.makedirs(filesystem_path(target_parent), exist_ok=True)
    image, codec_copy = _load_conversion_image(source_path)
    try:
        width, height = _image_size(image)
        if width <= 0 or height <= 0:
            raise TextureStageError(
                "Texture %r has invalid size %dx%d" %
                (os.path.basename(source_path), width, height))
        raw = np.array(image.pixels, dtype=np.float32)
        pixel_count = width * height
        channel_count = int(getattr(image, "channels", 0) or 0)
        if pixel_count <= 0 or raw.size == 0:
            raise TextureStageError(
                "Texture %r has no decoded pixels" % os.path.basename(source_path))
        if raw.size == pixel_count * 4:
            pixels = raw.reshape(height, width, 4).copy()
            had_alpha = channel_count >= 4
        elif raw.size == pixel_count * 3:
            rgb = raw.reshape(height, width, 3)
            pixels = np.ones((height, width, 4), dtype=np.float32)
            pixels[:, :, :3] = rgb
            had_alpha = False
        elif raw.size == pixel_count:
            gray = raw.reshape(height, width)
            pixels = np.ones((height, width, 4), dtype=np.float32)
            pixels[:, :, :3] = gray[:, :, None]
            had_alpha = False
        else:
            raise TextureStageError(
                "Texture %r has unsupported %d-value pixel buffer" %
                (os.path.basename(source_path), raw.size))

        if soften:
            pixels[:, :, 3] *= float(alpha_scale)
            if alpha_lift:
                lift = ((1.0 - pixels[:, :, 3])
                        * (float(alpha_lift) / 255.0))
                pixels[:, :, :3] = np.clip(
                    pixels[:, :, :3] + lift[:, :, None], 0.0, 1.0)
        if fill_black:
            fill_black_alpha(pixels)
        elif fill_fringe:
            fill_black_alpha(pixels)
        if int(dilate_alpha or 0) > 0:
            dilate_opaque_alpha(pixels, radius=int(dilate_alpha))
        if flip_green:
            pixels[:, :, 1] = 1.0 - pixels[:, :, 1]
        if pack_normal_ag:
            # GEM2's ordinary bump shader reads n.agb: X comes from alpha,
            # Y from green and Z from blue. The red channel is unused.
            pixels[:, :, 3] = pixels[:, :, 0]

        alpha = pixels[:, :, 3]
        if had_alpha:
            has_alpha = bool((alpha < (250.0 / 255.0)).any())
            partial = (alpha > (2.0 / 255.0)) & (alpha < (253.0 / 255.0))
            transparent = alpha <= (2.0 / 255.0)
            profile = {
                "has_alpha": has_alpha,
                "partial_ratio": float(partial.mean()),
                "transparent_ratio": float(transparent.mean()),
                "opaque_ratio": float((alpha >= (253.0 / 255.0)).mean()),
                "min_alpha": float(alpha.min()),
                "max_alpha": float(alpha.max()),
                "transparent_is_border": bool(
                    transparent_is_border_padding(alpha)),
            }
        else:
            profile = {
                "has_alpha": False,
                "partial_ratio": 0.0,
                "transparent_ratio": 0.0,
                "opaque_ratio": 1.0,
                "min_alpha": 1.0,
                "max_alpha": 1.0,
                "transparent_is_border": True,
            }

        bgra = np.clip(pixels[:, :, [2, 1, 0, 3]], 0.0, 1.0)
        payload = (bgra * 255.0 + 0.5).astype(np.uint8).tobytes()
        header = bytes((
            0, 0, 2,
            0, 0, 0, 0, 0,
            0, 0, 0, 0,
            width & 0xFF, (width >> 8) & 0xFF,
            height & 0xFF, (height >> 8) & 0xFF,
            32, 0x08,
        ))
        if target_parent:
            os.makedirs(filesystem_path(target_parent), exist_ok=True)
        with open(filesystem_path(target_path), "wb") as handle:
            handle.write(header)
            handle.write(payload)
        return profile if return_profile else bool(profile["has_alpha"])
    finally:
        try:
            bpy.data.images.remove(image)
        except (AttributeError, RuntimeError, ValueError):
            pass
        if codec_copy and os.path.isfile(codec_copy):
            os.remove(codec_copy)


def _write_atomic(destination, source_path=None, payload=None):
    parent = os.path.dirname(destination)
    fd, temporary = tempfile.mkstemp(
        prefix=".__gem2_texture_", suffix=".tmp", dir=filesystem_path(parent, force=True))
    os.close(fd)
    try:
        if source_path is not None:
            # Staged textures are working copies that conversion may replace
            # or remove. Copy bytes only: copy2 also inherits the source's
            # Windows read-only bit and makes a valid source unexportable.
            # The original texture's data and permissions remain untouched.
            shutil.copyfile(filesystem_path(source_path), temporary)
        else:
            with open(temporary, "wb") as handle:
                handle.write(payload or b"")
        os.replace(temporary, filesystem_path(destination))
    finally:
        if os.path.isfile(temporary):
            os.remove(temporary)


def normal_staging_variant(image, source_info):
    """Separate normal consumers whose output encoding differs from colour."""
    encoding = str((source_info or {}).get("encoding") or "unknown").casefold()
    if encoding == "rgb-opengl":
        return "bump-rgb-opengl"
    filename = image_export_filename(image, resolved_image_path(image))
    return "bump-dds" if filename.lower().endswith(".dds") else ""


def _native_texture_family(source_path):
    """Inspect only the associated family of a verified native TGA/DDS."""
    if not source_path:
        return [], ""
    source_path = os.path.abspath(source_path)
    source_stem, extension = os.path.splitext(os.path.basename(source_path))
    extension = extension.casefold()
    directory = os.path.dirname(source_path)
    # A packed primary may no longer exist externally while its verified
    # source directory still contains the associated texture variants.
    if extension not in {".tga", ".dds"} or not os.path.isdir(filesystem_path(directory)):
        return [], ""
    base_stem, separator, primary_variant = source_stem.partition("#")
    primary_suffix = "#" + primary_variant if separator else ""
    prefix = (base_stem + "#").casefold()
    names = sorted(os.listdir(filesystem_path(directory)), key=str.casefold)
    # A directly referenced variant also belongs to the base texture family.
    if primary_suffix:
        base_name = base_stem + extension
        if (base_name not in names
                and os.path.isfile(filesystem_path(os.path.join(directory, base_name)))):
            names.append(base_name)
    members = {}
    source_key = os.path.normcase(source_path)
    for filename in names:
        stem, member_extension = os.path.splitext(filename)
        if (member_extension.casefold() != extension
                or not (stem.casefold().startswith(prefix)
                        or (primary_suffix and stem.casefold() == base_stem.casefold()))):
            continue
        candidate = os.path.join(directory, filename)
        if (not os.path.isfile(filesystem_path(candidate))
                or os.path.normcase(candidate) == source_key):
            continue
        suffix = stem[len(base_stem):]
        key = suffix.casefold()
        digest = _sha256_file(candidate)
        old = members.get(key)
        if old is not None:
            if old["digest"] != digest:
                raise TextureStageError("Conflicting native texture variants: %s" % candidate)
            continue
        members[key] = {"suffix": suffix, "extension": extension,
                        "source": candidate, "digest": digest}
    family = [members[key] for key in sorted(members)]
    digest = hashlib.sha256()
    digest.update(primary_suffix.casefold().encode("utf-8") + b"\0")
    for member in family:
        digest.update(member["suffix"].casefold().encode("utf-8") + b"\0")
        digest.update(member["extension"].encode("ascii") + b"\0")
        digest.update(member["digest"].encode("ascii") + b"\0")
    return family, digest.hexdigest()


class TextureStager:
    """Stage images with collision-safe extensionless GEM2 texture stems."""

    def __init__(self, output_dir):
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(filesystem_path(self.output_dir), exist_ok=True)
        self._by_image = {}
        self._by_source = {}
        self._by_digest = {}
        # GEM2 MTL references omit file extensions, so stem uniqueness is the
        # real invariant. A PNG and TGA named ``foo`` must never coexist.
        self._by_stem = {}

    def _disk_paths_for_stem(self, stem):
        key = stem.casefold()
        result = []
        try:
            filenames = os.listdir(filesystem_path(self.output_dir))
        except OSError:
            return result
        allowed = set(SOURCE_EXTENSIONS) | set(NATIVE_RESOURCE_EXTENSIONS)
        for filename in filenames:
            base, extension = os.path.splitext(filename)
            if (base.casefold() == key
                    and extension.casefold() in allowed):
                candidate = os.path.join(self.output_dir, filename)
                if os.path.isfile(filesystem_path(candidate)):
                    result.append(candidate)
        return result

    def _allocate(self, filename, digest, identity, family):
        _variant, _preserve_native, family_digest = identity
        preferred_stem, extension = os.path.splitext(filename)
        base_stem, separator, primary_variant = preferred_stem.partition("#")
        primary_suffix = "#" + primary_variant if separator else ""
        ordinal = 1
        while True:
            base = base_stem if ordinal == 1 else "%s_%d" % (base_stem, ordinal)
            stem = base + primary_suffix
            candidates = [{"stem": stem, "filename": stem + extension,
                           "digest": digest}]
            for member in family:
                member_stem = base + member["suffix"]
                candidates.append({"stem": member_stem,
                                   "filename": member_stem + member["extension"],
                                   "digest": member["digest"],
                                   "source": member["source"]})
            expected_stems = {candidate["stem"].casefold() for candidate in candidates}
            collision = False
            if family_digest:
                # An unrelated leftover variant must not become part of this
                # actor merely because its primary payload happens to match.
                prefix = (base + "#").casefold()
                planned_stems = set(self._by_stem)
                disk_stems = {os.path.splitext(name)[0].casefold()
                              for name in os.listdir(filesystem_path(self.output_dir))
                              if os.path.splitext(name)[1].casefold()
                              in SOURCE_EXTENSIONS + NATIVE_RESOURCE_EXTENSIONS}
                collision = any(
                    (key == base.casefold() or key.startswith(prefix))
                    and key not in expected_stems
                    for key in planned_stems | disk_stems)
            for candidate in candidates:
                candidate["path"] = os.path.join(self.output_dir, candidate["filename"])
                planned = self._by_stem.get(candidate["stem"].casefold())
                if planned is not None:
                    if (planned["digest"] != candidate["digest"]
                            or planned.get("_gem2_identity") != identity):
                        collision = True
                    continue
                disk_paths = self._disk_paths_for_stem(candidate["stem"])
                if not disk_paths and not os.path.exists(filesystem_path(candidate["path"])):
                    continue
                try:
                    same = (len(disk_paths) == 1
                            and os.path.normcase(disk_paths[0]) == os.path.normcase(candidate["path"])
                            and _sha256_file(disk_paths[0]) == candidate["digest"])
                except OSError:
                    same = False
                if not same:
                    collision = True
            if not collision:
                return self._by_stem.get(stem.casefold()), candidates
            ordinal += 1

    def _use_ref(self, image_key, ref, role):
        self._by_image[image_key] = ref
        if role:
            ref["role"] = role
            roles = ref.setdefault("_gem2_roles", [])
            if role not in roles:
                roles.append(role)
        return ref

    def stage_native_file(self, source_path, role=''):
        """Copy an encoded shader slot/family without image decoding.

        In particular a height-slot DDS can be a cubemap, not a 2D normal map.
        This uses the same extensionless-stem allocator as ordinary textures,
        but a separate consumer identity prevents later image conversion from
        altering a lightmap, cubemap or compressed engine resource.
        """
        source_path = os.path.abspath(source_path)
        if (not os.path.isfile(filesystem_path(source_path)) or os.path.splitext(source_path)[1].casefold()
                not in SOURCE_EXTENSIONS + NATIVE_RESOURCE_EXTENSIONS):
            raise TextureStageError('Unsupported native shader resource: ' + source_path)
        digest = _sha256_file(source_path)
        family, family_digest = _native_texture_family(source_path)
        identity = ('native-slot', True, family_digest)
        digest_key = (digest,) + identity
        ref = self._by_digest.get(digest_key)
        if ref is None:
            ref, candidates = self._allocate(os.path.basename(source_path), digest, identity, family)
            if ref is None:
                created = []
                try:
                    for index, candidate in enumerate(candidates):
                        destination = candidate['path']
                        if os.path.exists(filesystem_path(destination)):
                            if (not os.path.isfile(filesystem_path(destination))
                                    or _sha256_file(destination) != candidate['digest']):
                                raise TextureStageError('Reserved texture changed: ' + destination)
                            continue
                        _write_atomic(destination,
                                      source_path=candidate['source'] if index else source_path)
                        created.append(destination)
                        if _sha256_file(destination) != candidate['digest']:
                            raise TextureStageError('Native shader resource changed: ' + source_path)
                except BaseException:
                    for destination in created:
                        if os.path.isfile(filesystem_path(destination)):
                            os.remove(filesystem_path(destination))
                    raise
                ref = dict(candidates[0])
                ref.update(_gem2_variant='native-slot', _gem2_preserve_native=True,
                           _gem2_family_digest=family_digest, _gem2_identity=identity,
                           _gem2_family=candidates[1:])
                for candidate in candidates:
                    candidate['_gem2_identity'] = identity
                    self._by_stem[candidate['stem'].casefold()] = ref if candidate is candidates[0] else candidate
            self._by_digest[digest_key] = ref
        if role:
            roles = ref.setdefault('_gem2_roles', [])
            if role not in roles:
                roles.append(role)
        return ref

    def stage(self, image, source_label="", strict=True, role="", variant="",
              preserve_native=False, family_source=""):
        """Stage pixels, sharing only consumers with the same output treatment.

        The caller verifies native provenance before requesting preservation
        or supplying a TGA/DDS family source. Dirty pixels always override
        preservation, while associated native variants retain their bytes.
        """
        if image is None:
            return None
        variant = str(variant or "")
        dirty = bool(getattr(image, "is_dirty", False))
        source_path = resolved_image_path(image)
        packed = getattr(image, "packed_file", None)
        packed_data = None
        if packed is not None:
            try:
                packed_data = bytes(packed.data)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                packed_data = None

        temporary_source = None
        try:
            preserve_native = bool(preserve_native and not dirty
                                   and (packed_data or (source_path and os.path.isfile(filesystem_path(source_path)))))
            family, family_digest = _native_texture_family(family_source)
            identity = (variant, preserve_native, family_digest)
            image_key = (_pointer(image),) + identity
            existing = self._by_image.get(image_key) if not dirty else None
            if existing is not None:
                return self._use_ref(image_key, existing, role)

            # Unsaved pixels win over both encoded sources. Snapshot them into
            # an independent image so saving cannot clear the source's dirty
            # flag or make its retained filepath authoritative next time.
            if dirty or not (packed_data or (source_path and os.path.isfile(filesystem_path(source_path)))):
                filename = image_export_filename(image, source_path)
                # Blender serializes pixels to an ordinary scratch filename;
                # _write_atomic then commits them to any deep output directory.
                fd, temporary_source = tempfile.mkstemp(
                    prefix=".__gem2_image_", suffix=".png")
                os.close(fd)
                _save_image_as_png(image, temporary_source)
                filename = os.path.splitext(filename)[0] + ".png"
                digest = _sha256_file(temporary_source)
                writer = ("file", temporary_source)
                source_key = None
            # Clean packed pixels remain authoritative even when the retained
            # external filepath exists but contains a different revision.
            elif packed_data:
                filename = image_export_filename(image, source_path)
                digest = hashlib.sha256(packed_data).hexdigest()
                writer = ("bytes", packed_data)
                source_key = None
            else:
                filename = image_export_filename(image, source_path)
                digest = _sha256_file(source_path)
                writer = ("file", source_path)
                source_key = (os.path.normcase(os.path.abspath(source_path)), digest) + identity
                old = self._by_source.get(source_key)
                if old is not None:
                    return self._use_ref(image_key, old, role)

            digest_key = (digest,) + identity
            ref = self._by_digest.get(digest_key)
            if ref is None:
                ref, candidates = self._allocate(filename, digest, identity, family)
                if ref is None:
                    created = []
                    try:
                        for index, candidate in enumerate(candidates):
                            destination = candidate["path"]
                            if os.path.exists(filesystem_path(destination)):
                                if (not os.path.isfile(filesystem_path(destination))
                                        or _sha256_file(destination) != candidate["digest"]):
                                    raise TextureStageError("Reserved texture changed: %s" % destination)
                                continue
                            if index:
                                _write_atomic(destination, source_path=candidate["source"])
                            elif writer[0] == "file":
                                _write_atomic(destination, source_path=writer[1])
                            else:
                                _write_atomic(destination, payload=writer[1])
                            created.append(destination)
                    except BaseException:
                        for destination in created:
                            if os.path.isfile(filesystem_path(destination)):
                                os.remove(filesystem_path(destination))
                        raise
                    ref = dict(candidates[0])
                    ref["_gem2_variant"] = variant
                    ref["_gem2_preserve_native"] = preserve_native
                    ref["_gem2_family_digest"] = family_digest
                    ref["_gem2_identity"] = identity
                    ref["_gem2_family"] = candidates[1:]
                    self._by_stem[ref["stem"].casefold()] = ref
                    for candidate in candidates[1:]:
                        candidate["_gem2_identity"] = identity
                        self._by_stem[candidate["stem"].casefold()] = candidate
                self._by_digest[digest_key] = ref
            # Packed revisions must not populate the external-file cache.
            if source_key is not None:
                self._by_source[source_key] = ref
            return self._use_ref(image_key, ref, role)
        except (OSError, RuntimeError, ValueError, TypeError,
                AttributeError, ReferenceError, TextureStageError) as exc:
            if not strict:
                print("[GEM2] texture skipped: %s (%s)" % (
                    source_label or getattr(image, "name", "<unnamed>"), exc))
                return None
            raise TextureStageError(
                "Cannot stage texture %r: %s" % (
                    source_label or getattr(image, "name", "<unnamed>"), exc)) from exc

        finally:
            if temporary_source and os.path.isfile(temporary_source):
                os.remove(temporary_source)

    def stage_material(self, material, source_label=""):
        """Stage diffuse/bump/specular role images for one material."""
        refs = {}
        for role in ("diffuse", "bump", "specular"):
            image = resolve_material_image(material, role)
            if image is None:
                continue
            label = "%s:%s" % (
                source_label or getattr(material, "name", "material"), role)
            source_info = None
            if role == "bump":
                from .source_materials import normal_source_info
                source_info = normal_source_info(material, image)
            variant = normal_staging_variant(image, source_info) if source_info else ""
            ref = self.stage(image, source_label=label, role=role, variant=variant)
            if source_info:
                ref["source_normal_encoding"] = source_info["encoding"]
                ref["normal_confidence"] = source_info["confidence"]
            refs[role] = ref
        return refs


def convert_staged_to_tga(refs, fill_black_default=False):
    """Convert processed images; retain verified, clean native TGA/DDS bytes.

    ``TextureStager`` has already reserved unique stems. Conversion preserves
    those stems, so every MTL reference remains tied to exactly one TGA file.
    A ref can set ``fill_black`` to True only for a consumer that is known to
    be opaque. The conservative default preserves alpha/RGB for blend and
    alpha-test rendering when no semantic classifier was run.
    """
    unique = {}
    for ref in (refs or ()):
        if ref is None:
            continue
        unique[os.path.normcase(os.path.abspath(ref["path"]))] = ref
    for ref in unique.values():
        source = ref["path"]
        stem = ref["stem"]
        fill_black = bool(ref.get("fill_black", fill_black_default))
        extension = os.path.splitext(source)[1].casefold()
        roles = {str(role).casefold()
                 for role in (ref.get("_gem2_roles") or ())}
        if not roles and ref.get("role"):
            roles.add(str(ref["role"]).casefold())
        bump_only = roles == {"bump"}
        source_normal_encoding = str(
            ref.get("source_normal_encoding") or "unknown").casefold()
        pack_normal_ag = bool(
            bump_only and source_normal_encoding == "rgb-opengl"
            and extension != ".dds")
        # GEM2 bump maps are commonly BC5/ATI2 DDS (DirectX). Re-encoding them
        # through TGA inverts the green channel and loses the compression the
        # engine expects. Leave original DDS bytes alone.
        if extension == ".dds" and (bump_only or (
                ref.get('_gem2_preserve_native') and not fill_black)):
            continue
        # Only a verified Blender tangent Normal Map graph proves RGB OpenGL
        # input. Candidate filenames and legacy game TGA/DDS remain untouched.
        flip_green = pack_normal_ag
        if extension == ".tga":
            if ref.get("_gem2_preserve_native") and not fill_black and not pack_normal_ag:
                # Native RLE, extension areas and Gamma metadata are meaningful
                # source data; decoding equal pixels is not a faithful copy.
                continue
            temporary = source + ".__gem2_normalized.tga"
            try:
                image_file_to_tga(
                    source, temporary, soften=False, fill_black=fill_black,
                    flip_green=flip_green, pack_normal_ag=pack_normal_ag)
                os.replace(filesystem_path(temporary), filesystem_path(source))
            finally:
                if os.path.isfile(filesystem_path(temporary)):
                    os.remove(filesystem_path(temporary))
            ref["filename"] = stem + ".tga"
            ref["path"] = source
            continue
        target = os.path.join(os.path.dirname(source), stem + ".tga")
        if os.path.exists(filesystem_path(target)):
            raise TextureStageError(
                "Reserved texture target already exists: %s" % target)
        try:
            image_file_to_tga(
                source, target, soften=False, fill_black=fill_black,
                flip_green=flip_green, pack_normal_ag=pack_normal_ag)
        except BaseException:
            if os.path.isfile(filesystem_path(target)):
                os.remove(filesystem_path(target))
            raise
        if os.path.isfile(filesystem_path(source)):
            os.remove(filesystem_path(source))
        ref["filename"] = stem + ".tga"
        ref["path"] = target
    return refs
