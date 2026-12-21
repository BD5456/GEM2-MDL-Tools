# -*- coding: utf-8 -*-
"""Robust texture-reference resolution for imported MMD/PMX models.

``mmd_tools`` (``core/material.py::FnMaterial._load_image``) turns any PMX
texture reference it cannot open into a 1x1 placeholder Image datablock whose
``filepath`` is copied verbatim from the reference.  A broken rip therefore ends
up with Image datablocks whose path is a *directory* (``...\\Textures``,
``...\\spa``) or a file that is genuinely absent (``spa\\hd.png``,
``spa\\toon-1.bmp`` -- shared-``spa``-folder references that most packs never
ship).  Such an image has ``has_data == False``, so Blender samples it as flat
magenta: the whole character renders purple after an import.

This module re-resolves every imported texture reference before the pipeline
touches the materials:

1. the literal path,
2. the literal path with a common texture extension appended,
3. a case-insensitive filename search inside the model folder and its
   ``Textures`` / ``spa`` sub-folders,
4. the same search ignoring the referenced sub-directory prefix (rips that
   reference ``textures\\foo.png`` while the file sits in ``Texture\\``).

References that still cannot be decoded are detached from the shader graph --
the socket stays unconnected, so the MMD shader group falls back to its own
diffuse colour instead of magenta -- and reported with the material, the socket
and the original reference string.  Nothing else about the imported node groups
or materials is modified.
"""

import os

import bpy


# Extensions tried when the reference itself has none (or the wrong one).
TEXTURE_EXTENSIONS = (".png", ".tga", ".dds", ".bmp", ".jpg", ".jpeg")
# Texture folder names used by MMD rips, searched case-insensitively.
TEXTURE_SUBDIRECTORIES = ("textures", "texture", "tex", "spa", "toon")


def _repair_mojibake(text):
    """Undo a UTF-8 path that was decoded with a single-byte codec.

    ``è„¸éƒ¨.png`` is ``脸部.png`` read as latin-1.  Only a genuine mojibake
    round-trips: re-encoding to the single-byte codec has to produce valid UTF-8
    again, which ordinary accented filenames (``café.png``) never do.
    """
    if not text or all(ord(char) < 128 for char in text):
        return text
    for codec in ("latin-1", "cp1252"):
        try:
            repaired = text.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError, LookupError):
            continue
        if repaired and repaired != text:
            return repaired
    return text


def decode_reference(value):
    """Return *value* as a decoded filesystem path string.

    PMX name tables are UTF-8 or UTF-16, and every path in a rip contains
    non-ASCII characters.  A reference that reached us as bytes, or that was
    decoded with a single-byte codec (latin-1/cp1252 mojibake), is repaired here
    so the Chinese directory names keep resolving.
    """
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        for codec in ("utf-8", "utf-16-le", "cp932"):
            try:
                return raw.decode(codec)
            except (UnicodeDecodeError, LookupError):
                continue
        return raw.decode("utf-8", "replace")
    return _repair_mojibake(str(value))


def _slashed(value):
    """Normalize ``\\`` / ``/`` separators into a comparable path string."""
    return os.path.normpath(str(value).replace("\\", "/")) if value else ""


def absolute_reference(reference, model_dir):
    """Return *reference* as an absolute path resolved against *model_dir*."""
    normalized = _slashed(reference)
    if not normalized:
        return ""
    drive, _tail = os.path.splitdrive(normalized)
    if drive or normalized.startswith("//"):
        return normalized
    # A rooted-but-driveless reference ("\Textures\foo.png") is relative to the
    # model in every rip that produces it, never to the current drive root.
    return os.path.normpath(os.path.join(model_dir, normalized.lstrip("/\\")))


def texture_search_directories(model_dir):
    """Return the model folder plus its existing texture sub-folders."""
    model_dir = os.path.abspath(model_dir) if model_dir else ""
    result = []
    seen = set()

    def add(path):
        if not path or not os.path.isdir(path):
            return
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            return
        seen.add(key)
        result.append(path)

    add(model_dir)
    try:
        names = sorted(os.listdir(model_dir))
    except OSError:
        names = []
    for hint in TEXTURE_SUBDIRECTORIES:
        for name in names:
            if name.casefold() == hint:
                add(os.path.join(model_dir, name))
    return result


def _match_in_directory(directory, filename):
    """Case-insensitive filename search, tolerant of a changed extension."""
    try:
        names = os.listdir(directory)
    except OSError:
        return None
    key = filename.casefold()
    for name in names:
        if name.casefold() != key:
            continue
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate):
            return candidate
    stem, extension = os.path.splitext(key)
    if not stem:
        return None
    for name in names:
        candidate_stem, candidate_extension = os.path.splitext(name.casefold())
        if candidate_stem != stem:
            continue
        if extension and candidate_extension != extension:
            continue
        if candidate_extension not in TEXTURE_EXTENSIONS:
            continue
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def resolve_texture_reference(reference, model_dir, search_dirs=None):
    """Resolve one texture reference to an existing file.

    Returns ``(path, detail)``.  *path* is an existing file or ``None``;
    *detail* names the resolution step so callers can report fallbacks:
    ``"literal"``, ``"extension .png"``, ``"case-insensitive:Textures"``,
    ``"sub-directory-ignored:spa"``, ``"directory"`` or ``"missing"``.
    """
    model_dir = os.path.abspath(model_dir) if model_dir else os.getcwd()
    text = decode_reference(reference).strip().strip('"')
    if not text:
        return None, "missing"
    directories = (list(search_dirs) if search_dirs is not None
                   else texture_search_directories(model_dir))

    literal_is_directory = False
    literal = absolute_reference(text, model_dir)
    if literal and os.path.isdir(literal):
        literal_is_directory = True
    if literal and os.path.isfile(literal):
        return literal, "literal"
    if literal:
        stem, extension = os.path.splitext(literal)
        for candidate_extension in TEXTURE_EXTENSIONS:
            if extension and extension.casefold() == candidate_extension:
                continue
            candidate = stem + candidate_extension
            if os.path.isfile(candidate):
                return candidate, "extension " + candidate_extension

    normalized = _slashed(text).rstrip("/")
    filename = os.path.basename(normalized)
    referenced_directory = os.path.dirname(normalized)
    if filename:
        for directory in directories:
            found = _match_in_directory(directory, filename)
            if found is None:
                continue
            directory_name = os.path.basename(os.path.normpath(directory))
            if referenced_directory and os.path.normcase(
                    os.path.basename(referenced_directory)) != os.path.normcase(
                        directory_name):
                return found, "sub-directory-ignored:" + directory_name
            return found, "case-insensitive:" + directory_name
    return None, "directory" if literal_is_directory else "missing"


def _pointer(value):
    try:
        return value.as_pointer()
    except (AttributeError, RuntimeError, ReferenceError):
        return id(value)


def _writable_datablock(value):
    """Return whether a Blender ID can be changed by a scene repair.

    Linked IDs and library overrides are not safe mutation targets.  A repair
    may still be able to make a local copy, but callers must not fall through
    to editing the linked node tree when that copy fails.
    """
    if value is None:
        return False
    return (not getattr(value, 'library', None)
            and not getattr(value, 'override_library', None))


def _context_scene(scene=None):
    """Return the requested scene, or the active scene during UI callbacks."""
    if scene is not None:
        return scene
    try:
        return bpy.context.scene
    except Exception:  # noqa: BLE001 - Blender startup/restricted data
        return None


def _scene_repair_state(scene):
    """Return mutable auto-repair state scoped to one Blender scene."""
    key = _pointer(scene)
    state = _SCENE_REPAIR_STATE.get(key)
    # Blender may recycle an RNA pointer after a scene is removed.  Keeping the
    # old attempt budget under that pointer would make a newly-created scene
    # look as though it had already exhausted its repair retries.  Retain the
    # actual scene object as an identity guard and reset stale state on reuse.
    if state is None or state.get("scene") is not scene:
        state = {
            "scene": scene,
            "last_signature": None,
            "last_attempt": 0.0,
            "attempt_count": 0,
        }
        _SCENE_REPAIR_STATE[key] = state
    return state


def _scene_only_object(obj, scene):
    """Return whether *obj* can be changed without affecting another scene.

    Blender objects can be linked into several scenes at once.  A material
    slot on such an object is shared by every link, so changing its node tree
    while repairing one scene would silently edit the other scene as well.
    """
    if obj is None or scene is None:
        return False
    try:
        users = list(getattr(obj, "users_scene", ()) or ())
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        users = []
    return (bool(users) and all(candidate == scene for candidate in users)
            and not getattr(obj, 'library', None)
            and not getattr(obj, 'override_library', None))


def _slot_material(slot):
    # Mesh.materials iterates Material datablocks directly; MaterialSlot
    # collections expose the same value through ``.material``.
    return slot.material if hasattr(slot, 'material') else slot


def _object_materials(obj):
    # Object overrides are the effective render material. Reading Mesh.materials
    # alone misses them and can repair an unused datablock instead.
    slots = getattr(obj, 'material_slots', None)
    if slots is None:
        slots = getattr(getattr(obj, 'data', None), 'materials', ())
    return [_slot_material(slot) for slot in slots]


def _tree_needs_repair(tree, seen=None):
    if tree is None:
        return False
    seen = set() if seen is None else seen
    key = _pointer(tree)
    if key in seen:
        return False
    seen.add(key)
    return any(
        (getattr(node, 'type', '') == 'TEX_IMAGE'
         and node.image is not None
         # The tree is used to decide whether it must be copied before the
         # actual repair.  Materialize here as well: a readable path with a
         # corrupt header otherwise looks usable until node removal, at which
         # point a shared group could already have been edited.
         and not image_is_decodable(node.image, materialize=True))
        or _tree_needs_repair(getattr(node, 'node_tree', None), seen)
        for node in tree.nodes)


def _copy_repair_groups(tree, copies, visited):
    """Separate affected nested groups from other materials/worlds."""
    if tree is None or _pointer(tree) in visited:
        return
    visited.add(_pointer(tree))
    for node in tree.nodes:
        group = getattr(node, 'node_tree', None)
        if group is None or not _tree_needs_repair(group):
            continue
        key = _pointer(group)
        if key not in copies:
            try:
                copied = group.copy()
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                # A linked/read-only node group may refuse to copy.  Leave it
                # untouched; iter_image_nodes will skip the read-only owner
                # instead of mutating a foreign graph.
                continue
            if copied is None or not _writable_datablock(copied):
                continue
            copies[key] = copied
        try:
            node.node_tree = copies[key]
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            # Assignment can fail independently of copy() for linked group
            # nodes.  Do not let one foreign graph abort all scene repairs.
            copies.pop(key, None)
            continue
        _copy_repair_groups(node.node_tree, copies, visited)


def _isolate_shared_scene_materials(scene):
    """Copy shared materials before a scene-scoped repair mutates nodes.

    A material may be used by objects in several scenes even when each object
    itself belongs to only one scene.  Copy those slots for local objects so a
    repair can detach a broken image node without changing the other scene.
    Objects linked into multiple scenes cannot be isolated through a material
    slot alone; they are filtered by :func:`_scene_materials` instead.
    """
    if scene is None:
        return 0
    try:
        local_objects = [obj for obj in list(scene.objects)
                         if _scene_only_object(obj, scene)]
        all_objects = list(bpy.data.objects)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return 0

    local_materials = {}
    for obj in local_objects:
        for material in _object_materials(obj):
            if material is not None and _tree_needs_repair(material.node_tree):
                local_materials[_pointer(material)] = material

    foreign = set()
    for obj in all_objects:
        if _scene_only_object(obj, scene):
            continue
        for material in _object_materials(obj):
            if material is not None:
                key = _pointer(material)
                if key in local_materials:
                    foreign.add(key)

    clones = {}
    changed = 0
    for obj in local_objects:
        for slot in obj.material_slots:
            material = slot.material
            key = _pointer(material) if material is not None else None
            if key not in foreign and _writable_datablock(material):
                continue
            clone = clones.get(key)
            if clone is None:
                try:
                    clone = material.copy()
                except (AttributeError, ReferenceError, RuntimeError, TypeError):
                    # Keep a linked/read-only material untouched.  It is
                    # filtered from the repair walk below when no local copy
                    # can be made.
                    continue
                if clone is None or not _writable_datablock(clone):
                    continue
                clones[key] = clone
            # DATA slots belong to the Mesh, which may itself be shared by a
            # different object. An OBJECT override isolates this slot without
            # changing that shared mesh or another object's material.
            try:
                slot.link = 'OBJECT'
                slot.material = clone
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                continue
            changed += 1

    # Material.copy duplicates the root node tree, but group node trees stay
    # shared. Only copy groups containing unusable images. The same rule applies
    # to world and compositor graphs used by the texture repair.
    copies, visited = {}, set()
    for material in _scene_materials(scene, writable_only=True):
        _copy_repair_groups(material.node_tree, copies, visited)
    world = getattr(scene, 'world', None)
    if world is not None and _tree_needs_repair(world.node_tree):
        if (getattr(world, 'users', 1) > 1
                or not _writable_datablock(world)):
            try:
                copied_world = world.copy()
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                copied_world = None
            if copied_world is not None and _writable_datablock(copied_world):
                try:
                    scene.world = copied_world
                    world = copied_world
                except (AttributeError, ReferenceError, RuntimeError, TypeError):
                    world = None
            else:
                world = None
        if world is not None:
            _copy_repair_groups(world.node_tree, copies, visited)
    scene_tree = getattr(scene, 'node_tree', None)
    if _writable_datablock(scene):
        _copy_repair_groups(scene_tree, copies, visited)
    return changed


def _scene_materials(scene, writable_only=False):
    """Return materials reachable from objects in *scene*.

    Materials and images are file-level datablocks, but a repair is a
    scene-specific operation.  Scanning every material can rewrite an
    unrelated model loaded in another scene.
    """
    if scene is None:
        return list(bpy.data.materials)
    materials = []
    seen = set()
    for obj in list(getattr(scene, "objects", ())):
        # An object linked into several scenes has one material slot and one
        # node tree for all links.  Excluding it keeps scene-scoped repairs
        # from changing an unrelated scene through that shared object.
        if not _scene_only_object(obj, scene):
            continue
        for material in _object_materials(obj):
            if material is None:
                continue
            if writable_only and not _writable_datablock(material):
                continue
            key = _pointer(material)
            if key in seen:
                continue
            seen.add(key)
            materials.append(material)
    return materials


def iter_image_nodes(scene=None):
    """Yield image nodes reachable from the active scene's render graphs."""
    scene = _context_scene(scene)
    seen_trees = set()

    def walk(tree, owner_label):
        if tree is None:
            return
        key = _pointer(tree)
        if key in seen_trees:
            return
        seen_trees.add(key)
        for node in list(getattr(tree, "nodes", ())):
            if getattr(node, "type", "") == "TEX_IMAGE":
                yield owner_label, tree, node
            nested = getattr(node, "node_tree", None)
            if nested is not None:
                yield from walk(nested, owner_label)

    for material in _scene_materials(scene, writable_only=True):
        if getattr(material, "use_nodes", False) and material.node_tree:
            yield from walk(material.node_tree, "material:" + material.name)
    world = getattr(scene, "world", None) if scene is not None else None
    if (world is not None and _writable_datablock(world)
            and getattr(world, "use_nodes", False)) \
            and getattr(world, "node_tree", None):
        yield from walk(world.node_tree, "world:" + world.name)
    if scene is not None:
        scene_tree = getattr(scene, "node_tree", None)
        if scene_tree is not None and _writable_datablock(scene):
            yield from walk(scene_tree, "scene:" + scene.name)


def image_node_uses(scene=None):
    """Map image pointer -> list of ``(owner_label, tree, node)``."""
    uses = {}
    for owner_label, tree, node in iter_image_nodes(scene):
        image = getattr(node, "image", None)
        if image is None:
            continue
        uses.setdefault(_pointer(image), []).append((owner_label, tree, node))
    return uses


def downstream_sockets(tree, node):
    """Return readable ``node.socket`` labels for everything *node* feeds."""
    result = []
    for link in list(getattr(tree, "links", ())):
        if getattr(link, "from_node", None) != node:
            continue
        result.append("%s.%s" % (
            getattr(getattr(link, "to_node", None), "name", "?"),
            getattr(getattr(link, "to_socket", None), "name", "?")))
    return result


def _image_filepath(image):
    original = _placeholder_reference(image)
    if original:
        # A neutralised placeholder has its bogus path cleared, but warnings
        # must still name the reference the PMX actually carried.
        return original
    raw = (getattr(image, "filepath_raw", "") or getattr(image, "filepath", ""))
    return decode_reference(raw).strip()


def _absolute_filepath(image):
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


def _image_dimensions(image):
    try:
        width, height = image.size
        return int(width), int(height)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return 0, 0


def _readable_file(image):
    path = _absolute_filepath(image)
    return bool(path) and os.path.isfile(path)


def image_has_source(image):
    """True when *image* can still produce pixels (packed, buffer, or file).

    ``has_data`` alone is not a usable test: Blender 5.2 reports it as False for
    a file-backed image whose header is readable but whose pixel buffer has not
    been materialized yet. A missing file, a directory used as a texture path,
    and an unreadable file all leave ``size`` at ``(0, 0)`` instead -- that is
    exactly the flat-magenta case.
    """
    if image is None:
        return False
    if _placeholder_reference(image):
        # Generated 1x1 mmd_tools placeholders have has_data=True. Their
        # remembered failed reference is authoritative until repair reloads
        # a real source, even after the bogus filepath has been cleared.
        return False
    packed = getattr(image, "packed_file", None)
    if packed is not None:
        try:
            if bytes(packed.data):
                return True
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass
    width, height = _image_dimensions(image)
    if width <= 0 or height <= 0:
        return False
    if bool(getattr(image, "has_data", False)):
        return True
    if str(getattr(image, "source", "") or "").upper() != "FILE":
        return True
    return _readable_file(image)


def image_is_decodable(image, materialize=False):
    """True when Blender can actually produce pixels for *image*.

    With ``materialize`` the pixel buffer is forced for a wired image, because
    an image left at ``has_data == False`` renders as flat magenta.
    """
    if image is None:
        return False
    if not image_has_source(image):
        if (str(getattr(image, "source", "") or "").upper() == "FILE"
                and _readable_file(image)):
            try:
                image.reload()
            except Exception:  # noqa: BLE001 - Blender raises several types
                return False
        if not image_has_source(image):
            return False
    if bool(getattr(image, "has_data", False)) or not materialize:
        return True
    try:
        return bool(image.pixels[0:4])
    except Exception:  # noqa: BLE001 - Blender raises several types
        return False


def _relative_label(reference, model_dir):
    """Render *reference* relative to the model folder when it lives inside it."""
    if not reference:
        return "<empty filepath>"
    absolute = absolute_reference(reference, model_dir)
    if absolute:
        try:
            relative = os.path.relpath(absolute, os.path.abspath(model_dir))
        except (ValueError, OSError):
            relative = ""
        if relative and not relative.startswith(".."):
            return relative
    return reference


def broken_reason(reference, model_dir):
    """Human readable reason why a texture reference stays unresolvable."""
    if not reference:
        return "has no filepath"
    absolute = absolute_reference(reference, model_dir)
    if absolute and os.path.isdir(absolute):
        return "resolves to the directory %s" % absolute
    if absolute and os.path.isfile(absolute):
        return "exists but Blender cannot decode it"
    return "is missing on disk"


def repair_imported_textures(model_dir, verbose=True, scene=None):
    """Resolve every imported texture reference and detach what stays broken.

    Returns a summary dictionary with ``already_ok``, ``resolved``,
    ``fallbacks``, ``missing``, ``detached`` and ``removed_images`` entries.
    """
    scene = _context_scene(scene)
    # Material/node datablocks are global to the .blend.  Isolate local slots
    # before collecting image nodes so a repair in one scene cannot detach a
    # node still used by another scene.
    _isolate_shared_scene_materials(scene)
    model_dir = os.path.abspath(model_dir) if model_dir else os.getcwd()
    search_dirs = texture_search_directories(model_dir)
    summary = {
        "model_dir": model_dir,
        "already_ok": [],
        "resolved": [],
        "fallbacks": [],
        "missing": [],
        "detached": 0,
        "removed_images": 0,
    }
    uses = image_node_uses(scene)
    candidate_images = set(uses)
    broken = []

    for image in list(bpy.data.images):
        pointer = _pointer(image)
        if pointer not in candidate_images:
            continue
        wired = uses.get(pointer, ())
        reference = _image_filepath(image)
        if not reference and not wired:
            continue  # e.g. Render Result: not a texture, not wired.
        if image_is_decodable(image, materialize=bool(wired)):
            # Packed/generated/painted buffers are already valid source pixels.
            # A same-named file next to another model must not replace them.
            summary["already_ok"].append(image.name)
            continue

        resolved = None
        detail = None
        if reference:
            literal = absolute_reference(reference, model_dir)
            if literal and os.path.isfile(literal):
                resolved, detail = literal, "literal"
            else:
                resolved, detail = resolve_texture_reference(
                    reference, model_dir, search_dirs)
        changed = False
        if resolved is not None:
            if image.users > len(wired):
                # Separate image buffers as well as the node trees: rewriting a
                # shared filepath/source otherwise retargets the other scene.
                remembered_reference = _placeholder_reference(image)
                try:
                    copied_image = image.copy()
                except (AttributeError, ReferenceError, RuntimeError, TypeError):
                    # A linked/read-only image cannot be separated safely.  Keep
                    # the foreign datablock untouched and let this local use be
                    # handled by the unresolved-node path below.
                    resolved = None
                    copied_image = None
                if copied_image is None:
                    # Blender normally raises on a read-only datablock, but
                    # wrappers and test doubles may return ``None`` instead.
                    # Treat both forms identically; otherwise the code below
                    # would continue with the original shared image and rewrite
                    # its filepath for this scene.
                    resolved = None
                if copied_image is not None:
                    image = copied_image
                    if remembered_reference:
                        # ``Image.copy()`` does not copy this Python-side
                        # marker.  Without transferring it, a generated 1x1
                        # mmd_tools placeholder becomes indistinguishable from
                        # a real image after isolation.
                        _remember_placeholder(image, remembered_reference)
                    pointer = _pointer(image)
            if image is not None and resolved is not None:
                for _owner, _tree, node in wired:
                    node.image = image
                try:
                    image.filepath_raw = resolved
                    if str(getattr(image, "source", "") or "").upper() != "FILE":
                        image.source = "FILE"
                    # A broken image can already remember the exact path that
                    # was just found (for example, a placeholder whose path
                    # was cleared by the load guard).  Reload every resolved
                    # candidate instead of using path equality as a proxy for
                    # successful pixel loading.
                    image.reload()
                    changed = True
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    changed = False
                else:
                    _PLACEHOLDER_REFERENCES.pop(pointer, None)

        if image_is_decodable(image, materialize=bool(wired)):
            label = _relative_label(reference, model_dir)
            if not changed:
                summary["already_ok"].append(image.name)
            elif detail in (None, "", "literal"):
                summary["resolved"].append(
                    {"image": image.name, "reference": label, "path": resolved})
                if verbose:
                    print("[GEM2 texture] resolved %s -> %s"
                          % (label, resolved))
            else:
                summary["fallbacks"].append({
                    "image": image.name, "reference": label,
                    "path": resolved, "detail": detail})
                if verbose:
                    print("[GEM2 texture] resolved %s -> %s (fallback %s)"
                          % (label, resolved, detail))
            continue

        broken.append((image, pointer, wired, reference))

    removed_nodes = set()
    for image, pointer, wired, reference in broken:
        label = _relative_label(reference, model_dir)
        reason = broken_reason(reference, model_dir)
        if not wired:
            summary["missing"].append({
                "image": image.name, "reference": label, "reason": reason,
                "owner": "", "sockets": []})
            if verbose:
                print("[GEM2 texture] WARNING: image %r (%s) %s; no material "
                      "uses it" % (image.name, label, reason))
            continue
        for owner_label, tree, node in wired:
            node_key = (_pointer(tree), _pointer(node))
            if node_key in removed_nodes:
                continue
            removed_nodes.add(node_key)
            sockets = downstream_sockets(tree, node)
            summary["missing"].append({
                "image": image.name, "reference": label, "reason": reason,
                "owner": owner_label, "sockets": sockets})
            if verbose:
                print("[GEM2 texture] WARNING %s socket %s: texture reference "
                      "%s %s -> socket left unconnected"
                      % (owner_label, ", ".join(sockets) or "<unlinked>",
                         label, reason))
            try:
                tree.nodes.remove(node)
                summary["detached"] += 1
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                pass

    if broken:
        # Unresolvable datablocks must not survive the import: a directory path or
        # a missing file can never be decoded, and leaving it wired renders the
        # material flat magenta. Detaching the node keeps the socket unconnected
        # so the MMD shader falls back to its own diffuse colour.
        still_used = set(image_node_uses(scene)) if removed_nodes else set()
        for image, pointer, _wired, _reference in broken:
            if pointer in still_used:
                continue
            if int(getattr(image, "users", 0) or 0) > 0:
                continue
            try:
                bpy.data.images.remove(image)
                summary["removed_images"] += 1
            except (AttributeError, ReferenceError, RuntimeError):
                pass
            else:
                _PLACEHOLDER_REFERENCES.pop(pointer, None)

    if verbose:
        print("[GEM2 texture] %s: %d usable, %d recovered by fallback, "
              "%d resolved, %d unresolvable (detached nodes: %d, removed "
              "images: %d)" % (
                  os.path.basename(model_dir.rstrip("\\/")) or model_dir,
                  len(summary["already_ok"]), len(summary["fallbacks"]),
                  len(summary["resolved"]), len(summary["missing"]),
                  summary["detached"], summary["removed_images"]))
    return summary


# ---------------------------------------------------------------------------
# Unconditional repair
#
# ``repair_imported_textures`` above only helps when it is *called*, and the
# original call site was inside this add-on's own ``import_pmx`` helper.  A PMX
# that entered the scene any other way -- ``mmd_tools`` File > Import, a
# drag-and-drop, a script, ``mmd_tools``' own re-import -- kept its magenta
# materials, because nothing ever ran the repair.
#
# Everything from here down makes the repair unconditional without touching the
# third-party extension on disk:
#
# * ``_load_image`` in ``mmd_tools.core.material`` is wrapped in memory, so the
#   1x1 ``bpy.data.images.new(...)`` placeholder whose ``filepath`` is a
#   *directory* (``...\Textures``, ``...\spa``) is replaced by an image with no
#   path at all.  That placeholder is the actual magenta source: it keeps a
#   non-zero ``size`` (1,1), so it survives every "does this image have data"
#   test while Blender refuses to sample it.
# * A one-shot ``depsgraph_update_post`` guard notices a freshly imported MMD
#   root (``object.mmd_type == "ROOT"``, which only ``mmd_tools`` creates) and
#   runs the repair on the current scene after the import settles.
# * A manual operator lets the user repair the scene at any time.
#
# Every entry point is guarded, idempotent and reversible: nothing here raises,
# nothing disconnects a texture that resolved, and the whole mechanism can be
# removed with ``uninstall_texture_guard()``.

import time

import bpy
from bpy.app.handlers import persistent

_ORIGINAL_LOAD_IMAGE = None
_LOAD_IMAGE_OWNER = None
_PATCH_ACTIVE = False
_DEGRAPH_HANDLER = None
_LOAD_POST_HANDLER = None
_RETRY_TIMER = None
_INSTALLED = False

# A repair may only run once per distinct "this scene is broken" signature, so a
# handler can never start a repair loop.
_LAST_SIGNATURE = None
# Wall-clock debounce: the depsgraph fires many times per import.
_LAST_ATTEMPT = 0.0
_ATTEMPT_DEBOUNCE_SECONDS = 0.5
# Absolute ceiling for one scene/session signature, as a belt-and-braces stop.
_MAX_ATTEMPTS = 40
_ATTEMPT_COUNT = 0
_PENDING_MODEL_DIR = ""
_PENDING_SCENE = None
# The timer itself is process-global, but the repair budget and last signature
# belong to each scene. A failed MMD import in one scene must not suppress a
# later import in another scene.
_SCENE_REPAIR_STATE = {}
# Imports can settle in more than one scene before Blender services the timer.
# Keep one request per scene and drain the queue in one callback.
_PENDING_REQUESTS = {}
# A repair is re-entrant only for the scene currently being repaired.  Keeping
# this as a process-wide boolean made an import in scene B disappear whenever a
# scene A repair happened to trigger a depsgraph update at the same time.
_FIXING_SCENES = set()
_FIXING = False  # compatibility/diagnostic view: whether any scene is fixing
# image pointer -> the PMX reference that produced a neutralised placeholder.
# Cleared of a bogus directory path, such an image can no longer report what it
# was supposed to be, so the reference is remembered for the warnings.
_PLACEHOLDER_REFERENCES = {}


def _placeholder_reference(image):
    """Return a remembered PMX reference only for the same Image identity.

    RNA pointers are allocator handles, not durable identities.  After an
    image is removed Blender can reuse its pointer for a later import; a plain
    ``pointer -> string`` map would then classify an unrelated image as the old
    neutralised placeholder.  Keep the original Python RNA object beside the
    pointer and invalidate a reused handle before it reaches repair logic.
    """
    if image is None:
        return ''
    pointer = _pointer(image)
    record = _PLACEHOLDER_REFERENCES.get(pointer)
    if record is None:
        return ''
    if isinstance(record, tuple) and len(record) == 2:
        owner, reference = record
        if owner is image:
            return str(reference or '')
    elif isinstance(record, dict):
        if record.get('image') is image:
            return str(record.get('reference') or '')
    # Drop stale entries immediately.  This also keeps pointer reuse from
    # accumulating records across repeated imports in a long Blender session.
    _PLACEHOLDER_REFERENCES.pop(pointer, None)
    return ''


def _remember_placeholder(image, reference):
    if image is None:
        return
    _PLACEHOLDER_REFERENCES[_pointer(image)] = (image, str(reference or ''))


def texture_guard_available():
    """True when the in-memory ``mmd_tools`` placeholder patch is installed."""
    return _PATCH_ACTIVE


def _load_module(module_name):
    try:
        return __import__(module_name, fromlist=["*"])
    except Exception:  # noqa: BLE001 - ImportError, RuntimeError, ...
        return None


def _reason_string(function):
    """Return the module-level function a bound method came from, or None."""
    target = getattr(function, "__func__", None)
    if target is None or not hasattr(target, "__code__"):
        return None
    module = _load_module(getattr(target, "__module__", "") or "")
    if module is None:
        return None
    if getattr(module, getattr(target, "__name__", ""), None) is target:
        return target
    return None


def _neutralise_placeholder(image):
    """Clear a bogus path that makes Blender sample flat magenta.

    Two shapes of bad image come out of a broken texture reference, and both
    must be handled:

    * Blender's own ``bpy.data.images.load`` does not raise for a *directory*
      on Windows -- it returns an image with ``size == (0, 0)`` whose
      ``filepath`` is that directory.  This is what really happens for the
      ``Textures`` / ``spa`` entries in the PMX that motivated this fix.
    * When the load does raise, ``mmd_tools`` builds a 1x1
      ``bpy.data.images.new(...)`` and assigns the reference to
      ``filepath``.  That image reports ``size == (1, 1)`` and
      ``has_data == True`` while having no pixels, so it survives every
      "does this image have data" test.

    Clearing the path in both cases makes the image behave like the empty
    placeholder it really is: the repair then detaches the node and deletes the
    datablock, and the MMD shader falls back to its own diffuse colour.
    """
    try:
        try:
            size = (int(image.size[0]), int(image.size[1]))
        except (AttributeError, IndexError, TypeError, ValueError):
            return image
        if size[0] > 0 and size[1] > 0 and size != (1, 1):
            return image
        packed = getattr(image, "packed_file", None)
        if packed is not None:
            try:
                if bytes(packed.data):
                    return image
            except (AttributeError, TypeError, ValueError, RuntimeError):
                pass
        raw = getattr(image, "filepath_raw", "") or ""
        if not raw:
            return image
        try:
            absolute = bpy.path.abspath(raw)
        except Exception:  # noqa: BLE001
            absolute = raw
        # A failed ``mmd_tools`` load is commonly represented by a generated
        # 1x1 image with the original path copied onto ``filepath_raw``.  It
        # has ``has_data == True`` despite containing no source pixels, so a
        # directory-only check lets the bad path survive and the material
        # renders magenta.  A real 1x1 file (or packed image) is valid and is
        # deliberately preserved here.
        if size == (1, 1):
            if os.path.isfile(absolute):
                return image
        elif not os.path.isdir(absolute):
            return image
        # Remember what the reference was; clearing the path is the actual fix,
        # but the warnings must still name the original PMX reference.
        _remember_placeholder(image, decode_reference(raw).strip())
        image.filepath_raw = ""
        print("[GEM2 texture] unusable texture reference %r neutralised "
              "(image size %s, no pixels; %s created it)" % (
                  raw, size, "mmd_tools" if size == (1, 1) else "Blender"))
    except Exception as error:  # noqa: BLE001 - never break an import
        print("[GEM2 texture] placeholder inspection skipped: %r" % (error,))
    return image


def _safe_load_image(original, arguments, kwargs):
    """Call the stock ``_load_image``, then neutralise an unusable result."""
    image = original(*arguments, **kwargs)
    if image is None:
        return image
    return _neutralise_placeholder(image)


def install_load_image_patch():
    """Patch ``FnMaterial._load_image`` in memory.  Returns True on success."""
    global _ORIGINAL_LOAD_IMAGE, _LOAD_IMAGE_OWNER, _PATCH_ACTIVE

    if _PATCH_ACTIVE:
        return True
    for module_name in ("bl_ext.blender_org.mmd_tools.core.material",
                        "mmd_tools.core.material"):
        module = _load_module(module_name)
        owner = getattr(module, "FnMaterial", None) if module else None
        original = getattr(owner, "_load_image", None) if owner else None
        if not callable(original) or not hasattr(original, "__code__"):
            continue
        _ORIGINAL_LOAD_IMAGE = original
        _LOAD_IMAGE_OWNER = owner

        def patched(self, filepath, _original=original):
            return _safe_load_image(_original, (self, filepath), {})

        patched.__name__ = "_load_image"
        patched.__doc__ = original.__doc__
        patched.__module__ = original.__module__
        patched.gem2_texture_guard = True
        owner._load_image = patched
        _PATCH_ACTIVE = True
        print("[GEM2 texture] mmd_tools placeholder patch installed in %s"
              % module_name)
        return True
    return False


def uninstall_load_image_patch():
    """Restore the stock ``_load_image``.  Safe to call at any time."""
    global _PATCH_ACTIVE
    if not _PATCH_ACTIVE or _LOAD_IMAGE_OWNER is None:
        return False
    try:
        current = getattr(_LOAD_IMAGE_OWNER, "_load_image", None)
        if getattr(current, "gem2_texture_guard", False):
            _LOAD_IMAGE_OWNER._load_image = _ORIGINAL_LOAD_IMAGE
    except Exception:  # noqa: BLE001
        return False
    _PATCH_ACTIVE = False
    return True


# --- broken-state detection -------------------------------------------------

def _mmd_root_present(scene=None):
    try:
        scene = _context_scene(scene)
        objects = list(getattr(scene, "objects", ())) if scene is not None \
            else list(bpy.data.objects)
    except Exception:  # noqa: BLE001 - RestrictedData during startup
        return False
    for obj in objects:
        try:
            if getattr(obj, "mmd_type", "NONE") == "ROOT":
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def broken_texture_signature(unique=True, scene=None):
    """Describe every *wired* texture node that cannot produce pixels.

    Only images a material graph actually uses count: an unused datablock
    (Blender's own ``Viewer Node``, a leftover orphan) never renders magenta, and
    counting it would make the guard retry forever on a healthy scene.

    Returns a tuple of ``(image pointer, image name, reference)`` entries; an
    empty tuple means nothing is broken.  With ``unique=False`` the owning tree
    and node pointers are included, so two states that differ only in *which*
    material wires the broken image produce different signatures.
    """
    uses = image_node_uses(scene)
    entries = []
    for image in list(bpy.data.images):
        pointer = _pointer(image)
        wired = uses.get(pointer, ())
        if not wired:
            continue
        if image_is_decodable(image, materialize=False):
            continue
        try:
            name = image.name
            reference = _image_filepath(image)
        except Exception:  # noqa: BLE001 - a doomed datablock
            continue
        if unique:
            entries.append((pointer, name, reference))
            continue
        for _owner_label, tree, node in wired:
            entries.append((pointer, _pointer(tree), _pointer(node),
                            name, reference))
    return tuple(sorted(entries, key=lambda item: str(item)))


def scene_model_dir(scene=None):
    """Best-effort model folder for the current scene, for ANY import path.

    Resolution order:

    1. an already-loaded image that lives next to the model -- this works even
       for an import that never went through this add-on, because a working
       neighbour texture proves where the model folder is;
    2. ``mowas2_props.pmx_path``, recorded when the user used this add-on;
    3. the current working directory (folder-relative fallbacks are lost, but
       every unresolvable reference is still detached, which is the whole point).
    """
    scene = _context_scene(scene)
    used_images = set(image_node_uses(scene))
    # 1. an existing texture next to the model.  A texture inside ``Textures``
    #    or ``spa`` proves where that *folder* is, not where the model is, so
    #    such a folder is replaced by its parent -- the PMX itself and the other
    #    texture folder both live there.
    folders = {}
    for image in list(bpy.data.images):
        if _pointer(image) not in used_images:
            continue
        absolute = _absolute_filepath(image)
        if not absolute or not os.path.isfile(absolute):
            continue
        folder = os.path.dirname(absolute)
        if not folder:
            continue
        if os.path.basename(os.path.normpath(folder)).casefold() in \
                TEXTURE_SUBDIRECTORIES:
            parent = os.path.dirname(os.path.normpath(folder))
            if parent and os.path.isdir(parent):
                folder = parent
        key = os.path.normcase(os.path.abspath(folder))
        folders[key] = folder
    ranked = sorted(folders.values(),
                    key=lambda path: (os.path.basename(
                        os.path.normpath(path)).casefold()
                        in TEXTURE_SUBDIRECTORIES, len(path)))
    if ranked:
        return ranked[0]

    # 2. the PMX recorded by this add-on.
    try:
        scene = scene or bpy.context.scene
    except Exception:  # noqa: BLE001 - RestrictedData during startup
        scene = None
    props = getattr(scene, "mowas2_props", None) if scene else None
    value = str(getattr(props, "pmx_path", "") or "") if props else ""
    if value:
        try:
            value = bpy.path.abspath(value)
        except Exception:  # noqa: BLE001
            pass
        folder = os.path.dirname(value)
        if folder and os.path.isdir(folder):
            return folder

    # 3. last resort.
    return os.getcwd()


# --- the entry points -------------------------------------------------------

def fix_scene_textures(verbose=True, model_dir=None, force=False, scene=None):
    """Repair the CURRENT scene, whatever imported it.  Never raises.

    Returns the ``repair_imported_textures`` summary (possibly empty).
    """
    global _LAST_SIGNATURE, _LAST_ATTEMPT, _ATTEMPT_COUNT, _FIXING

    scene = _context_scene(scene)
    state = _scene_repair_state(scene)
    scene_key = _pointer(scene)

    if scene_key in _FIXING_SCENES:
        return {"model_dir": "", "already_ok": [], "resolved": [],
                "fallbacks": [], "missing": [], "detached": 0,
                "removed_images": 0, "skipped": "repair already running"}
    if not force:
        broken = broken_texture_signature(scene=scene)
        signature = (_pointer(scene), broken)
        if not broken:
            state["last_signature"] = None
            _LAST_SIGNATURE = None
            return {"model_dir": "", "already_ok": [], "resolved": [],
                    "fallbacks": [], "missing": [], "detached": 0,
                    "removed_images": 0, "skipped": "scene is clean"}
        if signature == state["last_signature"]:
            return {"model_dir": "", "already_ok": [], "resolved": [],
                    "fallbacks": [], "missing": [], "detached": 0,
                    "removed_images": 0, "skipped": "already repaired"}
        state["last_signature"] = signature
        state["last_attempt"] = time.monotonic()
        state["attempt_count"] += 1
    else:
        state["attempt_count"] += 1

    # Keep the historical module-level fields as a diagnostic view of the most
    # recently processed scene; scheduling decisions below use the scoped state.
    _LAST_SIGNATURE = state["last_signature"]
    _LAST_ATTEMPT = state["last_attempt"]
    _ATTEMPT_COUNT = sum(item["attempt_count"]
                         for item in _SCENE_REPAIR_STATE.values())

    target = model_dir or scene_model_dir(scene)
    _FIXING_SCENES.add(scene_key)
    _FIXING = True
    try:
        return repair_imported_textures(target, verbose=verbose, scene=scene)
    except Exception as error:  # noqa: BLE001 - a texture fix must never raise
        print("[GEM2 texture] repair skipped: %r" % (error,))
        return {"model_dir": target, "already_ok": [], "resolved": [],
                "fallbacks": [], "missing": [], "detached": 0,
                "removed_images": 0, "error": repr(error)}
    finally:
        _FIXING_SCENES.discard(scene_key)
        _FIXING = bool(_FIXING_SCENES)


def _deferred_fix():
    """Timer callback: run shortly after an import so links settle first."""
    global _RETRY_TIMER, _PENDING_MODEL_DIR, _PENDING_SCENE
    _RETRY_TIMER = None
    requests = list(_PENDING_REQUESTS.values())
    _PENDING_REQUESTS.clear()
    # Keep these fields meaningful for old diagnostics and callers that inspect
    # the pending request while a timer is active.
    model_dir = _PENDING_MODEL_DIR or None
    scene = _PENDING_SCENE
    _PENDING_MODEL_DIR = ""
    _PENDING_SCENE = None
    if not requests and scene is not None:
        requests = [(scene, model_dir or "")]
    for request_scene, request_dir in requests:
        try:
            # The scene/setting can change between scheduling and the timer.
            # Never substitute the UI scene for a deleted request's owner.
            if (not _repair_scene_alive(request_scene)
                    or not _auto_fix_enabled(request_scene)):
                continue
            fix_scene_textures(verbose=True, model_dir=request_dir or None,
                               scene=request_scene)
        except Exception as error:  # noqa: BLE001 - keep other queued scenes runnable
            print('[GEM2 texture] deferred repair skipped: %r' % (error,))
    return None


def _repair_scene_alive(scene):
    try:
        return scene is not None and bpy.data.scenes.get(scene.name) is scene
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _auto_fix_enabled(scene=None):
    scene = _context_scene(scene)
    try:
        props = getattr(scene, "mowas2_props", None)
    except Exception:  # noqa: BLE001
        return True
    if props is None:
        return True
    return bool(getattr(props, "auto_fix_textures", True))


def _arm_deferred_fix(delay=0.15, reason="auto-repair triggered (MMD import "
                                            "detected)", scene=None):
    """Schedule one repair.  Never blocks, never runs twice concurrently."""
    global _RETRY_TIMER, _PENDING_MODEL_DIR, _PENDING_SCENE

    scene = _context_scene(scene)
    if not _auto_fix_enabled(scene):
        return False
    if reason:
        print("[GEM2 texture] " + reason)
    # Resolve this scene's path independently; a previous scene's queued
    # directory must never become the fallback for the current one.
    model_dir = ""
    try:
        props = getattr(scene, "mowas2_props", None)
    except Exception:  # noqa: BLE001
        props = None
    if not model_dir and props is not None and getattr(props, "pmx_path", ""):
        try:
            model_dir = os.path.dirname(bpy.path.abspath(str(props.pmx_path)))
        except Exception:  # noqa: BLE001
            model_dir = ""
    model_dir = model_dir or ""
    _PENDING_MODEL_DIR = model_dir
    _PENDING_SCENE = scene
    _PENDING_REQUESTS[_pointer(scene)] = (scene, model_dir)

    # A timer is already scheduled; the request above will be drained by that
    # callback instead of being silently dropped as it was before.
    if _RETRY_TIMER is not None:
        # Non-persistent timers disappear on file load. A retained Python token
        # is not evidence that Blender will ever execute its callback.
        if bpy.app.timers.is_registered(_RETRY_TIMER):
            return True
        _RETRY_TIMER = None

    try:
        # ``bpy.app.timers`` lets the import finish wiring links before the
        # repair runs; doing the work inside the depsgraph handler is not safe.
        # Blender's register() intentionally returns None.  Keep the callback
        # as the ownership token instead of treating that normal return value
        # as a registration failure.
        if bpy.app.background:
            raise RuntimeError("background timer unavailable")
        bpy.app.timers.register(_deferred_fix, first_interval=delay)
    except Exception as error:  # noqa: BLE001
        # Background Blender has no event loop for an import callback.  Repair
        # inline there; foreground Blender keeps the deferred timer above.
        print("[GEM2 texture] timer unavailable (%r); repairing inline" % (error,))
        _PENDING_MODEL_DIR = ""
        _PENDING_SCENE = None
        _PENDING_REQUESTS.pop(_pointer(scene), None)
        fix_scene_textures(verbose=True, model_dir=model_dir or None,
                           scene=scene)
        return True
    _RETRY_TIMER = _deferred_fix
    return True


@persistent
def _depsgraph_post_handler(scene, depsgraph=None):
    """One-shot guard: repair once an MMD import has landed in the scene."""
    try:
        if (not _INSTALLED or _pointer(scene) in _FIXING_SCENES
                or not _auto_fix_enabled(scene)):
            return
        state = _scene_repair_state(scene)
        if state["attempt_count"] >= _MAX_ATTEMPTS:
            return
        if (time.monotonic() - state["last_attempt"]
                < _ATTEMPT_DEBOUNCE_SECONDS):
            return
        if not _mmd_root_present(scene):
            return
        if not broken_texture_signature(scene=scene):
            return  # already clean; this is the common, cheap case
        _arm_deferred_fix(
            delay=0.15,
            reason="" if _RETRY_TIMER is not None else None,
            scene=scene)
    except Exception as error:  # noqa: BLE001 - handlers must not raise
        print("[GEM2 texture] auto-trigger skipped: %r" % (error,))


def _clear_texture_runtime():
    """Clear only this guard's file-scoped runtime and owned pending timer."""
    global _RETRY_TIMER, _LAST_SIGNATURE, _LAST_ATTEMPT, _ATTEMPT_COUNT, _FIXING
    global _PENDING_MODEL_DIR, _PENDING_SCENE
    if _RETRY_TIMER is not None:
        try:
            if bpy.app.timers.is_registered(_RETRY_TIMER):
                bpy.app.timers.unregister(_RETRY_TIMER)
        except (ValueError, RuntimeError):
            pass
    _RETRY_TIMER = None
    _PENDING_MODEL_DIR = ''
    _PENDING_SCENE = None
    _PENDING_REQUESTS.clear()
    _SCENE_REPAIR_STATE.clear()
    _LAST_SIGNATURE = None
    _LAST_ATTEMPT = 0.0
    _ATTEMPT_COUNT = 0
    _FIXING_SCENES.clear()
    _FIXING = False
    _PLACEHOLDER_REFERENCES.clear()


@persistent
def _texture_load_post_handler(_unused):
    if _INSTALLED:
        # The persistent depsgraph callback outlives every Scene/Image loaded
        # here, whereas its timer and remembered RNA identities do not.
        _clear_texture_runtime()


def install_texture_guard():
    """Install the placeholder patch and the import auto-trigger.  Idempotent."""
    global _DEGRAPH_HANDLER, _LOAD_POST_HANDLER, _INSTALLED

    if _INSTALLED:
        return True
    install_load_image_patch()
    if _DEGRAPH_HANDLER is None:
        _DEGRAPH_HANDLER = _depsgraph_post_handler
        if _DEGRAPH_HANDLER not in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.append(_DEGRAPH_HANDLER)
    if _LOAD_POST_HANDLER is None:
        _LOAD_POST_HANDLER = _texture_load_post_handler
        if _LOAD_POST_HANDLER not in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.append(_LOAD_POST_HANDLER)
    _INSTALLED = True
    return True


def uninstall_texture_guard():
    """Remove the handler, the pending timer and the patch.  Idempotent."""
    global _DEGRAPH_HANDLER, _LOAD_POST_HANDLER, _INSTALLED

    _INSTALLED = False
    for handlers, name in ((bpy.app.handlers.depsgraph_update_post, '_depsgraph_post_handler'),
                           (bpy.app.handlers.load_post, '_texture_load_post_handler')):
        for callback in list(handlers):
            if (getattr(callback, '__module__', None) == __name__
                    and getattr(callback, '__name__', None) == name):
                handlers.remove(callback)
    _DEGRAPH_HANDLER = None
    _LOAD_POST_HANDLER = None
    _clear_texture_runtime()
    uninstall_load_image_patch()
    return True
