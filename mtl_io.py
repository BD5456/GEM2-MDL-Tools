"""
MTL material file parser and writer for GEM2 engine.
Supports {material simple} and {material bump} variants.
"""
import os
import hashlib
import json
from array import array
import bpy
from .i18n import _
from .export_files import filesystem_path
from .mtl_source import (texture_read_token, decode_mtl_bytes, hash_file, image_signature, import_signature,
                         material_blend_mode, parse_mtl_bytes)
from .texture_export import image_reference_stem, resolve_material_image

TEXTURE_EXTENSIONS = ['.dds', '.DDS', '.tga', '.TGA', '.png', '.PNG',
                      '.jpg', '.JPG', '.jpeg', '.JPEG', '.bmp', '.BMP',
                      '.ctm', '.ebm', '.tex', '.tif', '.TIF', '.tiff', '.TIFF']
TOON_SHADER_WORKSHOP_ID = '3565678181'
TOON_SHADER_ROOT_CANDIDATES = (
    r'D:\SteamLibrary\steamapps\workshop\content\400750\3565678181',
    r'C:\Program Files (x86)\Steam\steamapps\workshop\content\400750\3565678181',
)
_IMPORT_IMAGE_STATE_COMPONENT_LIMIT = 1024 * 1024
IMPORT_GRAPH_REVISION = 3


def _find_texture_root(start_dir):
    """从给定目录向上逐级查找 mod 的 resource/texture 根目录。

    MOWAS2 的贴图按约定放在 <mod>/resource/texture/common/ 下，
    而 .ply/.mtl 通常在 <mod>/resource/entity/... 下。
    返回 ('<mod>/resource/texture', '<mod>/resource/texture/common') 或 (None, None)。
    """
    d = os.path.abspath(start_dir)
    for _ in range(12):
        texture_dir = os.path.join(d, 'resource', 'texture')
        common_dir = os.path.join(texture_dir, 'common')
        # Mods can place custom maps directly beneath resource/texture and
        # provide no common directory. Do not skip that nearer owning mod in
        # favor of an unrelated parent/game texture root.
        if os.path.isdir(texture_dir):
            return texture_dir, common_dir
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None, None


def _find_game_texture_root():
    """尝试从 .gem2_paths.json 的 import 路径推导游戏 texture 根。"""
    try:
        from .core import get_paths
        imp = get_paths().get('import') or ''
        if imp and os.path.isdir(imp):
            texture_dir, common_dir = _find_texture_root(imp)
            if common_dir:
                return texture_dir, common_dir
    except Exception:
        pass
    return None, None


def _find_toon_texture_root():
    """查找可选 Toon Shader Workshop 的 $/dummyTex 与 $/envmap 根。"""
    candidates = []
    env_root = os.environ.get('GOH_TOON_SHADER_ROOT')
    if env_root:
        candidates.append(env_root)
    candidates.extend(TOON_SHADER_ROOT_CANDIDATES)
    try:
        from .core import get_paths
        configured = [get_paths().get(key) or '' for key in ('import', 'export')]
    except Exception:
        configured = []
    for start in configured:
        current = os.path.abspath(start) if start else ''
        for _ in range(15):
            if os.path.basename(current).casefold() == 'steamapps':
                candidates.append(os.path.join(
                    current, 'workshop', 'content', '400750',
                    TOON_SHADER_WORKSHOP_ID))
                break
            parent = os.path.dirname(current)
            if not current or parent == current:
                break
            current = parent
    seen = set()
    for candidate in candidates:
        common = os.path.join(os.path.abspath(candidate),
                              'resource', 'texture', 'common')
        key = os.path.normcase(common)
        if key in seen:
            continue
        seen.add(key)
        if (os.path.isfile(os.path.join(common, 'dummyTex', 'normal.dds')) and
                os.path.isfile(os.path.join(common, 'dummyTex', 'black.dds')) and
                os.path.isfile(os.path.join(common, 'envmap', 'env.dds'))):
            return common
    return None


def _search_texture_file(tex_name, search_dirs, prefer_dirs=None, *, exact=False):
    """在多个搜索根下查找贴图文件。

    tex_name 可能的形式：
      - 纯文件名:        "power_sabre_dif"
      - 相对路径:        "_w40/_weapon/power_sabre_dif"
      - $ 前缀路径:      "$/_w40/_weapon/power_sabre_dif"
      - $ + 特殊子目录:  "$/[nrm]/w40/power_sabre_nrm"
    """
    if not tex_name:
        return None

    name = tex_name.strip()
    is_dollar = name.startswith('$')
    if is_dollar:
        name = name[1:].lstrip('/\\')
    # 归一化斜杠
    name = name.replace('\\', '/')
    basename = os.path.basename(name)
    dirpart = os.path.dirname(name)

    existing_extension = os.path.splitext(name)[1].casefold()
    suffixes = ('',) if existing_extension in {
        extension.casefold() for extension in TEXTURE_EXTENSIONS
    } else TEXTURE_EXTENSIONS
    for ext in suffixes:
        # 1) 优先: 精确路径 + 扩展名
        for base in search_dirs:
            cand = os.path.join(base, name + ext)
            if os.path.isfile(filesystem_path(cand)):
                return cand
        # Secondary shader slots must not adopt an unrelated basename when a
        # qualified cubemap/lightmap path is missing.
        if not exact:
            # 2) 仅文件名 (搜索根直接命中, 如 common/<name>.dds)
            for base in search_dirs:
                cand = os.path.join(base, basename + ext)
                if os.path.isfile(filesystem_path(cand)):
                    return cand
        # 3) 仅目录部分 + 扩展名
        if dirpart:
            for base in search_dirs:
                cand = os.path.join(base, dirpart, basename + ext)
                if os.path.isfile(filesystem_path(cand)):
                    return cand

    # GOH ships base-game textures inside ZIP-compatible PAK archives. Resolve
    # only the requested member into the local cache instead of unpacking PAKs.
    try:
        from .pak_io import resolve_packed_texture
        return resolve_packed_texture(tex_name, search_dirs)
    except Exception as exc:
        print('[PAK] texture lookup failed for %s: %s' % (tex_name, exc))
        return None


def _collect_search_dirs(mtl_path, base_dir):
    """收集所有候选贴图搜索根目录。"""
    dirs = []
    seen = set()

    def _add(d):
        d = os.path.abspath(d)
        if os.path.isdir(filesystem_path(d)) and d not in seen:
            seen.add(d)
            dirs.append(d)

    # 1) .ply 同目录
    _add(base_dir)
    # 2) .mtl 同目录
    _add(os.path.dirname(os.path.abspath(mtl_path)))
    # 3) mod 的 resource/texture (向上推断)
    for start in (base_dir, os.path.dirname(os.path.abspath(mtl_path))):
        tex_root, common = _find_texture_root(start)
        if tex_root:
            _add(tex_root)
            _add(common)
    # 4) 游戏 mod 全局扫描到的 resource/texture/common
    tex_root2, common2 = _find_game_texture_root()
    if tex_root2:
        _add(tex_root2)
        _add(common2)
    # Optional external dependency used by the Toon Shader material contract.
    toon_common = _find_toon_texture_root()
    if toon_common:
        _add(toon_common)
    return dirs


def _canonical_image_path(path):
    return os.path.normcase(os.path.realpath(path))


def prepare_mtl_import(mtl_path, base_dir, *, texture_digests=None):
    """Resolve one immutable source plan before selecting a cached Material.

    The optional digest cache belongs to a single PLY import, never the global
    Blender session: replacements with the same size/mtime must be detected.
    """
    if not os.path.isfile(filesystem_path(mtl_path)):
        print(_("mtl.not_found", path=mtl_path))
        return None
    with open(filesystem_path(mtl_path), 'rb') as handle:
        raw = handle.read()
    parsed = parse_mtl_bytes(raw)
    if parsed is None:
        print(_("mtl.no_material_block", path=mtl_path))
        return None
    search_dirs = _collect_search_dirs(mtl_path, base_dir)
    texture_digests = {} if texture_digests is None else texture_digests
    textures = {}
    for role in ('diffuse', 'bump', 'specular'):
        token = parsed[role]
        if not token:
            continue
        path = _search_texture_file(token, search_dirs)
        if not path:
            direct = os.path.join(base_dir, token.lstrip('$/\\').replace('\\', '/'))
            if os.path.isfile(filesystem_path(direct)):
                path = direct
        resolved = os.path.realpath(path) if path else ''
        canonical = _canonical_image_path(resolved) if resolved else ''
        digest = ''
        if path:
            if canonical not in texture_digests:
                texture_digests[canonical] = hash_file(path)
            digest = texture_digests[canonical]
        # Preserve the filesystem spelling for actual I/O. The case-normalized
        # key is only an identity, not a filename on case-sensitive directories.
        textures[role] = {'token': token, 'path': resolved, 'sha256': digest,
                          'colorspace': 'Non-Color' if role == 'bump' else 'sRGB'}
    content, encoding = decode_mtl_bytes(raw)
    from .native_material import texture_references
    dependencies = []
    for role, token in texture_references(content):
        if role in textures and token == textures[role]['token']:
            continue
        readable = texture_read_token(token)
        path = _search_texture_file(token, search_dirs, exact=True) if readable else None
        resolved = os.path.realpath(path) if path else ''
        canonical = _canonical_image_path(resolved) if resolved else ''
        digest = ''
        if path:
            if canonical not in texture_digests:
                texture_digests[canonical] = hash_file(path)
            digest = texture_digests[canonical]
        dependencies.append({'role': role, 'token': token, 'path': resolved, 'sha256': digest})
    identity = dict(textures)
    if dependencies:
        identity['_native_dependencies'] = dependencies
    images = json.dumps(identity, sort_keys=True, ensure_ascii=True)
    from .hs2_surface_preview import load as load_hs2_surface
    hs2_surface = load_hs2_surface(mtl_path)
    signature_identity = dict(identity, hs2_surface=hs2_surface['signature']) if hs2_surface else identity
    return {'material': parsed, 'textures': textures,
            'signature': import_signature(raw, signature_identity),
            'hs2_surface': hs2_surface,
            'legacy_signature': import_signature(raw, textures), 'search_dirs': search_dirs,
            'native_text': content, 'native_encoding': encoding,
            'native_sha256': hashlib.sha256(raw).hexdigest(),
            'native_images': images,
            'native_images_sha256': hashlib.sha256(images.encode('utf-8')).hexdigest()}


def _legacy_packed_import_document(plan, raw, signature):
    """Verify an old cache spelling through the original full import digest."""
    from .pak_io import legacy_packed_texture_path, packed_cache_member
    images = json.loads(plan['native_images'])
    identity, changed = {}, False
    for role, source in images.items():
        rows = source if role == '_native_dependencies' else [source]
        converted = []
        for row in rows:
            row = dict(row)
            if row['path'] and packed_cache_member(row['path']):
                old = legacy_packed_texture_path(row['token'], plan['search_dirs'])
                if old and packed_cache_member(old) == packed_cache_member(row['path']):
                    old = os.path.realpath(old)
                    changed = changed or old != row['path']
                    row['path'] = old
            converted.append(row)
        identity[role] = converted if role == '_native_dependencies' else converted[0]
    textures = {key: value for key, value in identity.items() if key != '_native_dependencies'}
    if changed and signature in {import_signature(raw, identity), import_signature(raw, textures)}:
        return identity
    return None


def native_material_document(material):
    """Return the verified imported contract, never arbitrary current disk text.

    New scenes keep small text/codec/hash snapshots, including unmodeled shader
    fields. Legacy scenes can use the source only if their full import identity
    still matches. Export does not mutate the scene or migrate its metadata.
    """
    text = material.get('gem2_mtl_native_text')
    if text is not None:
        encoding = material.get('gem2_mtl_native_encoding')
        digest = material.get('gem2_mtl_native_sha256')
        allowed = {'utf-8', 'utf-8-sig', 'utf-16-le', 'utf-16-be', 'cp1251', 'latin-1'}
        try:
            valid = (isinstance(text, str) and encoding in allowed
                     and hashlib.sha256(text.encode(encoding)).hexdigest() == digest)
            image_document = material.get('gem2_mtl_native_images', '{}')
            images = json.loads(image_document)
            valid = (valid and isinstance(images, dict)
                     and hashlib.sha256(image_document.encode('utf-8')).hexdigest()
                     == material.get('gem2_mtl_native_images_sha256'))
        except (TypeError, ValueError, UnicodeError):
            valid = False
        if not valid:
            raise RuntimeError(_('mtl.native_snapshot_invalid', name=material.name))
        return {'text': text, 'encoding': encoding, 'images': images,
                'legacy_import': False}
    source = material.get('gem2_mtl_source')
    signature = material.get('gem2_mtl_import_signature')
    if not source or not signature:
        return None
    if not os.path.isfile(filesystem_path(source)):
        raise RuntimeError(_('mtl.native_source_unverified', name=material.name))
    plan = prepare_mtl_import(source, os.path.dirname(source))
    images = json.loads(plan['native_images']) if plan is not None else None
    if plan is not None and signature not in {plan['signature'], plan['legacy_signature']}:
        with open(filesystem_path(source), 'rb') as stream:
            images = _legacy_packed_import_document(plan, stream.read(), signature)
    if plan is None or images is None:
        raise RuntimeError(_('mtl.native_source_unverified', name=material.name))
    return {'text': plan['native_text'], 'encoding': plan['native_encoding'],
            'images': images, 'legacy_import': True}


def validated_native_material_dependencies(material):
    """Resolve current extra shader resources without changing the saved scene.

    Unmodeled bindings use readable current files. A removed local dependency
    is searched again by its exact token, then skipped with a warning. Tokens
    already unresolved at import remain external game/mod references.
    """
    source = native_material_document(material)
    if source is not None:
        from .pak_io import packed_cache_member
        from .export_recovery import material_recovery
        resolved_rows, recovery, search_dirs = [], [], None
        for row in source['images'].get('_native_dependencies', []):
            original = row.get('path')
            path = original
            if not path or packed_cache_member(path) or not os.path.isfile(filesystem_path(path)):
                if search_dirs is None:
                    owner = material.get('gem2_mtl_source') or material.get('gem2_ply_mtl_source')
                    search_dirs = _collect_search_dirs(owner, os.path.dirname(owner)) if owner else []
                path = (_search_texture_file(row['token'], search_dirs, exact=True)
                        if texture_read_token(row['token']) else None)
            digest = hash_file(path) if path else None
            skipped = bool(original and not path)
            if skipped or (path and digest != row.get('sha256')):
                recovery.append(material_recovery(material,
                    'texture_skipped' if skipped else 'texture_updated', row['token']))
            resolved_rows.append(dict(row, path=path or '', sha256=digest, export_skipped=skipped))
        source = dict(source, images=dict(source['images'], _native_dependencies=resolved_rows),
                      export_recovery=recovery)
    return source


def _import_image_state_signature(image):
    """Verify the actually loaded buffer, not only an old filepath stamp.

    Reloading a FILE Image or changing alpha interpretation can leave it clean
    while changing the revision represented by its pixels. Only matching
    importer-owned source/role candidates need this check. No source Image
    properties or pixels are written when checking an existing datablock.
    """
    try:
        size = tuple(int(value) for value in image.size)
        count = len(image.pixels)
        if (len(size) != 2 or min(size) <= 0 or count <= 0
                or count > _IMPORT_IMAGE_STATE_COMPONENT_LIMIT):
            # RNA slicing may copy a complete internal buffer before returning
            # the requested slice. For larger images, do not do quadratic
            # verification or trust a stale stamp: a separate import gets a
            # fresh source Image instead. Existing scene Images stay untouched.
            return None
        # RNA slices are materialized as Python floats. Bound both that
        # temporary sequence and the float32 byte buffer instead of allocating
        # another full image (hundreds of MB for a large RGBA texture).
        pixel_digest = hashlib.sha256()
        for start in range(0, count, 65536):
            pixel_digest.update(array('f', image.pixels[start:min(start + 65536, count)]))
        state = {'size': size, 'alpha_mode': image.alpha_mode,
                 'channels': int(image.channels), 'is_float': bool(image.is_float),
                 'use_view_as_render': bool(image.use_view_as_render),
                 'pixels': pixel_digest.hexdigest()}
        return hashlib.sha256(json.dumps(state, sort_keys=True).encode('utf-8')).hexdigest()
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError, MemoryError):
        return None


def _normal_layout(path):
    """Native packed normals store X in alpha (AG) or red (BC5)."""
    ext = os.path.splitext(path)[1].casefold()
    if ext not in {'.dds', '.tga'}:
        return None
    with open(filesystem_path(path), 'rb') as stream:
        header = stream.read(148)
    if ext == '.tga':
        return 'AG' if header[16:17] == b'\x20' else None
    fourcc = header[84:88]
    dxgi = int.from_bytes(header[128:132], 'little') if fourcc == b'DX10' else 0
    if fourcc in {b'ATI2', b'BC5U', b'BC5S'} or dxgi in {82, 83, 84}:
        return 'RG'
    return 'AG' if fourcc == b'DXT5' or dxgi in {76, 77, 78} else None


def _preview_normal(tree, tex, normal, layout):
    """Decode XY for Blender only; keep the original image as the export source."""
    link = tree.links.new
    if layout == 'AG':
        # Ordinary RGB normals can also be stored in a DXT5 or 32-bit TGA.
        # Do not substitute an opaque, unused alpha for their red channel.
        rgba = tex.image.pixels[:256]
        if rgba and min(rgba[3::4]) > 0.999 and max(rgba[0::4]) > 0.2:
            layout = None
    if not layout:
        link(tex.outputs['Color'], normal.inputs['Color'])
        return

    def node(kind, x, y):
        n = tree.nodes.new('ShaderNode' + kind)
        n.location = (x, y)
        n.hide = True
        return n

    def math_socket(op, a, b, x, y):
        n = node('Math', x, y)
        n.operation = op
        for socket, arg in zip(n.inputs, (a, b)):
            if isinstance(arg, (int, float)):
                socket.default_value = arg
            else:
                link(arg, socket)
        return n.outputs[0]

    # DirectX Y points down. Reconstruct positive Z even when the packed
    # source has a black/unused blue channel: z01 = .5 + sqrt(.25-dx²-dy²).
    tex.location = (-1830, -660)
    normal.location = (-210, -660)
    channels = node('SeparateXYZ', -1520, -740)
    link(tex.outputs['Color'], channels.inputs[0])
    red = tex.outputs['Alpha'] if layout == 'AG' else channels.outputs[0]
    green = math_socket('SUBTRACT', 1, channels.outputs[1], -1310, -710)
    dx = math_socket('SUBTRACT', red, .5, -1310, -830)
    dy = math_socket('SUBTRACT', green, .5, -1120, -920)
    xx = math_socket('MULTIPLY', dx, dx, -1120, -830)
    yy = math_socket('MULTIPLY', dy, dy, -930, -920)
    zz = math_socket('SUBTRACT', math_socket('SUBTRACT', .25, xx, -930, -830), yy, -750, -830)
    blue = math_socket('ADD', .5, math_socket('SQRT', zz, 0, -750, -930), -560, -830)
    rgb = node('CombineXYZ', -400, -700)
    rgb.label = 'GEM2 ' + layout + ' DirectX'
    for channel, socket in zip((red, green, blue), rgb.inputs):
        link(channel, socket)
    link(rgb.outputs[0], normal.inputs['Color'])


def _load_import_image(source):
    """Reuse only our unchanged image revision in the same color treatment.

    Never pass check_existing=True: it can return another add-on's Image,
    unsaved user pixels, or a diffuse Image about to be relabeled Non-Color.
    """
    path, digest, colorspace = source['path'], source['sha256'], source['colorspace']
    if os.path.getsize(filesystem_path(path)) == 0:
        # A zero-byte DDS cannot be decoded. Do not hand it to Blender's lazy
        # pixel loader, which prints repeated native mmap errors first.
        raise ValueError(_('mtl.empty_texture', path=path))
    source_key = _canonical_image_path(path)
    signature = image_signature(source_key, digest, colorspace)
    for image in bpy.data.images:
        if (image.get('gem2_mtl_image_signature') != signature
                or image.library is not None or image.source != 'FILE'
                or image.is_dirty
                or image.colorspace_settings.name != colorspace
                or _canonical_image_path(bpy.path.abspath(image.filepath_raw)) != source_key):
            continue
        if image.packed_file and hashlib.sha256(bytes(image.packed_file.data)).hexdigest() != digest:
            continue
        original_state = image.get('gem2_mtl_image_state_signature')
        if (not original_state
                or _import_image_state_signature(image) != original_state):
            # Old scenes without this proof retain their own material/image;
            # an independent import uses a fresh source Image instead of
            # adopting unverified or user-reloaded cache pixels.
            continue
        return image
    image = bpy.data.images.load(path, check_existing=False)
    try:
        # Set color treatment only on the fresh, importer-owned datablock.
        image.colorspace_settings.name = colorspace
        if colorspace == 'Non-Color' and _normal_layout(path) == 'AG':
            image.alpha_mode = 'CHANNEL_PACKED'
        # Blender can defer file pixels in background mode. Load this revision
        # before stamping it, so later disk changes cannot enter a lazy Image.
        _first_pixel = image.pixels[0]
        if hash_file(path) != digest:
            raise RuntimeError(_("mtl.source_changed", path=path))
        image['gem2_mtl_image_signature'] = signature
        image['gem2_mtl_image_source_sha256'] = digest
        state = _import_image_state_signature(image)
        if state is not None:
            image['gem2_mtl_image_state_signature'] = state
    except Exception:
        bpy.data.images.remove(image)
        raise
    return image


def import_mtl(mtl_path, mat, base_dir, *, source_plan=None):
    """解析 .mtl 文件，设置 Principled BSDF 材质"""
    plan = source_plan if source_plan is not None else prepare_mtl_import(mtl_path, base_dir)
    if plan is None:
        return False
    parsed = plan['material']
    kind = parsed['kind']
    diffuse, bump, specular = (parsed[role] for role in ('diffuse', 'bump', 'specular'))
    blend_mode, alpha_ref = parsed['blend_mode'], parsed['alpha_ref']

    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    output = nodes.new(type='ShaderNodeOutputMaterial')
    principled = nodes.new(type='ShaderNodeBsdfPrincipled')
    output.location = (300, 0)
    principled.location = (0, 0)
    links.new(principled.outputs['BSDF'], output.inputs['Surface'])

    failed_images = []
    image_warnings = []

    def _load_image(role, socket_name, is_normal=False):
        source = plan['textures'].get(role)
        if source is None:
            return None
        texture_name, img_path = source['token'], source['path']
        if not img_path:
            print(_("mtl.texture_not_found", name=texture_name,
                    dir="; ".join(plan['search_dirs']) or base_dir))
            return None
        try:
            img = _load_import_image(source)
        except Exception as e:
            failed_images.append(role)
            image_warnings.append({'path': img_path, 'role': role, 'reason': str(e)})
            print(_("mtl.load_failed", path=img_path, error=e))
            return None
        tex_node = nodes.new(type='ShaderNodeTexImage')
        tex_node.image = img
        tex_node.location = (-200, -200 * len(nodes))
        if is_normal:
            nm = nodes.new(type='ShaderNodeNormalMap')
            nm.location = (-50, -200 * len(nodes))
            _preview_normal(mat.node_tree, tex_node, nm, _normal_layout(img_path))
            links.new(nm.outputs['Normal'], principled.inputs[socket_name])
        else:
            links.new(tex_node.outputs['Color'], principled.inputs[socket_name])
        return tex_node

    diffuse_node = _load_image('diffuse', 'Base Color') if diffuse else None
    if bump:
        _load_image('bump', 'Normal', is_normal=True)
    if specular:
        _load_image('specular', 'Specular IOR Level')

    # GEM ``blend test`` and ``blend blend`` both use the diffuse texture's
    # alpha. Without this link Blender renders transparent RGB (usually black)
    # as opaque geometry when a game-exported model is imported again.
    if blend_mode == 'test' and diffuse_node is not None:
        alpha_test = nodes.new(type='ShaderNodeMath')
        alpha_test.name = 'GEM2 Alpha Test'
        alpha_test.label = 'GEM2 alpharef %g' % alpha_ref
        alpha_test.operation = 'GREATER_THAN'
        alpha_test.inputs[1].default_value = alpha_ref / 255.0
        alpha_test.location = (-20, -300)
        links.new(diffuse_node.outputs['Alpha'], alpha_test.inputs[0])
        links.new(alpha_test.outputs[0], principled.inputs['Alpha'])
    elif blend_mode == 'blend' and diffuse_node is not None:
        links.new(diffuse_node.outputs['Alpha'], principled.inputs['Alpha'])
    else:
        principled.inputs['Alpha'].default_value = 1.0

    if blend_mode == 'blend':
        # Facial decals can have nearly coincident transparent layers. In
        # EEVEE the dithered path exposes their backing as dark card contours.
        # Use soft blending only for these decals; keep the established path
        # for ordinary transparent materials and alpha-tested cutouts.
        decal_name = (mat.name + ' ' + (diffuse or '')).casefold()
        facial_decal = any(token in decal_name for token in (
            'eyeline', 'eyelash', 'mayuge', 'eyebrow', 'brow',
            'matsuge', 'eyekage', 'eyeshadow', 'eye_shadow', '眉', '眼线', '睫', '眼影'))
        if hasattr(mat, 'surface_render_method'):
            mat.surface_render_method = 'BLENDED' if facial_decal else 'DITHERED'
        elif hasattr(mat, 'blend_method'):
            mat.blend_method = 'HASHED'
    elif blend_mode == 'test':
        if hasattr(mat, 'surface_render_method'):
            mat.surface_render_method = 'DITHERED'
        elif hasattr(mat, 'blend_method'):
            mat.blend_method = 'CLIP'
        if hasattr(mat, 'alpha_threshold'):
            mat.alpha_threshold = alpha_ref / 255.0
    elif hasattr(mat, 'blend_method'):
        mat.blend_method = 'OPAQUE'

    # Native Simple has no specular-map response. Verified HS2 shadow shells
    # are soft black overlays, not glossy lenses. Scope the exception to the
    # actual alpha/material contract, never to every material containing eye.
    shadow_name = (mat.name + ' ' + (diffuse or '')).casefold()
    if (blend_mode == 'blend' and kind == 'simple' and not bump and not specular
            and diffuse_node is not None
            and any(k in shadow_name for k in ('eyekage', 'eyeshadow', 'eye_shadow', '眼影'))):
        from .eye_shadow_surface import configure_shadow_overlay
        configure_shadow_overlay(mat, principled)

    from .hs2_surface_preview import apply as apply_hs2_surface
    apply_hs2_surface(mat, principled, plan.get('hs2_surface'))
    mat['gem2_mtl_graph_revision'] = IMPORT_GRAPH_REVISION
    mat['gem2_blend_mode'] = blend_mode
    mat['gem2_alpha_ref'] = alpha_ref
    mat['gem2_material_kind'] = kind
    if 'native_text' in plan:
        mat['gem2_mtl_native_text'] = plan['native_text']
        mat['gem2_mtl_native_encoding'] = plan['native_encoding']
        mat['gem2_mtl_native_sha256'] = plan['native_sha256']
        mat['gem2_mtl_native_images'] = plan['native_images']
        mat['gem2_mtl_native_images_sha256'] = plan['native_images_sha256']
    else:
        # Third-party callers with legacy plans must not retain another MTL's
        # snapshot when explicitly replacing this Material.
        for key in ('gem2_mtl_native_text', 'gem2_mtl_native_encoding',
                    'gem2_mtl_native_sha256', 'gem2_mtl_native_images',
                    'gem2_mtl_native_images_sha256'):
            if key in mat:
                del mat[key]
    mat['gem2_mtl_source'] = os.path.normcase(os.path.abspath(mtl_path))
    mat['gem2_mtl_import_warnings'] = json.dumps(image_warnings, ensure_ascii=False)
    # Keep the native diffuse token even when the game texture is resolved
    # from a PAK/workshop tree and cannot be staged beside the export.  The
    # legacy exporter needs this token as its fallback; otherwise Blender's
    # auto-suffixed material name (for example ``ger_pack.008``) leaks into
    # the MTL on repeated imports.
    if diffuse:
        mat['gem2_diffuse_tex'] = diffuse
    elif 'gem2_diffuse_tex' in mat:
        del mat['gem2_diffuse_tex']
    if bump:
        mat['gem2_bump_tex'] = bump
    elif 'gem2_bump_tex' in mat:
        del mat['gem2_bump_tex']
    if specular:
        mat['gem2_specular_tex'] = specular
    elif 'gem2_specular_tex' in mat:
        del mat['gem2_specular_tex']
    # An unresolved token is a valid missing-source state in the plan. A real
    # image load failure, however, must not become a reusable success cache.
    if not failed_images:
        mat['gem2_mtl_import_signature'] = plan['signature']
    elif 'gem2_mtl_import_signature' in mat:
        del mat['gem2_mtl_import_signature']
    return True


def material_wants_bump(material):
    """Whether AUTO/generic export should write ``{material bump}`` for *material*.

    Live Blender bump/specular images win, so a user-assigned normal map on an
    imported simple skin still takes the bump branch. Otherwise honor the
    imported MTL kind and original ``{bump}`` / ``{specular}`` tokens — those
    survive even when the texture files were not resolved beside the PLY.
    """
    if material is None:
        return False
    # A native PLY stores bump intent in its MESH flags. A standalone PLY
    # import may not have the companion MTL beside it, so the material graph
    # alone cannot recover this information during a later AUTO export.
    try:
        from .core import MESH_FLAG_BUMP
        if int(material.get('gem2_ply_mesh_flags', 0) or 0) & MESH_FLAG_BUMP:
            return True
    except (TypeError, ValueError):
        pass
    from .texture_export import resolve_material_image, material_image_candidates
    for role in ('bump', 'specular'):
        image = resolve_material_image(material, role)
        if image is None:
            continue
        if not image.get('gem2_recovered_normal_source'):
            return True
        # A recovery helper left by an earlier export is not native Bump intent.
        # An explicit user connection into a normal/specular graph is intent.
        if any(row['image'] == image and row.get('role_evidence')
               for row in material_image_candidates(material, role)):
            return True
    kind = str(material.get('gem2_material_kind', '') or '').strip().lower()
    if ('gem2_ply_material_kind' in material
            and kind == str(material['gem2_ply_material_kind']).strip().lower()):
        return bool(int(material.get('gem2_ply_mesh_flags', 0)) & MESH_FLAG_BUMP)
    if kind == 'bump':
        return True
    if material.get('gem2_bump_tex') or material.get('gem2_specular_tex'):
        return True
    return False


def export_mtl(filepath, mat, mode='SIMPLE', texture_names=None, alpha_mode=None,
               preserve_native=True):
    """Write an MTL using staged texture tokens when supplied.

    ``texture_names`` is the shared stager's role-to-stem mapping, with optional
    transient ``_gem2_blend_mode`` inference. ``None`` resolves existing source
    tokens; an empty supplied map remains authoritative. Explicit native blend
    metadata always wins over inferred ``alpha_mode`` or staging metadata.
    Verified native contracts are patched instead of regenerated, retaining
    shader markers, extra texture slots, options, comments and encoding. AUTO
    keeps an imported Bump contract even if its source PLY has no tangents.
    An explicit Simple conversion refuses to discard shader-specific fields.
    """

    def _token(value):
        if value is None:
            return None
        is_ref = isinstance(value, dict)
        if is_ref:
            value = value.get('stem')
        if not value:
            return None
        value = str(value)
        # A stager ref already carries an extensionless stem; splitting it
        # would truncate legitimate names such as ``body.v2``.
        if is_ref:
            return os.path.basename(value.replace('\\', '/'))
        stem, extension = os.path.splitext(value)
        return stem if extension.lower() in {ext.lower() for ext in TEXTURE_EXTENSIONS} else value

    def _stored_tex(role):
        return _token(mat.get('gem2_%s_tex' % role))

    def _stable_material_stem():
        # A PLY may carry the native MTL filename without carrying a local
        # diffuse image.  Prefer that stable source name over Blender's
        # datablock name, which can be suffixed after repeated imports.
        for value in (
                mat.get('gem2_export_mtl_name'),
                getattr(mat, 'gem2_export_mtl_name', ''),
        ):
            value = os.path.basename(str(value or '').replace('\\', '/'))
            if value.lower().endswith('.mtl'):
                value = value[:-4]
            if value:
                return value
        return str(getattr(mat, 'name', '') or '')

    def _role_name(role):
        # Once a stager mapping is supplied it is authoritative. Falling back
        # to the resolver here can lose an allocated ``_2`` collision suffix
        # and make the MTL point at a file that was never emitted.
        if texture_names is not None:
            if role in texture_names:
                token = _token(texture_names.get(role))
                if token:
                    return token
            # Preserve a native token when the texture lives in the game/mod
            # tree and was never staged locally.  This applies to diffuse too:
            # falling back to ``mat.name`` would serialize Blender's .001,
            # .002, ... datablock suffixes into the game MTL.
            return _stored_tex(role)
        image = resolve_material_image(mat, role)
        stem = image_reference_stem(image) if image is not None else None
        return stem or _stored_tex(role)

    diffuse = _role_name('diffuse') or _stable_material_stem()
    if alpha_mode is None and texture_names is not None:
        alpha_mode = texture_names.get('_gem2_blend_mode')
    blend_mode = material_blend_mode(mat, alpha_mode)
    try:
        alpha_ref = int(mat.get('gem2_alpha_ref', 127))
    except (TypeError, ValueError):
        alpha_ref = 127
    alpha_ref = max(0, min(255, alpha_ref))

    source = native_material_document(mat)
    if source is not None:
        from .engine_text import blocks, command
        from .native_material import (directives, material_alpha_ref, patch_mtl,
                                      patch_texture_references, source_settings)
        content, encoding = source['text'], source['encoding']
        rows, _closing = directives(content)
        block = next(node for node in blocks(content) if command(node) == 'material')
        kind = block['values'][1][0].casefold() if len(block['values']) > 1 else 'simple'
        regenerate = not preserve_native and mode == 'SIMPLE' and kind != 'simple'
        if regenerate:
            representable = {'diffuse', 'bump', 'specular', 'blend', 'alpharef', 'alphatocoverage'}
            if any(row['key'] not in representable for row in rows):
                raise RuntimeError(_('mtl.native_simple_shader', name=mat.name))
        else:
            if kind == 'simple' and mode == 'BUMP' and len(block['values']) > 1:
                _value, start, end = block['values'][1]
                content = content[:start] + 'bump' + content[end:]
            original = parse_mtl_bytes(source['text'].encode(encoding))
            replacements = dict((texture_names or {}).get('_gem2_native_texture_tokens', {}))
            additions = {}
            for role in ('diffuse', 'bump', 'specular'):
                value = None
                if texture_names is not None:
                    if role in texture_names:
                        value = _token(texture_names[role])
                else:
                    image = resolve_material_image(mat, role)
                    if image is not None:
                        imported = source['images'].get(role, {})
                        current_path = bpy.path.abspath(image.filepath_raw)
                        if (not imported.get('path')
                                or _canonical_image_path(current_path)
                                != _canonical_image_path(imported['path'])):
                            value = image_reference_stem(image)
                if not value:
                    continue
                token = original[role]
                if token:
                    if value != token or (role, token) not in replacements:
                        replacements[(role, token)] = value
                else:
                    additions[role] = value
            from .native_material import skip_texture_references
            content = skip_texture_references(content, (texture_names or {}).get('_gem2_native_skipped', []))
            content = patch_texture_references(content, replacements)
            original_blend, original_alpha = source_settings(content)
            settings = {
                'gem2_blend_mode': material_blend_mode(mat, alpha_mode or original_blend),
                'gem2_alpha_ref': mat.get('gem2_alpha_ref', original_alpha),
            }
            if source.get('legacy_import'):
                settings['gem2_alpha_ref'] = material_alpha_ref(
                    settings, source['text'], legacy_import=True)
            content = patch_mtl(content, settings, additions)
            with open(filesystem_path(filepath), 'wb') as handle:
                handle.write(content.encode(encoding))
            return

    def _write_blend(handle):
        if blend_mode == 'test':
            handle.write('\t{alpharef %d}\n' % alpha_ref)
            handle.write('\t{blend test}\n')
            handle.write('\t{alphatocoverage}\n')
        else:
            handle.write('\t{blend %s}\n' % blend_mode)

    with open(filesystem_path(filepath), "w", encoding="utf-8") as f:
        if mode == 'SIMPLE':
            f.write("{material simple\n")
            f.write('\t{diffuse "' + diffuse + '"}\n')
            _write_blend(f)
            f.write("}\n")
            return

        # BUMP 模式
        f.write("{material bump\n")
        f.write('\t{diffuse "' + diffuse + '"}\n')

        bump = _role_name('bump')
        specular = _role_name('specular')
        if bump:
            f.write('\t{bump "' + bump + '"}\n')
        if specular:
            f.write('\t{specular "' + specular + '"}\n')

        color = (255, 255, 255, 255)
        if mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type == 'BSDF_PRINCIPLED':
                    if not node.inputs["Base Color"].links:
                        col = node.inputs["Base Color"].default_value
                        color = tuple(int(c * 255) for c in col[:3]) + (255,)
                    break
        f.write('\t{color "' + f"{color[0]} {color[1]} {color[2]} {color[3]}" + '"}\n')
        _write_blend(f)
        f.write("}\n")
