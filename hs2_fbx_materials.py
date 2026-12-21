"""Portable HS2 skin coverage for FBX's limited material representation.

RGB is copied unchanged; only the shader's documented coverage expression is
evaluated. No lighting, camera render or geometry bake is involved.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil

import bpy
import numpy as np

from .texture_export import resolve_material_image
from .import_transaction import snapshot_datablocks, remove_new_datablocks


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _surface_entry(filepath, mat):
    if mat.get('gem2_hs2_surface_contract') != 'HS2-skin-surface-1':
        return None
    data = json.loads(mat['hs2_skin_surface'])
    if data.get('format') != 'HS2-skin-surface-1':
        raise ValueError('Unknown HS2 skin surface contract: ' + mat.name)
    maps = {}
    for kind, entry in data['maps'].items():
        source = Path(entry['path'])
        if _sha(source) != entry['sha256']:
            raise ValueError('HS2 skin surface changed after conversion: ' + str(source))
        target = filepath.with_suffix('.fbm') / ('hs2_surface_' + entry['sha256'][:24] + '.png')
        target.parent.mkdir(exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        maps[kind] = dict(file=target.relative_to(filepath.parent).as_posix(), sha256=_sha(target))
    return dict(format=data['format'], recipe=data['recipe'], goh_policy=data['goh_policy'], maps=maps)


def _restore_surface(filepath, mat, entry, shader):
    data = entry.get('surface')
    if data is None:  # Existing coverage-only exports remain valid.
        return
    if (entry['shader'] not in {'AIT/Skin True', 'AIT/Skin True Face'}
            or data.get('format') != 'HS2-skin-surface-1'
            or set(data.get('maps', {})) != {'normal', 'metallic', 'roughness', 'ao'}
            or data.get('goh_policy') != 'diffuse-normal-coverage; omit nonportable PBR and translucency'):
        raise ValueError('Invalid HS2 skin surface contract: ' + mat.name)
    paths = {}
    for kind, row in data['maps'].items():
        path = (filepath.parent / row['file']).resolve()
        if (not path.is_relative_to(filepath.parent.resolve()) or not path.is_file()
                or _sha(path) != row['sha256']):
            raise ValueError('HS2 surface map does not match: ' + mat.name + '/' + kind)
        paths[kind] = path
    tree = mat.node_tree
    uv = tree.nodes.new('ShaderNodeUVMap')
    uv.name = uv.label = 'AIT skin surface UV0'
    uv.uv_map = 'uv_main'
    for kind, path in paths.items():
        image = bpy.data.images.load(str(path), check_existing=True)
        image.colorspace_settings.name = 'Non-Color'
        image.alpha_mode = 'CHANNEL_PACKED'
        node = tree.nodes.new('ShaderNodeTexImage')
        node.name = node.label = 'HS2 verified ' + kind
        node.image = image
        tree.links.new(uv.outputs['UV'], node.inputs['Vector'])
        if kind in ('metallic', 'roughness'):
            tree.links.new(node.outputs['Color'], shader.inputs[kind.title()])
        elif kind == 'normal':
            normal = tree.nodes.new('ShaderNodeNormalMap')
            normal.name = normal.label = 'HS2 verified tangent normal'
            normal.uv_map = 'uv_main'
            normal.inputs['Strength'].default_value = 1
            tree.links.new(node.outputs['Color'], normal.inputs['Color'])
            tree.links.new(normal.outputs['Normal'], shader.inputs['Normal'])
    mat['gem2_hs2_surface_contract'] = data['format']
    mat['gem2_normal_encoding'] = 'rgb-opengl'
    mat['hs2_skin_recipe'] = data['recipe']
    mat['hs2_skin_surface'] = json.dumps(dict(data, maps={kind: dict(path=str(path), sha256=data['maps'][kind]['sha256']) for kind, path in paths.items()}))
    mat['gem2_hs2_goh_surface_policy'] = data['goh_policy']


def _image_path(image):
    return Path(bpy.path.abspath(image.filepath, library=image.library)).resolve()


def _unsuffixed(name):
    return re.sub(r'\.\d{3}$', '', name)


def _pixels(image):
    data = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
    image.pixels.foreach_get(data)
    return data.reshape((image.size[1], image.size[0], 4))


def _sample(data, u, v, wrap_u, wrap_v):
    """Unity bilinear texel-centre sampling, with the exported per-axis wrap."""
    def indices(value, size, wrap):
        if wrap == 'Clamp':
            value = np.clip(value, 0, 1)
        elif wrap == 'Mirror':
            value = 1 - np.abs((value % 2) - 1)
        elif wrap == 'MirrorOnce':
            value = np.minimum(np.abs(value), 1)
        x = value * size - .5
        left = np.floor(x).astype(np.int64)
        fraction = (x - left).astype(np.float32)
        if wrap == 'Repeat':
            return left % size, (left + 1) % size, fraction
        return np.clip(left, 0, size - 1), np.clip(left + 1, 0, size - 1), fraction
    x, xx, fx = indices(u, data.shape[1], wrap_u)
    y, yy, fy = indices(v, data.shape[0], wrap_v)
    a = data[y, x] * (1 - fx[..., None]) + data[y, xx] * fx[..., None]
    b = data[yy, x] * (1 - fx[..., None]) + data[yy, xx] * fx[..., None]
    return a * (1 - fy[..., None]) + b * fy[..., None]


def write_fbx_coverage(filepath, materials, expected_albedos=None, *, write_sidecar=True):
    """Called by the HS2 exporter; keep this JSON beside FBX + its .fbm folder."""
    filepath = Path(filepath)
    entries = {}
    for mat in materials:
        if not mat or not mat.get('hs2_source_metadata'):
            continue
        md = json.loads(mat['hs2_source_metadata'])
        if (md.get('ShaderName') in {'Hanmen/Clothes True Pantyhose', 'AIT/Clothes Alpha True'}
                and mat.get('hs2_surface_mode') == 'blend'):
            base = mat.node_tree.nodes.get('Portable unlit albedo + alpha')
            shader = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if (base and base.image and shader
                    and all(socket.is_linked and socket.links[0].from_node == base
                            for socket in (shader.inputs['Base Color'], shader.inputs['Alpha']))):
                source = _image_path(base.image)
                digest = _sha(source)
                if expected_albedos is None or expected_albedos.get(md['MaterialName']) == digest:
                    folder=filepath.with_suffix('.fbm'); folder.mkdir(exist_ok=True)
                    target=folder/source.name
                    if target != source:
                        if target.exists() and _sha(target) != digest:
                            target=folder/('hs2_rgba_'+digest[:24]+target.suffix)
                        if not target.exists():shutil.copyfile(source,target)
                    entries[md['MaterialName']] = dict(file=target.relative_to(filepath.parent).as_posix(),
                        sha256=digest,albedo_sha256=digest,shader=md['ShaderName'],cutout=False,
                        blend_mode='blend',rgba_channels_independent=True)
            continue
        if md.get('ShaderName') in {'Hanmen/Next-Gen Eyeshadow', 'AIT/main eyeshadow lambert'}:
            # The importer already composed this shader's opacity into alpha.
            # FBX preserves its image but not its transparent-overlay intent.
            albedo = resolve_material_image(mat, 'diffuse')
            if albedo and _image_path(albedo).is_file():
                digest = _sha(_image_path(albedo))
                if expected_albedos is None or expected_albedos.get(md['MaterialName']) == digest:
                    folder=filepath.with_suffix('.fbm');folder.mkdir(exist_ok=True)
                    target=folder/_image_path(albedo).name
                    if target != _image_path(albedo):
                        if target.exists() and _sha(target) != digest:
                            target=folder/('hs2_overlay_'+digest[:24]+target.suffix)
                        if not target.exists():
                            shutil.copyfile(_image_path(albedo),target)
                    entries[md['MaterialName']] = dict(file=target.relative_to(filepath.parent).as_posix(),
                        sha256=digest,albedo_sha256=digest,shader=md['ShaderName'],cutout=False,
                        blend_mode='blend',shadow_overlay=True)
            continue
        if mat.get('hs2_hair_surface'):
            entry = _hair_surface_entry(filepath, mat, expected_albedos)
            if entry:
                entries[md['MaterialName']] = entry
            continue
        if md.get('ShaderName') not in {'AIT/Skin True', 'AIT/Skin True Face'}:
            continue
        albedo = resolve_material_image(mat, 'diffuse')
        if not albedo or not _image_path(albedo).is_file():
            continue
        original_name = md['MaterialName']
        albedo_hash = _sha(_image_path(albedo))
        if expected_albedos is not None and expected_albedos.get(original_name) != albedo_hash:
            # A sibling .blend must prove it belongs to this exact FBX material.
            continue
        fs = dict(zip(md['FloatNames'], md['FloatValues']))
        names = md['TextureNames']
        pixels = _pixels(albedo)
        height, width = pixels.shape[:2]
        u, v = np.meshgrid((np.arange(width) + .5) / width,
                           (np.arange(height) + .5) / height)
        # AIT face albedo is already composed in UV0 by the source importer.
        if not mat.get('hs2_composite_recipe') and '_MainTex' in names:
            index = names.index('_MainTex')
            scale, offset = md['TextureScales'][index], md['TextureOffsets'][index]
            if abs(scale['x'] * scale['y']) < 1e-9:
                raise ValueError('HS2 coverage cannot invert a zero MainTex UV scale: ' + original_name)
            u, v = (u - offset['x']) / scale['x'], (v - offset['y']) / scale['y']

        def mask(slot):
            if slot not in names:
                return None
            node = mat.node_tree.nodes.get(slot)
            if node is None or node.type != 'TEX_IMAGE' or not node.image:
                raise ValueError('HS2 source coverage image missing: ' + original_name + '/' + slot)
            index = names.index(slot)
            scale, offset = md['TextureScales'][index], md['TextureOffsets'][index]
            return _sample(_pixels(node.image), u * scale['x'] + offset['x'],
                           v * scale['y'] + offset['y'],
                           md.get('TextureWrapU', ['Repeat'] * len(names))[index],
                           md.get('TextureWrapV', ['Repeat'] * len(names))[index])

        coverage = np.ones((height, width), dtype=np.float32)
        first, second = mask('_AlphaMask'), mask('_AlphaMask2')
        if first is not None:
            a = np.maximum(first[..., 0], 1 - fs.get('_alpha_a', 0))
            b = np.maximum(first[..., 1], 1 - fs.get('_alpha_b', 0))
            coverage = np.maximum(np.minimum(a, b), first[..., 2] * fs.get('_alpha_c', 0))
            if second is not None:
                coverage = np.minimum(coverage, np.maximum(second[..., 0], 1 - fs.get('_alpha_d', 0)))
        if md.get('RenderType', '').lower() == 'transparentcutout':
            coverage = (coverage >= fs.get('_Cutoff', .5)).astype(np.float32)
        pixels[..., 3] = np.clip(coverage, 0, 1)
        key = hashlib.sha256(pixels.tobytes()).hexdigest()[:20]
        out = filepath.with_suffix('.fbm') / ('hs2_coverage_' + key + '.png')
        out.parent.mkdir(exist_ok=True)
        if not out.exists():
            converted = bpy.data.images.new(out.stem, width=width, height=height, alpha=True)
            try:
                converted.colorspace_settings.name = albedo.colorspace_settings.name
                converted.alpha_mode = 'STRAIGHT'
                converted.pixels.foreach_set(pixels.ravel())
                converted.filepath_raw = str(out)
                converted.file_format = 'PNG'
                converted.save()
            finally:
                bpy.data.images.remove(converted)
        entries[original_name] = dict(file=out.relative_to(filepath.parent).as_posix(),
                                      sha256=_sha(out), albedo_sha256=albedo_hash,
                                      shader=md['ShaderName'],
                                      cutout=bool(np.any(coverage < .5)))
        surface = _surface_entry(filepath, mat)
        if surface:
            entries[original_name]['surface'] = surface
    if entries and write_sidecar:
        sidecar = filepath.with_suffix('.hs2-materials.json')
        sidecar.write_text(json.dumps(dict(format='HS2-FBX-coverage-1',
                                           fbx_sha256=_sha(filepath), materials=entries),
                                      ensure_ascii=False, indent=2), encoding='utf-8')
    return entries


def _hair_surface_entry(filepath, mat, expected_albedos=None):
    from .hs2_hair_surface import SLOTS
    data = json.loads(mat['hs2_hair_surface'])
    md = data['metadata']
    albedo = resolve_material_image(mat, 'diffuse')
    if albedo is None or not _image_path(albedo).is_file():
        return None
    albedo_hash = _sha(_image_path(albedo))
    if expected_albedos is not None and expected_albedos.get(md['MaterialName']) != albedo_hash:
        return None
    maps = {}
    folder = filepath.with_suffix('.fbm')
    folder.mkdir(exist_ok=True)
    def share(slot, source, space):
        source = Path(source)
        sha = _sha(source)
        candidates = [folder / source.name] + sorted(folder.glob('*.png'))
        target = next((p for p in dict.fromkeys(candidates) if p.is_file()
                       and p.stat().st_size == source.stat().st_size and _sha(p) == sha), None)
        if target is None:
            target = folder / ('hs2_surface_' + sha[:24] + source.suffix)
            if target.exists() and _sha(target) != sha:
                raise ValueError('Conflicting HS2 surface map: ' + str(target))
            if not target.exists():
                shutil.copyfile(source, target)
        maps[slot] = dict(file=target.relative_to(filepath.parent).as_posix(), sha256=sha, colorspace=space)
    for slot in SLOTS:
        node = mat.node_tree.nodes.get(slot)
        if node is not None and node.type == 'TEX_IMAGE' and node.image:
            share(slot, _image_path(node.image), node.image.colorspace_settings.name)
    share('albedo', _image_path(albedo), 'sRGB')
    if mat.get('hs2_normal_file'):
        share('normal', mat['hs2_normal_file'], 'Non-Color')
    return dict(file=maps['albedo']['file'], sha256=albedo_hash, albedo_sha256=albedo_hash,
                shader=md['ShaderName'], cutout=True, hair_surface=dict(data, maps=maps))


def _recover_from_sibling_blend(filepath, materials):
    blend = filepath.with_suffix('.blend')
    if not blend.is_file():
        return {}
    expected = {}
    for mat in materials:
        image = resolve_material_image(mat, 'diffuse')
        if image and _image_path(image).is_file():
            expected[_unsuffixed(mat.name)] = _sha(_image_path(image))
    before = snapshot_datablocks()
    try:
        with bpy.data.libraries.load(str(blend), link=False) as (available, loaded):
            loaded.materials = [name for name in available.materials if _unsuffixed(name) in expected]
        return write_fbx_coverage(filepath, loaded.materials, expected, write_sidecar=False)
    finally:
        # These library reads are temporary, including their authored fake users.
        for category in ('materials', 'images'):
            for block in getattr(bpy.data, category):
                if block.as_pointer() not in before[category]:
                    block.use_fake_user = False
        remove_new_datablocks(before)


def restore_fbx_coverage(filepath, materials):
    filepath = Path(filepath)
    materials = list(materials)
    sidecar = filepath.with_suffix('.hs2-materials.json')
    if sidecar.is_file():
        data = json.loads(sidecar.read_text(encoding='utf-8'))
        if data.get('format') != 'HS2-FBX-coverage-1' or data.get('fbx_sha256') != _sha(filepath):
            raise ValueError('HS2 FBX material sidecar does not match this FBX; re-export the pair.')
        missing = [mat for mat in materials if _unsuffixed(mat.name) not in data['materials']]
        if missing:
            # Legacy sidecars only carried skin/hair. Recover transparent eye
            # contracts from hash-matched sibling materials, not guessed names.
            data['materials'].update(_recover_from_sibling_blend(filepath, missing))
    else:
        data = {'materials': _recover_from_sibling_blend(filepath, materials)}
    from .hs2_particle_surface import restore as restore_particle
    restored = sum(bool(restore_particle(mat)) for mat in materials)
    for mat in materials:
        name = mat.name if mat.name in data['materials'] else _unsuffixed(mat.name)
        entry = data['materials'].get(name)
        if not entry:
            continue
        image_path = (filepath.parent / entry['file']).resolve()
        if not image_path.is_relative_to(filepath.parent.resolve()) or _sha(image_path) != entry['sha256']:
            raise ValueError('HS2 FBX coverage image does not match: ' + mat.name)
        original = resolve_material_image(mat, 'diffuse')
        if not original or _sha(_image_path(original)) not in {
                entry['albedo_sha256'], entry['sha256']}:
            raise ValueError('HS2 FBX albedo does not match its coverage metadata: ' + mat.name)
        shader = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        color_node = shader.inputs['Base Color'].links[0].from_node
        if color_node.type != 'TEX_IMAGE':
            raise ValueError('HS2 FBX base colour is not an image: ' + mat.name)
        corrected = bpy.data.images.load(str(image_path), check_existing=True)
        corrected.colorspace_settings.name = original.colorspace_settings.name
        if entry.get('rgba_channels_independent'):
            # These portable maps store unassociated RGB and coverage as
            # independent data. Straight alpha changes their RGB in Blender.
            corrected.alpha_mode = 'CHANNEL_PACKED'
        color_node.image = corrected
        mat.node_tree.links.new(color_node.outputs['Alpha'], shader.inputs['Alpha'])
        mat['hs2_shader'] = entry['shader']
        mat['gem2_hs2_alpha_coverage'] = 'cutout' if entry['cutout'] else 'opaque'
        if entry.get('rgba_channels_independent') and entry.get('blend_mode') == 'blend':
            mat['gem2_blend_mode'] = 'blend'
            mat['gem2_hs2_alpha_coverage'] = 'blend'
            mat['hs2_surface_mode'] = 'blend'
        if entry.get('blend_mode') == 'blend' and entry.get('shadow_overlay'):
            mat['gem2_blend_mode'] = 'blend'
            mat['gem2_hs2_alpha_coverage'] = 'blend'
            mat['hs2_shadow_overlay'] = 'verified source shadow alpha overlay'
            from .eye_shadow_surface import configure_shadow_overlay
            configure_shadow_overlay(mat, shader)
        mat['gem2_hs2_fbx_material'] = name
        mat['gem2_diffuse_source'] = str(image_path)
        _restore_surface(filepath, mat, entry, shader)
        if entry.get('hair_surface'):
            _restore_hair_surface(filepath, mat, entry['hair_surface'], shader)
        restored += 1
    return restored


def _restore_hair_surface(filepath, mat, data, shader):
    from . import hs2_hair_surface as hair
    if (data.get('format') != hair.FORMAT or data.get('recipe') != hair.RECIPE
            or data.get('goh_policy') != hair.POLICY
            or data.get('metadata', {}).get('ShaderName') != 'Shader Forge/hair_07'
            or data.get('color_space') not in {'Linear', 'Gamma'}
            or 'albedo' not in data.get('maps', {})
            or not set(data.get('maps', {})) <= set(hair.SLOTS) | {'albedo', 'normal'}):
        raise ValueError('Invalid HS2 hair surface contract: ' + mat.name)
    paths = {}
    for slot, row in data['maps'].items():
        path = (filepath.parent / row['file']).resolve()
        if (not path.is_relative_to(filepath.parent.resolve()) or not path.is_file()
                or _sha(path) != row['sha256'] or row.get('colorspace') not in {'sRGB', 'Non-Color'}):
            raise ValueError('HS2 hair surface map does not match: ' + mat.name + '/' + slot)
        paths[slot] = path
    md, tree = data['metadata'], mat.node_tree
    # Reuse the importer's exact ST/wrap node implementation, bundled locally.
    from .hs2_hair_surface import source_texture
    textures = {slot: source_texture(tree, slot, path, data['maps'][slot]['colorspace'], md)
                for slot, path in paths.items() if slot in hair.SLOTS}
    normal = shader.inputs['Normal'].links[0].from_socket if shader.inputs['Normal'].is_linked else None
    if 'normal' in paths:
        tex = source_texture(tree, 'normal', paths['normal'], 'Non-Color', None)
        node = tree.nodes.new('ShaderNodeNormalMap')
        node.name = node.label = 'HS2 verified hair normal'
        node.uv_map = 'uv_main'
        tree.links.new(tex.outputs['Color'], node.inputs['Color'])
        tree.links.new(node.outputs['Normal'], shader.inputs['Normal'])
        normal = node.outputs['Normal']
        mat['hs2_normal_file'] = str(paths['normal'])
        mat['gem2_normal_encoding'] = 'rgb-opengl'
    hair.install(mat, shader, textures, md, data['color_space'], normal)
    mat['hs2_source_metadata'] = json.dumps(md, ensure_ascii=False)
    mat['hs2_source_albedo'] = str(paths['albedo'])
    mat['gem2_diffuse_source'] = str(paths['albedo'])
    mat['hs2_shader'] = md['ShaderName']
    mat.use_backface_culling = False
