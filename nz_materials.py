"""Lossless NZ source PBR and an explicit, non-baked stock-GOH approximation.

FBX cannot carry arbitrary PBR/alpha graphs. Its adjacent .nz-materials.json
records verified texture identities and recipes. The original RGB is never
lit, tinted, AO-multiplied, or replaced by a material-name heuristic.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import tempfile

import bpy
import numpy as np

FORMAT = 'nz-ue3-pbr-1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pixels(image):
    w, h = image.size[:]
    pixels = np.empty(w*h*4, np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape((h, w, 4))


def _derived(name, pixels, *, noncolor=True):
    h, w, _ = pixels.shape
    image = bpy.data.images.new(name, width=w, height=h, alpha=True)
    image.colorspace_settings.name = 'Non-Color' if noncolor else 'sRGB'
    image.alpha_mode = 'CHANNEL_PACKED' if noncolor else 'STRAIGHT'
    image.pixels.foreach_set(np.asarray(pixels, np.float32).ravel())
    image.file_format = 'PNG'
    image.pack()
    return image


def _gltf_output_group():
    # Use Blender's complete current glTF interface. A hand-made AO-only group
    # works for export, but shadows the official group on the next import and
    # crashes Blender 5.2's iridescence/volume setup with missing sockets.
    from io_scene_gltf2.blender.com.material_helpers import create_settings_group, get_gltf_node_name
    group = bpy.data.node_groups.get(get_gltf_node_name())
    if group is None:
        return create_settings_group(get_gltf_node_name())
    template = create_settings_group('NZ glTF interface template')
    try:
        present = {item.name for item in group.interface.items_tree
                   if item.item_type == 'SOCKET' and item.in_out == 'INPUT'}
        for item in template.interface.items_tree:
            if item.item_type == 'SOCKET' and item.in_out == 'INPUT' and item.name not in present:
                socket = group.interface.new_socket(item.name, in_out='INPUT', socket_type=item.socket_type)
                socket.default_value = item.default_value
    finally:
        bpy.data.node_groups.remove(template)
    return group


def configure(material, entry, images):
    """Images are already validated. Rebuild only this material's node graph."""
    material.use_nodes = True
    material.diffuse_color = (1, 1, 1, 1)
    material.use_backface_culling = not bool(entry.get('two_sided', False))
    material['gem2_nz_surface'] = FORMAT
    material['gem2_nz_material'] = entry['name']
    material['gem2_nz_recipe'] = json.dumps({k: v for k, v in entry.items() if k != 'maps'}, ensure_ascii=False)
    material['gem2_normal_encoding'] = 'rgb-opengl'
    material['gem2_blend_mode'] = entry.get('blend', 'test')
    material['gem2_hs2_alpha_coverage'] = {'test': 'cutout', 'none': 'opaque', 'blend': 'blend'}[material['gem2_blend_mode']]
    material['gem2_sidedness'] = 'two-sided' if entry.get('two_sided') else 'single-sided'
    material['gem2_nz_clip'] = float(entry.get('alpha_clip', .333))
    material['gem2_nz_material_role'] = entry.get('role', 'other')
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output = nodes.new('ShaderNodeOutputMaterial')
    output.location = (780, 200)
    shader = nodes.new('ShaderNodeBsdfPrincipled')
    shader.location = (450, 200)
    shader.inputs['Roughness'].default_value = float(entry.get('roughness', math.sqrt(2/82)))
    shader.inputs['Specular IOR Level'].default_value = float(entry.get('specular_level', .5))
    links.new(shader.outputs['BSDF'], output.inputs['Surface'])
    uv = nodes.new('ShaderNodeUVMap')
    uv.location = (-900, 100)
    inputs = {}
    if 'rmo' in images:
        pixels = _pixels(images['rmo'])
        for index, kind in enumerate(('roughness', 'metallic', 'ao')):
            channel = np.ones_like(pixels)
            channel[:, :, :3] = pixels[:, :, index:index+1]
            images[kind] = _derived(images['rmo'].name+'_'+kind, channel)
    for i, (kind, image) in enumerate(images.items()):
        node = nodes.new('ShaderNodeTexImage')
        node.name = 'NZ '+kind
        node.label = 'NZ original '+kind
        node.location = (-650, 500-i*240)
        node.image = image
        links.new(uv.outputs['UV'], node.inputs['Vector'])
        inputs[kind] = node
    links.new(inputs['diffuse'].outputs['Color'], shader.inputs['Base Color'])
    blend = material['gem2_blend_mode']
    if blend == 'test':
        clip = nodes.new('ShaderNodeMath')
        clip.operation = 'GREATER_THAN'
        clip.inputs[1].default_value = material['gem2_nz_clip']
        clip.label = 'Original UE3 opacity threshold'
        clip.location = (180, -150)
        links.new(inputs['diffuse'].outputs['Alpha'], clip.inputs[0])
        links.new(clip.outputs[0], shader.inputs['Alpha'])
    elif blend == 'blend':
        links.new(inputs['diffuse'].outputs['Alpha'], shader.inputs['Alpha'])
    else:
        shader.inputs['Alpha'].default_value = 1.
    if 'normal' in inputs:
        normal = nodes.new('ShaderNodeNormalMap')
        normal.location = (180, -400)
        links.new(inputs['normal'].outputs['Color'], normal.inputs['Color'])
        links.new(normal.outputs['Normal'], shader.inputs['Normal'])
    for kind, socket in (('roughness', 'Roughness'), ('metallic', 'Metallic'), ('specular', 'Specular Tint')):
        if kind in inputs:
            links.new(inputs[kind].outputs['Color'], shader.inputs[socket])
    if 'ao' in inputs:
        node = nodes.new('ShaderNodeGroup')
        node.node_tree = _gltf_output_group()
        node.label = 'Original AO, not painted into diffuse'
        links.new(inputs['ao'].outputs['Color'], node.inputs['Occlusion'])


def restore(filepath, materials):
    filepath = Path(filepath)
    sidecar = filepath.with_suffix('.nz-materials.json')
    if not sidecar.is_file():
        return 0
    document = json.loads(sidecar.read_text('utf8'))
    if document.get('format') != FORMAT:
        raise ValueError('Unknown NZ material sidecar: '+str(sidecar))
    entries = document['materials']
    restored, cache = 0, {}
    for material in materials:
        key = material.get('gem2_nz_material', material.get('gem2_hs2_fbx_material', material.name))
        if key not in entries:
            key = re.sub(r'\.\d{3}$', '', key)
        entry = entries.get(key)
        if entry is None:
            print('[nz-material] missing entry:', material.name)
            continue
        images = {}
        # Validate the complete material before modifying its original graph.
        for kind, row in entry['maps'].items():
            path = (sidecar.parent/row['file']).resolve()
            if not path.is_relative_to(sidecar.parent.resolve()) or not path.is_file() or sha(path) != row['sha256']:
                raise ValueError('NZ map changed or missing: '+str(path))
            color = row.get('colorspace', 'sRGB' if kind == 'diffuse' else 'Non-Color')
            identity = (str(path), color)
            if identity not in cache:
                image = bpy.data.images.load(str(path), check_existing=False)
                image.colorspace_settings.name = color
                if color == 'Non-Color':
                    image.alpha_mode = 'CHANNEL_PACKED'
                cache[identity] = image
            images[kind] = cache[identity]
        configure(material, dict(entry, name=key), images)
        restored += 1
    return restored


def write_sidecar(filepath, materials):
    """Stage every original/derived PBR channel with content identities."""
    from .texture_export import TextureStager
    filepath = Path(filepath)
    folder = filepath.with_suffix('.nz-textures')
    folder.mkdir(parents=True, exist_ok=True)
    stager = TextureStager(str(folder))
    entries = {}
    for material in materials:
        if material.get('gem2_nz_surface') != FORMAT:
            continue
        entry = json.loads(material['gem2_nz_recipe'])
        entry['name'] = material.name
        maps = {}
        for node in material.node_tree.nodes:
            if node.type != 'TEX_IMAGE' or not node.image or not node.name.startswith('NZ '):
                continue
            kind = node.name[3:]
            ref = stager.stage(node.image, role='nz-source-'+kind, source_label=material.name+':'+kind)
            path = Path(ref['path'])
            maps[kind] = dict(file=path.relative_to(filepath.parent).as_posix(), sha256=sha(path),
                             colorspace=node.image.colorspace_settings.name)
        entry['maps'] = maps
        entries[material.name] = entry
    if entries:
        filepath.with_suffix('.nz-materials.json').write_text(json.dumps(
            dict(format=FORMAT, materials=entries), ensure_ascii=False, indent=2), 'utf8')
    return len(entries)


def stage_diffuse(stager, material):
    if material.get('gem2_nz_surface') != FORMAT:
        return None
    node = material.node_tree.nodes.get('NZ diffuse')
    if node is None or node.image is None:
        return None
    image = node.image
    if material.get('gem2_blend_mode') != 'test':
        return stager.stage(image, role='diffuse', source_label=material.name)
    pixels = _pixels(image)
    pixels[:, :, 3] = (pixels[:, :, 3] > float(material['gem2_nz_clip'])).astype(np.float32)
    derived = _derived('NZ thresholded '+image.name, pixels, noncolor=False)
    try:
        return stager.stage(derived, role='diffuse', source_label=material.name,
                            variant='nz-clip-'+hashlib.sha256(pixels.tobytes()).hexdigest())
    finally:
        bpy.data.images.remove(derived)


def _sample(image, size):
    from .hs2_native_surface import sample_roughness
    pixels = _pixels(image)
    return np.stack([sample_roughness(pixels[:, :, i], size) for i in range(3)], axis=2)


def stage_specular(stager, material, texture_format='TGA'):
    if material.get('gem2_nz_surface') != FORMAT:
        return None
    from .hs2_native_surface import sample_roughness
    nodes = material.node_tree.nodes
    base = nodes['NZ diffuse'].image
    size = min(2048, max(base.size))
    rough_node = nodes.get('NZ roughness')
    shader = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    rough = (sample_roughness(_pixels(rough_node.image)[:, :, 0], size) if rough_node else
             np.full((size, size), float(shader.inputs['Roughness'].default_value), np.float32))
    metal_node = nodes.get('NZ metallic')
    metal = _sample(metal_node.image, size)[:, :, :1] if metal_node else 0.
    color = _sample(base, size)
    # sRGB texture RGB is converted to linear reflectance, not baked lighting.
    color = np.where(color <= .04045, color/12.92, ((color+.055)/1.055)**2.4)
    level = float(shader.inputs['Specular IOR Level'].default_value)
    f0 = .08*level*(1.-metal)+color*metal
    spec = nodes.get('NZ specular')
    if spec:
        f0 = np.broadcast_to(f0, color.shape)*_sample(spec.image, size)
    smooth = 1.-np.clip(rough, 0., 1.)
    pixels = np.empty((size, size, 4), np.uint8)
    pixels[:, :, :3] = np.rint(np.clip(f0*(1.+7.*smooth[:, :, None]**2), 0., 1.)*255).astype(np.uint8)
    pixels[:, :, 3] = np.rint(smooth*255).astype(np.uint8)
    digest = hashlib.sha256(pixels.tobytes()).hexdigest()[:20]
    header = struct.pack('<BBBHHBHHHHBB', 0, 0, 2, 0, 0, 0, 0, 0, size, size, 32, 8)
    with tempfile.TemporaryDirectory(prefix='gem2_nz_surface_') as scratch:
        path = Path(scratch)/('nz_'+digest+'_specular.tga')
        path.write_bytes(header+pixels[:, :, [2, 1, 0, 3]].tobytes())
        if texture_format == 'DDS':
            from .mowas2_pipeline import _compress_tga_to_dds
            output = path.with_suffix('.dds')
            _compress_tga_to_dds(str(path), str(output), 'blend')
            path = output
        ref = stager.stage_native_file(str(path), role='specular')
    return ref
