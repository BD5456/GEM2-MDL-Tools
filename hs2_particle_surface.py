"""Installed Hovl CenterGlow DX11 arithmetic; no illumination or geometry bake.

The native Blend keeps Transparent + Emission for One/One blending. FBX carries
ordinary image/emission channels and a small material property that GEM2 can
restore after either Blender FBX importer has finished.
"""
import hashlib
import json
from pathlib import Path

import bpy
import numpy as np

SHADER = 'Hovl/Particles/Add_CenterGlow'
RECIPE = 'Hovl-CenterGlow-static-DX11-v1'
FORMAT = 'HS2-particle-surface-1'
REQUIRED = {'_Blend2', '_Usecenterglow', '_Usedepth', '_Depthpower',
            '_SpeedMainTexUVNoiseZW', '_DistortionSpeedXYPowerZ'}


def supports(md):
    return (md['ShaderName'].strip() == SHADER
            and set(md['TextureNames']) <= {'_MainTex', '_Noise', '_Flow', '_Mask', '_texcoord'})


def portable_images(folder, md, manifest, loader, mesh_source=None):
    if not supports(md):
        return None
    from . import composite as c
    fs = dict(_Emission=2, _Blend2=1, _Usecenterglow=0, _Usedepth=0, _Depthpower=1)
    fs.update(c._pairs(md, 'Float'))
    if fs['_Blend2'] != 1:
        return None  # Do not apply additive rules to a custom destination blend.
    signature = {k: v for k, v in md.items() if k not in
                 {'MaterialName', 'OriginalName', 'Group', 'RendererName', 'RendererPath', 'MaterialIndex'}}
    source = mesh_source if mesh_source and mesh_source.get('colors') else None
    key = hashlib.sha256(json.dumps([RECIPE, manifest['ColorSpace'], signature, source],
                                   sort_keys=True).encode()).hexdigest()[:20]
    output = folder / 'portable' / ('hovl_' + key + '_radiance.png')
    scale_file = output.with_suffix('.json')
    missing = sorted(REQUIRED - set(md['FloatNames']) - set(md['VectorNames']))
    warning = 'Static t=0 particle maps; Unity scroll, scene-depth fading and camera bloom are not baked.'
    if missing:
        warning += ' Older capture lacks controls; shader defaults used: ' + ', '.join(missing)
    if fs['_Usecenterglow'] != 0:
        warning += ' UV0.z centre-glow control is unavailable; retained as source data.'
    if not output.is_file() or not scale_file.is_file():
        linear = manifest['ColorSpace'] == 'Linear'
        smp = c.Sampler(folder, md, loader, linear)
        sizes = [smp.load(slot).shape[:2] for slot in ('_MainTex', '_Noise', '_Flow', '_Mask')
                 if smp.present(slot)] or [(4, 4)]
        h, w = max(s[0] for s in sizes), max(s[1] for s in sizes)
        result = np.empty((h, w, 4), np.float32)
        tint = c._color(md, '_Color', (.5, .5, .5, 1), linear)
        distortion = c._vector(md, '_DistortionSpeedXYPowerZ', (0, 0, 0, 0))
        for row in range(0, h, 64):
            end = min(h, row + 64)
            u, v = np.meshgrid((np.arange(w) + .5) / w, (np.arange(row, end) + .5) / h)
            uv = np.stack((u, v), -1)
            mask = smp.sample('_Mask', uv)
            flow = smp.sample('_Flow', uv)
            main_uv = smp.st('_MainTex', uv) if smp.present('_MainTex') else uv
            main_uv = main_uv - flow[..., :2] * mask[..., :2] * distortion[2]
            main = smp.sample('_MainTex', main_uv, apply_st=False)
            noise = smp.sample('_Noise', uv)
            # Actual fragment instructions multiply source alpha twice in A,
            # once in RGB; _Emission affects output RGB and A alike.
            rgba = main * noise * tint
            rgba *= (main[..., 3:4] * noise[..., 3:4] * tint[3])
            result[row:end] = rgba * max(0, fs['_Emission'])
        if source:
            from .shader_bridge import _mesh_pixels
            for ys, xs, _uv1, colors in _mesh_pixels(source, w, h):
                result[ys, xs] *= colors * colors[..., 3:4]
        strength = max(1., float(result[..., :3].max()))
        result[..., :3] /= strength
        # The portable ordinary-FBX fallback is an emissive alpha surface.
        # Its alpha removes black texels; the additive graph below has zero
        # occlusion and uses only RGB radiance, exactly like ColorMask RGB.
        result[..., 3] = np.max(result[..., :3], axis=-1)
        if linear:
            result[..., :3] = c.encode(result[..., :3])
        image = c._save_portable(output, result, loader, RECIPE)
        scale_file.write_text(json.dumps({'strength': strength}), encoding='utf-8')
    else:
        image = loader(output, 'sRGB')
        strength = json.loads(scale_file.read_text('utf-8'))['strength']
    return dict(albedo=image, strength=strength, warning=warning, recipe=RECIPE)


def install(mat, shader, base, bundle):
    """Keep FBX-readable Principled channels as well as exact Blend output."""
    tree = mat.node_tree
    base.name = base.label = 'HS2 particle radiance'
    shader.inputs['Base Color'].default_value = (0, 0, 0, 1)
    for link in list(shader.inputs['Base Color'].links):
        tree.links.remove(link)
    tree.links.new(base.outputs['Color'], shader.inputs['Base Color'])
    tree.links.new(base.outputs['Color'], shader.inputs['Emission Color'])
    tree.links.new(base.outputs['Alpha'], shader.inputs['Alpha'])
    shader.inputs['Emission Strength'].default_value = bundle['strength']
    shader.inputs['Specular IOR Level'].default_value = 0
    shader.inputs['Roughness'].default_value = 1
    path = Path(bpy.path.abspath(base.image.filepath))
    mat['hs2_particle_surface'] = json.dumps(dict(
        format=FORMAT, recipe=RECIPE, shader=SHADER, blend='additive',
        image=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        strength=bundle['strength']), sort_keys=True)
    mat['hs2_composite_recipe'] = RECIPE
    mat['hs2_bridge_family'] = 'hovl-particle'
    mat['hs2_surface_mode'] = 'additive'
    mat['hs2_support_level'] = 'explicit-colour-recipe'
    mat['hs2_preview_warning'] = bundle['warning']
    restore(mat)


def restore(mat):
    """Restore only a tagged, hash-matched material; leave authored edits alone."""
    if not mat.get('hs2_particle_surface') or not mat.node_tree:
        return False
    contract = json.loads(mat['hs2_particle_surface'])
    if (contract.get('format') != FORMAT or contract.get('recipe') != RECIPE
            or contract.get('shader') != SHADER or contract.get('blend') != 'additive'):
        return False
    if mat.get('gem2_hs2_particle_restored') == contract['sha256']:
        # Dithered EEVEE surfaces can occlude an additive attachment as black.
        # Repair already-restored tagged materials without rebuilding nodes.
        changed = mat.surface_render_method != 'BLENDED' or not mat.use_transparency_overlap
        mat.surface_render_method = 'BLENDED'
        mat.use_transparency_overlap = True
        return changed
    tree = mat.node_tree
    image_node = None
    for node in tree.nodes:
        if node.type != 'TEX_IMAGE' or not node.image:
            continue
        path = Path(bpy.path.abspath(node.image.filepath))
        if path.name == contract['image'] and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == contract['sha256']:
            image_node = node
            break
    if image_node is None:
        return False
    # The alpha is only the conventional-FBX fallback coverage. Radiance RGB
    # remains independent of it, including filtered low-alpha edge texels.
    image_node.image.colorspace_settings.name = 'sRGB'
    image_node.image.alpha_mode = 'CHANNEL_PACKED'
    output = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if output is None:
        return False
    transparent = tree.nodes.new('ShaderNodeBsdfTransparent')
    transparent.name = 'HS2 particle zero occlusion'
    glow = tree.nodes.new('ShaderNodeEmission')
    glow.name = 'HS2 particle source emission'
    glow.inputs['Strength'].default_value = contract['strength']
    tree.links.new(image_node.outputs['Color'], glow.inputs['Color'])
    add = tree.nodes.new('ShaderNodeAddShader')
    add.name = 'HS2 verified additive output'
    tree.links.new(transparent.outputs[0], add.inputs[0])
    tree.links.new(glow.outputs[0], add.inputs[1])
    tree.links.new(add.outputs[0], output.inputs['Surface'])
    mat.surface_render_method = 'BLENDED'
    mat.use_transparency_overlap = True
    mat['gem2_hs2_particle_restored'] = contract['sha256']
    mat['gem2_blend_mode'] = 'additive'
    return True


_SEEN = {}
_PENDING = set()


def _key(mat):
    # Blender reuses freed ID addresses during successive imports. The session
    # UID distinguishes the new material even when its tag and address match.
    return mat.as_pointer(), getattr(mat, 'session_uid', None)


def _restore_pending():
    pending = set(_PENDING)
    _PENDING.clear()
    for mat in bpy.data.materials:
        if _key(mat) not in pending:
            continue
        try:
            restore(mat)
        except Exception as exc:
            print('HS2 particle material warning:', mat.name, str(exc))
    return None


@bpy.app.handlers.persistent
def _particle_import_post(scene, depsgraph=None):
    # Node edits run after the importer finishes wiring all material links.
    # Importers may create a material before attaching custom properties. Only
    # remember tagged contracts, so that first empty observation cannot hide it.
    for mat in bpy.data.materials:
        contract = mat.get('hs2_particle_surface')
        pointer = _key(mat)
        if contract and _SEEN.get(pointer) != contract:
            _SEEN[pointer] = contract
            _PENDING.add(pointer)
    if _PENDING and not bpy.app.timers.is_registered(_restore_pending):
        bpy.app.timers.register(_restore_pending, first_interval=.1)


@bpy.app.handlers.persistent
def _particle_load_post(_unused):
    _SEEN.clear()
    _PENDING.clear()


def install_auto_restore():
    for handlers, callback in ((bpy.app.handlers.depsgraph_update_post, _particle_import_post),
                               (bpy.app.handlers.load_post, _particle_load_post)):
        if callback not in handlers:
            handlers.append(callback)


def uninstall_auto_restore():
    for handlers, callback in ((bpy.app.handlers.depsgraph_update_post, _particle_import_post),
                               (bpy.app.handlers.load_post, _particle_load_post)):
        if callback in handlers:
            handlers.remove(callback)
    if bpy.app.timers.is_registered(_restore_pending):
        bpy.app.timers.unregister(_restore_pending)
    _SEEN.clear()
    _PENDING.clear()
