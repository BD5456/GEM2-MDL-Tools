"""Verified HS2 skin and cloth to the stock GOH specular/gloss channels.

RGB carries a gloss-weighted dielectric Phong peak; A carries smoothness.
GOH's native full_specular flag makes the stock shader read both. It remains
a Phong approximation, not Unity BRDF/SSS. No shader mod or metadata tag is
required, and no lighting is painted into albedo or coverage.
"""
import hashlib
from pathlib import Path
import struct
import tempfile

import bpy
import numpy as np

RECIPE='hs2-stock-specular-gloss-2'
CLOTH_RECIPE='hs2-stock-cloth-metal-gloss-1'
_CLOTH_SHADERS={'AIT/Clothes','AIT/Clothes Alpha','AIT/Clothes True',
                'AIT/Clothes Alpha True','AIT/Clothes Alpha True BackCull',
                'AIT/Item','AIT/Item studio','AIT/Item Meka studio'}


def _parameter(material, name):
    shader=next((n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
    if shader is None:return None
    socket=shader.inputs[name]
    if not socket.is_linked:
        value=socket.default_value
        return np.array(value[:3]) if hasattr(value,'__len__') else float(value)
    link=socket.links[0];node=link.from_node
    if node.type!='TEX_IMAGE' or node.image is None or link.from_socket.name!='Color':return None
    if node.inputs['Vector'].is_linked:
        vector=node.inputs['Vector'].links[0].from_node
        if vector.type!='UVMAP' or vector.uv_map not in {'','uv_main','UVMap'}:return None
    image=node.image
    if name!='Base Color' and image.colorspace_settings.name!='Non-Color':return None
    w,h=image.size[:]
    if not w or not h:return None
    pixels=np.empty(w*h*4,np.float32);image.pixels.foreach_get(pixels)
    pixels=pixels.reshape((h,w,4))
    return pixels[:,:,:3] if name=='Base Color' else pixels[:,:,0]


def _known_cloth(material):
    return bool(material.get('hs2_stock_item_surface')
                and material.get('hs2_shader') in _CLOTH_SHADERS)


def _roughness(material):
    if (material.get('gem2_hs2_surface_contract')!='HS2-skin-surface-1'
            or material.get('hs2_shader') not in {'AIT/Skin True','AIT/Skin True Face'}):
        return None
    shader=next((n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
    if shader is None:return None
    socket=shader.inputs['Roughness']
    if not socket.is_linked:return float(socket.default_value)
    link=socket.links[0];node=link.from_node
    if node.type!='TEX_IMAGE' or node.image is None or link.from_socket.name!='Color':return None
    if node.inputs['Vector'].is_linked:
        vector=node.inputs['Vector'].links[0].from_node
        if vector.type!='UVMAP' or vector.uv_map not in {'','uv_main'}:return None
    image=node.image
    if image.colorspace_settings.name!='Non-Color':return None
    w,h=image.size[:]
    if not w or not h:return None
    pixels=np.empty(w*h*4,np.float32);image.pixels.foreach_get(pixels)
    return pixels.reshape((h,w,4))[:,:,0]


def sample_roughness(source,size):
    if np.isscalar(source):return np.full((size,size),np.clip(source,0.,1.),np.float32)
    h,w=source.shape
    x=(np.arange(size)+.5)*w/size-.5;y=(np.arange(size)+.5)*h/size-.5
    left,bottom=np.floor(x).astype(int),np.floor(y).astype(int)
    fx,fy=x-left,y-bottom
    right,top=np.clip(left+1,0,w-1),np.clip(bottom+1,0,h-1)
    left,bottom=np.clip(left,0,w-1),np.clip(bottom,0,h-1)
    a=source[bottom[:,None],left]*(1.-fx)+source[bottom[:,None],right]*fx
    b=source[top[:,None],left]*(1.-fx)+source[top[:,None],right]*fx
    return np.clip(a*(1.-fy[:,None])+b*fy[:,None],0.,1.).astype(np.float32)


def phong_pixels(roughness, specular_level=.5):
    """Bounded legacy-Phong approximation, not a Unity BRDF reconstruction.

    Stock GOH multiplies RGB by an *unnormalized* Phong lobe. The old fixed
    10/255 RGB discarded glossy skin/lip contrast even where A was correct.
    Retain the dielectric base and compensate the peak in glossy texels only;
    do not globally brighten skin or invent face/UV-specific painted highlights.
    A remains the engine's relative shininess, not transparency. Environment
    intensity/power and light position still control the visible reflection.
    """
    smooth=1.-np.clip(np.nan_to_num(roughness,nan=1.),0.,1.)
    f0=.08*np.clip(specular_level,0.,1.)
    peak=np.clip(f0*(1.+7.*smooth*smooth),0.,.64)
    pixels=np.empty(smooth.shape+(4,),np.uint8)
    pixels[:,:,:3]=np.rint(peak[:,:,None]*255).astype(np.uint8)
    pixels[:,:,3]=np.rint(smooth*255).astype(np.uint8)
    return pixels


def stage(stager,material,texture_format='DDS'):
    if _known_cloth(material):
        return _stage_cloth(stager,material,texture_format)
    source=_roughness(material)
    if source is None:return None
    size=16 if np.isscalar(source) else 1024
    shader=next(n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    specular=shader.inputs['Specular IOR Level']
    # Unknown linked reflectance must not be guessed. Its existing export path
    # remains available; only this optional, verified skin conversion is omitted.
    if specular.is_linked:return None
    pixels=phong_pixels(sample_roughness(source,size),float(specular.default_value))
    return _stage_pixels(stager,pixels,texture_format,RECIPE)


def cloth_phong_pixels(roughness, metallic, color, specular_level=.5):
    """Native reflectance, not an inverted-white roughness-as-specular map.

    Fabric retains a bounded dielectric peak; actual metallic texels use their
    linear albedo F0. Smoothness belongs in specular A, never in diffuse alpha.
    """
    rough=np.clip(np.nan_to_num(roughness,nan=1.),0.,1.)
    smooth=1.-rough
    metal=np.clip(np.nan_to_num(metallic,nan=0.),0.,1.)
    color=np.clip(np.nan_to_num(color,nan=0.),0.,1.)
    f0=.08*float(np.clip(specular_level,0.,1.))*(1.-metal[:,:,None])+color*metal[:,:,None]
    peak=np.clip(f0*(.25+.75*smooth[:,:,None]**2),0.,.75)
    pixels=np.empty(smooth.shape+(4,),np.uint8)
    pixels[:,:,:3]=np.rint(peak*255).astype(np.uint8)
    pixels[:,:,3]=np.rint(smooth*255).astype(np.uint8)
    return pixels


def _stage_cloth(stager,material,texture_format):
    rough=_parameter(material,'Roughness')
    metal=_parameter(material,'Metallic')
    color=_parameter(material,'Base Color')
    specular=_parameter(material,'Specular IOR Level')
    if any(value is None for value in (rough,metal,color,specular)) or not np.isscalar(specular):return None
    size=16 if all(np.ndim(value)<2 for value in (rough,metal,color)) else 1024
    rough=sample_roughness(rough,size);metal=sample_roughness(metal,size)
    if np.ndim(color)==1:
        color=np.broadcast_to(color,(size,size,3))
    else:
        color=np.stack([sample_roughness(color[:,:,i],size) for i in range(3)],axis=2)
    pixels=cloth_phong_pixels(rough,metal,color,specular)
    return _stage_pixels(stager,pixels,texture_format,CLOTH_RECIPE)


def _stage_pixels(stager,pixels,texture_format,recipe):
    size=pixels.shape[0]
    digest=hashlib.sha256(pixels.tobytes()).hexdigest()[:20]
    # Direct BGRA avoids Blender's float-image alpha unpremultiplication.
    header=struct.pack('<BBBHHBHHHHBB',0,0,2,0,0,0,0,0,size,size,32,8)
    payload=header+pixels[:,:,[2,1,0,3]].tobytes()
    with tempfile.TemporaryDirectory(prefix='gem2_hs2_surface_') as scratch:
        path=Path(scratch)/('hs2_native_'+digest+'_specular.tga')
        path.write_bytes(payload)
        if texture_format=='DDS':
            from .mowas2_pipeline import _compress_tga_to_dds
            dds=path.with_suffix('.dds')
            _compress_tga_to_dds(str(path),str(dds),'blend')
            path=dds
        ref=stager.stage_native_file(str(path),role='specular')
    ref['_gem2_hs2_native_surface']=dict(recipe=recipe)
    return ref
