"""Portable source-BSDF opacity for the HS2 FBX export route.

No render bake or name inference. Read the active Principled Alpha connection;
retain image alpha, constants and image-alpha times a scalar. Only derived
export copies are changed. Verified native/HS2 cutout contracts take priority.
"""
import math

import bpy
import numpy as np


class UnsupportedOpacity(ValueError):
    pass


def _upstream(socket):
    seen=set()
    while socket.is_linked:
        link=socket.links[0]
        node=link.from_node
        if node.type!='REROUTE':return node,link.from_socket
        if node.as_pointer() in seen:raise UnsupportedOpacity('cyclic alpha graph')
        seen.add(node.as_pointer());socket=node.inputs[0]
    return None,socket


def _expression(socket,image,color_node,depth=0):
    if depth>12:raise UnsupportedOpacity('alpha graph is too deep')
    node,output=_upstream(socket)
    if node is None:return 'constant',float(output.default_value)
    if node.type=='VALUE':return 'constant',float(output.default_value)
    if node.type=='TEX_IMAGE' and output.name=='Alpha':
        if node.image!=image or color_node!=node:
            raise UnsupportedOpacity('separate/transformed opacity map is not a proven diffuse-alpha connection')
        return 'image-alpha',1.
    if node.type=='MATH' and node.operation=='MULTIPLY':
        a,b=[_expression(s,image,color_node,depth+1) for s in list(node.inputs)[:2]]
        if a[0]=='constant' and b[0]=='constant':return 'constant',a[1]*b[1]
        if a[0]=='constant':a,b=b,a
        if a[0]=='image-alpha' and b[0]=='constant' and 0.<=b[1]<=1.:
            return a[0],a[1]*b[1]
    raise UnsupportedOpacity('unsupported alpha expression '+node.type)


def source_recipe(material,image):
    """Return an evidenced opacity expression; do not infer from render method.

FBX imports set DITHERED even for opaque materials. That flag, a filename, or
an unused alpha channel is not evidence for translucency.
"""
    if not material or not material.use_nodes:return None
    coverage=material.get('gem2_hs2_alpha_coverage')
    verified_blend=(coverage=='blend' and material.get('gem2_blend_mode')=='blend')
    if (str(material.get('gem2_blend_mode','')).lower() in {'none','test','blend'}
            and not verified_blend):return None
    if coverage in {'opaque','cutout'}:return None
    tree=material.node_tree
    output=next((n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
    if output is None:return None
    shader,_=_upstream(output.inputs['Surface'])
    if shader is None or shader.type!='BSDF_PRINCIPLED':return None
    color_node,_=_upstream(shader.inputs['Base Color'])
    try:
        kind,factor=_expression(shader.inputs['Alpha'],image,color_node)
    except (UnsupportedOpacity,TypeError,ValueError) as error:
        print('[source-opacity] warning:',material.name,str(error),'| keep legacy alpha treatment')
        return None
    if not math.isfinite(factor) or not 0.<=factor<=1.:
        print('[source-opacity] warning:',material.name,'alpha factor is outside [0,1]')
        return None
    if kind=='image-alpha' and image and image.alpha_mode=='NONE':
        # Blender's Alpha output is 1 when image alpha is explicitly ignored.
        kind='constant'
    recipe=dict(kind=kind,factor=factor)
    if verified_blend:
        # The verified FBX coverage contract must survive the later global
        # alpha-test preference. Still require the actual supported BSDF alpha
        # connection above; an unused channel or render flag is insufficient.
        recipe['blend_mode']='blend'
    return recipe


def alpha_mode(profile,recipe):
    """Preserve substantive used fractional alpha, not isolated AA/padding."""
    if recipe.get('blend_mode')=='blend':return 'blend'
    if recipe.get('kind')=='constant':
        return 'none' if float(recipe['factor'])>=253./255. else 'blend'
    if float(recipe.get('factor',1.))<253./255.:
        return 'blend'
    if not profile or not profile.get('has_alpha'):return None
    if float(profile.get('partial_ratio',0.))>.02:return 'blend'
    if float(profile.get('transparent_ratio',0.))>.01:
        # This alpha is connected and used, including at atlas boundaries.
        # Filename-only padding guesses must not erase the evidenced cutout.
        return 'test'
    return None


def stage_source_alpha(stager,material,image):
    """Stage independent alpha consumers; never overwrite a shared source image."""
    recipe=source_recipe(material,image)
    if recipe is None:return None
    factor=recipe['factor']
    if ((recipe['kind']=='image-alpha' and abs(factor-1.)<1e-7)
            or (recipe['kind']=='constant' and factor>=253./255.)):
        # Opaque consumers ignore the stored alpha, without resaving huge RGB
        # images. Isolate them from consumers that actually use image alpha.
        variant=('verified-source-blend-alpha' if recipe.get('blend_mode')=='blend'
                 else 'used-source-alpha' if recipe['kind']=='image-alpha' else 'used-source-opaque')
        ref=stager.stage(image,source_label=material.name,role='diffuse',variant=variant)
    else:
        width,height=image.size
        if not width or not height:return None
        pixels=np.empty(width*height*4,dtype=np.float32)
        image.pixels.foreach_get(pixels)
        pixels=pixels.reshape((-1,4))
        pixels[:,3]=(factor if recipe['kind']=='constant' else pixels[:,3]*factor)
        derived=bpy.data.images.new('source_alpha_'+image.name,width=width,height=height,alpha=True,
                                    float_buffer=bool(image.is_float))
        try:
            derived.colorspace_settings.name=image.colorspace_settings.name
            derived.alpha_mode='STRAIGHT'
            derived.pixels.foreach_set(pixels.ravel())
            derived.file_format='PNG'
            variant='source-alpha-%s-%.9g'%(recipe['kind'],factor)
            if recipe.get('blend_mode')=='blend':variant+='-verified-blend'
            ref=stager.stage(derived,source_label=material.name,role='diffuse',variant=variant)
        finally:
            bpy.data.images.remove(derived)
    ref['_gem2_source_opacity']=recipe
    return ref
