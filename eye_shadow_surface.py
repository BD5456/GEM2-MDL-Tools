"""An alpha shadow shell is not a reflective physical coating on the eye."""


def configure_shadow_overlay(material, shader):
    """Preserve composed RGB/alpha/UV; remove specular and double shadowing.

    Hanmen's verified forward pass is unlit black alpha blend, with no shadow
    caster. Keep a standard diffuse input for portable texture discovery; the
    ray bypass also preserves the no-caster intent after merging into a body.
    """
    shader.inputs['Specular IOR Level'].default_value = 0.
    shader.inputs['Metallic'].default_value = 0.
    shader.inputs['Roughness'].default_value = 1.
    tree = material.node_tree
    path = tree.nodes.get('GEM2 eye shadow ray bypass')
    if path is None:
        path = tree.nodes.new('ShaderNodeLightPath')
        path.name = path.label = 'GEM2 eye shadow ray bypass'
        transparent = tree.nodes.new('ShaderNodeBsdfTransparent')
        transparent.name = 'GEM2 eye shadow non-caster'
        mix = tree.nodes.new('ShaderNodeMixShader')
        mix.name = 'GEM2 eye shadow surface'
        tree.links.new(path.outputs['Is Shadow Ray'], mix.inputs[0])
        tree.links.new(shader.outputs['BSDF'], mix.inputs[1])
        tree.links.new(transparent.outputs[0], mix.inputs[2])
        output = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
        tree.links.new(mix.outputs[0], output.inputs['Surface'])
    material.surface_render_method = 'BLENDED'
    material['gem2_eye_shadow_surface'] = 'soft-no-specular-no-shadow-caster-1'
