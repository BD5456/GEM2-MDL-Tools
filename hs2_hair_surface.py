"""Hair07 portable reflectance + explicit source reference, no light bake.

Standalone on purpose: the same file is shipped with GEM2 to restore the
graph after FBX. Unity's internal substrate is NOT the portable diffuse.
The source half-vector-dependent horizontal ring is not
available to a light-agnostic BSDF: it is explicitly omitted, not frozen to
a camera/light or painted into the diffuse. Blender supplies its own lights
and reflection environment rather than Unity's scene-specific probe cubes.
"""
import json

FORMAT = 'HS2-hair07-surface-1'
RECIPE = 'hair07-portable-reflectance-source-reference-v2'
POLICY = 'portable colour-normal-coverage; dielectric source reflectance; GOH native lighting'
MODE_NODE = 'HS2 source reference (0=portable, 1=Unity lighting reference)'
SLOTS = ('_MainTex', '_ColorMask', '_ColorMask_B', '_MeshColorMask', '_MeshColorMask_B',
         '_Occlusion', '_Ring_onwoffb')


class Graph:
    def __init__(self, tree):
        self.tree = tree

    def node(self, kind, label):
        n = self.tree.nodes.new(kind)
        n.name = n.label = label
        n.location = (-1600 + (len(self.tree.nodes) % 8) * 220, -1800 - (len(self.tree.nodes) // 8) * 160)
        return n

    def set(self, socket, value):
        if hasattr(value, 'node'):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def s(self, op, a, b=0, label=''):
        n = self.node('ShaderNodeMath', label or 'Hair ' + op)
        n.operation = op
        self.set(n.inputs[0], a)
        self.set(n.inputs[1], b)
        return n.outputs[0]

    def v(self, op, a, b=(0, 0, 0), label=''):
        n = self.node('ShaderNodeVectorMath', label or 'Hair ' + op)
        n.operation = op
        self.set(n.inputs[0], a)
        self.set(n.inputs[3] if op == 'SCALE' else n.inputs[1], b)
        return n.outputs['Value'] if op in ('DOT_PRODUCT', 'LENGTH') else n.outputs['Vector']

    def sat(self, value, vector=False):
        if vector:
            return self.v('MINIMUM', self.v('MAXIMUM', value, (0, 0, 0)), (1, 1, 1))
        return self.s('MINIMUM', self.s('MAXIMUM', value, 0), 1)

    def mix(self, a, b, f):
        # MixRGB clamps the factor; the DXBC's gradient sum can exceed 1.
        return self.v('ADD', a, self.v('SCALE', self.v('SUBTRACT', b, a), f))

    def split(self, value):
        n = self.node('ShaderNodeSeparateXYZ', 'Hair components')
        self.set(n.inputs[0], value)
        return n.outputs

    def transfer(self, value, encode=False):
        parts = self.split(value)
        combine = self.node('ShaderNodeCombineXYZ', 'Hair source Gamma' if encode else 'Hair scene linear')
        for i in range(3):
            x = parts[i]
            if encode:
                lo = self.s('MULTIPLY', x, 12.92)
                hi = self.s('SUBTRACT', self.s('MULTIPLY', self.s('POWER', self.s('MAXIMUM', x, 0), 1 / 2.4), 1.055), .055)
                gate = self.s('GREATER_THAN', x, .0031308)
            else:
                lo = self.s('DIVIDE', x, 12.92)
                hi = self.s('POWER', self.s('DIVIDE', self.s('ADD', x, .055), 1.055), 2.4)
                gate = self.s('GREATER_THAN', x, .04045)
            self.set(combine.inputs[i], self.s('ADD', lo, self.s('MULTIPLY', self.s('SUBTRACT', hi, lo), gate)))
        return combine.outputs[0]


def portable_values(md):
    fs = dict(zip(md.get('FloatNames', []), md.get('FloatValues', [])))
    ex = fs.get('_ExGloss', 0)
    return dict(roughness=max(.02, min(1, 1 - max(fs.get('_Smoothness', 0), .8 * ex))),
                metallic=0.)


def build(mat, bsdf, textures, md, color_space, normal=None, portable_color=None):
    """Build live material arithmetic using captured source image nodes/ST."""
    g = Graph(mat.node_tree)
    if portable_color is None:
        socket = bsdf.inputs['Base Color']
        portable_color = (socket.links[0].from_socket if socket.is_linked
                          else tuple(socket.default_value)[:3])
    fs = dict(zip(md.get('FloatNames', []), md.get('FloatValues', [])))
    cs = dict(zip(md.get('ColorNames', []), md.get('ColorValues', [])))
    linear = color_space == 'Linear'
    extended = md.get('ShaderProfile') == 'asslie-hair07-maskB-mesh-v1' or (
        {'_ColorMask_A0B1', '_Mesh_onoff', '_Ringoff', '_Ringcontrolr_onoff'} <= set(fs))

    def colour(name, default):
        c = cs.get(name, dict(zip('rgba', (*default, 1))))
        def decode(v):
            return v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
        return tuple(decode(c[k]) if linear else c[k] for k in 'rgb')

    def texture(slot, default=(1, 1, 1)):
        node = textures.get(slot)
        if node is None:
            return default
        value = node.outputs['Color']
        if not linear and node.image.colorspace_settings.name == 'sRGB':
            value = g.transfer(value, True)
        return value

    def channel(value, i):
        return g.split(value)[i] if hasattr(value, 'node') else value[i]

    col = colour('_Color', (.5849056, .3172837, .3172837))
    top, under = colour('_TopColor', (0, 0, 0)), colour('_UnderColor', (0, .1044993, 1))
    spec = colour('_Specular', (.1549929, .6405537, .764151))
    switch = fs.get('_ColorMask_A0B1', 0) if extended else 0
    if extended:
        uv = g.node('ShaderNodeUVMap', 'Hair source UV1 tint masks')
        uv.uv_map = 'uv_nipple_and_shine'
        weight = 1
        for slot in ('_MeshColorMask', '_MeshColorMask_B'):
            source_uv = mat.node_tree.nodes.get(slot + ' UV')
            if source_uv:
                source_uv.uv_map = uv.uv_map
            # The installed Asslie shader declares A white and B BLACK.
            # Mirror portable compositing, including when both are null.
            default = (0, 0, 0) if slot == '_MeshColorMask_B' else (1, 1, 1)
            weight = g.s('MULTIPLY', weight, channel(texture(slot, default), 0))
        col = g.mix(col, colour('_MeshColor_01', (1, .6050749, 0)),
                    g.s('MULTIPLY', weight, fs.get('_Mesh_onoff', 0)))

    def grad(mask):
        wt = g.s('MINIMUM', g.s('POWER', channel(mask, 2), max(0, fs.get('_TopGradation', 1))), 1)
        wu = g.s('MINIMUM', g.s('POWER', channel(mask, 1), max(0, fs.get('_UnderGradation', 1))), 1)
        return g.mix(g.mix(col, top, wt), under, wu), g.s('ADD', wt, wu)

    if extended:
        alternate, w = grad(texture('_ColorMask_B'))
        col = g.sat(g.mix(col, alternate, g.s('MULTIPLY', w, switch)), True)
    main = texture('_MainTex')
    d = g.mix(g.v('SCALE', col, .745283), g.v('ADD', col, (.084, .049, .049)), channel(main, 2))
    d = g.mix(d, g.v('ADD', col, (.070588, .066353, .066353)), channel(main, 1))
    gradient, w = grad(texture('_ColorMask'))
    w = g.s('MULTIPLY', w, 1 - switch)
    control = g.mix(d, gradient, w)

    layer = g.node('ShaderNodeLayerWeight', 'Hair normal-dependent N dot V')
    layer.inputs['Blend'].default_value = .5
    if normal is not None:
        g.set(layer.inputs['Normal'], normal)
    facing = layer.outputs['Facing']
    sv = g.sat(g.s('SUBTRACT', 1.3, g.s('MULTIPLY', facing, 2)))
    mv = g.sat(g.s('SUBTRACT', 1.9, g.s('MULTIPLY', facing, 2)))
    ex = fs.get('_ExGloss', 0)
    smooth = max(fs.get('_Smoothness', 0), .8 * ex)
    roughness = g.s('SUBTRACT', 1, g.s('MULTIPLY', sv, smooth), 'Hair source view roughness')
    metal = g.s('MULTIPLY', mv, max(fs.get('_Metallic', 0), .5 * ex), 'Hair source view metallic')

    max_col = g.s('MAXIMUM', channel(col, 0), g.s('MAXIMUM', channel(col, 1), channel(col, 2)))
    power = g.s('MAXIMUM', g.s('MAXIMUM', g.s('ADD',
        g.s('ADD', g.s('MAXIMUM', g.s('MULTIPLY', g.s('SUBTRACT', max(spec), max_col), 2), 0),
              fs.get('_HighLight', 8.9)), g.s('SUBTRACT', 1, g.s('MULTIPLY', max_col, 4))), 2.7), 16 * ex)
    rim = g.s('POWER', facing, max(8 * ex, fs.get('_Rimpower', 2.35)))
    geom = g.node('ShaderNodeNewGeometry', 'Hair source reflection axes')
    n = normal if normal is not None else geom.outputs['Normal']
    # Source ring is abs(V.y - reflect(-V,N).y), not V.y - N.y.
    # Unity vertical +Y maps to Blender +Z; Incoming is -V.
    reflected = g.v('REFLECT', geom.outputs['Incoming'], n)
    ring = g.s('POWER', g.s('SUBTRACT', 1, g.sat(g.s('ABSOLUTE', g.s('SUBTRACT',
        g.s('MULTIPLY', channel(geom.outputs['Incoming'], 2), -1), channel(reflected, 2))))), power)
    ring_mask = g.v('SCALE', g.mix((1, 1, 1), texture('_Ring_onwoffb'),
                                fs.get('_Ringcontrolr_onoff', 0) if extended else 0),
                    1 - fs.get('_Ringoff', 0) if extended else 1)
    ring_v = g.v('SCALE', ring_mask, ring)
    rim_vec = g.v('SCALE', (1, 1, 1), g.s('MULTIPLY', rim, 2))
    auxiliary = g.sat(g.v('ADD', rim_vec, ring_v), True)
    tint = g.v('SCALE', spec, g.sat(g.s('ADD', max_col, .55)))
    tint = g.sat(g.v('SCALE', tint, .7), True)
    shaped = g.v('ADD', g.v('MULTIPLY', auxiliary, tint),
                 g.v('SCALE', g.sat(ring_v, True), .2 * ex))
    screened = g.sat(g.v('SUBTRACT', (1, 1, 1), g.v('MULTIPLY',
        g.v('SUBTRACT', (1, 1, 1), shaped),
        g.v('SUBTRACT', (1, 1, 1), g.v('SCALE', col, .745283)))), True)
    combined = g.v('ADD', screened, g.v('MULTIPLY', texture('_Occlusion'), control))
    substrate = g.sat(g.v('SCALE', g.mix(combined, control, w), .24), True)
    f0 = g.mix((.04, .04, .04), substrate, metal)
    reflectivity = g.s('ADD', .04, g.s('MULTIPLY', metal, .96))
    grazing = g.sat(g.s('ADD', g.s('MULTIPLY', sv, smooth), reflectivity))
    fresnel = g.mix(f0, g.v('SCALE', (1, 1, 1), grazing), g.s('POWER', facing, 5))
    surface_reduction = g.s('DIVIDE', 1, g.s('ADD', 1, g.s('POWER', roughness, 4)))
    # Source explicitly adds the authored auxiliary reflection alongside probes.
    # This is not an arbitrary brightness gain or light baked onto the albedo.
    reflection = g.v('SCALE', g.v('MULTIPLY', auxiliary, fresnel), surface_reduction)
    diffuse_energy = g.s('MULTIPLY', g.s('SUBTRACT', 1, metal), .96)
    # ForwardBase adds a literal .2 ambient to the energy-reduced diffuse.
    # Retain that authored floor; it is independent of Blender scene lighting.
    ambient = g.v('SCALE', substrate, g.s('MULTIPLY', diffuse_energy, .2))
    emission = g.v('ADD', reflection, ambient, 'Hair source auxiliary reflection + ambient .2')
    if not linear:
        substrate = g.transfer(substrate)
        emission = g.transfer(emission)
    # Unity's .24 substrate and metallic attenuation are coupled to its own
    # BRDF and probe lighting. Applying them to an ordinary FBX/GOH albedo
    # darkened the verified peach/gold hair to brown. Keep that source graph
    # as an explicit reference branch, not the default portable appearance.
    mode = g.node('ShaderNodeValue', MODE_NODE)
    mode.outputs[0].default_value = 0
    choose = mode.outputs[0]
    g.set(bsdf.inputs['Base Color'], g.mix(portable_color, substrate, choose))
    g.set(bsdf.inputs['Roughness'], roughness)
    g.set(bsdf.inputs['Metallic'], g.s('MULTIPLY', metal, choose))
    # Retain the source's authored colour reflectance as a dielectric specular
    # term. This portable approximation does not take diffuse energy away as
    # a metal would. No arbitrary gloss/brightness is added when Smoothness=0.
    reflectance = g.split(f0)
    peak = g.s('MAXIMUM', reflectance[0], g.s('MAXIMUM', reflectance[1], reflectance[2]))
    root_f0 = g.s('SQRT', g.s('MINIMUM', peak, .99))
    ior = g.s('DIVIDE', g.s('ADD', 1, root_f0), g.s('SUBTRACT', 1, root_f0))
    tint = g.v('SCALE', f0, g.s('DIVIDE', 1, g.s('MAXIMUM', peak, 1e-8)))
    # Invert F0=((ior-1)/(ior+1))^2 instead of exceeding Principled's
    # 0..1 specular-level range for the source's high authored reflectance.
    g.set(bsdf.inputs['IOR'], g.s('ADD', ior,
        g.s('MULTIPLY', g.s('SUBTRACT', 1.5, ior), choose)))
    bsdf.inputs['Specular IOR Level'].default_value = .5
    g.set(bsdf.inputs['Specular Tint'], g.mix(tint, (1, 1, 1), choose))
    g.set(bsdf.inputs['Emission Color'], g.v('SCALE', emission, choose))
    bsdf.inputs['Emission Strength'].default_value = 1
    mat['hs2_hair_surface_recipe'] = RECIPE
    mat['hs2_hair_surface_policy'] = POLICY
    mat['hs2_hair_surface_limitations'] = (
        'Default portable mode retains verified colour, normal, coverage, view roughness and dielectric source F0; '
        'it does not apply the Unity .24/metal diffuse attenuation. The source-reference branch retains .24, '
        'view metallic/Fresnel, ambient .2 and vertical rim/ring. Blender GGX/environment differs from Unity '
        'BRDF/probes; horizontal ExGloss ring is not equivalent. FBX alone uses portable colour/normal/coverage.')
    mat['hs2_hair_surface_mode'] = 'portable'
    return dict(substrate=substrate, emission=emission, roughness=roughness, metallic=metal,
                auxiliary=auxiliary, facing=facing, source_f0=f0)


def install(mat, bsdf, textures, md, color_space, normal=None):
    build(mat, bsdf, textures, md, color_space, normal)
    mat['hs2_hair_surface'] = json.dumps(dict(format=FORMAT, recipe=RECIPE, goh_policy=POLICY,
        metadata=md, color_space=color_space), ensure_ascii=False)


def source_texture(tree, slot, path, space, md):
    """Rebuild a hashed sidecar source map with separate U/V wrap and ST."""
    import bpy
    g = Graph(tree)
    node = g.node('ShaderNodeTexImage', slot)
    node.image = bpy.data.images.load(str(path), check_existing=True)
    node.image.colorspace_settings.name = space
    node.image.alpha_mode = 'CHANNEL_PACKED'
    uv = g.node('ShaderNodeUVMap', slot + ' UV')
    uv.uv_map = 'uv_main'
    coord = uv.outputs['UV']
    wu = wv = 'Repeat'
    if md is not None:
        i = md['TextureNames'].index(slot)
        scale, offset = md['TextureScales'][i], md['TextureOffsets'][i]
        coord = g.v('ADD', g.v('MULTIPLY', coord, (scale['x'], scale['y'], 1)),
                    (offset['x'], offset['y'], 0))
        wu, wv = (md.get('TextureWrap' + axis, ['Repeat'] * len(md['TextureNames']))[i] for axis in 'UV')
    if (wu, wv) == ('Clamp', 'Clamp'):
        node.extension = 'EXTEND'
    elif (wu, wv) == ('Repeat', 'Repeat'):
        node.extension = 'REPEAT'  # Keep bilinear sampling across the seam.
    else:
        parts = g.split(coord)
        combine = g.node('ShaderNodeCombineXYZ', slot + ' wrapped UV')
        for i, wrap in enumerate((wu, wv)):
            x = parts[i]
            if wrap == 'Clamp':
                # Clamp to texel centres; REPEAT must not wrap the endpoint.
                half = .5 / node.image.size[i]
                x = g.s('MINIMUM', g.s('MAXIMUM', x, half), 1 - half)
            elif wrap == 'Mirror':
                x = g.s('PINGPONG', x, 1)
            elif wrap == 'MirrorOnce':
                x = g.s('MINIMUM', g.s('ABSOLUTE', x), 1)
            g.set(combine.inputs[i], x)
        coord = combine.outputs[0]
        node.extension = 'REPEAT'
    g.set(node.inputs['Vector'], coord)
    return node
