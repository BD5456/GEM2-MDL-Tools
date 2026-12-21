"""Opt-in Workbench baked-colour preview, not a KKS shader emulator.

Only newly imported, finalized packages with an explicit appearance contract
use this branch. Original MMD shading, alpha, normal bindings and export image
roles remain available. No texture pixels, geometry or eye positions change.
"""
import json
import ntpath
import os


REPORT_KEY = 'gem2_kkwb_appearance_report'
APPLIED_KEY = 'gem2_kkwb_appearance'
SWITCH_NAME = 'gem2_kkwb_preview_switch'
COLOR_OUTPUT = 'gem2_kkwb_baked_color'
DISPLAY = {'view_transform': 'Standard', 'look': 'None', 'exposure': 0.0, 'gamma': 1.0}


def enabled(scene):
    return bool(scene.get('gem2_kkwb_auto_appearance', True)) if scene else True


def load_appearance_package(pmx_path):
    from .kkwb_normals import _read_json, _sha256
    path = os.path.abspath(os.fspath(pmx_path))
    report_path = os.path.join(os.path.dirname(path), 'report.json')
    if not os.path.isfile(report_path):
        return None
    report = _read_json(report_path)
    contract = report.get('blender_appearance')
    if contract is None:
        return None
    if (not isinstance(contract, dict)
            or contract.get('schema') != 'kkwb-blender-appearance'
            or contract.get('schema_version') != 1
            or contract.get('mode') != 'baked_texture'
            or contract.get('color') != 'texture_times_pmx_diffuse'
            or contract.get('alpha') != 'original_mmd_alpha'
            or contract.get('normal_policy') != 'preserve_bindings_for_export'
            or contract.get('display') != DISPLAY):
        raise ValueError('unsupported-workbench-appearance-contract')
    finalized = report.get('pmx_sha256')
    declared = report.get('pmx')
    if (report.get('status') not in ('completed', 'completed_with_notes')
            or report.get('source_files_unchanged') is not True
            or not isinstance(finalized, str) or len(finalized) != 64
            or contract.get('pmx_sha256') != finalized
            or not isinstance(declared, str)
            or ntpath.basename(declared).casefold() != os.path.basename(path).casefold()
            or _sha256(path) != finalized.lower()):
        raise ValueError('finalized-appearance-PMX-mismatch')
    return {'pmx': path, 'pmx_sha256': finalized.lower(), 'contract': contract}


def _add_preview(material, package):
    import bpy
    from .i18n import _
    from .texture_export import resolve_material_image
    if material.get(APPLIED_KEY):
        return False
    tree = material.node_tree if material.use_nodes else None
    shader = tree.nodes.get('mmd_shader') if tree else None
    group = shader.node_tree if shader and shader.type == 'GROUP' else None
    if (material.library is not None or group is None
            or not (group.name.startswith('MMDShaderDev')
                    or group.get('gem2_kkwb_normal_uid'))
            or any(shader.inputs.get(name) is None for name in
                   ('Diffuse Color', 'Base Tex', 'Base Tex Fac'))
            or shader.outputs.get('Alpha') is None
            or shader.outputs.get('Shader') is None):
        raise ValueError('custom-or-unrecognized-material-preserved')
    outputs = [node for node in tree.nodes
               if node.type == 'OUTPUT_MATERIAL' and node.is_active_output]
    if not outputs or any(len(output.inputs['Surface'].links) != 1
            or output.inputs['Surface'].links[0].from_socket != shader.outputs['Shader']
            for output in outputs):
        raise ValueError('custom-surface-wiring-preserved')
    roles = {role: resolve_material_image(material, role)
             for role in ('diffuse', 'bump', 'specular')}
    source = json.loads(material.get('gem2_source_material_record', '{}')).get('material', {})
    matcap = source.get('kkcf_matcap') or {}
    separated_matcap = (matcap.get('recipe') == 'vertex_plain_v1'
                        and matcap.get('reflection_in_diffuse') is False
                        and source.get('sphere_mode') == 1)
    if separated_matcap and any(shader.inputs.get(name) is None
                                for name in ('Sphere Tex', 'Sphere Tex Fac')):
        raise ValueError('native-matcap-sockets-missing')
    created = []
    local_group = group.copy()
    try:
        # Keep the MMD prefix for optional normal binding AFTER this preview.
        # A per-material copy leaves ordinary PMX/shared MMD groups untouched.
        local_group.name = group.name + '_KKWBColor'
        local_group.interface.new_socket(name=COLOR_OUTPUT, in_out='OUTPUT',
                                         socket_type='NodeSocketColor')
        group_input = next(node for node in local_group.nodes if node.type == 'GROUP_INPUT')
        group_output = next(node for node in local_group.nodes
                            if node.type == 'GROUP_OUTPUT' and node.is_active_output)
        multiply = local_group.nodes.new('ShaderNodeMixRGB')
        multiply.name = 'gem2_kkwb_color_multiply'
        multiply.label = _('kkwb.preview.color')
        multiply.blend_type = 'MULTIPLY'
        multiply.location = (1400, 900)
        # Live group inputs preserve material morphs and later MMD edits;
        # copying Diffuse Color's current default would freeze those colours.
        for name, index in (('Base Tex Fac', 0), ('Diffuse Color', 1), ('Base Tex', 2)):
            local_group.links.new(group_input.outputs[name], multiply.inputs[index])
        local_group.links.new(multiply.outputs[0], group_output.inputs[COLOR_OUTPUT])
        if separated_matcap:
            # The native Sphere variant deliberately has a white albedo. Keep
            # its live MMD sampler in the unlit preview as well as in export.
            sphere = local_group.nodes.new('ShaderNodeMixRGB')
            sphere.name = 'gem2_kkwb_matcap_multiply'
            sphere.blend_type = 'MULTIPLY'
            sphere.location = (1600, 900)
            local_group.links.new(group_input.outputs['Sphere Tex Fac'], sphere.inputs[0])
            local_group.links.new(multiply.outputs[0], sphere.inputs[1])
            local_group.links.new(group_input.outputs['Sphere Tex'], sphere.inputs[2])
            local_group.links.new(sphere.outputs[0], group_output.inputs[COLOR_OUTPUT])
        shader.node_tree = local_group

        emission = tree.nodes.new('ShaderNodeEmission')
        created.append(emission)
        emission.name = 'gem2_kkwb_color_preview'
        emission.label = _('kkwb.preview.color')
        emission.inputs['Strength'].default_value = 1.0
        emission.location = (300, 50)
        tree.links.new(shader.outputs[COLOR_OUTPUT], emission.inputs['Color'])
        transparent = tree.nodes.new('ShaderNodeBsdfTransparent')
        created.append(transparent)
        transparent.name = 'gem2_kkwb_preview_transparency'
        transparent.location = (300, -100)
        alpha = tree.nodes.new('ShaderNodeMixShader')
        created.append(alpha)
        alpha.name = 'gem2_kkwb_preview_alpha'
        alpha.label = _('kkwb.preview.alpha')
        alpha.location = (510, 40)
        tree.links.new(shader.outputs['Alpha'], alpha.inputs[0])
        tree.links.new(transparent.outputs[0], alpha.inputs[1])
        tree.links.new(emission.outputs[0], alpha.inputs[2])
        switch = tree.nodes.new('ShaderNodeMixShader')
        created.append(switch)
        switch.name = SWITCH_NAME
        switch.label = _('kkwb.preview.switch')
        switch.location = (730, 300)
        switch.inputs[0].default_value = 1.0
        # Normal/export discovery follows shader inputs. Keep the original
        # MMD Shader reachable, not just its Alpha output. Factor 0 restores it.
        tree.links.new(shader.outputs['Shader'], switch.inputs[1])
        tree.links.new(alpha.outputs[0], switch.inputs[2])
        for output in outputs:
            tree.links.new(switch.outputs[0], output.inputs['Surface'])
        if any(resolve_material_image(material, role) != image for role, image in roles.items()):
            raise ValueError('preview-changed-export-image-role')
        material[APPLIED_KEY] = json.dumps({
            'pmx_sha256': package['pmx_sha256'], 'mode': 'baked_texture',
            'switch': SWITCH_NAME, 'original_group': group.name,
        })
        return True
    except Exception:
        for node in created:
            tree.nodes.remove(node)
        shader.node_tree = group
        for output in outputs:
            tree.links.new(shader.outputs['Shader'], output.inputs['Surface'])
        if local_group.users == 0:
            bpy.data.node_groups.remove(local_group)
        raise


def _display_state(scene):
    view = scene.view_settings
    return dict({key: getattr(view, key) for key in DISPLAY},
                display_device=scene.display_settings.display_device,
                use_curve_mapping=view.use_curve_mapping)


def _apply_display(scene, mesh):
    from .kkwb_normals import _mmd_root
    root = _mmd_root(mesh)
    for obj in scene.objects:
        if obj == mesh or obj.type not in ('MESH', 'CURVE', 'SURFACE', 'META', 'FONT', 'VOLUME', 'GREASEPENCIL'):
            continue
        if obj.type == 'MESH' and not obj.data.polygons:
            continue
        if (root and _mmd_root(obj) == root) or obj.get(APPLIED_KEY):
            continue
        # View transforms affect the whole scene, not just the new character.
        return {'status': 'preserved', 'reason': 'other-scene-content',
                'display': _display_state(scene)}
    before = _display_state(scene)
    for key, value in DISPLAY.items():
        setattr(scene.view_settings, key, value)
    scene.display_settings.display_device = 'sRGB'
    scene.view_settings.use_curve_mapping = False
    if 'gem2_kkwb_display_previous' not in scene:
        scene['gem2_kkwb_display_previous'] = json.dumps(before)
    return {'status': 'applied', 'before': before, 'display': _display_state(scene)}


def apply_workbench_appearance(mesh, armature=None, pmx_path=None, scene=None):
    """Apply an explicitly requested new-import preview, independently of normals."""
    import bpy
    from .kkwb_normals import _discover_pmx
    from .source_materials import capture_blender_provenance
    scene = scene or bpy.context.scene
    result = {'status': 'no_appearance_package', 'applied': [], 'preserved': [], 'skipped': []}
    if not enabled(scene):
        result['status'] = 'disabled'
        return result
    if mesh.get(APPLIED_KEY):
        return json.loads(mesh[REPORT_KEY])
    path = pmx_path or mesh.get('gem2_pmx_path') or _discover_pmx(mesh)
    if not path:
        return result
    try:
        package = load_appearance_package(path)
        if package is None:
            return result
        provenance = capture_blender_provenance(mesh, armature, package['pmx'])
        if not provenance.get('captured'):
            raise ValueError('appearance-import-material-provenance-mismatch')
        result.update(pmx=package['pmx'], pmx_sha256=package['pmx_sha256'])
        for material in mesh.data.materials:
            try:
                target = 'applied' if _add_preview(material, package) else 'preserved'
                result[target].append(material.name)
            except (ValueError, RuntimeError, KeyError, TypeError, StopIteration) as error:
                result['skipped'].append({'material': material.name, 'reason': str(error)})
        result['status'] = 'applied' if result['applied'] else 'checked'
        if result['applied'] or result['preserved']:
            mesh[APPLIED_KEY] = json.dumps({'pmx_sha256': package['pmx_sha256']})
            mesh['gem2_pmx_path'] = package['pmx']
            result['display'] = _apply_display(scene, mesh)
        else:
            result['display'] = {'status': 'preserved', 'reason': 'no-preview-materials'}
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.update(status='rejected', reason=str(error))
    mesh[REPORT_KEY] = json.dumps(result, ensure_ascii=True)
    print('[kkwb-appearance]', json.dumps({
        'status': result['status'], 'applied': len(result['applied']),
        'skipped': result['skipped'], 'display': result.get('display'),
        'reason': result.get('reason')}, ensure_ascii=True))
    return result
