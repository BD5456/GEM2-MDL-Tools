"""Live native-part roles, selection and collision authoring.

Adapted from the contributor 1.4.1 parts/equipment workflow. Read current
model membership and bone identities instead of another MDL parser or a
scene-wide first matching bone/object name.
"""
import json
import re

from mathutils import Matrix, Vector

from .native_binding_contract import mesh_bone, model_meshes, model_root, resolve_root_armature
from .native_rig_contract import bone_sources, export_frames


ROLE_FAMILIES = ('basis', 'body', 'turret', 'gun_rot', 'gun', 'sho', 'engine', 'cabin',
    'wheel_left', 'wheel_right', 'track_left', 'track_right', 'standl', 'standr',
    'driver', 'gunner', 'commander', 'charger', 'seat', 'support', 'emit', 'pivot',
    'visor', 'fs', 'foresight', 'shank', 'detail', 'cover', 'door', 'shield',
    'enumerator', 'mgun', 'fxfire', 'fxshot', 'fxsmoke', 'fxstop', 'headlight', 'fxtrace')
_ID = re.compile(r'(^|;)\s*ID\s*=\s*([^;]*)', re.I)
_VIS = re.compile(r'(^|;)\s*Vis\s*(?=;|$)', re.I)


def parameter_id(parameters):
    match = _ID.search(parameters or '')
    return match[2].strip() if match else ''


def role_for_bone(name, parameters=''):
    """Keep native semantic names/families, falling back to the actual ID."""
    name = re.sub(r'(?<=[a-z])(?=[A-Z])', '_', name).replace('-', '_').casefold()
    if name in ROLE_FAMILIES or name in {'cover1', 'gun2', 'pivot_back', 'pivot_front',
                                        'fx_invers', 'link', 'link1'}:
        return name
    for pattern, role in ((r'wheel_?left\d*|wheell\d+', 'wheel_left'),
                          (r'wheel_?right\d*|wheelr\d+', 'wheel_right'),
                          (r'track_?left|trackl', 'track_left'),
                          (r'track_?right|trackr', 'track_right'),
                          (r'shank[lr]', 'shank'), (r'fxtrace[lr]\d*', 'fxtrace')):
        if re.fullmatch(pattern, name):
            return role
    for family in ROLE_FAMILIES:
        if re.fullmatch(re.escape(family) + r'\d+', name):
            return family
    return parameter_id(parameters).casefold()


def replace_parameters(parameters, *, role=None, visible=None):
    """Edit only ID/Vis; unknown gameplay parameters retain their spelling."""
    result = parameters or ''
    if role is not None:
        match = _ID.search(result)
        if match and not role.strip():
            result = _without_parameter(result, match)
        elif match:
            # Replace just the value, not separators or other parameter text.
            result = result[:match.start(2)] + role.strip() + result[match.end(2):]
        elif role.strip():
            result += ('' if not result or result.endswith(';') else ';') + 'ID=' + role.strip()
    if visible is not None:
        match = _VIS.search(result)
        if match and not visible:
            result = _without_parameter(result, match)
        elif not match and visible:
            result += ('' if not result or result.endswith(';') else ';') + 'Vis'
    return result


def _without_parameter(text, match):
    start, end = match.span()
    if not match[1] and text[end:end + 1] == ';':
        end += 1
    return text[:start] + text[end:]


def set_bone_parameters(armature, bone, *, role=None, visible=None, reset=False):
    source = bone_sources(armature).get(bone, bone)
    metadata = json.loads(armature.get('gem2_meta', '{}'))
    entry = dict(metadata.get(source, metadata.get(bone, {})))
    if reset:
        from .native_rig_contract import _import_state
        original = _import_state(armature).get('raw', {}).get('gem2_meta', {}).get(source, {})
        parameters = original.get('p', '') or ''
        entry['p'] = replace_parameters(entry.get('p', ''), role=parameter_id(parameters),
                                        visible=bool(_VIS.search(parameters)))
    else:
        entry['p'] = replace_parameters(entry.get('p', ''), role=role, visible=visible)
    metadata[source] = entry
    armature['gem2_meta'] = json.dumps(metadata, ensure_ascii=False)
    return entry.get('p', '')


def root_for_context(context, explicit=None):
    if explicit is not None:
        return explicit
    active = context.active_object
    root = active if active is not None and active.get('gem2_vehicle_root') else (
        model_root(active) if active is not None else None)
    if root is not None:
        return root
    roots = [obj for obj in context.scene.objects if obj.get('gem2_vehicle_root')]
    return roots[0] if len(roots) == 1 else None


def rows_for_root(root):
    from .vehicle_io import is_collision_volume
    armature = resolve_root_armature(root)
    if armature is None:
        return []
    metadata = export_frames(armature)[2]
    members = model_meshes(root)
    by_bone = {}
    collisions = []
    for obj in members:
        if is_collision_volume(obj):
            collisions.append(obj)
        else:
            by_bone.setdefault(mesh_bone(obj, armature), []).append(obj)
    sources = bone_sources(armature)
    result = []
    for bone in armature.data.bones:
        params = metadata.get(bone.name, {}).get('p', '') or ''
        details = {'bone': bone.name, 'bone_source': sources.get(bone.name, bone.name),
                   'parameters': params, 'bone_id': parameter_id(params),
                   'role': role_for_bone(bone.name, params), 'visible': bool(_VIS.search(params))}
        objects = by_bone.get(bone.name, [])
        result.extend(dict(details, kind='MESH' if obj is not None else 'BONE', object=obj)
                      for obj in objects or [None])
    for bone, objects in by_bone.items():
        if bone not in armature.data.bones:
            result.extend({'kind': 'MESH', 'object': obj, 'bone': bone, 'bone_source': '',
                           'parameters': '', 'bone_id': '', 'role': '', 'visible': False}
                          for obj in objects)
    for obj in collisions:
        result.append({'kind': 'COLLISION', 'object': obj, 'bone': mesh_bone(obj, armature),
                       'bone_source': '', 'role': 'collision', 'parameters': '',
                       'bone_id': '', 'visible': not obj.hide_get()})
    return result


def create_box_collision(context, root, source, *, name='body', bone_name=''):
    """Create an editable, attached Box around the evaluated source in rest space."""
    import bpy
    from . import vehicle_io
    from .export_options import object_mode
    from .vehicle_template import evaluated_collision_mesh
    armature = resolve_root_armature(root)
    sources = [source] if hasattr(source, 'type') else list(source)
    bone_name = bone_name or mesh_bone(sources[0], armature)
    worlds = export_frames(armature)[0]
    if bone_name not in worlds:
        from .i18n import _
        raise ValueError(_('parts.choose_bone'))
    bone_frame = worlds[bone_name]
    points = []
    with object_mode(context):
        # Bone parenting follows the preview pose even when Armature modifiers
        # are disabled. Read both geometry and object transforms at rest.
        pose_position = armature.data.pose_position
        armature.data.pose_position = 'REST'
        context.view_layer.update()
        try:
            for source in sources:
                with evaluated_collision_mesh(source) as current:
                    transform = bone_frame.inverted() @ root.matrix_world.inverted() @ current.matrix_world
                    points.extend(transform @ vertex.co for vertex in current.data.vertices)
        finally:
            armature.data.pose_position = pose_position
            context.view_layer.update()
    if not points:
        raise ValueError('The selected mesh has no vertices')
    low = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    # Include all source declarations as well as live helpers in the namespace.
    from .mdl_resources import read_resource_text
    from .mdl_structure import quoted_argument, volume_blocks
    source_text = read_resource_text(armature['gem2_mdl_path'])
    used = {quoted_argument(source_text, node).casefold() for node in volume_blocks(source_text)}
    used.update(str(obj.get('gem2_vehicle_volume_name', '')).casefold() for obj in model_meshes(root)
                if vehicle_io.is_collision_volume(obj))
    stem = str(name).strip() or 'body'
    allocated, suffix = stem, 2
    while allocated.casefold() in used:
        allocated = stem + '_' + str(suffix)
        suffix += 1
    local = Matrix.Translation((low + high) * .5)
    home = bone_frame @ local
    mesh = vehicle_io._create_primitive_volume_mesh('VOL_' + allocated, 'box', high - low)
    obj = bpy.data.objects.new('VOL_' + allocated, mesh)
    collection = next((collection for member in model_meshes(root)
                       if vehicle_io.is_collision_volume(member)
                       for collection in member.users_collection), root.users_collection[0])
    collection.objects.link(obj)
    obj.parent = root
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = home
    obj[vehicle_io.PRIMITIVE_VOL_KEY] = True
    obj[vehicle_io.FOLDER_KEY] = root[vehicle_io.FOLDER_KEY]
    obj[vehicle_io.BONE_KEY] = bone_name
    obj['gem2_vehicle_volume_name'] = allocated
    obj['gem2_vehicle_primitive_type'] = 'box'
    obj['gem2_vehicle_primitive_values'] = json.dumps(list(high - low))
    obj['gem2_vehicle_volume_local_matrix'] = json.dumps([list(row) for row in local])
    obj['gem2_vehicle_home_matrix'] = json.dumps([list(row) for row in home])
    obj['gem2_vehicle_primitive_geometry_hash'] = vehicle_io._mesh_geometry_hash(mesh)
    vehicle_io._add_rigid_bone_binding(obj, armature, bone_name)
    vehicle_io._style_vol_object(obj, True)
    bpy.context.view_layer.update()
    obj['gem2_vehicle_import_basis'] = json.dumps([list(row) for row in obj.matrix_basis])
    from .native_binding_contract import capture_mesh
    capture_mesh(obj, armature)
    return obj
