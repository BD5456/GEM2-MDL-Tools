"""Edit native inventory cameras and lights belonging to a specific model."""
import math

import bpy
from mathutils import Matrix, Quaternion, Vector

from .engine_text import blocks, command
from .i18n import _, _rna
from .item_icon import PROFILES, preview_profiles, replace_preview_profile


def owner_for(obj):
    from .native_binding_contract import model_root
    if obj is None:
        return None
    link = getattr(obj, 'gem2_preview', None)
    if link is not None and link.owner is not None:
        return link.owner
    if obj.get('gem2_vehicle_root') or obj.type == 'ARMATURE':
        return obj
    return model_root(obj) or (obj.find_armature() if obj.type == 'MESH' else None) or obj


def widgets(owner, profile=None):
    return [obj for obj in bpy.context.scene.objects if obj.type in {'CAMERA', 'LIGHT'}
            and obj.gem2_preview.owner == owner
            and (profile is None or obj.gem2_preview.profile.casefold() == profile.casefold())]


def _record(owner, name):
    settings = owner.gem2_preview_model
    record = next((item for item in settings.profiles if item.name.casefold() == name.casefold()), None)
    if record is None:
        record = settings.profiles.add()
        record.name = name
    settings.enabled = True
    return record


def _remove(objects):
    for obj in objects:
        data, kind = obj.data, obj.type
        bpy.data.objects.remove(obj, do_unlink=True)
        if data.users == 0:
            (bpy.data.cameras if kind == 'CAMERA' else bpy.data.lights).remove(data)


def _fields(node):
    return {command(child): [value[0] for value in child['values'][1:]] for child in node['children']}


def _update_block(text, fields, *, remove=()):
    node = blocks(text)[0]
    edits, seen = [], set()
    for child in node['children']:
        key = command(child)
        if key in fields or key in remove:
            edits.append((child['start'], child['end'], fields.get(key, '')))
            seen.add(key)
    additions = [value for key, value in fields.items() if key not in seen]
    if additions:
        edits.append((node['end'] - 1, node['end'] - 1, '\n' + '\n'.join(additions) + '\n'))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    return text


def _new_widget(owner, profile, data, label, text=''):
    obj = bpy.data.objects.new(owner.name + '_' + profile + '_' + label, data)
    (owner.users_collection[0] if owner.users_collection else bpy.context.scene.collection).objects.link(obj)
    obj.parent = owner
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.gem2_preview.owner, obj.gem2_preview.profile = owner, profile
    obj.gem2_preview.source_text = text
    return obj


def _create_camera(owner, profile, node=None, text='', frame=None):
    data = bpy.data.cameras.new(owner.name + '_' + profile)
    obj = _new_widget(owner, profile, data, 'Camera', text)
    values = _fields(node) if node else {key: value if isinstance(value, (tuple, list)) else [value]
                                      for key, value in (frame or {}).items()}
    origin = Vector(tuple(float(v) for v in values.get('origin', (4, -8, 6))))
    lookat = Vector(tuple(float(v) for v in values.get('lookat', (0, 0, 0))))
    direction = lookat - origin
    obj.location = origin
    obj.rotation_euler = (direction.to_track_quat('-Z', 'Y') @ Quaternion(
        (0, 0, 1), math.radians(float(values.get('horizon', [0])[0])))).to_euler('XYZ')
    obj.gem2_preview.lookat_distance = direction.length
    data.lens_unit = 'FOV'
    data.angle = math.radians(float(values.get('fov', [45])[0]))
    data.clip_end = max(1000., direction.length * 10.)
    return obj


def create_light(owner, profile, kind='directional', *, node=None, text=''):
    record = _record(owner, profile)
    record.deleted = False
    values = _fields(node) if node else {}
    kind = values.get('type', [kind])[0]
    name = node['values'][0][0] if node else str(len([obj for obj in widgets(owner, profile) if obj.type == 'LIGHT']))
    used = {obj.gem2_preview.native_name for obj in widgets(owner, profile) if obj.type == 'LIGHT'}
    if name in used:
        ordinal = 0
        while str(ordinal) in used:
            ordinal += 1
        name = str(ordinal)
    data = bpy.data.lights.new(owner.name + '_' + profile + '_' + name, 'SUN' if kind == 'directional' else 'POINT')
    obj = _new_widget(owner, profile, data, 'Light_' + name, text)
    obj.gem2_preview.native_name = name
    if kind == 'directional':
        direction = Vector(tuple(float(v) for v in values.get('direction', (.25, -.35, -.25))))
        obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler('XYZ')
        obj.gem2_preview.direction_length = direction.length
        obj.location = (0, 0, 2)
    else:
        obj.location = tuple(float(v) for v in values.get('position', (0, 0, 2)))
    if 'ambient' in values:
        ambient = int(values['ambient'][0], 0)
        obj.gem2_preview.ambient_enabled = True
        obj.gem2_preview.ambient_high = (ambient >> 24) & 255
        obj.gem2_preview.ambient = tuple(((ambient >> shift) & 255) / 255. for shift in (16, 8, 0))
    return obj


def import_preview(owner, content, profile=None):
    created = []
    for key, source in preview_profiles(content).items():
        if profile is not None and key != profile.casefold():
            continue
        name, text = source['name'], source['text']
        _remove(widgets(owner, name))
        record = _record(owner, name)
        record.text, record.deleted = text, False
        node = blocks(text)[0]
        for child in node['children']:
            if command(child) == 'camera':
                created.append(_create_camera(owner, name, child, text[child['start']:child['end']]))
            elif command(child) == 'lights':
                for light in child['children']:
                    values = _fields(light)
                    kind = values.get('type', ['directional' if 'direction' in values else 'point'])[0]
                    created.append(create_light(owner, name, kind, node=light, text=text[light['start']:light['end']]))
    bpy.context.view_layer.update()
    return created


def _model_bounds(owner, objects=None):
    from .native_binding_contract import model_meshes
    from .native_lod import is_lod
    from .vehicle_io import is_collision_volume
    meshes = objects if objects is not None else (model_meshes(owner) if owner.get('gem2_vehicle_root') else (
        [owner] if owner.type == 'MESH' else list(owner.children_recursive)))
    meshes = [obj for obj in meshes if obj.type == 'MESH' and not is_lod(obj) and not is_collision_volume(obj)]
    from .export_options import flush_edit_mode
    flush_edit_mode(meshes)
    rigs = {rig for obj in meshes if (rig := obj.find_armature()) is not None}
    poses = {rig: rig.data.pose_position for rig in rigs}
    points = []
    try:
        for rig in rigs:
            rig.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        inverse = owner.matrix_world.inverted()
        for obj in meshes:
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            transform = inverse @ obj.matrix_world
            points.extend(transform @ vertex.co for vertex in mesh.vertices)
            evaluated.to_mesh_clear()
    finally:
        for rig, pose in poses.items():
            rig.data.pose_position = pose
        bpy.context.view_layer.update()
    return tuple(min(point[i] for point in points) for i in range(3)) + tuple(
        max(point[i] for point in points) for i in range(3)) if points else (-.5, -.5, -.5, .5, .5, .5)


def create_profile(owner, profile='Stuff'):
    from .item_icon import camera_frame
    record = _record(owner, profile)
    record.deleted = False
    objects = widgets(owner, profile)
    if not any(obj.type == 'CAMERA' for obj in objects):
        frame = camera_frame(_model_bounds(owner), {'profile': profile})
        objects.append(_create_camera(owner, profile, frame=frame))
    if not any(obj.type == 'LIGHT' for obj in objects):
        objects.extend(create_light(owner, profile) for _index in range(3))
    bpy.context.view_layer.update()
    return objects


def copy_camera(owner, source_profile, target_profile, *, distance_factor=1.):
    source = next(obj for obj in widgets(owner, source_profile) if obj.type == 'CAMERA')
    data, text = source.data.copy(), source.gem2_preview.source_text
    basis, origin = source.matrix_basis.copy(), source.location.copy()
    distance = source.gem2_preview.lookat_distance
    record = _record(owner, target_profile)
    record.deleted = False
    _remove([obj for obj in widgets(owner, target_profile) if obj.type == 'CAMERA'])
    obj = _new_widget(owner, target_profile, data, 'Camera', text)
    obj.matrix_basis = basis
    settings = obj.gem2_preview
    settings.lookat_distance = distance * distance_factor
    forward = basis.to_quaternion() @ Vector((0, 0, -1))
    obj.location = origin + forward * distance * (1. - distance_factor)
    bpy.context.view_layer.update()
    return obj


def delete_profile(owner, profile):
    _remove(widgets(owner, profile))
    _record(owner, profile).deleted = True


def _vec(value):
    return ' '.join('%.9g' % item for item in value)


def _camera_text(obj, matrix):
    settings, origin, basis = obj.gem2_preview, matrix.translation, matrix.to_3x3()
    # A native/display frame can be reflected or non-uniformly scaled. Its
    # quaternion drops that information and can reverse both forward and up.
    forward = basis @ Vector((0, 0, -1))
    lookat = origin + forward * settings.lookat_distance
    up = forward.to_track_quat('-Z', 'Y').inverted() @ (basis @ Vector((0, 1, 0)))
    horizon = math.degrees(math.atan2(-up.x, up.y))
    return _update_block(settings.source_text or '{camera}', {
        'origin': '{origin ' + _vec(origin) + '}', 'lookat': '{lookat ' + _vec(lookat) + '}',
        'fov': '{fov %.9g}' % math.degrees(obj.data.angle), 'horizon': '{horizon %.9g}' % horizon})


def _light_text(obj, matrix):
    settings = obj.gem2_preview
    text = settings.source_text or '{"' + settings.native_name + '"}'
    name = blocks(text)[0]['values'][0]
    text = text[:name[1]] + '"' + settings.native_name + '"' + text[name[2]:]
    directional = obj.data.type == 'SUN'
    fields = {'type': '{type %s}' % ('directional' if directional else 'point')}
    if directional:
        direction = (matrix.to_3x3() @ Vector((0, 0, -1))).normalized() * settings.direction_length
        fields['direction'] = '{direction ' + _vec(direction) + '}'
    else:
        fields['position'] = '{position ' + _vec(matrix.translation) + '}'
    if settings.ambient_enabled:
        ambient = settings.ambient_high << 24
        for shift, color in zip((16, 8, 0), settings.ambient):
            ambient |= round(color * 255) << shift
        fields['ambient'] = '{ambient 0x%06X}' % ambient
    remove = ('position' if directional else 'direction',) + (() if settings.ambient_enabled else ('ambient',))
    return _update_block(text, fields, remove=remove)


def merge_preview(content, owner, *, frame=None):
    settings = getattr(owner, 'gem2_preview_model', None)
    if settings is None or not settings.enabled:
        return content
    bpy.context.view_layer.update()
    inverse = (owner.matrix_world if frame is None else frame).inverted()
    for record in owner.gem2_preview_model.profiles:
        if record.deleted:
            content = replace_preview_profile(content, record.name, None)
            continue
        objects = widgets(owner, record.name)
        cameras = [obj for obj in objects if obj.type == 'CAMERA']
        lights = [obj for obj in objects if obj.type == 'LIGHT']
        fields = {}
        if cameras:
            fields['camera'] = _camera_text(cameras[0], inverse @ cameras[0].matrix_world)
        if lights:
            fields['lights'] = '{lights\n' + '\n'.join(_light_text(obj, inverse @ obj.matrix_world) for obj in lights) + '\n}'
        text = _update_block(record.text or '{"' + record.name + '"}', fields,
                             remove=tuple(key for key in ('camera', 'lights') if key not in fields))
        content = replace_preview_profile(content, record.name, text)
    return content


def write_preview(mdl_path, owner, *, frame=None):
    from .mdl_resources import read_resource_document
    from .export_files import filesystem_path
    settings = getattr(owner, 'gem2_preview_model', None)
    if settings is None or not settings.enabled:
        return False
    content, encoding = read_resource_document(mdl_path)
    updated = merge_preview(content, owner, frame=frame)
    if updated != content:
        with open(filesystem_path(mdl_path), 'wb') as handle:
            handle.write(updated.encode(encoding))
    return updated != content


class GEM2_PreviewProfile(bpy.types.PropertyGroup):
    text: bpy.props.StringProperty()
    deleted: bpy.props.BoolProperty(default=False)


class GEM2_PreviewModel(bpy.types.PropertyGroup):
    enabled: bpy.props.BoolProperty(name=_rna('preview.write'), default=False)
    profiles: bpy.props.CollectionProperty(type=GEM2_PreviewProfile)


class GEM2_PreviewWidget(bpy.types.PropertyGroup):
    owner: bpy.props.PointerProperty(type=bpy.types.Object)
    profile: bpy.props.StringProperty(default='Stuff')
    source_text: bpy.props.StringProperty()
    native_name: bpy.props.StringProperty(name=_rna('preview.light_name'))
    lookat_distance: bpy.props.FloatProperty(name=_rna('preview.distance'), default=10., min=0., subtype='DISTANCE')
    direction_length: bpy.props.FloatProperty(name=_rna('preview.direction_length'), default=.5, min=0.)
    ambient_enabled: bpy.props.BoolProperty(name=_rna('preview.ambient_enabled'), default=False)
    ambient: bpy.props.FloatVectorProperty(name=_rna('preview.ambient'), size=3, subtype='COLOR', min=0., max=1., default=(.125, .125, .125))
    ambient_high: bpy.props.IntProperty(default=0)


class GEM2_PreviewSettings(bpy.types.PropertyGroup):
    model: bpy.props.PointerProperty(name=_rna('preview.model'), type=bpy.types.Object,
        poll=lambda self, obj: obj.type in {'EMPTY', 'ARMATURE', 'MESH'})
    profile: bpy.props.EnumProperty(name=_rna('item_icon.profile'), items=[(name, name, '') for name in PROFILES])
    copy_to: bpy.props.EnumProperty(name=_rna('preview.copy_to'), items=[(name, name, '') for name in PROFILES], default='Stuff_primary')
    distance_factor: bpy.props.FloatProperty(name=_rna('preview.copy_factor'), default=1., min=.01, soft_max=3.)


class GEM2_OT_PreviewAction(bpy.types.Operator):
    bl_idname = 'gem2.preview_edit'
    bl_label = _rna('preview.editor_panel')
    bl_options = {'REGISTER', 'UNDO'}
    action: bpy.props.EnumProperty(items=[(name, name, '') for name in ('IMPORT', 'CREATE', 'COPY', 'SUN', 'POINT', 'DELETE')])

    def execute(self, context):
        from .native_binding_contract import resolve_root_armature
        from .mdl_resources import read_resource_text
        settings = context.scene.gem2_preview
        owner = owner_for(settings.model or context.object)
        if owner is None:
            self.report({'ERROR'}, _('preview.choose_model'))
            return {'CANCELLED'}
        settings.model = owner
        try:
            if self.action == 'IMPORT':
                rig = owner if owner.type == 'ARMATURE' else resolve_root_armature(owner)
                path = owner.get('gem2_mdl_path') or (rig or {}).get('gem2_mdl_path')
                if not path:
                    self.report({'ERROR'}, _('preview.no_mdl'))
                    return {'CANCELLED'}
                import_preview(owner, read_resource_text(path))
            elif self.action == 'CREATE':
                create_profile(owner, settings.profile)
            elif self.action == 'COPY':
                copy_camera(owner, settings.profile, settings.copy_to, distance_factor=settings.distance_factor)
            elif self.action in {'SUN', 'POINT'}:
                create_light(owner, settings.profile, 'directional' if self.action == 'SUN' else 'point')
            elif self.action == 'DELETE':
                delete_profile(owner, settings.profile)
        except (ValueError, RuntimeError, OSError, StopIteration) as error:
            self.report({'ERROR'}, str(error) or _('preview.no_camera'))
            return {'CANCELLED'}
        return {'FINISHED'}


class GEM2_OT_PreviewImport(bpy.types.Operator):
    bl_idname = 'gem2.preview_import_mdl'
    bl_label = _rna('preview.import_file')
    bl_options = {'REGISTER', 'UNDO'}
    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default='*.mdl', options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from .mdl_resources import read_resource_text
        owner = owner_for(context.scene.gem2_preview.model or context.object)
        if owner is None:
            self.report({'ERROR'}, _('preview.choose_model'))
            return {'CANCELLED'}
        try:
            import_preview(owner, read_resource_text(self.filepath))
        except (ValueError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        context.scene.gem2_preview.model = owner
        return {'FINISHED'}


class GEM2_PT_PreviewEditor(bpy.types.Panel):
    bl_label = _rna('preview.editor_panel')
    bl_idname = 'GEM2_PT_native_preview'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_order = 35
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout, settings = self.layout, context.scene.gem2_preview
        layout.prop(settings, 'model')
        owner = owner_for(settings.model or context.object)
        if owner is not None:
            layout.prop(owner.gem2_preview_model, 'enabled')
        row = layout.row(align=True)
        row.operator('gem2.preview_edit', text=_('preview.import')).action = 'IMPORT'
        row.operator('gem2.preview_import_mdl')
        layout.prop(settings, 'profile')
        row = layout.row(align=True)
        row.operator('gem2.preview_edit', text=_('preview.create')).action = 'CREATE'
        row.operator('gem2.preview_edit', text=_('preview.delete')).action = 'DELETE'
        row = layout.row(align=True)
        row.operator('gem2.preview_edit', text=_('preview.sun')).action = 'SUN'
        row.operator('gem2.preview_edit', text=_('preview.point')).action = 'POINT'
        layout.prop(settings, 'copy_to')
        layout.prop(settings, 'distance_factor', slider=True)
        layout.operator('gem2.preview_edit', text=_('preview.copy')).action = 'COPY'
        if owner is None:
            return
        for obj in widgets(owner, settings.profile):
            box = layout.box()
            row = box.row()
            row.label(text=obj.name, icon='CAMERA_DATA' if obj.type == 'CAMERA' else 'LIGHT_DATA')
            row.operator('gem2.skins_lod_select', text='', icon='RESTRICT_SELECT_OFF').object_name = obj.name
            box.prop(obj, 'location')
            box.prop(obj, 'rotation_quaternion' if obj.rotation_mode == 'QUATERNION' else 'rotation_euler')
            if obj.type == 'CAMERA':
                box.prop(obj.data, 'angle', slider=True)
                box.prop(obj.gem2_preview, 'lookat_distance')
            else:
                box.prop(obj.gem2_preview, 'native_name')
                if obj.data.type == 'SUN':
                    box.prop(obj.gem2_preview, 'direction_length')
                box.prop(obj.gem2_preview, 'ambient_enabled')
                if obj.gem2_preview.ambient_enabled:
                    box.prop(obj.gem2_preview, 'ambient')


CLASSES = (GEM2_PreviewProfile, GEM2_PreviewModel, GEM2_PreviewWidget, GEM2_PreviewSettings,
           GEM2_OT_PreviewAction, GEM2_OT_PreviewImport, GEM2_PT_PreviewEditor)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gem2_preview = bpy.props.PointerProperty(type=GEM2_PreviewSettings)
    bpy.types.Object.gem2_preview = bpy.props.PointerProperty(type=GEM2_PreviewWidget)
    bpy.types.Object.gem2_preview_model = bpy.props.PointerProperty(type=GEM2_PreviewModel)


def unregister():
    del bpy.types.Scene.gem2_preview
    del bpy.types.Object.gem2_preview
    del bpy.types.Object.gem2_preview_model
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
