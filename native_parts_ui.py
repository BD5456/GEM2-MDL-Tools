"""Model-scoped part selection, native parameters and collision authoring."""
import json

import bpy

from .i18n import _, _load_locale, _locale_text, _rna
from .native_binding_contract import model_meshes, model_root, resolve_root_armature
from .native_parts import (ROLE_FAMILIES, create_box_collision, root_for_context,
                           rows_for_root, set_bone_parameters)
from .native_parts_shapes import MARKER, OPTIONS, apply_helpers, clear_helpers
from .native_rig_contract import bone_sources


_TRACK_CONTEXT = 'GEM2 Track Generator'


def _native_root(_settings, obj):
    return bool(obj.get('gem2_vehicle_root'))


def current_bone(item, rig):
    sources = bone_sources(rig)
    return next((name for name, source in sources.items() if source == item.source_bone), item.bone)


def current_item(settings):
    return settings.rows[settings.active_index] if 0 <= settings.active_index < len(settings.rows) else None


def _select(settings, context):
    item = current_item(settings)
    rig = settings.armature
    if item is None or rig is None:
        return
    if context.object is not None and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for obj in context.selected_objects:
        obj.select_set(False)
    obj = item.object or rig
    obj.hide_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    if item.object is None:
        bone = rig.data.bones.get(current_bone(item, rig))
        if bone is not None:
            selection = rig.pose.bones if hasattr(rig.pose.bones[bone.name], 'select') else rig.data.bones
            for other in selection:
                other.select = False
            bone.hide = False
            selection[bone.name].select = True
            rig.data.bones.active = bone
            bpy.ops.object.mode_set(mode='POSE')
    settings.id_value, settings.vis_value = item.bone_id, item.visible


def _row_changed(settings, context):
    if not settings.refreshing:
        _select(settings, context)


def refresh_rows(settings, context):
    root = root_for_context(context, settings.model)
    old = current_item(settings)
    identity = (old.object, old.source_bone or old.bone) if old is not None else None
    settings.refreshing = True
    try:
        settings.model = root
        settings.armature = resolve_root_armature(root) if root is not None else None
        settings.rows.clear()
        if settings.armature is None:
            return
        for row in rows_for_root(root):
            item = settings.rows.add()
            item.object = row['object']
            item.kind, item.bone, item.source_bone = row['kind'], row['bone'], row['bone_source']
            item.role, item.bone_id = row['role'], row['bone_id']
            item.parameters, item.visible = row['parameters'], row['visible']
        index = next((i for i, row in enumerate(settings.rows)
                      if (row.object, row.source_bone or row.bone) == identity), 0)
        settings.active_index = index
        item = current_item(settings)
        if item is not None:
            settings.id_value, settings.vis_value = item.bone_id, item.visible
        settings.show_helpers = any(MARKER in bone for bone in settings.armature.pose.bones)
        options = json.loads(root.get(OPTIONS, '{}'))
        settings.helper_scale = options.get('scale', 1.)
        settings.helper_rotation = options.get('rotation', (0., 0., 0.))
        settings.helper_translation = options.get('translation', (0., 0., 0.))
    finally:
        settings.refreshing = False


def _model_changed(settings, context):
    if not settings.refreshing:
        refresh_rows(settings, context)


def _helpers_changed(settings, _context):
    if settings.refreshing or settings.model is None or settings.armature is None:
        return
    if settings.show_helpers:
        apply_helpers(settings.model, scale=settings.helper_scale, rotation=settings.helper_rotation,
                      translation=settings.helper_translation)
    else:
        clear_helpers(settings.model)


class GEM2_NativePartRow(bpy.types.PropertyGroup):
    object: bpy.props.PointerProperty(type=bpy.types.Object)
    kind: bpy.props.StringProperty()
    bone: bpy.props.StringProperty()
    source_bone: bpy.props.StringProperty()
    role: bpy.props.StringProperty()
    bone_id: bpy.props.StringProperty()
    parameters: bpy.props.StringProperty()
    visible: bpy.props.BoolProperty()


class GEM2_NativePartsSettings(bpy.types.PropertyGroup):
    model: bpy.props.PointerProperty(type=bpy.types.Object, name=_rna('parts.model'),
                                    poll=_native_root, update=_model_changed)
    armature: bpy.props.PointerProperty(type=bpy.types.Object, options={'HIDDEN'})
    rows: bpy.props.CollectionProperty(type=GEM2_NativePartRow)
    active_index: bpy.props.IntProperty(default=0, update=_row_changed)
    refreshing: bpy.props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
    kind: bpy.props.EnumProperty(name=_rna('parts.filter'), items=[
        (value, _rna('parts.filter.' + value.lower()), '') for value in
        ('ALL', 'MESH', 'BONE', 'COLLISION', 'NO_ID', 'NO_ROLE')])
    id_value: bpy.props.StringProperty(name=_rna('parts.id'))
    vis_value: bpy.props.BoolProperty(name='Vis')
    show_helpers: bpy.props.BoolProperty(name=_rna('parts.helpers'), update=_helpers_changed)
    helper_scale: bpy.props.FloatProperty(name=_rna('parts.size'), default=1., min=.01,
        soft_max=20., update=_helpers_changed)
    helper_rotation: bpy.props.FloatVectorProperty(name=_rna('parts.rotation'), subtype='EULER',
        update=_helpers_changed)
    helper_translation: bpy.props.FloatVectorProperty(name=_rna('parts.offset'), subtype='TRANSLATION',
        update=_helpers_changed)
    collision_name: bpy.props.StringProperty(name=_rna('parts.collision_name'), default='body')
    collision_bone: bpy.props.StringProperty(name=_rna('parts.collision_bone'))
    collision_fit: bpy.props.EnumProperty(name=_rna('authoring.fit'), items=[
        (value, _rna('authoring.fit.' + value.lower()), '') for value in ('BOX', 'HULL', 'LOFT', 'BARREL')])
    collision_axis: bpy.props.EnumProperty(items=[(axis, axis, '') for axis in 'XYZ'])
    collision_segments: bpy.props.IntProperty(default=6, min=2, max=32)
    bounds_source: bpy.props.EnumProperty(name=_rna('parts.bounds'), items=[
        (value, _rna('parts.bounds.' + value.lower()), '') for value in ('ACTIVE', 'SELECTED', 'MODEL')])
    track_source: bpy.props.EnumProperty(name=_rna('parts.track.source'), translation_context=_TRACK_CONTEXT, items=[
        (value, _rna('parts.track.' + value.lower()), '') for value in ('MODEL', 'SELECTED', 'EXISTING')],
        default='EXISTING')
    track_side: bpy.props.EnumProperty(name=_rna('parts.track.side'), translation_context=_TRACK_CONTEXT, items=[
        (value, _rna('parts.track.' + value.lower()), '') for value in ('BOTH', 'l', 'r')])
    track_axis: bpy.props.EnumProperty(name=_rna('parts.track.axis'), translation_context=_TRACK_CONTEXT,
        items=[(v, v, '') for v in 'XY'])
    track_width: bpy.props.FloatProperty(name=_rna('parts.track.width'), translation_context=_TRACK_CONTEXT, min=0.)
    track_thickness: bpy.props.FloatProperty(name=_rna('parts.track.thickness'), translation_context=_TRACK_CONTEXT, min=0.)
    track_repeats: bpy.props.IntProperty(name=_rna('parts.track.repeats'), translation_context=_TRACK_CONTEXT,
        min=1, default=12)
    track_length: bpy.props.FloatProperty(name=_rna('parts.track.length'), translation_context=_TRACK_CONTEXT,
        description=_rna('parts.track.length_desc'), min=.001, default=1.)
    track_builtin: bpy.props.BoolProperty(name=_rna('parts.track.builtin'), translation_context=_TRACK_CONTEXT)
    track_material: bpy.props.PointerProperty(type=bpy.types.Material, name=_rna('parts.track.material'),
        translation_context=_TRACK_CONTEXT)


def row_matches(item, kind, text=''):
    matches = (kind == 'ALL' or item.kind == kind or
               (item.kind != 'COLLISION' and ((kind == 'NO_ID' and not item.bone_id) or
                                             (kind == 'NO_ROLE' and not item.role))))
    text = text.casefold()
    return matches and (not text or text in ' '.join((item.object.name if item.object else '',
        item.bone, item.role, item.bone_id, item.parameters)).casefold())


class GEM2_UL_NativeParts(bpy.types.UIList):
    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active_propname):
        icons = {'MESH': 'MESH_DATA', 'BONE': 'BONE_DATA', 'COLLISION': 'MESH_CUBE'}
        row = layout.row()
        row.label(text=item.object.name if item.object else item.bone, icon=icons[item.kind])
        row.label(text=item.bone_id or item.role)

    def filter_items(self, _context, data, propname):
        return [self.bitflag_filter_item if row_matches(item, data.kind, self.filter_name) else 0
                for item in getattr(data, propname)], []


class GEM2_OT_NativePartsRefresh(bpy.types.Operator):
    bl_idname = 'gem2.native_parts_refresh'
    bl_label = _rna('parts.refresh')
    bl_options = {'INTERNAL'}

    def execute(self, context):
        refresh_rows(context.scene.gem2_native_parts, context)
        return {'FINISHED'}


class GEM2_OT_NativePartsSelect(bpy.types.Operator):
    bl_idname = 'gem2.native_parts_select'
    bl_label = _rna('parts.select')
    bl_options = {'INTERNAL'}

    def execute(self, context):
        _select(context.scene.gem2_native_parts, context)
        return {'FINISHED'}


class GEM2_OT_NativePartsParameters(bpy.types.Operator):
    bl_idname = 'gem2.native_parts_parameters'
    bl_label = _rna('parts.apply')
    bl_options = {'REGISTER', 'UNDO'}
    reset: bpy.props.BoolProperty(default=False)
    preset: bpy.props.EnumProperty(items=[('CUSTOM', 'ID', '')] + [(role, role, '') for role in ROLE_FAMILIES])

    def execute(self, context):
        settings = context.scene.gem2_native_parts
        item = current_item(settings)
        if (item is None or item.kind == 'COLLISION' or settings.armature is None or
                current_bone(item, settings.armature) not in settings.armature.data.bones):
            self.report({'ERROR'}, _('parts.choose_bone'))
            return {'CANCELLED'}
        role = settings.id_value if self.preset == 'CUSTOM' else self.preset
        set_bone_parameters(settings.armature, current_bone(item, settings.armature),
                            role=role, visible=settings.vis_value, reset=self.reset)
        refresh_rows(settings, context)
        return {'FINISHED'}


class GEM2_OT_NativePartsCollision(bpy.types.Operator):
    bl_idname = 'gem2.native_parts_collision'
    bl_label = _rna('parts.create_collision')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from .vehicle_io import is_collision_volume
        settings = context.scene.gem2_native_parts
        root = root_for_context(context, settings.model)
        if root is None or resolve_root_armature(root) is None:
            self.report({'ERROR'}, _('parts.choose_model'))
            return {'CANCELLED'}
        if settings.bounds_source == 'MODEL':
            objects = model_meshes(root)
        elif settings.bounds_source == 'SELECTED':
            objects = [obj for obj in context.selected_objects if model_root(obj) is root]
        else:
            item = current_item(settings)
            obj = context.active_object
            objects = [obj] if obj is not None and model_root(obj) is root and obj.type == 'MESH' else (
                [item.object] if item is not None and item.object else [])
        objects = [obj for obj in objects if obj.type == 'MESH' and not is_collision_volume(obj)]
        if not objects:
            self.report({'ERROR'}, _('parts.choose_mesh'))
            return {'CANCELLED'}
        if settings.collision_bone and settings.collision_bone not in resolve_root_armature(root).data.bones:
            self.report({'ERROR'}, _('parts.choose_bone'))
            return {'CANCELLED'}
        try:
            from .collision_fitting import create_fitted_collision
            obj, recoveries = create_fitted_collision(context, root, objects, name=settings.collision_name,
                bone_name=settings.collision_bone, mode=settings.collision_fit,
                axis=settings.collision_axis, segments=settings.collision_segments)
            from .export_recovery import report_recovery
            report_recovery(self, recoveries)
        except (ValueError, RuntimeError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        refresh_rows(settings, context)
        settings.active_index = next(i for i, item in enumerate(settings.rows) if item.object is obj)
        return {'FINISHED'}


class GEM2_OT_GenerateTracks(bpy.types.Operator):
    bl_idname = 'gem2.generate_tracks'
    bl_label = _rna('parts.track.generate')
    bl_description = _rna('parts.track.generate_desc')
    bl_translation_context = _TRACK_CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        from .vehicle_tracks import generate
        settings = context.scene.gem2_native_parts
        try:
            source = 'MODEL' if settings.track_source == 'EXISTING' else settings.track_source
            tracks = generate(context, source, settings.track_side, settings.track_axis,
                              settings.track_width, settings.track_thickness, settings.track_repeats,
                              settings.track_material, use_builtin=settings.track_builtin,
                              scroll_length=settings.track_length)
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if model_root(tracks[0]):
            refresh_rows(settings, context)
        self.report({'INFO'}, _('parts.track.done', names=', '.join(obj.name for obj in tracks)))
        return {'FINISHED'}


class GEM2_OT_SetupTrackScroll(bpy.types.Operator):
    bl_idname = 'gem2.setup_track_scroll'
    bl_label = _rna('parts.track.setup')
    bl_description = _rna('parts.track.setup_desc')
    bl_translation_context = _TRACK_CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        from .vehicle_tracks import TRACK_SIDE, setup_existing
        settings = context.scene.gem2_native_parts
        try:
            tracks = setup_existing(context, settings.track_side, settings.track_axis,
                                    settings.track_repeats, settings.track_length)
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if model_root(tracks[0]):
            refresh_rows(settings, context)
        names = ', '.join(obj.name + ' (' + _('parts.track.' + obj[TRACK_SIDE]) + ')' for obj in tracks)
        self.report({'INFO'}, _('parts.track.setup_done', names=names))
        return {'FINISHED'}


class GEM2_PT_NativeParts(bpy.types.Panel):
    bl_label = _rna('parts.panel')
    bl_idname = 'GEM2_PT_native_parts'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_order = 34
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.gem2_native_parts
        row = layout.row(align=True)
        row.prop(settings, 'model', text=_('parts.model'))
        row.operator('gem2.native_parts_refresh', text='', icon='FILE_REFRESH')
        header, controls = layout.panel('gem2_native_track_builder', default_closed=True)
        header.label(text=_('parts.track.title'))
        if controls:
            for option in ('source', 'side', 'axis', 'length'):
                controls.prop(settings, 'track_' + option, text=_('parts.track.' + option))
            if settings.track_source == 'EXISTING':
                controls.operator('gem2.setup_track_scroll', text=_('parts.track.setup'))
            else:
                for option in ('width', 'thickness', 'repeats', 'builtin'):
                    controls.prop(settings, 'track_' + option, text=_('parts.track.' + option))
                if not settings.track_builtin:
                    controls.prop(settings, 'track_material', text=_('parts.track.material'))
                controls.operator('gem2.generate_tracks', text=_('parts.track.generate'))
        if settings.armature is None:
            layout.label(text=_('parts.choose_model'), icon='INFO')
            return
        layout.prop(settings, 'kind', text=_('parts.filter'))
        layout.template_list('GEM2_UL_NativeParts', '', settings, 'rows', settings, 'active_index', rows=6)
        item = current_item(settings)
        if item is not None:
            layout.label(text=_('parts.bone_label', bone=current_bone(item, settings.armature)))
            layout.operator('gem2.native_parts_select', text=_('parts.select'), icon='RESTRICT_SELECT_OFF')
            box = layout.box()
            box.enabled = (item.kind != 'COLLISION' and
                           current_bone(item, settings.armature) in settings.armature.data.bones)
            box.prop(settings, 'id_value', text=_('parts.id'))
            box.operator_menu_enum('gem2.native_parts_parameters', 'preset', text=_('parts.presets'))
            box.prop(settings, 'vis_value', text='Vis')
            row = box.row(align=True)
            row.operator('gem2.native_parts_parameters', text=_('parts.apply')).preset = 'CUSTOM'
            row.operator('gem2.native_parts_parameters', text=_('parts.reset')).reset = True
        box = layout.box()
        box.prop(settings, 'show_helpers', text=_('parts.helpers'))
        if settings.show_helpers:
            box.prop(settings, 'helper_scale', text=_('parts.size'), slider=True)
            box.prop(settings, 'helper_rotation', text=_('parts.rotation'))
            box.prop(settings, 'helper_translation', text=_('parts.offset'))
        box = layout.box()
        box.label(text=_('parts.collision'), icon='MESH_CUBE')
        box.prop(settings, 'bounds_source', text=_('parts.bounds'))
        box.prop(settings, 'collision_name', text=_('parts.collision_name'))
        box.prop_search(settings, 'collision_bone', settings.armature.data, 'bones', text=_('parts.collision_bone'))
        box.prop(settings, 'collision_fit', text=_('authoring.fit'))
        if settings.collision_fit in {'LOFT', 'BARREL'}:
            box.prop(settings, 'collision_axis', text=_('authoring.axis'))
            box.prop(settings, 'collision_segments', text=_('authoring.segments'))
        box.operator('gem2.native_parts_collision', text=_('parts.create_collision'))
        layout.operator('gem2.export_vehicle_only_mdl', text=_('mdl_only.export'), icon='EXPORT')


CLASSES = (GEM2_NativePartRow, GEM2_NativePartsSettings, GEM2_UL_NativeParts,
           GEM2_OT_NativePartsRefresh, GEM2_OT_NativePartsSelect, GEM2_OT_NativePartsParameters,
           GEM2_OT_NativePartsCollision, GEM2_OT_GenerateTracks, GEM2_OT_SetupTrackScroll, GEM2_PT_NativeParts)


def _track_menu(self, _context):
    self.layout.operator(GEM2_OT_SetupTrackScroll.bl_idname, text=_('parts.track.setup'))
    self.layout.operator(GEM2_OT_GenerateTracks.bl_idname, text=_('parts.track.generate'))


def unregister_runtime():
    try:
        bpy.app.translations.unregister(__name__)
    except (RuntimeError, ValueError):
        pass


def register():
    unregister_runtime()
    locales = {'en_US': 'en', 'en_GB': 'en', 'zh_HANS': 'zh', 'zh_CN': 'zh', 'ru_RU': 'ru', 'uk_UA': 'uk'}
    english = _load_locale('en')
    bpy.app.translations.register(__name__, {
        locale: {(_TRACK_CONTEXT if key.startswith('parts.track.') else '*', text): _locale_text(key, language)
                 for key, text in english.items()
                 if key.startswith('parts.')} for locale, language in locales.items()})
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gem2_native_parts = bpy.props.PointerProperty(type=GEM2_NativePartsSettings)
    bpy.types.VIEW3D_MT_object.append(_track_menu)


def unregister():
    bpy.types.VIEW3D_MT_object.remove(_track_menu)
    unregister_runtime()
    if hasattr(bpy.types.Scene, 'gem2_native_parts'):
        del bpy.types.Scene.gem2_native_parts
    for cls in reversed(CLASSES):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
