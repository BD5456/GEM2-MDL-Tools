"""Discoverable item-icon settings shared by model and folder export dialogs."""
import bpy
import os
from bpy_extras.io_utils import ExportHelper

from .i18n import _, _rna, _load_locale, _locale_text
from .item_icon import draw_export_options, export_properties, _preview_update
from .item_icon_preview import resolution_changed


class GEM2_ItemIconObject(bpy.types.PropertyGroup):
    object: bpy.props.PointerProperty(type=bpy.types.Object)


class GEM2_ItemIconSettings(bpy.types.PropertyGroup):
    __annotations__ = export_properties(update=_preview_update)
    preview_model: bpy.props.PointerProperty(type=bpy.types.Object)
    preview_camera: bpy.props.PointerProperty(type=bpy.types.Object)
    preview_objects: bpy.props.CollectionProperty(type=GEM2_ItemIconObject)
    preview_bounds: bpy.props.FloatVectorProperty(size=6)
    preview_zoom: bpy.props.FloatProperty(name=_rna('item_icon.preview.zoom'),
        default=1., min=.25, max=5., soft_max=3., update=_preview_update)
    preview_resolution: bpy.props.IntProperty(name=_rna('item_icon.preview.resolution'),
        default=512, min=64, max=4096, update=resolution_changed)


class GEM2_OT_PreviewItemIcon(bpy.types.Operator):
    bl_idname = 'gem2.item_icon_preview'
    bl_label = _rna('item_icon.preview.start')
    action: bpy.props.EnumProperty(items=[(name, name, '') for name in ('START', 'REFRAME', 'END')])

    def execute(self, context):
        from . import item_icon_preview
        try:
            if self.action == 'END':
                item_icon_preview.end(context)
            else:
                item_icon_preview.begin(context, reframe=self.action == 'REFRAME')
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class GEM2_OT_RenderItemIcon(bpy.types.Operator, ExportHelper):
    bl_idname = 'gem2.item_icon_png'
    bl_label = _rna('item_icon.preview.png')
    filename_ext = '.png'
    filter_glob: bpy.props.StringProperty(default='*.png', options={'HIDDEN'})

    def invoke(self, context, event):
        from .item_icon_preview import prepare
        try:
            settings = prepare(context)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if not self.filepath:
            directory = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else bpy.path.abspath('//')
            self.filepath = os.path.join(directory, settings.preview_model.name + '_icon.png')
        return ExportHelper.invoke(self, context, event)

    def draw(self, context):
        self.layout.prop(context.scene.gem2_item_icon, 'preview_resolution', slider=True)
        self.layout.label(text=_('item_icon.preview.png_hint'))

    def execute(self, context):
        from .item_icon_preview import render_png
        try:
            render_png(context, bpy.path.ensure_ext(bpy.path.abspath(self.filepath), '.png'))
        except (ValueError, RuntimeError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, _('item_icon.preview.saved', path=self.filepath))
        return {'FINISHED'}


class GEM2_OT_ExportIconModel(bpy.types.Operator):
    bl_idname = 'gem2.item_icon_export_model'
    bl_label = _rna('item_icon.export')

    def execute(self, context):
        from . import item_icon, item_icon_preview
        from .export_options import copy_scene_options
        settings = context.scene.gem2_item_icon
        meshes = item_icon_preview.objects(settings)
        if meshes:
            if context.object is not None and context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            bpy.ops.object.select_all(action='DESELECT')
            for obj in meshes:
                obj.select_set(True)
            context.view_layer.objects.active = meshes[0]
        arguments = {name: getattr(settings, name) for name in item_icon.PROPERTY_NAMES}
        from types import SimpleNamespace
        assets = SimpleNamespace()
        copy_scene_options(context.scene.mowas2_props, assets)
        arguments.update(vars(assets))
        arguments['record_limit'] = context.scene.mowas2_props.split_record_limit
        bpy.ops.export_scene.gem2_multipart('INVOKE_DEFAULT', **arguments)
        return {'FINISHED'}


class GEM2_PT_ItemIcon(bpy.types.Panel):
    # Native translation handles the panel title without freezing the language
    # at module import time. Property labels are resolved during each draw.
    bl_label = _locale_text('item_icon.panel', 'en')
    bl_idname = 'GEM2_PT_item_icon'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_order = 35
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        settings = context.scene.gem2_item_icon
        layout = self.layout
        layout.label(text=_("item_icon.panel.desc"), icon='INFO')
        row = layout.row(align=True)
        row.operator('gem2.item_icon_preview', text=_('item_icon.preview.start'), icon='CAMERA_DATA').action = 'START'
        from .item_icon_preview import previewing
        if previewing(context.scene):
            row.operator('gem2.item_icon_preview', text=_('item_icon.preview.end'), icon='LOOP_BACK').action = 'END'
        if settings.preview_model is not None:
            layout.label(text=settings.preview_model.name, icon='OBJECT_DATA')
            layout.operator('gem2.item_icon_preview', text=_('item_icon.preview.reframe'), icon='FILE_REFRESH').action = 'REFRAME'
        draw_export_options(layout, settings)
        if settings.preview_camera is not None:
            layout.prop(settings, 'preview_zoom', slider=True)
        layout.prop(settings, 'preview_resolution', slider=True)
        layout.operator('gem2.item_icon_png', text=_('item_icon.preview.png'), icon='IMAGE_DATA')
        row = layout.row()
        row.enabled = settings.export_item_icon
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator('gem2.item_icon_export_model', text=_("item_icon.export"), icon='EXPORT')
        layout.label(text=_('item_icon.preview.scope'), icon='INFO')


CLASSES = (GEM2_ItemIconObject, GEM2_ItemIconSettings, GEM2_OT_PreviewItemIcon,
           GEM2_OT_RenderItemIcon, GEM2_OT_ExportIconModel, GEM2_PT_ItemIcon)


def translation_dictionary():
    english = _load_locale('en')
    locales = {'en_US': 'en', 'en_GB': 'en', 'zh_HANS': 'zh',
               'zh_CN': 'zh', 'ru_RU': 'ru', 'uk_UA': 'uk'}
    return {
        locale: {('*', value): _locale_text(key, language)
                 for key, value in english.items()
                 if key.startswith(('item_icon.', 'export_assets.', 'equipment_root.', 'export_target.', 'export_type.',
                                    'resource_category.', 'resource_kind.'))}
        for locale, language in locales.items()
    }


def unregister_runtime():
    from .item_icon_preview import unregister_runtime as cleanup_preview
    cleanup_preview()
    try:
        bpy.app.translations.unregister(__name__)
    except (RuntimeError, ValueError):
        pass


def register():
    unregister_runtime()
    bpy.app.translations.register(__name__, translation_dictionary())
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    # These defaults belong to the Blender scene and survive saving/reopening it.
    bpy.types.Scene.gem2_item_icon = bpy.props.PointerProperty(type=GEM2_ItemIconSettings)


def unregister():
    unregister_runtime()
    if hasattr(bpy.types.Scene, 'gem2_item_icon'):
        del bpy.types.Scene.gem2_item_icon
    for cls in reversed(CLASSES):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
