"""Optional native vehicle and shape-animation tools in the existing GOH sidebar."""
import bpy

from .i18n import _, _rna, _load_locale, _locale_text
from .native_binding_contract import resolve_root_armature
from .native_parts import root_for_context
from . import authored_animation as clips


def _native(_settings, obj):
    return bool(obj.get('gem2_vehicle_root'))


class GEM2_AuthoringSettings(bpy.types.PropertyGroup):
    model: bpy.props.PointerProperty(type=bpy.types.Object, poll=_native)
    barrel: bpy.props.StringProperty()
    hull: bpy.props.StringProperty()
    turret: bpy.props.StringProperty()
    antennas: bpy.props.StringProperty()
    mount: bpy.props.EnumProperty(items=[(v, _rna('authoring.mount.' + v.lower()), '') for v in ('TURRET', 'BODY')])
    axis: bpy.props.EnumProperty(items=[(v, v, '') for v in ('X', '-X', 'Y', '-Y', 'Z', '-Z')])
    stroke: bpy.props.FloatProperty(default=.15, min=0., soft_max=2.)
    body_strength: bpy.props.FloatProperty(default=1., min=0., soft_max=5.)
    antenna_strength: bpy.props.FloatProperty(default=1., min=0., soft_max=5.)
    frequency: bpy.props.FloatProperty(default=2., min=.01, soft_max=10.)
    damping: bpy.props.FloatProperty(default=.35, min=0., soft_max=2.)
    mass: bpy.props.FloatProperty(default=1., min=.001, soft_max=10.)
    frames: bpy.props.IntProperty(default=25, min=3, max=1000)
    prefix: bpy.props.StringProperty(default='fire')
    sequence: bpy.props.StringProperty(default='mesh_motion')
    start: bpy.props.IntProperty(default=0)
    end: bpy.props.IntProperty(default=24)


class GEM2_OT_Authoring(bpy.types.Operator):
    bl_idname = 'gem2.native_authoring'
    bl_label = _rna('authoring.panel')
    bl_options = {'REGISTER', 'UNDO'}
    task: bpy.props.EnumProperty(items=[(v, v, '') for v in ('VEHICLE', 'MESH', 'CLEAR', 'LEGACY')])

    def execute(self, context):
        settings = context.scene.gem2_authoring
        root = root_for_context(context, settings.model)
        try:
            if self.task == 'LEGACY':
                from .legacy_props import apply
                rows = apply(context.selected_objects)
                count = sum(bool(row['applied']) for row in rows)
                for row in rows:
                    for warning in row.get('warnings', []):
                        self.report({'WARNING'}, _('authoring.legacy_' + warning['reason'],
                            object=row['object'], value=warning['value'])[:1024])
            elif root is None:
                raise ValueError(_('parts.choose_model'))
            elif self.task == 'VEHICLE':
                rows = clips.bake_vehicle(root, barrel=settings.barrel, hull=settings.hull, turret=settings.turret,
                    antennas=tuple(name.strip() for name in settings.antennas.split(',') if name.strip()),
                    antenna_mount=settings.mount, axis=settings.axis, stroke=settings.stroke,
                    body_strength=settings.body_strength, antenna_strength=settings.antenna_strength,
                    frequency=settings.frequency, damping=settings.damping, mass=settings.mass,
                    frames=settings.frames, prefix=settings.prefix)
                count = len(rows)
            elif self.task == 'MESH':
                from .vehicle_io import is_collision_volume
                objects = [obj for obj in context.selected_objects if not is_collision_volume(obj)]
                clips.add_mesh_clip(root, objects, settings.sequence, settings.start, settings.end)
                count = 1
            else:
                count = len(clips.clips(root))
                root[clips.REGISTRY] = '[]'
        except (ValueError, RuntimeError, OSError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, _('authoring.done', count=count))
        return {'FINISHED'}


class GEM2_PT_Authoring(bpy.types.Panel):
    bl_idname = 'GEM2_PT_native_authoring'
    bl_label = _rna('authoring.panel')
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_order = 36
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout, settings = self.layout, context.scene.gem2_authoring
        layout.prop(settings, 'model', text=_('parts.model'))
        root = root_for_context(context, settings.model)
        rig = resolve_root_armature(root) if root is not None else None
        if rig is not None:
            box = layout.box()
            for field in ('barrel', 'hull', 'turret'):
                box.prop_search(settings, field, rig.data, 'bones', text=_('authoring.' + field))
            box.prop(settings, 'antennas', text=_('authoring.antennas'))
            box.prop(settings, 'mount', text=_('authoring.mount'))
            for field in ('axis', 'stroke', 'body_strength', 'antenna_strength', 'frequency', 'damping', 'mass', 'frames', 'prefix'):
                box.prop(settings, field, text=_('authoring.' + field))
            box.operator('gem2.native_authoring', text=_('authoring.bake')).task = 'VEHICLE'
            box = layout.box()
            for field in ('sequence', 'start', 'end'):
                box.prop(settings, field, text=_('authoring.' + field))
            box.operator('gem2.native_authoring', text=_('authoring.mesh')).task = 'MESH'
            layout.label(text=_('authoring.pending', count=len(clips.clips(root))))
            layout.label(text=_('authoring.export_hint'), icon='INFO')
            for clip in clips.clips(root):
                layout.label(text=clip['sequence'] + ' [' + clip['kind'] + ']')
            layout.operator('gem2.native_authoring', text=_('authoring.clear')).task = 'CLEAR'
        else:
            layout.label(text=_('parts.choose_model'), icon='INFO')
        layout.operator('gem2.native_authoring', text=_('authoring.legacy')).task = 'LEGACY'


CLASSES = (GEM2_AuthoringSettings, GEM2_OT_Authoring, GEM2_PT_Authoring)


def unregister_runtime():
    try:
        bpy.app.translations.unregister(__name__)
    except (RuntimeError, ValueError):
        pass


def register():
    unregister_runtime()
    english = _load_locale('en')
    bpy.app.translations.register(__name__, {
        locale: {('*', text): _locale_text(key, language) for key, text in english.items()
                 if key.startswith('authoring.')} for locale, language in
        {'en_US': 'en', 'en_GB': 'en', 'zh_HANS': 'zh', 'zh_CN': 'zh', 'ru_RU': 'ru', 'uk_UA': 'uk'}.items()})
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gem2_authoring = bpy.props.PointerProperty(type=GEM2_AuthoringSettings)


def unregister():
    unregister_runtime()
    if hasattr(bpy.types.Scene, 'gem2_authoring'):
        del bpy.types.Scene.gem2_authoring
    for cls in reversed(CLASSES):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
