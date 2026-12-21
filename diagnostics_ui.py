"""Localized user entry points for GEM2 support and geometry diagnostics."""
import bpy
from bpy.app.handlers import persistent
from bpy_extras.io_utils import ExportHelper

from .i18n import _, _load_locale, _locale_text
from . import input_resources, support_diagnostics, deformation_checks


def _rna(key):
    # Blender translates stable RNA strings even after a live language switch.
    return _locale_text(key, 'en')


class GEM2_DiagnosticSettings(bpy.types.PropertyGroup):
    source_mode: bpy.props.EnumProperty(name=_rna('support.resources.mode'), items=(
        ('SCENE', _rna('support.resources.scene'), _rna('support.resources.scene.desc')),
        ('FILE', _rna('support.resources.file'), _rna('support.resources.file.desc'))))
    source_file: bpy.props.StringProperty(name=_rna('support.resources.path'), subtype='FILE_PATH')
    texture_directory: bpy.props.StringProperty(name=_rna('support.resources.textures'), subtype='DIR_PATH')
    maximum_samples: bpy.props.IntProperty(name=_rna('support.deform.maximum'), default=48, min=3, max=120)
    stretch_limit: bpy.props.FloatProperty(name=_rna('support.deform.threshold'), default=4., min=1.01, max=100.)
    description: bpy.props.StringProperty(name=_rna('support.description'), maxlen=8192)


class GEM2_OT_CheckInputResources(bpy.types.Operator):
    bl_idname = 'gem2.check_input_resources'
    bl_label = _rna('support.resources.check')
    bl_description = _rna('support.resources.check.desc')

    def execute(self, context):
        settings = context.scene.gem2_diagnostics
        try:
            if settings.source_mode == 'SCENE':
                result = input_resources.inspect_selected(context)
            else:
                if not settings.source_file:
                    raise ValueError(_('support.resources.err.path'))
                result = input_resources.inspect_file(
                    bpy.path.abspath(settings.source_file),
                    bpy.path.abspath(settings.texture_directory) if settings.texture_directory else '')
            support_diagnostics.store_result(context.scene, 'resources', result)
            self.report({'WARNING'} if result['issues'] else {'INFO'}, _(
                'support.resources.summary', models=len(result['models']),
                dependencies=len(result['dependencies']), issues=len(result['issues'])))
            return {'FINISHED'}
        except Exception as error:
            # Never leave a previous success visible after a failed recheck.
            support_diagnostics.store_result(context.scene, 'resources', {'error': str(error)})
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


def _check_options(context):
    settings = context.scene.gem2_diagnostics
    return {'maximum': settings.maximum_samples, 'stretch_limit': settings.stretch_limit}


def _show_deformation(operator, result):
    operator.report({'WARNING'} if result['suspicious_samples'] else {'INFO'}, _(
        'support.deform.summary', count=result['sample_count'], issues=result['suspicious_samples']))
    if result.get('comparison'):
        operator.report({'INFO'}, _('support.compare.' + result['comparison']['status']))


class GEM2_OT_CheckDeformation(bpy.types.Operator):
    bl_idname = 'gem2.check_deformation'
    bl_label = _rna('support.deform.check')
    bl_description = _rna('support.deform.check.desc')

    def execute(self, context):
        try:
            _show_deformation(self, deformation_checks.check(context, **_check_options(context)))
            return {'FINISHED'}
        except Exception as error:
            support_diagnostics.store_result(context.scene, 'deformation', {'error': str(error)})
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_CaptureWeightBaseline(bpy.types.Operator):
    bl_idname = 'gem2.capture_weight_baseline'
    bl_label = _rna('support.deform.baseline')
    bl_description = _rna('support.deform.baseline.desc')

    def execute(self, context):
        try:
            result = deformation_checks.capture_baseline(context, **_check_options(context))
            _show_deformation(self, result)
            self.report({'INFO'}, _('support.deform.baseline_done'))
            return {'FINISHED'}
        except Exception as error:
            support_diagnostics.store_result(context.scene, 'deformation', {'error': str(error)})
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_RestoreWeightBaseline(bpy.types.Operator):
    bl_idname = 'gem2.restore_weight_baseline'
    bl_label = _rna('support.deform.restore')
    bl_description = _rna('support.deform.restore.desc')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return support_diagnostics.scene_key(context.scene) in deformation_checks.BASELINES

    def execute(self, context):
        try:
            count = deformation_checks.restore_baseline(context)
            self.report({'INFO'}, _('support.deform.restore_done', count=count))
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_SelectDeformationProblems(bpy.types.Operator):
    bl_idname = 'gem2.select_deformation_problems'
    bl_label = _rna('support.deform.select')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return deformation_checks.valid_selection_report(
            support_diagnostics.scene_results(context.scene).get('deformation'))

    def execute(self, context):
        try:
            deformation_checks.select_problems(context)
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_ExportDiagnosticZIP(bpy.types.Operator, ExportHelper):
    bl_idname = 'gem2.export_diagnostic_zip'
    bl_label = _rna('support.export')
    bl_description = _rna('support.export.desc')
    filename_ext = '.zip'
    filter_glob: bpy.props.StringProperty(default='*.zip', options={'HIDDEN'})
    include_saved_blend: bpy.props.BoolProperty(name=_rna('support.include_blend'),
                                              description=_rna('support.include_blend.desc'), default=False)

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = 'gem2_diagnostic.zip'
        return ExportHelper.invoke(self, context, event)

    def draw(self, context):
        self.layout.prop(self, 'include_saved_blend')
        self.layout.label(text=_('support.archive_hint'))

    def execute(self, context):
        try:
            if self.include_saved_blend and (not bpy.data.filepath or bpy.data.is_dirty):
                raise ValueError(_('support.err.saved_blend'))
            report = support_diagnostics.build_report(context, context.scene.gem2_diagnostics.description)
            report['included_saved_blend'] = self.include_saved_blend
            summary = support_diagnostics.write_archive(
                self.filepath, report, bpy.data.filepath if self.include_saved_blend else None)
            self.report({'INFO'}, _('support.export_done', path=summary['path']))
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_PT_Diagnostics(bpy.types.Panel):
    bl_label = _rna('support.panel')
    bl_idname = 'GEM2_PT_Diagnostics'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 12

    def draw(self, context):
        layout, settings = self.layout, context.scene.gem2_diagnostics
        results = support_diagnostics.scene_results(context.scene)
        box = layout.box()
        box.label(text=_('support.resources.title'))
        box.prop(settings, 'source_mode', expand=True)
        if settings.source_mode == 'FILE':
            box.prop(settings, 'source_file')
            box.prop(settings, 'texture_directory')
        box.operator(GEM2_OT_CheckInputResources.bl_idname, icon='VIEWZOOM')
        resources = results.get('resources', {})
        if resources.get('error'):
            box.label(text=resources['error'][:100], icon='ERROR')
        elif resources:
            box.label(text=_('support.resources.summary', models=len(resources['models']),
                             dependencies=len(resources['dependencies']), issues=len(resources['issues'])))
            for issue in resources['issues'][:6]:
                box.label(text=_('support.status.' + issue['status']) + ': ' + issue['reference'][:70], icon='ERROR')
            if len(resources['issues']) > 6:
                box.label(text=_('support.more', count=len(resources['issues']) - 6))
        box = layout.box()
        box.label(text=_('support.deform.title'))
        box.prop(settings, 'maximum_samples')
        box.prop(settings, 'stretch_limit')
        box.operator(GEM2_OT_CaptureWeightBaseline.bl_idname, icon='BOOKMARKS')
        box.operator(GEM2_OT_CheckDeformation.bl_idname, icon='VIEWZOOM')
        box.operator(GEM2_OT_RestoreWeightBaseline.bl_idname, icon='LOOP_BACK')
        box.operator(GEM2_OT_SelectDeformationProblems.bl_idname, icon='VERTEXSEL')
        box.label(text=_('support.deform.hint'))
        deform = results.get('deformation', {})
        if deform.get('error'):
            box.label(text=deform['error'][:100], icon='ERROR')
        elif deform:
            box.label(text=_('support.deform.summary', count=deform['sample_count'], issues=deform['suspicious_samples']))
            if deform['available_samples'] > deform['sample_count']:
                box.label(text=_('support.deform.sampled', total=deform['available_samples']))
            if deform.get('comparison'):
                box.label(text=_('support.compare.' + deform['comparison']['status']))
            for row in [r for r in deform['samples'] if r['status'] != 'ok'][:4]:
                box.label(text='%s / %s / %.2f' % (row['object'], row['clip'], row['frame']), icon='ERROR')
        layout.prop(settings, 'description')
        layout.operator(GEM2_OT_ExportDiagnosticZIP.bl_idname, icon='PACKAGE')
        layout.label(text=_('support.archive_hint'))


CLASSES = (GEM2_DiagnosticSettings, GEM2_OT_CheckInputResources, GEM2_OT_CheckDeformation,
           GEM2_OT_CaptureWeightBaseline, GEM2_OT_RestoreWeightBaseline,
           GEM2_OT_SelectDeformationProblems, GEM2_OT_ExportDiagnosticZIP, GEM2_PT_Diagnostics)


def translation_dictionary():
    english = _load_locale('en')
    locales = {'en_US': 'en', 'en_GB': 'en', 'zh_HANS': 'zh',
               'zh_CN': 'zh', 'ru_RU': 'ru', 'uk_UA': 'uk'}
    return {locale: {('*', value): _locale_text(key, language)
                     for key, value in english.items() if key.startswith('support.')}
            for locale, language in locales.items()}


@persistent
def _diagnostics_load_post(_dummy):
    support_diagnostics.clear_runtime()
    deformation_checks.BASELINES.clear()


def _remove_load_handler():
    for callback in tuple(bpy.app.handlers.load_post):
        if (getattr(callback, '__module__', None) == __name__ and
                getattr(callback, '__name__', None) == '_diagnostics_load_post'):
            bpy.app.handlers.load_post.remove(callback)


def register():
    from . import _set_owned_property
    registered = []
    try:
        bpy.app.translations.unregister(__name__)
    except (RuntimeError, ValueError):
        pass
    bpy.app.translations.register(__name__, translation_dictionary())
    try:
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            registered.append(cls)
        _set_owned_property(bpy.types.Scene, 'gem2_diagnostics',
                            bpy.props.PointerProperty(type=GEM2_DiagnosticSettings), __name__)
        _remove_load_handler()
        bpy.app.handlers.load_post.append(_diagnostics_load_post)
    except Exception:
        for cls in reversed(registered):
            bpy.utils.unregister_class(cls)
        bpy.app.translations.unregister(__name__)
        raise


def unregister_runtime():
    _remove_load_handler()
    try:
        bpy.app.translations.unregister(__name__)
    except (RuntimeError, ValueError):
        pass
    support_diagnostics.clear_runtime()
    deformation_checks.BASELINES.clear()


def unregister():
    from . import _remove_owned_property
    unregister_runtime()
    _remove_owned_property(bpy.types.Scene, 'gem2_diagnostics', __name__)
    for cls in reversed(CLASSES):
        if getattr(cls, 'is_registered', False):
            bpy.utils.unregister_class(cls)
