"""Shared export controls, destination previews and Blender progress lifecycle."""
from contextlib import contextmanager
from functools import wraps
import math
import os

from .i18n import _, _locale_text
from .export_policy import (FIXED_OPERATOR_TARGETS, normalize_target, operator_target,
                            OBJECT_TYPES, OBJECT_TYPE_IDS, normalize_object_type,
                            classify_export_object, headgear_type_allowed)


def object_type_label(choice, language=None):
    choice = normalize_object_type(choice)
    key = ('export_type.' + choice.lower() if choice in {'AUTO', 'HEADGEAR', 'OTHER'}
           else 'resource_category.' + choice.lower())
    return _locale_text(key, language) if language else _(key)


def export_properties(update=None, target_property='target_game', target_default='PRESERVE'):
    import bpy
    arguments = {'name': _locale_text('export_assets.highest_only', 'en'),
                 'description': _locale_text('export_assets.highest_only.desc', 'en'),
                 'default': False}
    if update is not None:
        arguments['update'] = update
    headgear = {'name': _locale_text('equipment_root.enable', 'en'),
                'description': _locale_text('equipment_root.enable.desc', 'en'),
                'default': True}
    if update is not None:
        headgear['update'] = update
    target = {'name': _locale_text('export_target.name', 'en'),
              'description': _locale_text('export_target.desc', 'en'),
              'items': [(value, _locale_text('export_target.' + value.lower(), 'en'),
                         _locale_text('export_target.' + value.lower() + '.desc', 'en'))
                        for value in ('PRESERVE', 'GOH', 'MOWAS2')],
              'default': normalize_target(target_default)}
    if update is not None:
        target['update'] = update
    object_type = {'name': _locale_text('export_type.name', 'en'),
                   'description': _locale_text('export_type.desc', 'en'),
                   'default': 'AUTO',
                   'items': [(choice, object_type_label(choice, 'en'),
                              _locale_text('export_type.' + choice.lower() + '.desc', 'en')
                                  if choice in {'AUTO', 'HEADGEAR', 'OTHER'}
                                  else _locale_text('export_type.native.desc', 'en'),
                              'NONE', OBJECT_TYPE_IDS[choice]) for choice in OBJECT_TYPES]}
    # Deliberately scene-local: not a remembered global option or PMX preset.
    return {'export_object_type': bpy.props.EnumProperty(**object_type),
            'export_highest_lod_only': bpy.props.BoolProperty(**arguments),
            'export_fix_headgear_root': bpy.props.BoolProperty(**headgear),
            target_property: bpy.props.EnumProperty(**target)}


def copy_scene_options(settings, operator):
    """Copy only native export controls; PMX routing is deliberately excluded."""
    for name in ('export_highest_lod_only', 'export_fix_headgear_root', 'export_object_type'):
        if hasattr(settings, name):
            setattr(operator, name, getattr(settings, name))
    operator.target_game = FIXED_OPERATOR_TARGETS.get(
        getattr(operator, 'bl_idname', ''), getattr(settings, 'native_export_target', 'PRESERVE'))


def inherit_scene_options(operator, context):
    settings = getattr(context.scene, 'mowas2_props', None)
    properties = getattr(operator, 'properties', None)
    for name in ('export_highest_lod_only', 'export_fix_headgear_root', 'export_object_type'):
        if (settings is not None and hasattr(operator, name) and hasattr(settings, name)
                and properties is not None and not properties.is_property_set(name)):
            setattr(operator, name, getattr(settings, name))
    if (settings is not None and hasattr(operator, 'target_game') and properties is not None
            and not properties.is_property_set('target_game')
            and getattr(operator, 'bl_idname', '') not in FIXED_OPERATOR_TARGETS):
        operator.target_game = settings.native_export_target


def draw_target_options(layout, settings, target_property='target_game'):
    fixed = FIXED_OPERATOR_TARGETS.get(getattr(settings, 'bl_idname', ''))
    target = fixed or normalize_target(getattr(settings, target_property, None))
    if fixed:
        layout.label(text=_('export_target.fixed', target=fixed), icon='INFO')
    else:
        layout.prop(settings, target_property, text=_('export_target.name'))
    if hasattr(settings, 'export_object_type'):
        layout.prop(settings, 'export_object_type', text=_('export_type.name'))
    row = layout.row()
    row.enabled = target == 'MOWAS2' and headgear_type_allowed(getattr(settings, 'export_object_type', 'AUTO'))
    row.prop(settings, 'export_fix_headgear_root', text=_('equipment_root.enable'))
    layout.label(text=_('export_target.scope'), icon='DOT')
    layout.label(text=_('export_type.scope'), icon='DOT')


def flush_edit_mode(objects):
    """Read live vertices/UVs while retaining Blender's current editing mode."""
    seen = set()
    for obj in objects:
        if obj.type == 'MESH' and obj.mode == 'EDIT' and obj.data.as_pointer() not in seen:
            obj.update_from_editmode()
            seen.add(obj.data.as_pointer())


def report_progress(callback, fraction):
    if callback is not None:
        callback(max(0.0, min(1.0, float(fraction))))


@contextmanager
def object_mode(context):
    """Expose native corner attributes, restoring the caller's mode on failure too."""
    from .multipart_export import _mode_set
    active = context.active_object
    mode = active.mode if active else 'OBJECT'
    if mode == 'OBJECT':
        yield
        return
    flush_edit_mode(getattr(context, 'objects_in_mode', (active,)))
    if 'FINISHED' not in _mode_set('OBJECT'):
        raise RuntimeError('Blender could not enter Object Mode for export')
    operation_error = None
    try:
        yield
    except BaseException as error:
        operation_error = error
        raise
    finally:
        try:
            if 'FINISHED' not in _mode_set(mode):
                raise RuntimeError('Blender could not restore mode: ' + mode)
        except BaseException as restore_error:
            if operation_error is not None:
                raise BaseExceptionGroup('Export failed and mode restoration failed',
                                         [operation_error, restore_error]) from None
            raise


def readable_mesh_export(function):
    """Expose live mesh/UV data for script and operator export entry points."""
    @wraps(function)
    def run(*args, **kwargs):
        import bpy
        with object_mode(bpy.context):
            return function(*args, **kwargs)
    return run


@contextmanager
def blender_progress(window_manager):
    last = 0.0

    def update(fraction):
        nonlocal last
        fraction = float(fraction)
        if math.isfinite(fraction):
            last = max(last, min(1.0, max(0.0, fraction)))
            window_manager.progress_update(last * 100.0)

    window_manager.progress_begin(0, 100)
    try:
        yield update
    finally:
        window_manager.progress_end()


def source_mdl(context, folder=False, use_selection=True):
    if folder:
        from .vehicle_io import _resolve_vehicle_root, _find_mdl, FOLDER_KEY
        root = _resolve_vehicle_root(context)
        directory = root.get(FOLDER_KEY) or ''
        name = root.get('gem2_vehicle_mdl_file')
        return os.path.join(directory, name) if name else _find_mdl(directory)
    from .multipart_export import collect_mesh_objects, resolve_shared_armature
    meshes = collect_mesh_objects(context, use_selection=use_selection)
    armature = resolve_shared_armature(meshes)
    return str((armature or {}).get('gem2_mdl_path') or '')


def model_asset_info(context, folder=False, use_selection=True):
    from .entity_resources import decode_def_bytes, source_entity_contract
    from .sidecar_files import lod_info, referenced_sidecar_names, _inside
    path = source_mdl(context, folder, use_selection)
    if not path or not os.path.isfile(path):
        return None
    with open(path, 'rb') as handle:
        text = decode_def_bytes(handle.read())[0]
    references = referenced_sidecar_names(text)
    missing = [name for name in references if not os.path.isfile(_inside(os.path.dirname(path), name))]
    return {'mdl': path, 'references': references, 'missing': missing, 'lod': lod_info(text),
            'contract': source_entity_contract(path)}


def draw_source_info(layout, context, settings, folder=False):
    try:
        info = model_asset_info(context, folder, getattr(settings, 'use_selection', True))
        if not info:
            return
        contract = info.get('contract') or {'category': 'unknown', 'vehicle_kind': None}
        category = _('resource_category.' + contract['category'])
        if contract.get('vehicle_kind'):
            category += ' / ' + _('resource_kind.' + contract['vehicle_kind'])
        layout.label(text=_('export_assets.category', category=category), icon='OBJECT_DATA')
        policy = classify_export_object(contract, getattr(settings, 'export_object_type', 'AUTO'))
        if policy['manual']:
            layout.label(text=_('export_type.applied', type=object_type_label(policy['selection'])), icon='INFO')
            if policy['differs_from_detected']:
                layout.label(text=_('export_type.differs'), icon='INFO')
        if contract.get('classification_error'):
            layout.label(text=_('export_assets.definition_warning', error=contract['classification_error']), icon='ERROR')
        if folder:
            from .native_assembly import ASSEMBLY_KEY, validated_children
            from .vehicle_io import _resolve_vehicle_root
            root = _resolve_vehicle_root(context)
            if root.get(ASSEMBLY_KEY):
                layout.label(text=_('export_assets.assembly', count=len(validated_children(root))), icon='OUTLINER_COLLECTION')
        layout.label(text=_('export_assets.references', count=len(info['references'])), icon='LINKED')
        if info['missing']:
            layout.label(text=_('export_assets.missing', files=', '.join(info['missing'])), icon='ERROR')
        if info['lod']['had_lod']:
            layout.label(text=_('export_assets.lod_files', count=len(info['lod']['files'])), icon='INFO')
            layout.label(text=_('export_assets.lod_drop' if settings.export_highest_lod_only
                                else 'export_assets.lod_keep'), icon='DOT')
    except (ValueError, RuntimeError, OSError, AttributeError) as error:
        layout.label(text=_('export_assets.preview_error', error=error), icon='ERROR')


def draw_export_options(layout, operator, context, folder=False):
    box = layout.box()
    box.label(text=_('export_assets.heading'), icon='FILE_FOLDER')
    box.prop(operator, 'export_highest_lod_only', text=_('export_assets.highest_only'))
    if folder:
        box.prop(operator, 'test_copy', text=_('export_assets.test_copy'))
    draw_target_options(box, operator)
    if getattr(operator, 'bl_idname', '') == 'gem2.export_vehicle_to_goh':
        box.label(text=_('export_target.tank_rebuild'), icon='ERROR')
    box.label(text=_('export_assets.complete_references'), icon='LINKED')
    chosen = getattr(operator, 'directory' if folder else 'filepath', '')
    if chosen:
        try:
            if folder:
                from .vehicle_io import _resolve_vehicle_root, _vehicle_entity_name, _resolve_entity_output_dir
                root = _resolve_vehicle_root(context)
                path = source_mdl(context, folder=True)
                if getattr(operator, 'bl_idname', '') == 'gem2.export_vehicle_to_goh':
                    name = os.path.splitext(os.path.basename(path))[0]
                else:
                    from .vehicle_io import FOLDER_KEY
                    name = _vehicle_entity_name(root, root.get(FOLDER_KEY), path)
                directory = _resolve_entity_output_dir(chosen, name, operator.test_copy)
                mdl = os.path.join(directory, os.path.basename(path))
            else:
                from .multipart_export import resolve_export_destination
                name, directory, mdl = resolve_export_destination(chosen)
            box.label(text=_('export_assets.entity', name=name), icon='OBJECT_DATA')
            box.label(text=_('export_assets.destination', path=mdl), icon='FILE_TICK')
        except (ValueError, RuntimeError, OSError, AttributeError, TypeError) as error:
            box.label(text=_('export_assets.preview_error', error=error), icon='ERROR')
    draw_source_info(box, context, operator, folder)


def report_asset_summary(operator, summary):
    # A locator-only building MDL may need no dialect conversion while a
    # child or alternate state does. Summarize every actually emitted MDL.
    policy = summary.get('object_type_classification') or {}
    if policy.get('manual'):
        operator.report({'INFO'}, _('export_type.applied', type=object_type_label(policy['selection'])))
    pending, conversions, seen = [summary], [], set()
    recoveries = []
    while pending:
        entry = pending.pop()
        pending.extend(entry.get('children') or [])
        recoveries.extend(entry.get('export_recovery') or [])
        for compatibility in ([entry.get('mdl_compatibility')]
                              + list(entry.get('additional_mdl_compatibility') or [])):
            if not compatibility or not compatibility.get('changed'):
                continue
            path = compatibility.get('filepath')
            if path:
                key = os.path.normcase(os.path.abspath(path))
                if key in seen:
                    continue
                seen.add(key)
            conversions.append(compatibility)
    from .export_recovery import report_recovery
    report_recovery(operator, recoveries)
    for target in sorted({entry['target'] for entry in conversions}):
        matching = [entry for entry in conversions if entry['target'] == target]
        operator.report({'INFO'}, _('export_target.converted', target=target,
                                    hidden=sum(entry['events_hidden'] for entry in matching),
                                    restored=sum(entry['events_restored'] for entry in matching)))
    repair = summary.get('headgear_root_fix') or {}
    if repair.get('changed'):
        operator.report({'INFO'}, _('equipment_root.fixed', old=repair['old_name'],
                                    new=repair['new_name']))
    elif repair.get('warning'):
        operator.report({'WARNING'}, _('equipment_root.skipped',
            reason=_('equipment_root.reason.' + repair['reason'])))
    missing = list(dict.fromkeys(summary.get('missing_sidecars') or []))
    if missing:
        operator.report({'WARNING'}, _('export_assets.missing', files=', '.join(missing))[:1024])
    retained = list(dict.fromkeys(summary.get('retained_output_files') or []))
    if retained:
        operator.report({'WARNING'}, _('export_assets.retained_output_files',
                                       files=', '.join(retained))[:1024])
    lod = summary.get('lod') or {}
    if lod.get('had_lod'):
        operator.report({'INFO'}, _('export_assets.lod_drop' if lod.get('highest_only')
                                    else 'export_assets.lod_keep'))


def rebase_output_paths(summary, staged_directory, output_directory):
    """Reports point to committed output, never removed staging directories."""
    staged = os.path.normcase(os.path.abspath(staged_directory))
    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {'filepath', 'output_dir', 'mdl_path', 'def_path', 'output_def', 'backup_def'} and isinstance(item, str) and os.path.isabs(item):
                    candidate = os.path.normcase(os.path.abspath(item))
                    try:
                        inside = os.path.commonpath((staged, candidate)) == staged
                    except ValueError:
                        inside = False
                    if inside:
                        value[key] = os.path.join(output_directory, os.path.relpath(item, staged_directory))
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(summary)
    return summary
