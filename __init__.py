bl_info = {
    "name": "GEM2 Engine Tools",
    "author": "BD5456+VegetaBird+Simon",
    "version": (1, 3, 218),
    "blender": (4, 3, 0),
    "location": "File > Import/Export; 3D View > Sidebar > GOH",
    "description": "GEM2 models, native buildings and vehicles, animations, item icons, FBX export, and GOH DEF tools.",
    "category": "Import-Export",
}

import bpy
import importlib
import sys


# Blender reloads only this package when an installed ZIP changes. Children can
# survive both an upgrade and a failed enable, retaining old code/locale caches.
# A fresh import has no children; preserve modules imported by callers after it.
_RUNTIME_REFRESH_PENDING = globals().get('_RUNTIME_REFRESH_PENDING', False) or (
    globals().get('_RUNTIME_VERSION') != bl_info['version'] and
    any(name.startswith(__name__ + '.') for name in sys.modules))
_RUNTIME_VERSION = bl_info['version']


# Retain the implementation for regression and possible redesign, but do not
# expose the unreliable experimental workflow in normal add-on registration.
GENERAL_WEIGHT_PROJECTION_ENABLED = False
_REGISTERED = False

_RNA_BASE_NAMES = ('Operator', 'Panel', 'PropertyGroup', 'UIList', 'FileHandler')
_OWNERSHIP_ATTR = '_gem2_goh_property_owners'


def _registration_modules(include_disabled=False):
    from . import (operators, native_decimate, animation_tools, weight_tools,
                   general_weight_mapping, mowas2_pipeline, vehicle_io, item_icon_ui,
                   diagnostics_ui, kkwb_normals, native_parts_ui, native_lod, equipment_weights, native_preview,
                   equipment_edit, native_mdl_export, hs2_pipeline, nz_pipeline, native_authoring_ui)
    modules = [operators, native_decimate, animation_tools, weight_tools, item_icon_ui,
               diagnostics_ui, native_parts_ui, native_lod, equipment_weights, native_preview,
               equipment_edit, native_mdl_export, native_authoring_ui]
    if GENERAL_WEIGHT_PROJECTION_ENABLED or include_disabled:
        modules.append(general_weight_mapping)
    return modules + [mowas2_pipeline, hs2_pipeline, nz_pipeline, vehicle_io, kkwb_normals]


def _module_classes(module):
    for name in ('CLASSES', 'OPERATOR_CLASSES', 'VEHICLE_CLASSES', '_CLASSES'):
        if hasattr(module, name):
            return tuple(getattr(module, name))
    return ()


def _registration_classes(include_disabled=False):
    return tuple(cls for module in _registration_modules(include_disabled)
                 for cls in _module_classes(module))


def _operator_class(category, name):
    try:
        rna_type = getattr(getattr(bpy.ops, category), name).get_rna_type()
        return bpy.types.Operator.bl_rna_get_subclass_py(rna_type.identifier)
    except (AttributeError, KeyError, RuntimeError):
        return None


def _operator_registered(category, name):
    return _operator_class(category, name) is not None


def _owned_by_this_addon(value):
    module_name = getattr(value, '__module__', '')
    return module_name == __name__ or module_name.startswith(__name__ + '.')


def _registered_class(cls):
    """Resolve the actual RNA class, not an inherited/stale cls.bl_rna."""
    if issubclass(cls, bpy.types.Operator):
        category, name = cls.bl_idname.split('.', 1)
        return _operator_class(category, name)
    for base_name in _RNA_BASE_NAMES[1:]:
        base = getattr(bpy.types, base_name)
        if issubclass(cls, base):
            identifier = (cls.__name__ if base_name == 'PropertyGroup' else
                          getattr(cls, 'bl_idname', '') or cls.__name__)
            return base.bl_rna_get_subclass_py(identifier)
    return None


def _property_specs(module=None, include_disabled=False):
    from . import (operators, animation_tools, weight_tools, mowas2_pipeline,
                   item_icon_ui, diagnostics_ui, native_parts_ui, native_lod, equipment_weights, native_preview,
                   hs2_pipeline, nz_pipeline, native_authoring_ui)
    specs = [(bpy.types.Material, name, operators.__name__, None) for name in (
        'gem2_export_mtl_name', 'gem2_export_sidedness',
        'gem2_export_blend_mode', 'gem2_export_alpha_ref')]
    specs.extend((
        (bpy.types.Object, 'gem2_preview_state', animation_tools.__name__,
         animation_tools.GEM2_PreviewState),
        (bpy.types.Scene, 'gem2_weight_source', weight_tools.__name__, bpy.types.Object),
        (bpy.types.Scene, 'mowas2_props', mowas2_pipeline.__name__,
         mowas2_pipeline.MOWAS2_SceneProps),
        (bpy.types.Scene, 'gem2_hs2', hs2_pipeline.__name__,
         hs2_pipeline.GEM2_HS2Settings),
        (bpy.types.Scene, 'gem2_nz', nz_pipeline.__name__,
         nz_pipeline.GEM2_NZSettings),
        (bpy.types.Scene, 'gem2_item_icon', item_icon_ui.__name__,
         item_icon_ui.GEM2_ItemIconSettings),
        (bpy.types.Scene, 'gem2_diagnostics', diagnostics_ui.__name__,
         diagnostics_ui.GEM2_DiagnosticSettings),
        (bpy.types.Scene, 'gem2_native_parts', native_parts_ui.__name__,
         native_parts_ui.GEM2_NativePartsSettings),
        (bpy.types.Scene, 'gem2_authoring', native_authoring_ui.__name__,
         native_authoring_ui.GEM2_AuthoringSettings),
        (bpy.types.Scene, 'gem2_lod', native_lod.__name__, native_lod.GEM2_LodSettings),
        (bpy.types.Object, 'gem2_lod', native_lod.__name__, native_lod.GEM2_LodLink),
        (bpy.types.Scene, 'gem2_gear', equipment_weights.__name__, equipment_weights.GEM2_GearSettings),
        (bpy.types.Scene, 'gem2_preview', native_preview.__name__, native_preview.GEM2_PreviewSettings),
        (bpy.types.Object, 'gem2_preview', native_preview.__name__, native_preview.GEM2_PreviewWidget),
        (bpy.types.Object, 'gem2_preview_model', native_preview.__name__, native_preview.GEM2_PreviewModel),
    ))
    if GENERAL_WEIGHT_PROJECTION_ENABLED or include_disabled:
        from . import general_weight_mapping
        specs.append((bpy.types.Scene, 'gem2_general_weights',
                      general_weight_mapping.__name__,
                      general_weight_mapping.GEM2_GeneralWeightSettings))
    return tuple(spec for spec in specs
                 if module is None or spec[2] == module.__name__)


def _property_definition(owner, name):
    return vars(owner).get(name)


def _property_owned(owner, name, module_name):
    definition = _property_definition(owner, name)
    if definition is None:
        return False
    records = getattr(bpy.types.Scene, _OWNERSHIP_ATTR, {})
    record = records.get((owner.__name__, name))
    if record is not None:
        # _PropertyDeferred has stable identity; PropertyRNA wrappers do not.
        # Keep this test strict when another add-on replaces an owned property.
        return record[0] == module_name and record[1] is definition
    # Recover attributable properties from older registrations without relying
    # on their names. An unmarked scalar with no callbacks is deliberately not
    # guessed to be ours.
    keywords = getattr(definition, 'keywords', {})
    return any(getattr(keywords.get(key), '__module__', None) == module_name
               for key in ('type', 'get', 'set', 'update', 'poll'))


def _remember_property(owner, name, module_name):
    definition = _property_definition(owner, name)
    if definition is None:
        return
    records = getattr(bpy.types.Scene, _OWNERSHIP_ATTR, None)
    if records is None:
        records = {}
        setattr(bpy.types.Scene, _OWNERSHIP_ATTR, records)
    records[(owner.__name__, name)] = (module_name, definition)


def _remember_runtime(module):
    batches = getattr(module, '_ACTIVE_BATCHES', None)
    if batches is not None:
        records = getattr(bpy.types.Scene, _OWNERSHIP_ATTR, None)
        if records is None:
            records = {}
            setattr(bpy.types.Scene, _OWNERSHIP_ATTR, records)
        # importlib.reload replaces the module's dictionary, but ongoing modal
        # work still needs its original snapshot and timer cleaned up.
        records[('runtime', module.__name__)] = batches


def _set_owned_property(owner, name, definition, module_name):
    if hasattr(owner, name) and not _property_owned(owner, name, module_name):
        raise RuntimeError(f'{owner.__name__}.{name} has no matching GEM2 ownership marker')
    setattr(owner, name, definition)
    _remember_property(owner, name, module_name)


def _remove_owned_property(owner, name, module_name):
    records = getattr(bpy.types.Scene, _OWNERSHIP_ATTR, {})
    if _property_owned(owner, name, module_name):
        delattr(owner, name)
        records.pop((owner.__name__, name), None)
    elif not hasattr(owner, name):
        records.pop((owner.__name__, name), None)
    if not records and hasattr(bpy.types.Scene, _OWNERSHIP_ATTR):
        delattr(bpy.types.Scene, _OWNERSHIP_ATTR)


def _callback_specs(module=None, *, allow_stale=False):
    from . import operators, mowas2_pipeline, diagnostics_ui, kkwb_normals, texture_resolve, native_parts_ui
    definitions = (
        (bpy.types.TOPBAR_MT_file_import, operators, '_menu_import', True),
        (bpy.types.TOPBAR_MT_file_export, operators, '_menu_export', True),
        (bpy.types.VIEW3D_MT_object, native_parts_ui, '_track_menu', True),
        (bpy.app.handlers.load_post, mowas2_pipeline, '_mowas2_load_post', False),
        (bpy.app.handlers.load_post, texture_resolve, '_texture_load_post_handler', False),
        (bpy.app.handlers.depsgraph_update_post, texture_resolve, '_depsgraph_post_handler', False),
        (bpy.app.handlers.load_post, diagnostics_ui, '_diagnostics_load_post', False),
        (bpy.app.handlers.blend_import_post, mowas2_pipeline, '_mowas2_blend_import_post', False),
        (bpy.app.handlers.load_post, kkwb_normals, '_on_load_post', False),
        (bpy.app.handlers.depsgraph_update_post, kkwb_normals, '_on_depsgraph_update', False),
    )
    specs = []
    for surface, owner, name, is_menu in definitions:
        if module is not None and owner.__name__ != module.__name__:
            continue
        callback = getattr(owner, name, None)
        if callable(callback):
            specs.append((surface, callback, is_menu))
        elif allow_stale:
            # Upgrade cleanup sees the old child modules before refreshing them.
            # A new handler may not exist in that version. Still discover any
            # orphaned owned callbacks by identity, without requiring a new API.
            specs.extend((surface, value, is_menu)
                         for value in _callbacks(surface, is_menu)
                         if (getattr(value, '__module__', None) == owner.__name__
                             and getattr(value, '__name__', None) == name))
        else:
            raise RuntimeError('GEM2 runtime is missing a required callback: '
                               + owner.__name__ + '.' + name)
    return tuple(specs)


def _callbacks(surface, is_menu):
    if is_menu:
        return getattr(surface.draw, '_draw_funcs', ())
    return surface


def _same_callback(value, callback):
    return (getattr(value, '__module__', None) == callback.__module__ and
            getattr(value, '__name__', None) == callback.__name__)


def _remove_callback_duplicates(surface, callback, is_menu):
    for value in tuple(_callbacks(surface, is_menu)):
        if _same_callback(value, callback):
            surface.remove(value)


def _registration_surfaces():
    surfaces = [_registered_class(cls) is cls for cls in _registration_classes()]
    for owner, name, module_name, pointer_type in _property_specs():
        definition = _property_definition(owner, name)
        surfaces.append(_property_owned(owner, name, module_name) and (
            pointer_type is None or
            getattr(definition, 'keywords', {}).get('type') is pointer_type))
    for surface, callback, is_menu in _callback_specs():
        values = [value for value in _callbacks(surface, is_menu)
                  if _same_callback(value, callback)]
        surfaces.append(len(values) == 1 and values[0] is callback)
    if not GENERAL_WEIGHT_PROJECTION_ENABLED:
        from . import general_weight_mapping
        surfaces.append(not any(_owned_by_this_addon(_registered_class(cls))
                                for cls in _module_classes(general_weight_mapping)))
        surfaces.append(not _property_owned(bpy.types.Scene, 'gem2_general_weights',
                                            general_weight_mapping.__name__))
    return surfaces


def _registration_complete():
    return all(_registration_surfaces())


def _registration_present():
    runtime = getattr(bpy.types.Scene, _OWNERSHIP_ATTR, {})
    return (any(key[0] == 'runtime' and key[1].startswith(__name__ + '.') and value
                for key, value in runtime.items()) or
            any(_owned_by_this_addon(_registered_class(cls))
                for cls in _registration_classes(include_disabled=True)) or
            any(_property_owned(owner, name, module_name)
                for owner, name, module_name, _pointer_type in
                _property_specs(include_disabled=True)) or
            any(any(_same_callback(value, callback)
                    for value in _callbacks(surface, is_menu))
                for surface, callback, is_menu in _callback_specs(allow_stale=True)))


def _registration_preflight(modules=None):
    """Reject foreign RNA collisions before unregistering or assigning anything."""
    modules = _registration_modules() if modules is None else modules
    collisions = []
    for module in modules:
        for cls in _module_classes(module):
            actual = _registered_class(cls)
            if actual is not None and not _owned_by_this_addon(actual):
                collisions.append(getattr(cls, 'bl_idname', '') or cls.__name__)
        for owner, name, module_name, _pointer_type in _property_specs(module):
            if hasattr(owner, name) and not _property_owned(owner, name, module_name):
                collisions.append(f'{owner.__name__}.{name}')
    if collisions:
        raise RuntimeError('GEM2 registration conflicts with another add-on or '
                           'an unmarked older registration: ' + ', '.join(collisions) +
                           '. Disable the conflicting add-on, or restart Blender '
                           'after updating GEM2.')


def _unregister_module(module):
    """Clean actual owned RNA, including stale classes after a module reload."""
    errors = []
    # The ordinary animation hook also aborts outstanding modal/timer work.
    # Do that before removing its PropertyGroups, even in a partial registration.
    records = getattr(bpy.types.Scene, _OWNERSHIP_ATTR, {})
    current = getattr(module, '_ACTIVE_BATCHES', {})
    previous = records.get(('runtime', module.__name__), current)
    batch_maps = (current,) if previous is current else (current, previous)
    batches = {id(batch): batch for batch_map in batch_maps
               for batch in batch_map.values()}
    for batch in batches.values():
        aborted = False
        try:
            batch.abort()
            aborted = True
        except Exception as error:
            errors.append(error)
        # Timer/progress cleanup must still run when snapshot recovery fails.
        operator = getattr(batch, 'operator', None)
        if operator is not None:
            try:
                operator._cleanup(bpy.context)
            except Exception as error:
                errors.append(error)
        if aborted or getattr(batch, 'done', False):
            for batch_map in batch_maps:
                for key, value in tuple(batch_map.items()):
                    if value is batch:
                        batch_map.pop(key, None)
    if not any(batch_maps):
        records.pop(('runtime', module.__name__), None)
    for surface, callback, is_menu in _callback_specs(module, allow_stale=True):
        try:
            _remove_callback_duplicates(surface, callback, is_menu)
        except Exception as error:
            errors.append(error)
    for owner, name, module_name, _pointer_type in _property_specs(
            module, include_disabled=True):
        try:
            _remove_owned_property(owner, name, module_name)
        except Exception as error:
            errors.append(error)
    classes = list(_module_classes(module))
    # Include obsolete classes removed from the current Python class list.
    for base_name in _RNA_BASE_NAMES:
        for cls in getattr(bpy.types, base_name).__subclasses__():
            if cls.__module__ == module.__name__ and cls not in classes:
                classes.append(cls)
    seen = set()
    for cls in reversed(classes):
        try:
            actual = _registered_class(cls)
            if actual is not None and _owned_by_this_addon(actual) and actual not in seen:
                seen.add(actual)
                bpy.utils.unregister_class(actual)
        except Exception as error:
            errors.append(error)
    cleanup = getattr(module, 'unregister_runtime', None)
    if cleanup is not None:
        try:
            cleanup()
        except Exception as error:
            errors.append(error)
    if errors:
        raise ExceptionGroup(f'{module.__name__} cleanup was incomplete', errors)


def _suppress_enabled_legacy_menus():
    try:
        if "gem2_mdl_tools" not in bpy.context.preferences.addons:
            return
        import gem2_mdl_tools
        if getattr(gem2_mdl_tools, "DEPRECATED_WORKSPACE_ANCHOR", False):
            return
        from gem2_mdl_tools import operators as legacy_operators
        for menu, callback in (
                (bpy.types.TOPBAR_MT_file_export, legacy_operators._menu_export),
                (bpy.types.TOPBAR_MT_file_import, legacy_operators._menu_import)):
            try:
                menu.remove(callback)
            except (RuntimeError, ValueError):
                pass
    except (AttributeError, ImportError):
        pass


def _restore_enabled_legacy_variant():
    try:
        enabled = "gem2_mdl_tools" in bpy.context.preferences.addons
    except AttributeError:
        enabled = False
    if not enabled:
        return False
    import gem2_mdl_tools
    if getattr(gem2_mdl_tools, "DEPRECATED_WORKSPACE_ANCHOR", False):
        return False
    gem2_mdl_tools.restore_full_registration()
    return True


def _prepare_registration_runtime():
    """Refresh an installed release before importing its RNA declarations."""
    global _RUNTIME_REFRESH_PENDING
    from . import i18n
    if _RUNTIME_REFRESH_PENDING:
        importlib.reload(i18n)
        # 1.3.59's pure icon helper lacks functions needed to import the panel.
        # Update it before discovering/cleaning any remaining registered RNA.
        icon_module = sys.modules.get(__name__ + '.item_icon')
        if icon_module is not None and not hasattr(icon_module, 'copy_export_options'):
            importlib.reload(icon_module)
        if _registration_present():
            unregister()
        # All owned RNA has been removed using the original class objects.
        # Discard children together so dependent modules cannot retain old code.
        children = sorted((name for name in sys.modules
                           if name.startswith(__name__ + '.')),
                          key=lambda name: name.count('.'), reverse=True)
        for name in children:
            module = sys.modules.pop(name)
            parent_name, _, child_name = name.rpartition('.')
            parent = sys.modules.get(parent_name)
            if parent is not None and getattr(parent, child_name, None) is module:
                delattr(parent, child_name)
        importlib.invalidate_caches()
        _RUNTIME_REFRESH_PENDING = False
        from . import i18n
    i18n._CACHE.clear()


def register():
    global _REGISTERED
    _prepare_registration_runtime()
    if _registration_complete():
        _suppress_enabled_legacy_menus()
        _REGISTERED = True
        return
    _registration_preflight()
    if _REGISTERED or _registration_present():
        unregister()
        _registration_preflight()
    modules = _registration_modules()
    attempted = []
    try:
        for module in modules:
            # A failing module may already have classes/properties/callbacks.
            # Include it in rollback before executing any of its registration.
            attempted.append(module)
            module.register()
            for owner, name, module_name, _pointer_type in _property_specs(module):
                _remember_property(owner, name, module_name)
            _remember_runtime(module)
        if not _registration_complete():
            raise RuntimeError("gem2_goh_tools registration completed with missing RNA surfaces")
        _suppress_enabled_legacy_menus()
        _REGISTERED = True
    except Exception as registration_error:
        _REGISTERED = False
        recovery_errors = []
        for module in reversed(attempted):
            try:
                _unregister_module(module)
            except Exception as rollback_error:
                recovery_errors.append(rollback_error)
        try:
            _restore_enabled_legacy_variant()
        except Exception as legacy_error:
            recovery_errors.append(legacy_error)
        if recovery_errors:
            raise ExceptionGroup(
                "GOH GEM2 registration failed and recovery was incomplete",
                [registration_error, *recovery_errors])
        raise


def unregister():
    global _REGISTERED
    from . import pak_io
    errors = []
    for module in reversed(_registration_modules(include_disabled=True)):
        try:
            _unregister_module(module)
        except Exception as error:
            errors.append(error)
    try:
        pak_io.clear_pak_caches()
    except Exception as error:
        errors.append(error)
    _REGISTERED = False
    if errors:
        raise ExceptionGroup('GOH GEM2 unregister cleanup was incomplete', errors)
    try:
        _restore_enabled_legacy_variant()
    except Exception as legacy_error:
        try:
            register()
        except Exception as goh_recovery_error:
            raise ExceptionGroup(
                "Neither GEM2 add-on could recover shared RNA registration",
                [legacy_error, goh_recovery_error])
        raise RuntimeError(
            "GOH GEM2 disable was aborted because the enabled legacy "
            "variant could not be restored; GOH registration was restored"
        ) from legacy_error
