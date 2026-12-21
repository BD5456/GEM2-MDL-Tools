"""
Blender operators: Import GEM2 PLY, Export GEM2, and File Handler.
"""
import traceback
import os
import sys
import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty,
                       IntProperty, StringProperty)
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .i18n import _


def _get_paths():
    try:
        from .core import get_paths
        return get_paths()
    except Exception:
        return {'import': '', 'export': ''}

def _set_import_dir(d):
    try:
        from .core import set_import_dir as f
        f(d)
    except Exception:
        pass


_GEM2_RESOURCE_EXTENSIONS = frozenset({'.ply', '.mdl', '.def', '.vol'})


def _normal_path(value):
    """Return an absolute native path without accepting empty drop entries."""
    if value is None:
        return ''
    try:
        value = os.fsdecode(value)
    except (TypeError, ValueError):
        value = str(value)
    value = value.strip().strip('"')
    if not value:
        return ''
    try:
        value = bpy.path.abspath(value)
    except (AttributeError, TypeError):
        pass
    return os.path.abspath(value)


def _drop_input_path(value, directory):
    if value is None:
        return ''
    try:
        raw = os.fsdecode(value)
    except (TypeError, ValueError):
        raw = str(value)
    raw = raw.strip().strip('"')
    if directory and raw and not os.path.isabs(raw) and not raw.startswith('//'):
        raw = os.path.join(directory, raw)
    return _normal_path(raw)


def _drop_paths(operator):
    """Collect Blender File Handler paths, including directory-only drops.

    Blender supplies ``files`` as names relative to ``directory`` for some
    file handlers and as absolute paths for others.  Accept both forms and
    keep this normalization local to GEM2 so another add-on's operator state
    cannot leak into the import path.
    """
    directory = _normal_path(getattr(operator, 'directory', ''))
    paths = []
    for entry in tuple(getattr(operator, 'files', ()) or ()):
        raw = getattr(entry, 'path', None) or getattr(entry, 'name', None)
        # File-list names are relative to Blender's ``directory`` even when
        # a namesake happens to exist in the current working directory.
        path = _drop_input_path(raw, directory)
        if path:
            paths.append(path)
    filepath = _drop_input_path(getattr(operator, 'filepath', ''), directory)
    # Blender's multi-file File Handler payload can set ``filepath`` to the
    # containing directory while ``files`` carries the selected names.  Do
    # not turn that directory into an unrestricted recursive-looking scan;
    # only add the active filepath when it is a file, or when no file list was
    # supplied (the latter is how the folder/resource operator is invoked).
    if filepath and (not paths or os.path.isfile(filepath)):
        paths.append(filepath)
    result = []
    seen = set()
    for path in paths:
        key = os.path.normcase(os.path.realpath(path))
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def _inside_path(path, directory):
    try:
        return os.path.commonpath((os.path.realpath(path),
                                   os.path.realpath(directory))) == os.path.realpath(directory)
    except ValueError:
        return False


def _resource_key(path, auto_multipart=True):
    """Return a stable import identity for one dropped file.

    Multiple split PLYs on one attachment must dispatch once.  Two separately
    skinned MDL attachments stay independently addressable.  With auto
    multipart disabled every PLY remains independent as in the menu operator.
    """
    extension = os.path.splitext(path)[1].casefold()
    normalized = os.path.normcase(os.path.realpath(path))
    if extension == '.vol' or extension == '.mdl' or not auto_multipart:
        return extension, normalized
    if extension == '.ply':
        try:
            from .multipart_import import discover_ply_model
            plan = discover_ply_model(path)
        except Exception:
            plan = None
        if plan and plan.get('mdl_path'):
            mdl_key = ('.mdl', os.path.normcase(
                os.path.realpath(plan['mdl_path'])))
            if plan.get('mode') not in {'vehicle', 'assembly'} and plan.get(
                    'attachment_bone'):
                return (*mdl_key, str(plan['attachment_bone']).casefold())
            return mdl_key
        stem = os.path.splitext(os.path.basename(path))[0]
        match = multipart_import_split_identity(stem)
        return '.ply', os.path.normcase(os.path.join(
            os.path.dirname(normalized), match[0].casefold()))
    return extension, normalized


def multipart_import_split_identity(stem):
    """Small filename-only counterpart to multipart_import's private parser."""
    import re
    match = re.fullmatch(r'(?P<base>.+?)_split(?P<index>\d+)', stem,
                         re.IGNORECASE)
    return (match.group('base') if match else stem,
            int(match.group('index')) if match else -1)


def _folder_resource_files(directory):
    try:
        return [entry.path for entry in os.scandir(directory)
                if entry.is_file() and not entry.is_symlink()
                and os.path.splitext(entry.name)[1].casefold()
                in _GEM2_RESOURCE_EXTENSIONS]
    except OSError:
        return []


def _folder_child_model_dirs(directory):
    result = []
    try:
        entries = tuple(os.scandir(directory))
    except OSError:
        return result
    for entry in entries:
        if not entry.is_dir() or entry.is_symlink():
            continue
        files = _folder_resource_files(entry.path)
        if any(os.path.splitext(path)[1].casefold() in {'.ply', '.mdl'}
               for path in files):
            result.append(entry.path)
    return result


def _folder_child_volume_dirs(directory):
    """Find immediate child folders containing standalone VOL resources.

    A child with a PLY or MDL is a model folder and its sidecar VOL files are
    owned by that model import.  Only folders without model resources are
    recursed into here, so a vehicle's collision sidecars cannot be imported
    a second time.
    """
    result = []
    try:
        entries = tuple(os.scandir(directory))
    except OSError:
        return result
    for entry in entries:
        if not entry.is_dir() or entry.is_symlink():
            continue
        files = _folder_resource_files(entry.path)
        extensions = {os.path.splitext(path)[1].casefold()
                      for path in files}
        if '.vol' in extensions and not extensions.intersection({'.ply', '.mdl'}):
            result.append(entry.path)
    return result


def _assembly_volume_files(directory):
    """Find VOLs in an assembly's model and collision-only descendants.

    Stay within recognized resource subfolders rather than walking arbitrary
    directory trees or following symlinks on a folder drop.
    """
    pending = [directory]
    visited = set()
    volumes = []
    while pending:
        current = pending.pop()
        key = os.path.normcase(os.path.realpath(current))
        if key in visited or not _inside_path(current, directory):
            continue
        visited.add(key)
        volumes.extend(
            path for path in _folder_resource_files(current)
            if os.path.splitext(path)[1].casefold() == '.vol')
        for child in _folder_child_model_dirs(current):
            extensions = {os.path.splitext(path)[1].casefold()
                          for path in _folder_resource_files(child)}
            if {'.mdl', '.ply'}.issubset(extensions):
                pending.append(child)
        pending.extend(_folder_child_volume_dirs(current))
    return sorted(volumes, key=os.path.normcase)


def _import_drop_folder(directory, auto_multipart=True, merge_parts=False,
                        _visited=None):
    """Import a dropped model/resource folder and standalone VOL children."""
    from .multipart_import import import_model_folder, merge_imported_model
    from .ply_io import import_vol

    directory = os.path.abspath(directory)
    visited = set() if _visited is None else _visited
    real_directory = os.path.normcase(os.path.realpath(directory))
    if real_directory in visited:
        return []
    visited.add(real_directory)
    model_files = [path for path in _folder_resource_files(directory)
                   if os.path.splitext(path)[1].casefold() in {'.ply', '.mdl'}]
    child_dirs = _folder_child_model_dirs(directory)
    child_volume_dirs = _folder_child_volume_dirs(directory)
    volume_files = [path for path in _folder_resource_files(directory)
                    if os.path.splitext(path)[1].casefold() == '.vol']
    definition_files = [path for path in _folder_resource_files(directory)
                        if os.path.splitext(path)[1].casefold() == '.def']
    summaries = []
    assembly_children = [child for child in child_dirs
                         if any(os.path.splitext(path)[1].casefold() == '.mdl'
                                for path in _folder_resource_files(child))
                         and any(os.path.splitext(path)[1].casefold() == '.ply'
                                 for path in _folder_resource_files(child))]
    if model_files or assembly_children:
        summary = import_model_folder(directory)
        if (merge_parts and summary.get('mode') == 'multipart'
                and summary.get('mergeable', True) is not False):
            summary = merge_imported_model(summary)
            summary['merge_requested'] = True
        summaries.append(summary)
        # Vehicle import owns every local VOL (including unreferenced
        # sidecars).  An assembly only owns VOLs imported by its vehicle
        # components; other collision resources must remain discoverable.
        if summary.get('mode') == 'vehicle':
            volume_files = []
        elif summary.get('mode') == 'assembly':
            owned = {os.path.normcase(os.path.realpath(path))
                     for path in summary.get('owned_volume_paths') or ()}
            volume_files = [path for path in _assembly_volume_files(directory)
                            if os.path.normcase(os.path.realpath(path))
                            not in owned]
            child_volume_dirs = []
    elif definition_files:
        # A wrapper directory can contain only DEF entries whose model is in
        # a sibling/shared resource folder. Explicit reads need no local PLY.
        summaries.extend(_import_drop_paths(definition_files,
            auto_multipart=auto_multipart, merge_parts=merge_parts))
    elif child_dirs:
        # A dropped parent may simply contain several independent model
        # folders.  Import each recognized child instead of guessing that the
        # parent itself owns a model.
        for child in child_dirs:
            summaries.extend(_import_drop_folder(
                child, auto_multipart=auto_multipart,
                merge_parts=merge_parts, _visited=visited))
    for path in volume_files:
        obj = import_vol(path)
        summaries.append({
            'mode': 'volume', 'source': 'vol', 'directory': directory,
            'objects': [obj], 'part_count': 1, 'volume_path': path,
        })
    # A resource collection may contain collision-only subfolders.  Recurse
    # after model import so model-owned sidecars remain suppressed while
    # standalone volumes are still discoverable.
    for child in child_volume_dirs:
        summaries.extend(_import_drop_folder(
            child, auto_multipart=auto_multipart,
            merge_parts=merge_parts, _visited=visited))
    if not summaries:
        raise FileNotFoundError(
            'Folder contains no GEM2 .ply, .mdl, .def, or .vol resources: '
            + directory)
    return summaries


def _import_drop_paths(paths, auto_multipart=True, merge_parts=False):
    """Dispatch a normalized drop list and de-duplicate split siblings."""
    from .multipart_import import import_model_resource, merge_imported_model

    folders = [path for path in paths if os.path.isdir(path)]
    selected_folders = []
    for path in sorted(folders, key=lambda item: len(os.path.realpath(item))):
        if any(_inside_path(path, parent) for parent in selected_folders):
            continue
        selected_folders.append(path)

    files = [path for path in paths if os.path.isfile(path)
             and not any(_inside_path(path, folder) for folder in selected_folders)]
    summaries = []
    for directory in selected_folders:
        summaries.extend(_import_drop_folder(
            directory, auto_multipart=auto_multipart,
            merge_parts=merge_parts))

    seen = set()
    imported_ply_paths = set()
    owned_volume_paths = set()
    # A selected DEF supplies an explicit gameplay identity. Import it before
    # its MDL/PLY, so selecting the three output files does not create three
    # models or throw away the selected variant. Different selected DEFs keep
    # their independent identities even when they share a model.
    files = sorted(
        files,
        key=lambda path: ({'.def': 0, '.mdl': 1, '.ply': 2, '.vol': 3}.get(
            os.path.splitext(path)[1].casefold(), 4),
            os.path.normcase(path)))
    for path in files:
        extension = os.path.splitext(path)[1].casefold()
        if extension not in _GEM2_RESOURCE_EXTENSIONS:
            continue
        if (extension == '.ply'
                and os.path.normcase(os.path.realpath(path))
                in imported_ply_paths):
            continue
        if (extension == '.vol'
                and os.path.normcase(os.path.realpath(path))
                in owned_volume_paths):
            continue
        key = _resource_key(path, auto_multipart=auto_multipart)
        if key in seen:
            continue
        seen.add(key)
        summary = import_model_resource(
            path, auto_multipart=auto_multipart)
        if (merge_parts and summary.get('mode') == 'multipart'
                and summary.get('mergeable', True) is not False):
            summary = merge_imported_model(summary)
            summary['merge_requested'] = True
        summaries.append(summary)
        if extension == '.def' and summary.get('mdl_path'):
            seen.add(('.mdl', os.path.normcase(os.path.realpath(summary['mdl_path']))))
        # Explicit MDLs/folders own their imported PLYs even when automatic
        # sibling discovery is off. A single-PLY import reports only itself,
        # so independent PLYs still remain independent in that mode.
        imported_ply_paths.update(
            os.path.normcase(os.path.realpath(item))
            for item in summary.get('ply_paths') or ())
        if summary.get('mode') in {'vehicle', 'assembly'}:
            owned_volume_paths.update(
                os.path.normcase(os.path.realpath(item))
                for item in summary.get('owned_volume_paths') or ())
    if not summaries:
        raise FileNotFoundError(
            'Drop contains no supported GEM2 .ply, .mdl, .def, or .vol resource')
    return summaries

def _report_resource_import_warnings(operator, summaries):
    """One actionable texture warning per import, not per mesh/material role."""
    import json
    from .import_recovery import report
    report(operator, summaries)
    paths = set()
    for summary in summaries:
        for owner in summary.get('objects') or ():
            for obj in (owner, *owner.children_recursive):
                if obj.type != 'MESH':
                    continue
                for material in obj.data.materials:
                    if material is None:
                        continue
                    try:
                        rows = json.loads(material.get('gem2_mtl_import_warnings', '[]'))
                    except (TypeError, ValueError):
                        continue
                    for row in rows:
                        if isinstance(row, dict) and row.get('path'):
                            paths.add(row['path'])
    if paths:
        names = ', '.join(os.path.basename(path) for path in sorted(paths)[:3])
        operator.report({'WARNING'}, _('operator.import_resource.texture_warnings',
                                       count=len(paths), names=names))


def _set_export_dir(d):
    try:
        from .core import set_export_dir as f
        f(d)
    except Exception:
        pass


def _expanded_fbx_selection(context):
    """Include rig dependencies without pulling unrelated scene objects."""
    selected = {
        obj for obj in context.selected_objects
        if obj.type in {'ARMATURE', 'MESH', 'EMPTY'}
    }
    explicit_armatures = {
        obj for obj in selected if obj.type == 'ARMATURE'
    }
    for obj in tuple(selected):
        if obj.type != 'MESH':
            continue
        for modifier in obj.modifiers:
            if modifier.type == 'ARMATURE' and modifier.object:
                selected.add(modifier.object)
    if explicit_armatures:
        for obj in context.scene.objects:
            if obj.type != 'MESH':
                continue
            if any(modifier.type == 'ARMATURE' and
                   modifier.object in explicit_armatures
                   for modifier in obj.modifiers):
                selected.add(obj)
    for obj in tuple(selected):
        parent = obj.parent
        while parent and parent.type in {'ARMATURE', 'EMPTY'}:
            selected.add(parent)
            parent = parent.parent
    return selected


class ImportGEM2PLY(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.gem2ply"
    bl_label = _("operator.import_ply.label")
    bl_description = _("operator.import_ply.desc")
    bl_options = {'UNDO'}
    filter_glob: StringProperty(default="*.ply", options={'HIDDEN'})
    auto_multipart: BoolProperty(
        name=_("operator.import_ply.auto_multipart"),
        description=_("operator.import_ply.auto_multipart.desc"),
        default=True)
    merge_parts: BoolProperty(
        name=_("operator.import_ply.merge_parts"),
        description=_("operator.import_ply.merge_parts.desc"),
        default=False)

    def invoke(self, context, event):
        paths = _get_paths()
        if paths.get('import') and os.path.isdir(paths['import']):
            self.filepath = os.path.join(paths['import'], "")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.prop(self, "auto_multipart")
        row = self.layout.row()
        row.enabled = self.auto_multipart
        row.prop(self, "merge_parts")

    def execute(self, context):
        from .multipart_import import (_remove_new_datablocks,
                                       _restore_selection,
                                       _snapshot_datablocks)
        before = _snapshot_datablocks()
        selected = list(bpy.context.selected_objects)
        active = bpy.context.view_layer.objects.active
        original_mode = active.mode if active else 'OBJECT'
        try:
            _set_import_dir(os.path.dirname(self.filepath))
            from .multipart_import import import_model_from_ply
            summary = import_model_from_ply(
                self.filepath, auto_multipart=self.auto_multipart)
            if (self.merge_parts and summary.get('mode') == 'multipart'
                    and summary.get('mergeable', True) is not False):
                from .multipart_import import merge_imported_model
                summary = merge_imported_model(summary)
            if summary['part_count'] > 1:
                self.report({'INFO'}, _(
                    "operator.import_ply.imported_multi",
                    parts=summary['part_count'],
                    path=summary['directory']))
            else:
                self.report({'INFO'}, _(
                    "operator.import_ply.imported", path=self.filepath))
            _report_resource_import_warnings(self, [summary])
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            _remove_new_datablocks(before)
            _restore_selection(selected, active, original_mode)
            self.report({'ERROR'}, _("operator.import_ply.failed", error=e))
            return {'CANCELLED'}


class ImportGEM2PLYFolder(bpy.types.Operator):
    bl_idname = "import_scene.gem2ply_folder"
    bl_label = _("operator.import_ply_folder.label")
    bl_description = _("operator.import_ply_folder.desc")
    bl_options = {'UNDO'}

    directory: StringProperty(
        name=_("operator.import_ply_folder.directory"), subtype='DIR_PATH')
    filter_glob: StringProperty(
        default="*.mdl;*.ply;*.vol", options={'HIDDEN'})
    merge_parts: BoolProperty(
        name=_("operator.import_ply_folder.merge_parts"),
        description=_("operator.import_ply_folder.merge_parts.desc"),
        default=False)

    def invoke(self, context, event):
        paths = _get_paths()
        if paths.get('import') and os.path.isdir(paths['import']):
            self.directory = paths['import']
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.prop(self, "merge_parts")

    def execute(self, context):
        from .multipart_import import (_remove_new_datablocks,
                                       _restore_selection,
                                       _snapshot_datablocks)
        before = _snapshot_datablocks()
        selected = list(bpy.context.selected_objects)
        active = bpy.context.view_layer.objects.active
        original_mode = active.mode if active else 'OBJECT'
        try:
            directory = os.path.abspath(bpy.path.abspath(self.directory))
            _set_import_dir(directory)
            summaries = _import_drop_folder(
                directory, merge_parts=self.merge_parts)
            _report_resource_import_warnings(self, summaries)
            merged = sum(1 for summary in summaries
                         if summary.get('merge_requested'))
            volumes = sum(1 for summary in summaries
                          if summary.get('mode') == 'volume')
            parts = sum(int(summary.get('part_count') or 0)
                        for summary in summaries
                        if summary.get('mode') != 'volume')
            self.report({'INFO'}, _(
                "operator.import_resource.imported",
                resources=len(summaries), parts=parts,
                merged=merged, volumes=volumes))
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            _remove_new_datablocks(before)
            _restore_selection(selected, active, original_mode)
            self.report({'ERROR'}, _("operator.import_ply.failed", error=e))
            return {'CANCELLED'}


class ImportGEM2Resource(bpy.types.Operator, ImportHelper):
    """Unified File Handler target for GEM2 PLY, MDL, DEF, VOL and folders."""

    bl_idname = "import_scene.gem2_resource"
    bl_label = _("operator.import_resource.label")
    bl_description = _("operator.import_resource.desc")
    bl_options = {'UNDO'}
    filter_glob: StringProperty(
        default="*.ply;*.mdl;*.def;*.vol", options={'HIDDEN'})
    directory: StringProperty(
        subtype='DIR_PATH', options={'SKIP_SAVE', 'HIDDEN'})
    files: CollectionProperty(
        type=bpy.types.OperatorFileListElement,
        options={'SKIP_SAVE', 'HIDDEN'})
    auto_multipart: BoolProperty(
        name=_("operator.import_resource.auto_multipart"),
        description=_("operator.import_resource.auto_multipart.desc"),
        default=True)
    merge_parts: BoolProperty(
        name=_("operator.import_resource.merge_parts"),
        description=_("operator.import_resource.merge_parts.desc"),
        default=False)

    def invoke(self, context, event):
        # File Handler drops arrive with filepath/files already populated.  A
        # menu invocation starts empty and should still open the normal picker.
        if _drop_paths(self):
            return self.execute(context)
        paths = _get_paths()
        if paths.get('import') and os.path.isdir(paths['import']):
            self.filepath = os.path.join(paths['import'], "")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.prop(self, "auto_multipart")
        row = self.layout.row()
        row.enabled = self.auto_multipart
        row.prop(self, "merge_parts")

    def execute(self, context):
        from .multipart_import import (_remove_new_datablocks,
                                       _restore_selection,
                                       _snapshot_datablocks)
        paths = _drop_paths(self)
        if not paths:
            self.report({'ERROR'}, _("operator.import_resource.no_file"))
            return {'CANCELLED'}
        before = _snapshot_datablocks()
        selected = list(bpy.context.selected_objects)
        active = bpy.context.view_layer.objects.active
        original_mode = active.mode if active else 'OBJECT'
        try:
            summaries = _import_drop_paths(
                paths, auto_multipart=self.auto_multipart,
                merge_parts=self.merge_parts)
            _report_resource_import_warnings(self, summaries)
            first = paths[0]
            _set_import_dir(first if os.path.isdir(first)
                            else os.path.dirname(first))
            merged = sum(1 for summary in summaries
                         if summary.get('merge_requested'))
            volume_count = sum(1 for summary in summaries
                               if summary.get('mode') == 'volume')
            part_count = sum(
                int(summary.get('part_count') or 0)
                for summary in summaries
                if summary.get('mode') != 'volume')
            self.report({'INFO'}, _(
                "operator.import_resource.imported",
                resources=len(summaries), parts=part_count,
                merged=merged, volumes=volume_count))
            return {'FINISHED'}
        except Exception as error:
            traceback.print_exc()
            _remove_new_datablocks(before)
            _restore_selection(selected, active, original_mode)
            self.report({'ERROR'}, _(
                "operator.import_resource.failed", error=error))
            return {'CANCELLED'}


class ImportGEM2VOL(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.gem2vol"
    bl_label = _("operator.import_vol.label")
    bl_options = {'UNDO'}
    filter_glob: StringProperty(default="*.vol", options={'HIDDEN'})

    def invoke(self, context, event):
        paths = _get_paths()
        if paths.get('import') and os.path.isdir(paths['import']):
            self.filepath = os.path.join(paths['import'], "")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            _set_import_dir(os.path.dirname(self.filepath))
            from .ply_io import import_vol
            import_vol(self.filepath)
            self.report({'INFO'}, _("operator.import_vol.imported", path=self.filepath))
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            self.report({'ERROR'}, _("operator.import_vol.failed", error=e))
            return {'CANCELLED'}


class ExportGEM2FBX(bpy.types.Operator, ExportHelper):
    """Export the current Blender scene or selection as FBX."""
    bl_idname = "export_scene.gem2_goh_fbx"
    bl_label = _("operator.export_fbx.label")
    bl_description = _("operator.export_fbx.desc")
    bl_options = {'REGISTER'}

    filename_ext = ".fbx"
    filter_glob: StringProperty(default="*.fbx", options={'HIDDEN'})
    use_selection: bpy.props.BoolProperty(
        name=_("operator.export_fbx.selection"), default=True)
    bake_animation: bpy.props.BoolProperty(
        name=_("operator.export_fbx.animation"), default=True)
    apply_modifiers: bpy.props.BoolProperty(
        name=_("operator.export_fbx.modifiers"), default=True)
    global_scale: bpy.props.FloatProperty(
        name=_("operator.export_fbx.scale"), default=1.0,
        min=0.0001, soft_max=100.0)

    def invoke(self, context, event):
        paths = _get_paths()
        directory = paths.get('export') or ''
        if not os.path.isdir(directory):
            directory = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else ''
        basename = (os.path.splitext(os.path.basename(bpy.data.filepath))[0]
                    if bpy.data.filepath else "untitled")
        self.filepath = os.path.join(directory, basename + self.filename_ext)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "use_selection")
        layout.prop(self, "bake_animation")
        layout.prop(self, "apply_modifiers")
        layout.prop(self, "global_scale")

    def execute(self, context):
        try:
            filepath = self.filepath
            if not filepath:
                self.report({'ERROR'}, _("operator.export_fbx.select_file"))
                return {'CANCELLED'}
            if not filepath.lower().endswith(self.filename_ext):
                filepath += self.filename_ext
            original_selected = set(context.selected_objects)
            original_active = context.view_layer.objects.active
            if self.use_selection:
                export_selection = _expanded_fbx_selection(context)
                if not export_selection:
                    self.report(
                        {'ERROR'}, _("operator.export_fbx.no_selection"))
                    return {'CANCELLED'}
                for obj in context.view_layer.objects:
                    obj.select_set(obj in export_selection)
                if original_active not in export_selection:
                    context.view_layer.objects.active = next(
                        (obj for obj in export_selection
                         if obj.type == 'ARMATURE'),
                        next(iter(export_selection)))
            os.makedirs(os.path.dirname(os.path.abspath(filepath)),
                        exist_ok=True)
            _set_export_dir(os.path.dirname(os.path.abspath(filepath)))
            try:
                result = bpy.ops.export_scene.fbx(
                    filepath=filepath,
                    use_selection=self.use_selection,
                    object_types={'ARMATURE', 'MESH', 'EMPTY'},
                    global_scale=self.global_scale,
                    apply_unit_scale=True,
                    apply_scale_options='FBX_SCALE_NONE',
                    use_space_transform=True,
                    bake_space_transform=False,
                    use_mesh_modifiers=self.apply_modifiers,
                    use_mesh_modifiers_render=self.apply_modifiers,
                    use_triangles=False,
                    use_custom_props=True,
                    add_leaf_bones=False,
                    primary_bone_axis='Y',
                    secondary_bone_axis='X',
                    bake_anim=self.bake_animation,
                    bake_anim_use_all_bones=True,
                    bake_anim_use_nla_strips=False,
                    bake_anim_use_all_actions=False,
                    bake_anim_simplify_factor=0.0,
                    path_mode='AUTO',
                    embed_textures=False,
                    axis_forward='-Z',
                    axis_up='Y',
                )
            finally:
                if self.use_selection:
                    for obj in context.view_layer.objects:
                        obj.select_set(obj in original_selected)
                    if (original_active and
                            original_active.name in context.view_layer.objects):
                        context.view_layer.objects.active = original_active
            if 'FINISHED' in result:
                self.report({'INFO'}, _(
                    "operator.export_fbx.done", file=filepath))
            return result
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, _("operator.export.failed", error=exc))
            return {'CANCELLED'}


class GEM2_OT_MultipartPreflight(bpy.types.Operator):
    bl_idname = "gem2.multipart_preflight"
    bl_label = _("operator.export_multipart.preflight")
    bl_description = _("operator.export_multipart.preflight.desc")
    bl_options = {'REGISTER'}

    use_selection: bpy.props.BoolProperty(default=True, options={'HIDDEN'})
    record_limit: bpy.props.IntProperty(default=65535, min=3, max=65535)

    def draw(self, context):
        self.layout.prop(self, 'record_limit')
        self.layout.prop(self, 'export_object_type', text=_('export_type.name'))
        self.layout.label(text=_('export_type.scope'), icon='INFO')

    def execute(self, context):
        try:
            from .multipart_export import analyze_selected_model
            from .export_options import inherit_scene_options, report_asset_summary
            inherit_scene_options(self, context)
            summary = analyze_selected_model(
                context,
                use_selection=self.use_selection,
                record_limit=self.record_limit,
                export_object_type=self.export_object_type,
            )
            message = _(
                "operator.export_multipart.preflight.done",
                meshes=summary['source_meshes'],
                triangles=summary['triangles'],
                records=summary['total_records'],
                parts=summary['required_parts'],
                limit=summary['record_limit'])
            truncated = summary['truncated_influence_vertices']
            if truncated:
                message += " | " + _(
                    "operator.export_multipart.top2_warning",
                    count=truncated)
            props = getattr(context.scene, 'mowas2_props', None)
            from .export_orientation import messages
            orientation = list(messages(summary.get('export_recovery', ())))
            if props is not None:
                props.report = '\n'.join([message, *orientation])
            print('[multipart-preflight]', summary)
            self.report({'WARNING'} if truncated else {'INFO'}, message)
            report_asset_summary(self, summary)
            return {'FINISHED'}
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, _("operator.export.failed", error=exc))
            return {'CANCELLED'}


class GEM2_OT_BindSourcePMX(bpy.types.Operator, ImportHelper):
    """Record a chosen PMX only for uniquely matching original MMD materials."""
    bl_idname = "gem2.bind_source_pmx"
    bl_label = "关联原 PMX / Bind source PMX"
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ".pmx"
    filter_glob: StringProperty(default="*.pmx", options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return any(obj.type == 'MESH' for obj in context.selected_objects)

    def execute(self, context):
        try:
            from .source_materials import bind_legacy_source
            meshes = [obj for obj in context.selected_objects if obj.type == 'MESH']
            report = bind_legacy_source(meshes, self.filepath)
            print('[source-binding]', report)
            self.report({'INFO'}, "Source bound: %d; skipped: %d (details in console)" %
                        (report['bound'], len(report['skipped'])))
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class ExportGEM2Multipart(bpy.types.Operator, ExportHelper):
    """Export selected imported meshes as one lossless multipart GEM2 model."""

    bl_idname = "export_scene.gem2_multipart"
    bl_label = _("operator.export_multipart.label")
    bl_description = _("operator.export_multipart.desc")
    bl_options = {'REGISTER'}

    filename_ext = ".mdl"
    orientation_notice: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    orientation_selection: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    filter_glob: StringProperty(default="*.mdl", options={'HIDDEN'})
    use_selection: bpy.props.BoolProperty(
        name=_("operator.export_multipart.selection"), default=True)
    record_limit: bpy.props.IntProperty(
        name=_("operator.export_multipart.limit"),
        description=_("operator.export_multipart.limit.desc"),
        default=65535, min=3, max=65535)
    material_mode: bpy.props.EnumProperty(
        name=_("operator.export.material_format"),
        items=(
            ('AUTO', _("operator.export.auto"), ''),
            ('SIMPLE', _("operator.export.simple"), ''),
            ('BUMP', _("operator.export.bump"), ''),
        ),
        default='AUTO')
    copy_textures: bpy.props.BoolProperty(
        name=_("operator.export_multipart.textures"), default=True)

    def invoke(self, context, event):
        paths = _get_paths()
        directory = paths.get('export') or ''
        if not os.path.isdir(directory):
            directory = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else ''
        active = context.active_object
        basename = (active.name if active and active.type == 'MESH'
                    else os.path.splitext(os.path.basename(bpy.data.filepath))[0]
                    if bpy.data.filepath else 'model')
        if directory:
            self.filepath = os.path.join(directory, basename + self.filename_ext)
        from .item_icon import inherit_scene_options
        inherit_scene_options(self, context)
        from .export_options import inherit_scene_options as inherit_assets
        inherit_assets(self, context)
        from .export_orientation import selection_notice
        self.orientation_notice = selection_notice(context, self.use_selection)
        self.orientation_selection = self.use_selection
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def check(self, context):
        changed = ExportHelper.check(self, context)
        if self.use_selection != self.orientation_selection:
            from .export_orientation import selection_notice
            self.orientation_notice = selection_notice(context, self.use_selection)
            self.orientation_selection = self.use_selection
            return True
        return changed

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "use_selection")
        if self.orientation_notice:
            box = layout.box()
            box.alert = True
            for line in self.orientation_notice.splitlines():
                box.label(text=line, icon='ERROR')
        layout.prop(self, "record_limit")
        layout.prop(self, "material_mode")
        layout.prop(self, "copy_textures")
        from .item_icon import draw_export_options
        draw_export_options(layout, self)
        from .export_options import draw_export_options as draw_assets
        draw_assets(layout, self, context)
        active = context.active_object
        if active and active.type == 'MESH' and active.active_material:
            _draw_material_export(layout, active.active_material)

    def execute(self, context):
        try:
            if not self.filepath:
                self.report({'ERROR'}, _("operator.export.select_dir"))
                return {'CANCELLED'}
            _set_export_dir(os.path.dirname(self.filepath))
            from .multipart_export import export_selected_model
            from .item_icon import operator_settings
            from .export_options import blender_progress, report_asset_summary
            with blender_progress(context.window_manager) as progress:
                summary = export_selected_model(
                    context, self.filepath, use_selection=self.use_selection,
                    record_limit=self.record_limit, material_mode=self.material_mode,
                    copy_textures=self.copy_textures, item_icon_settings=operator_settings(self),
                    export_highest_lod_only=self.export_highest_lod_only, progress=progress,
                    export_fix_headgear_root=self.export_fix_headgear_root,
                    target_game=self.target_game, export_object_type=self.export_object_type)
            report_asset_summary(self, summary)
            print('[multipart-export]', summary)
            if summary.get('item_icon'):
                self.report({'INFO'}, _(
                    'item_icon.done', profile=summary['item_icon']['profile']))
            if summary['truncated_influence_vertices']:
                self.report({'WARNING'}, _(
                    "operator.export_multipart.top2_warning",
                    count=summary['truncated_influence_vertices']))
            self.report({'INFO'}, _(
                "operator.export_multipart.done",
                parts=len(summary['parts']),
                records=summary['total_records'],
                dir=summary['output_dir']))
            selfcheck = summary.get('selfcheck') or {}
            warnings = selfcheck.get('warnings') or []
            if warnings:
                message = " | ".join(warnings[:3])
                extra = len(warnings) - 3
                if extra > 0:
                    message += " " + _(
                        "operator.export_multipart.selfcheck.more",
                        count=extra)
                print('[multipart-selfcheck]', message)
                self.report({'WARNING'}, message[:1024])
            return {'FINISHED'}
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, _("operator.export.failed", error=exc))
            return {'CANCELLED'}


from .item_icon import export_properties as _item_icon_export_properties
ExportGEM2Multipart.__annotations__.update(_item_icon_export_properties())
from .export_options import export_properties as _asset_export_properties
ExportGEM2Multipart.__annotations__.update(_asset_export_properties())
GEM2_OT_MultipartPreflight.__annotations__['export_object_type'] = (
    _asset_export_properties()['export_object_type'])


def _anm_target_armature(context, anm=None):
    """Use explicit ownership first, then one compatible view-layer rig.

    Do not change the active mesh, selection, rest bones or bindings. A
    filename/skeleton name is never used to guess between compatible rigs.
    """
    available = {obj for obj in context.view_layer.objects if obj.type == 'ARMATURE'}
    active = context.object

    def linked(obj):
        rigs = set()
        if obj is None:
            return rigs
        if obj.type == 'ARMATURE':
            return {obj} & available
        if obj.type == 'MESH':
            rigs.update(mod.object for mod in obj.modifiers
                        if mod.type == 'ARMATURE' and mod.object in available)
        parent = obj
        while parent is not None:
            if parent.type == 'ARMATURE' and parent in available:
                rigs.add(parent)
            owner = bpy.data.objects.get(str(parent.get('gem2_vehicle_armature') or ''))
            if owner in available:
                rigs.add(owner)
            parent = parent.parent
        return rigs

    explicit = linked(active)
    if not explicit:
        explicit = set().union(*(linked(obj) for obj in context.selected_objects))
    candidates = explicit or available
    if anm is not None:
        # Unused BMAP names (often socket/item identities) do not establish
        # compatibility. At least one actually keyed bone must be present.
        keyed = {key.bone.casefold() for frame in anm.frames.values() for key in frame.keys}
        candidates = {arm for arm in candidates
                      if keyed.intersection(bone.name.casefold() for bone in arm.data.bones)}
    if len(candidates) == 1:
        return next(iter(candidates))
    if not candidates:
        if anm is not None:
            raise ValueError(_('anm.err.no_compatible', file=os.path.basename(anm.path)))
        raise ValueError(_('anm.err.select_armature'))
    raise ValueError(_('anm.err.target_ambiguous', names=', '.join(sorted(arm.name for arm in candidates))))


class ImportGEM2ANM(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.gem2anm"
    bl_label = _("anm.import.label")
    bl_description = _("anm.import.desc")
    bl_options = {'UNDO'}
    filter_glob: StringProperty(default="*.anm", options={'HIDDEN'})
    directory: StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE', 'HIDDEN'})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement,
                              options={'SKIP_SAVE', 'HIDDEN'})

    apply_only: bpy.props.BoolProperty(
        name=_("anm.import.apply_only"),
        description=_("anm.import.apply_only.desc"),
        default=False,
        # Preview is a per-import choice; do not reuse it on later file drops.
        # Unlike an unconditional invoke reset, explicit scripted previews work.
        options={'SKIP_SAVE'},
    )

    def invoke(self, context, event):
        # 拖放 (FileHandler) 路径: filepath/files 已由 Blender 设置 → 免对话框直接执行
        dropped = self.filepath or (getattr(self, 'files', None) and len(self.files))
        if dropped:
            return self.execute(context)
        if not any(obj.type == 'ARMATURE' for obj in context.view_layer.objects):
            self.report({'ERROR'}, _("anm.err.select_armature"))
            return {'CANCELLED'}
        paths = _get_paths()
        if paths.get('import') and os.path.isdir(paths['import']):
            self.filepath = os.path.join(paths['import'], "")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.prop(self, "apply_only")

    def execute(self, context):
        snapshots = {}
        imported_actions = []
        try:
            from .anm_io import AnmData, apply_anm_frame, import_anm_action
            paths = _drop_paths(self)
            if not paths:
                self.report({'ERROR'}, _("anm.err.no_file"))
                return {'CANCELLED'}
            from .animation_tools import _ACTIVE_BATCHES, AnimationSnapshot
            if _ACTIVE_BATCHES:
                raise ValueError(_("preview.err.busy"))
            plans = []
            for path in paths:
                if not os.path.isfile(path) or os.path.splitext(path)[1].casefold() != '.anm':
                    raise ValueError(_('anm.err.no_file'))
                anm = AnmData(path)
                arm = _anm_target_armature(context, anm)
                if getattr(getattr(arm, 'gem2_preview_state', None), 'active', False):
                    raise ValueError(_("preview.err.single_import"))
                plans.append((path, anm, arm))
            for _path, _anm, arm in plans:
                if arm not in snapshots:
                    snapshots[arm] = AnimationSnapshot(arm, context.scene)
            for path, anm, arm in plans:
                if self.apply_only:
                    first_frame = min(anm.frames.keys()) if anm.frames else 0
                    info = apply_anm_frame(arm, anm, first_frame)
                    self.report({'INFO'}, _("anm.info.frame0",
                                file=os.path.basename(path), applied=info['applied'],
                                frames=anm.frame_max + 1, bones=len(anm.bones)))
                else:
                    _anm, action = import_anm_action(arm, path)
                    imported_actions.append(action)
                    self.report({'INFO'}, _("anm.info.action",
                                action=action.name, frames=anm.frame_max + 1,
                                bones=len(anm.bones)))
                    if action.get('gem2_anm_portability_warning'):
                        self.report({'WARNING'}, _('anm.warn.portable_limit'))
            if len(plans) > 1:
                self.report({'INFO'}, _('anm.info.batch', count=len(plans)))
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            for arm, snapshot in snapshots.items():
                snapshot.restore(arm, context.scene)
            for action in reversed(imported_actions):
                bpy.data.actions.remove(action)
            self.report({'ERROR'}, _("anm.err.import_failed", error=e))
            return {'CANCELLED'}


class ExportGEM2ANM(bpy.types.Operator, ImportHelper):
    bl_idname = "export_scene.gem2anm"
    bl_label = _("anm.export.label")
    bl_description = _("anm.export.desc")
    bl_options = {'UNDO'}
    filter_glob: StringProperty(default="*.anm", options={'HIDDEN'})
    filename_ext = ".anm"

    use_action: bpy.props.BoolProperty(
        name=_("anm.export.use_action"),
        description=_("anm.export.use_action.desc"),
        default=True,
    )

    def invoke(self, context, event):
        try:
            _anm_target_armature(context)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        paths = _get_paths()
        if paths.get('export') and os.path.isdir(paths['export']):
            self.filepath = os.path.join(paths['export'], "pose.anm")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        self.layout.prop(self, "use_action")

    def execute(self, context):
        try:
            from .anm_io import write_anm
            arm = _anm_target_armature(context)
            if not self.filepath:
                raise ValueError(_("anm.err.export_path"))
            from .animation_tools import _ACTIVE_BATCHES
            if _ACTIVE_BATCHES:
                raise ValueError(_("preview.err.busy"))
            if self.use_action and getattr(getattr(arm, 'gem2_preview_state', None), 'active', False):
                raise ValueError(_("preview.err.export"))
            action = None
            if self.use_action and arm.animation_data and arm.animation_data.action:
                action = arm.animation_data.action
            path = self.filepath
            if not path.lower().endswith('.anm'):
                path += '.anm'
            n_bones, n_frames = write_anm(
                path, arm, action,
                report_warning=lambda message: self.report({'WARNING'}, message))
            self.report({'INFO'}, _("anm.info.exported", file=os.path.basename(path),
                                    bones=n_bones, frames=n_frames))
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            self.report({'ERROR'}, _("anm.err.export_failed", error=e))
            return {'CANCELLED'}


class IO_FH_gem2anm(bpy.types.FileHandler):
    bl_idname = "IO_FH_gem2anm"
    bl_label = _("anm.file_handler.label")
    bl_import_operator = "import_scene.gem2anm"
    bl_file_extensions = ".anm"

    @classmethod
    def poll_drop(cls, context):
        return (context.area and context.area.type == 'VIEW_3D')


class ExtractGOHANM(bpy.types.Operator):
    """GOH 版 (2026-08-18): 从 GOH properties.pak 一键提取 .anm。

    GOH 人形动画在 <game>\\resource\\properties.pak (zip) 的
    properties/animation/human/ 下 (1599 个), 该 pak 1.4MB~4GB 手动解包
    不便。本算子按关键词从 pak 内提取 .anm 到输出目录, 之后用
    现有 .anm 导入 (File > Import > GEM2 ANM) 测试动画。
    """
    bl_idname = "gem2.extract_goh_anm"
    bl_label = _("anm.extract_goh.label")
    bl_description = _("anm.extract_goh.desc")
    bl_options = {'REGISTER'}

    filepath: StringProperty(subtype='FILE_PATH')  # pak 路径
    keyword: StringProperty(name=_("anm.extract_goh.keyword"),
                            description=_("anm.extract_goh.keyword.desc"),
                            default='idle')
    limit: bpy.props.IntProperty(name=_("anm.extract_goh.limit"),
                                 description=_("anm.extract_goh.limit.desc"),
                                 default=50, min=1, max=2000)
    out_dir: StringProperty(name=_("anm.extract_goh.outdir"),
                            subtype='DIR_PATH', default="")

    def invoke(self, context, event):
        # 默认指向 GOH properties.pak (若本机装了 GOH)
        for cand in (
            r'D:\SteamLibrary\steamapps\common\Call to Arms - Gates of Hell\resource\properties.pak',
            r'E:\SteamLibrary\steamapps\common\Call to Arms - Gates of Hell\resource\properties.pak',
            r'C:\Program Files (x86)\Steam\steamapps\common\Call to Arms - Gates of Hell\resource\properties.pak',
        ):
            if os.path.isfile(cand):
                self.filepath = cand
                break
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "keyword")
        layout.prop(self, "limit")
        layout.prop(self, "out_dir")

    def execute(self, context):
        try:
            from .anm_io import list_goh_anm_in_pak, extract_goh_anm
            if not self.filepath or not os.path.isfile(self.filepath):
                self.report({'ERROR'}, _("anm.extract_goh.err_pak"))
                return {'CANCELLED'}
            entries = list_goh_anm_in_pak(self.filepath, self.keyword)
            if not entries:
                self.report({'ERROR'}, _("anm.extract_goh.err_none",
                                         kw=self.keyword))
                return {'CANCELLED'}
            out = self.out_dir or os.path.join(
                os.path.dirname(os.path.abspath(self.filepath)), 'anm_extracted')
            res = extract_goh_anm(self.filepath, self.keyword, out,
                                  limit=self.limit)
            self.report({'INFO'}, _("anm.extract_goh.done",
                                    n=len(res), total=len(entries),
                                    out=out))
            return {'FINISHED'}
        except Exception as e:
            traceback.print_exc()
            self.report({'ERROR'}, _("anm.extract_goh.err", error=e))
            return {'CANCELLED'}


class IO_FH_gem2ply(bpy.types.FileHandler):
    """Single GEM2 resource handler kept intentionally narrow for coexistence.

    One handler owns the model resource extensions so Blender does not have to
    choose between competing GEM2 handlers. It remains limited to 3D View drops;
    other add-ons' handlers and ordinary file-browser operations are untouched.
    """
    bl_idname = "IO_FH_gem2ply"
    bl_label = _("file_handler.resource_label")
    bl_import_operator = "import_scene.gem2_resource"
    bl_file_extensions = ".ply;.mdl;.def;.vol"

    @classmethod
    def poll_drop(cls, context):
        return (context.area and context.area.type == 'VIEW_3D')


def _menu_import(self, context):
    self.layout.operator(
        ImportGEM2Resource.bl_idname, text=_("menu.import.resource"))
    self.layout.operator(
        ImportGEM2PLYFolder.bl_idname, text=_("menu.import.ply_folder"))
    self.layout.operator(ImportGEM2PLY.bl_idname, text=_("menu.import.ply"))
    self.layout.operator(ImportGEM2VOL.bl_idname, text=_("menu.import.vol"))
    self.layout.operator(ImportGEM2ANM.bl_idname, text=_("menu.import.anm"))
    self.layout.operator("import_scene.gem2anm_set", text=_("preview.import.label"))

def _menu_export(self, context):
    self.layout.operator(
        ExportGEM2Multipart.bl_idname, text=_("menu.export.multipart"))
    self.layout.operator(ExportGEM2FBX.bl_idname, text=_("menu.export.fbx"))
    self.layout.operator(ExportGEM2ANM.bl_idname, text=_("menu.export.anm"))
    self.layout.operator('gem2.export_vehicle_only_mdl', text=_('mdl_only.export'))


def _get_export_mtl_name(material):
    return str(material.get('gem2_export_mtl_name', '') or '')


def _set_export_mtl_name(material, value):
    material['gem2_export_mtl_name'] = str(value)


def _get_export_blend_mode(material):
    return {'none': 1, 'test': 2, 'blend': 3}.get(
        str(material.get('gem2_blend_mode', '') or '').lower(), 0)


def _set_export_blend_mode(material, value):
    mode = {1: 'none', 2: 'test', 3: 'blend'}.get(value)
    if mode is None:
        if 'gem2_blend_mode' in material:
            del material['gem2_blend_mode']
    else:
        material['gem2_blend_mode'] = mode


def _get_export_sidedness(material):
    value = material.get('gem2_two_sided')
    return 2 if value is True else 1 if value is False else 0


def _set_export_sidedness(material, value):
    if value == 0:
        if 'gem2_two_sided' in material:
            del material['gem2_two_sided']
    else:
        two_sided = value == 2
        material['gem2_two_sided'] = two_sided


def _get_export_alpha_ref(material):
    try:
        value = int(material.get('gem2_alpha_ref', 127))
    except (TypeError, ValueError, OverflowError):
        value = 127
    return max(0, min(255, value))


def _set_export_alpha_ref(material, value):
    material['gem2_alpha_ref'] = max(0, min(255, int(value)))
    tree = material.node_tree
    test = tree.nodes.get('GEM2 Alpha Test') if tree else None
    if test is not None and test.type == 'MATH' and test.operation == 'GREATER_THAN':
        test.inputs[1].default_value = material['gem2_alpha_ref'] / 255.0


def _draw_material_export(layout, material):
    layout.prop(material, 'gem2_export_mtl_name')
    layout.prop(material, 'gem2_export_sidedness')
    layout.prop(material, 'gem2_export_blend_mode')
    row = layout.row()
    row.enabled = material.gem2_export_blend_mode in {'AUTO', 'TEST'}
    row.prop(material, 'gem2_export_alpha_ref')
    layout.separator()
    layout.prop(material, 'use_backface_culling', text=_("material_export.preview_culling"))
    layout.operator('gem2.material_preview_double_sided', text=_("material_export.preview_double_sided"))


class GEM2_OT_MaterialPreviewDoubleSided(bpy.types.Operator):
    bl_idname = 'gem2.material_preview_double_sided'
    bl_label = _("material_export.preview_double_sided")
    bl_description = _("material_export.preview_double_sided.desc")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        materials = set()
        objects = set(context.selected_objects)
        for obj in tuple(objects):
            if obj.type in {'EMPTY', 'ARMATURE'}:
                objects.update(obj.children_recursive)
        for obj in objects:
            if obj.type == 'MESH':
                materials.update(slot.material for slot in obj.material_slots if slot.material)
        active_material = getattr(context, 'material', None)
        if active_material is not None:
            materials.add(active_material)
        for material in materials:
            material.use_backface_culling = False
        self.report({'INFO'}, _("material_export.preview_double_sided.done", count=len(materials)))
        return {'FINISHED'}


class GEM2_PT_MaterialExportName(bpy.types.Panel):
    bl_label = _("material_export.panel")
    bl_idname = "GEM2_PT_MaterialExportName"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'material'

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def draw(self, context):
        _draw_material_export(self.layout, context.material)


OPERATOR_CLASSES = (ImportGEM2PLY, ImportGEM2PLYFolder, ImportGEM2Resource,
                     ImportGEM2VOL, ImportGEM2ANM,
                    GEM2_OT_MultipartPreflight, GEM2_OT_BindSourcePMX, ExportGEM2Multipart,
                    ExportGEM2FBX, ExportGEM2ANM,
                    ExtractGOHANM, IO_FH_gem2ply, IO_FH_gem2anm,
                    GEM2_OT_MaterialPreviewDoubleSided,
                    GEM2_PT_MaterialExportName)


def _material_property_definitions():
    export_name = StringProperty(
        name=_("operator.export_multipart.mtl_name"),
        description=_("operator.export_multipart.mtl_name.desc"),
        default="", get=_get_export_mtl_name, set=_set_export_mtl_name)
    # Proxy the existing ID properties so old blends retain their choices and
    # registering RNA defaults cannot create native intent on new materials.
    sidedness = EnumProperty(
        name=_("material_export.sidedness"),
        description=_("material_export.sidedness.desc"),
        items=(('AUTO', _("material_export.auto"), '', 0),
               ('SINGLE', _("material_export.single"), '', 1),
               ('DOUBLE', _("material_export.double"), '', 2)),
        get=_get_export_sidedness, set=_set_export_sidedness)
    blend_mode = EnumProperty(
        name=_("material_export.blend"),
        description=_("material_export.blend.desc"),
        items=(('AUTO', _("material_export.auto"), '', 0),
               ('NONE', _("material_export.none"), '', 1),
               ('TEST', _("material_export.test"), '', 2),
               ('BLEND', _("material_export.soft_blend"), '', 3)),
        get=_get_export_blend_mode, set=_set_export_blend_mode)
    alpha_ref = IntProperty(
        name=_("material_export.alpha_ref"),
        description=_("material_export.alpha_ref.desc"),
        min=0, max=255, default=127,
        get=_get_export_alpha_ref, set=_set_export_alpha_ref)
    return (
        ('gem2_export_mtl_name', export_name),
        ('gem2_export_sidedness', sidedness),
        ('gem2_export_blend_mode', blend_mode),
        ('gem2_export_alpha_ref', alpha_ref),
    )


def register():
    from . import _registration_preflight, _set_owned_property
    _registration_preflight((sys.modules[__name__],))
    unregister()
    print(_("gem2.ops.registering"))
    try:
        for name, definition in _material_property_definitions():
            _set_owned_property(bpy.types.Material, name, definition, __name__)
        for cls in OPERATOR_CLASSES:
            # Do not hide registration errors: a missing import/export operator
            # must fail the transaction instead of leaving a half-working menu.
            bpy.utils.register_class(cls)
            print(_("gem2.ops.registered", **{"class": cls.__name__}))
        bpy.types.TOPBAR_MT_file_import.append(_menu_import)
        bpy.types.TOPBAR_MT_file_export.append(_menu_export)
        print(_("gem2.ops.menu_added"))
    except Exception as registration_error:
        try:
            unregister()
        except Exception as recovery_error:
            raise ExceptionGroup('GEM2 operators registration rollback was incomplete',
                                 [registration_error, recovery_error])
        raise


def unregister():
    from . import _unregister_module
    _unregister_module(sys.modules[__name__])
