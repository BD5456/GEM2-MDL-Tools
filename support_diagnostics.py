"""Small, opt-in support archives and bounded traces of GEM2 operations."""
from collections import deque
from datetime import datetime, timezone
from functools import wraps
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import tempfile
import traceback
import zipfile

HISTORY = deque(maxlen=40)
RESULTS = {}
MAX_ARCHIVE_BYTES = 200 * 1024 * 1024


def compact(value, depth=0):
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:4096]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if depth >= 3:
        return str(type(value).__name__)
    if isinstance(value, dict):
        return {str(k): compact(v, depth + 1) for k, v in list(value.items())[:80]}
    if isinstance(value, (list, tuple, set)):
        return [compact(v, depth + 1) for v in list(value)[:80]]
    if hasattr(value, 'name'):
        return {'name': value.name, 'type': getattr(value, 'type', type(value).__name__)}
    return type(value).__name__


def _trace_scene(arguments):
    """Resolve the scene represented by a traced call's explicit arguments.

    Diagnostic history is metadata, but reading the active scene here made a
    batch export from another scene appear under the wrong route.  Prefer an
    explicit context/scene, then an object owner, and only fall back to the UI
    scene when the operation exposes neither.
    """
    import bpy

    context = arguments.get('context')
    scene = getattr(context, 'scene', None)
    if scene is not None:
        return scene
    scene = arguments.get('scene')
    if scene is not None and hasattr(scene, 'objects'):
        return scene
    active = getattr(getattr(bpy, 'context', None), 'scene', None)
    for name in ('arm', 'mesh', 'tgt', 'root_obj', 'obj'):
        owner = arguments.get(name)
        if owner is None:
            continue
        users = getattr(owner, 'users_scene', None)
        try:
            users = list(users or ())
        except (TypeError, ReferenceError, RuntimeError):
            users = []
        if users:
            if active in users:
                return active
            return users[0]
    return active


def trace_operation(name):
    """Record the invoked boundary; tracing must never change its outcome."""
    def decorate(function):
        signature = inspect.signature(function)

        @wraps(function)
        def run(*args, **kwargs):
            try:
                arguments = signature.bind_partial(*args, **kwargs).arguments
                event = {'time': datetime.now(timezone.utc).isoformat(),
                         'operation': name, 'arguments': compact(dict(arguments))}
                scene = _trace_scene(arguments)
                props = getattr(scene, 'mowas2_props', None)
                event['route'] = getattr(props, 'export_route', '')
            except Exception:
                event = {'operation': name}
            try:
                result = function(*args, **kwargs)
            except Exception as error:
                try:
                    event.update(status='error', error=str(error)[:8192],
                                 traceback=traceback.format_exc(limit=8)[-24000:])
                    HISTORY.append(event)
                except Exception:
                    pass
                raise
            try:
                event.update(status='cancelled' if result == {'CANCELLED'} else 'success', result=compact(result))
                HISTORY.append(event)
            except Exception:
                pass
            return result
        return run
    return decorate


def scene_key(scene):
    # Names are editable; the session UID follows the Blender ID across renames
    # and undo remapping without giving a newly created scene the old report.
    uid = getattr(scene, 'session_uid', None)
    return ('uid', uid) if uid is not None else ('pointer', scene.as_pointer())


def store_result(scene, kind, result):
    key = scene_key(scene)
    if key not in RESULTS and len(RESULTS) >= 16:
        RESULTS.pop(next(iter(RESULTS)))
    RESULTS.setdefault(key, {})[kind] = result


def scene_results(scene):
    return RESULTS.get(scene_key(scene), {})


def _properties(owner):
    if owner is None:
        return {}
    result = {}
    for prop in owner.bl_rna.properties:
        if prop.identifier == 'rna_type' or prop.type in {'POINTER', 'COLLECTION'}:
            continue
        try:
            value = getattr(owner, prop.identifier)
            result[prop.identifier] = compact(tuple(value) if prop.is_array else value)
        except (AttributeError, TypeError, RuntimeError):
            continue
    return result


def build_report(context, description=''):
    import bpy
    from . import bl_info
    objects, files, armatures = [], set(), {}
    for obj in context.selected_objects[:80]:
        metadata = {}
        for key in obj.keys():
            if not key.startswith(('gem2_', 'mowas2_')):
                continue
            value = obj[key]
            if isinstance(value, str):
                payload = value.encode('utf-8')
                metadata[key] = value if len(payload) <= 128 * 1024 else {
                    'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(),
                    'prefix': value[:4096], 'truncated': True}
            else:
                metadata[key] = compact(value)
        row = {'name': obj.name, 'type': obj.type, 'metadata': metadata,
               'world_matrix': compact([list(r) for r in obj.matrix_world])}
        if obj.type == 'MESH':
            row.update(vertices=len(obj.data.vertices), faces=len(obj.data.polygons),
                       materials=[mat.name if mat else '' for mat in obj.data.materials])
        if obj.type == 'ARMATURE':
            row['bones'] = [{'name': bone.name, 'parent': bone.parent.name if bone.parent else None}
                            for bone in obj.data.bones]
        arm = obj if obj.type == 'ARMATURE' else obj.find_armature() if obj.type == 'MESH' else None
        if arm:
            armatures[arm.as_pointer()] = {'name': arm.name, 'bones': [
                {'name': bone.name, 'parent': bone.parent.name if bone.parent else None}
                for bone in arm.data.bones]}
        for candidate in (obj, obj.parent, obj.find_armature() if obj.type == 'MESH' else None):
            if candidate:
                for key in ('gem2_mdl_path', 'gem2_ply_source', 'gem2_vol_source'):
                    value = candidate.get(key)
                    if isinstance(value, str) and value:
                        files.add(bpy.path.abspath(value))
        objects.append(row)
    inventory = []
    hash_budget = 64 * 1024 * 1024
    for name in sorted(files)[:160]:
        path = Path(name)
        row = {'path': name}
        try:
            row['exists'] = path.is_file()
            if row['exists']:
                row['bytes'] = path.stat().st_size
                if row['bytes'] <= hash_budget:
                    before = path.stat()
                    hash_budget -= row['bytes']
                    with path.open('rb') as stream:
                        row['sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
                    after = path.stat()
                    row['stable_during_hash'] = (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
                else:
                    row['hash_skipped'] = 'hash_budget'
        except OSError as error:
            row['read_error'] = str(error)[:4096]
        inventory.append(row)
    return {'schema_version': 1, 'application': bl_info['name'],
            'addon_version': list(bl_info['version']), 'blender_version': bpy.app.version_string,
            'description': description[:8192], 'created_at': datetime.now(timezone.utc).isoformat(),
            'blend_path': bpy.data.filepath, 'blend_has_unsaved_changes': bpy.data.is_dirty,
            'scene': context.scene.name, 'frame': context.scene.frame_current_final,
            'pipeline_settings': _properties(getattr(context.scene, 'mowas2_props', None)),
            'diagnostic_settings': _properties(getattr(context.scene, 'gem2_diagnostics', None)),
            'selected_objects': objects, 'armatures': list(armatures.values()), 'source_files': inventory,
            'operation_history': list(HISTORY), 'checks': scene_results(context.scene),
            'game_runtime_tested': False, 'source_content_included_by_default': False}


def write_archive(filepath, report, blend_path=None):
    """Publish only a complete ZIP, retaining an existing target on failure."""
    from .i18n import _
    destination = Path(filepath).absolute()
    if destination.suffix.lower() != '.zip':
        raise ValueError(_('support.err.zip'))
    source = Path(blend_path).resolve() if blend_path else None
    if source and (not source.is_file() or source.suffix.lower() != '.blend'):
        raise ValueError(_('support.err.saved_blend'))
    if source and (source == destination.resolve() or source.stat().st_size > MAX_ARCHIVE_BYTES):
        raise ValueError(_('support.err.archive_limit'))
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    if len(data) + (source.stat().st_size if source else 0) > MAX_ARCHIVE_BYTES:
        raise ValueError(_('support.err.archive_limit'))
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, pending = tempfile.mkstemp(prefix='.gem2_report_', suffix='.zip', dir=destination.parent)
    os.close(fd)
    try:
        hashes = {'report.json': hashlib.sha256(data).hexdigest()}
        with zipfile.ZipFile(pending, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('report.json', data)
            if source:
                before = source.stat()
                digest = hashlib.sha256()
                name = 'project/' + source.name
                with source.open('rb') as stream, archive.open(name, 'w', force_zip64=True) as target:
                    while block := stream.read(1024 * 1024):
                        digest.update(block)
                        target.write(block)
                after = source.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError(_('support.err.source_changed'))
                hashes[name] = digest.hexdigest()
            archive.writestr('checksums.json', json.dumps(hashes, indent=2))
        with zipfile.ZipFile(pending) as archive:
            if archive.testzip() is not None:
                raise RuntimeError(_('support.err.zip'))
        os.replace(pending, destination)
    finally:
        if os.path.exists(pending):
            os.unlink(pending)
    return {'path': str(destination), 'files': list(hashes) + ['checksums.json'],
            'bytes': destination.stat().st_size}


def clear_runtime():
    HISTORY.clear()
    RESULTS.clear()
