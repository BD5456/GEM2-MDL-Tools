import struct
import re
import os
import json
import math
import tempfile
import bpy
from mathutils import Matrix, Vector
from .i18n import _

# ── Binary struct packers / unpackers ──────────────────────────
pack_B = struct.Struct("B").pack
pack_BBBB = struct.Struct("BBBB").pack
pack_H = struct.Struct("H").pack
pack_HHH = struct.Struct("HHH").pack
pack_I = struct.Struct("I").pack
pack_f = struct.Struct("f").pack
pack_ff = struct.Struct("ff").pack
pack_fff = struct.Struct("fff").pack

unpack_I = struct.Struct('<I').unpack
unpack_H = struct.Struct('<H').unpack
unpack_HHH = struct.Struct('<HHH').unpack
unpack_f = struct.Struct('<f').unpack
unpack_fff = struct.Struct('<fff').unpack
unpack_ff = struct.Struct('<ff').unpack
unpack_BBBB = struct.Struct('<BBBB').unpack

# ── D3D9 Flexible Vertex Format flags ─────────────────────────
from .fvf_layout import (
    D3DFVF_XYZ, D3DFVF_XYZB1, D3DFVF_XYZB2, D3DFVF_XYZB3,
    D3DFVF_XYZB4, D3DFVF_XYZB5, D3DFVF_NORMAL, D3DFVF_PSIZE,
    D3DFVF_DIFFUSE, D3DFVF_SPECULAR, D3DFVF_TEX1, D3DFVF_TEX2,
    D3DFVF_TEX3, D3DFVF_TEX8, D3DFVF_LASTBETA_UBYTE4, parse_fvf_layout,
)

# ── GEM2 mesh flags ───────────────────────────────────────────
MESH_FLAG_TWO_SIDED = 0x0001
MESH_FLAG_ALPHA = 0x0002
MESH_FLAG_LIGHT = 0x0004
MESH_FLAG_MIRRORED = 0x0040
MESH_FLAG_SKINNED = 0x0010
MESH_FLAG_BUMP = 0x0100
MESH_FLAG_SPECULAR_COLOR = 0x0200
MESH_FLAG_MATERIAL = 0x0400
MESH_FLAG_SUBSKIN = 0x0800

# ── Coordinate system constants ────────────────────────────────
SCALE_RATIO = 0.5
TAB = "\t"

# ── Matrix utilities ───────────────────────────────────────────

def row34_to_blender(m):
    """行优先 4x3 矩阵 → Blender 列优先 4x4"""
    return Matrix((
        (m[0][0], m[1][0], m[2][0], m[3][0]),
        (m[0][1], m[1][1], m[2][1], m[3][1]),
        (m[0][2], m[1][2], m[2][2], m[3][2]),
        (0, 0, 0, 1)
    ))

def ori_to_blender(m):
    """行优先 3x3 旋转矩阵 → Blender 4x4"""
    return Matrix((
        (m[0][0], m[1][0], m[2][0], 0),
        (m[0][1], m[1][1], m[2][1], 0),
        (m[0][2], m[1][2], m[2][2], 0),
        (0, 0, 0, 1)
    ))

def blender_to_row34(mat):
    """Blender 4x4 → 行优先 4x3 列表"""
    m = mat.transposed()
    return [[m[i][j] for j in range(3)] for i in range(4)]

def blender_to_row33(mat):
    """Blender 4x4 → 行优先 3x3 旋转部分"""
    m = mat.transposed()
    return [[m[i][j] for j in range(3)] for i in range(3)]


def resolve_link_collection(collection=None, context=None):
    """Resolve the collection that importer-created objects should use.

    ``bpy.context.collection`` is an editor/UI value.  It may be absent in
    background execution or point at a stale collection override.  A caller
    can pass a captured collection to keep an entire import batch together;
    direct low-level callers retain the active-collection behavior when it is
    valid for the current scene.
    """
    context = context or bpy.context
    scene = getattr(context, 'scene', None)

    if collection is not None:
        # Importers create and then immediately operate on their objects through
        # the active view layer.  An explicitly supplied collection that belongs
        # only to another scene is therefore not a valid destination: linking an
        # object there succeeds at the RNA level, but the following operator
        # calls cannot select or edit that object in this view layer.  The old
        # unconditional return made a cross-scene call appear to succeed while
        # leaving a half-imported object in the inactive scene.
        if scene is not None:
            in_scene = (collection is scene.collection or
                        any(candidate is collection for candidate in
                            getattr(scene.collection, 'children_recursive', ())))
            if not in_scene:
                raise RuntimeError(
                    'Import collection %r is not linked to the active Blender '
                    'scene %r' % (getattr(collection, 'name', '<collection>'),
                                  getattr(scene, 'name', '<scene>')))
        return collection

    candidate = getattr(context, 'collection', None)
    if scene is not None and candidate is not None:
        if (candidate is scene.collection or
                candidate in getattr(scene.collection, 'children_recursive', ())):
            return candidate
    if scene is not None:
        return scene.collection
    fallback = getattr(bpy.context, 'scene', None)
    return fallback.collection if fallback is not None else None


def require_object_mode(context=None, operation='operation'):
    """Reject context-sensitive work while another object is in Edit/Pose mode.

    Low-level import helpers create and edit their own armatures.  Silently
    forcing the current active object back to Object Mode would terminate an
    unrelated user edit session and can leave a partially imported datablock
    behind when Blender refuses the subsequent mode switch.  Callers that need
    an operator context should fail before creating any new datablock instead.
    """
    context = context or bpy.context
    active = getattr(getattr(context, 'view_layer', None), 'objects', None)
    active = getattr(active, 'active', None)
    mode = getattr(active, 'mode', 'OBJECT') if active is not None else 'OBJECT'
    if mode != 'OBJECT':
        name = getattr(active, 'name', '<active object>')
        raise RuntimeError(
            'Cannot %s while %s is in %s mode; leave that mode first'
            % (operation, name, mode))
    return active

# ── String/binary utilities ────────────────────────────────────

def read_string_with_length(f):
    """读取带长度前缀的字符串（二进制流）"""
    length = struct.unpack('<B', f.read(1))[0]
    raw = f.read(length)
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        try:
            return raw.decode('gbk')
        except:
            return raw.decode('latin-1', errors='replace')

def read_string_at_p(file_bytes, p):
    """从 bytes 中读取带长度前缀的字符串，截断到第一个控制字符"""
    if p >= len(file_bytes):
        return '', p
    length = file_bytes[p]
    p += 1
    if length == 0:
        return '', p
    if p + length > len(file_bytes):
        return '', p - 1
    raw = file_bytes[p:p + length]
    p += length
    end = 0
    for b in raw:
        if b < 0x20:
            break
        end += 1
    if end == 0:
        return '', p
    return raw[:end].decode('ascii', errors='replace'), p

def find_matching_brace(text, start):
    """Match an engine block without counting comments or quoted braces."""
    from .engine_text import matching_brace
    return matching_brace(text, start)

# ── User settings persistence ──────────────────────────────────

_SETTINGS_VERSION = 2


def _get_legacy_paths_file():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '.gem2_paths.json')


def _get_settings_file():
    """Store personal paths/options outside .blend files and the add-on tree."""
    try:
        config_dir = bpy.utils.user_resource(
            'CONFIG', path='gem2_goh_tools', create=True)
    except Exception:
        config_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(config_dir, 'settings.json')


def _load_json_mapping(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _load_settings():
    data = _load_json_mapping(_get_settings_file()) or {}
    paths = data.get('paths')
    if not isinstance(paths, dict):
        # One-time migration from the original add-on-local path file.
        legacy = _load_json_mapping(_get_legacy_paths_file()) or {}
        paths = {
            'import': legacy.get('import', ''),
            'export': legacy.get('export', ''),
        }
    data['version'] = _SETTINGS_VERSION
    data['paths'] = {
        'import': str(paths.get('import') or ''),
        'export': str(paths.get('export') or ''),
    }
    if not isinstance(data.get('panels'), dict):
        data['panels'] = {}
    if not isinstance(data.get('export_presets'), dict):
        data['export_presets'] = {}
    return data


def _save_settings(settings=None, *, strict=False):
    """Persist one complete candidate without publishing a partial JSON file.

    Automatic path/panel updates remain best-effort. Explicit preset actions
    use strict mode so their operator cannot report success after a disk error.
    Unique temporary files also prevent concurrent Blender writers from sharing
    (or deleting) each other's staging file.
    """
    temp_path = None
    try:
        path = _get_settings_file()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        descriptor, temp_path = tempfile.mkstemp(
            prefix='settings.', suffix='.tmp', dir=os.path.dirname(path))
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as fh:
            json.dump(_settings if settings is None else settings, fh,
                      ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            fh.write('\n')
            fh.flush()
            if strict:
                os.fsync(fh.fileno())  # explicit actions, not every live slider tick
        os.replace(temp_path, path)
        return True
    except (OSError, ValueError, TypeError) as exc:
        if strict:
            raise
        print('[GEM2] user settings save failed: %s' % exc)
        return False
    finally:
        try:
            if temp_path is not None and os.path.isfile(temp_path):
                os.remove(temp_path)
        except OSError:
            pass


_settings = _load_settings()
_paths = _settings['paths']


def get_paths():
    return _paths


def set_import_dir(dirpath, save=True):
    _paths['import'] = str(dirpath or '')
    if save:
        _save_settings()


def set_export_dir(dirpath, save=True):
    _paths['export'] = str(dirpath or '')
    if save:
        _save_settings()


def get_panel_settings(panel_id):
    """Return a detached copy of one panel's persisted primitive values."""
    panel = _settings['panels'].get(str(panel_id), {})
    return dict(panel) if isinstance(panel, dict) else {}


def set_panel_settings(panel_id, values):
    """Atomically replace one panel's persisted settings."""
    if not isinstance(values, dict):
        raise TypeError('panel settings must be a mapping')
    clean = {}
    for key, value in values.items():
        if isinstance(key, str) and isinstance(
                value, (str, bool, int, float, type(None))):
            clean[key] = value
    _settings['panels'][str(panel_id)] = clean
    _save_settings()


def clear_panel_settings(panel_id):
    _settings['panels'].pop(str(panel_id), None)
    _save_settings()


def _clean_json_setting(value, depth=0):
    if depth > 6:
        raise ValueError('preset settings are nested too deeply')
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('preset settings must contain finite numbers')
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_clean_json_setting(item, depth + 1) for item in value]
    if isinstance(value, dict):
        clean = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError('preset setting keys must be nonempty text')
            clean[key] = _clean_json_setting(item, depth + 1)
        return clean
    raise TypeError('preset settings must contain JSON-compatible values')


def get_export_presets():
    """Return a detached mapping of named MOWAS2/GOH export presets."""
    return json.loads(json.dumps(_settings.get('export_presets', {}),
                                 ensure_ascii=False))


def get_export_preset(name):
    value = _settings.get('export_presets', {}).get(str(name), None)
    if not isinstance(value, dict):
        return None
    return json.loads(json.dumps(value, ensure_ascii=False))


def save_export_preset(name, values):
    name = str(name or '').strip()
    if not name or len(name) > 64 or any(ord(char) < 32 for char in name):
        raise ValueError('preset name must contain 1-64 printable characters')
    if name.casefold() == '__none__':
        raise ValueError('preset name __NONE__ is reserved for the empty selection')
    if not isinstance(values, dict):
        raise TypeError('preset settings must be a mapping')
    # Validate before removing an older case-insensitive spelling. Publish the
    # candidate in memory only after its atomic on-disk replacement succeeds.
    clean = _clean_json_setting(values)
    presets = dict(_settings['export_presets'])
    existing = next((key for key in presets
                     if key.casefold() == name.casefold()), None)
    if existing and existing != name:
        del presets[existing]
    presets[name] = clean
    candidate = dict(_settings, export_presets=presets)
    _save_settings(candidate, strict=True)
    _settings['export_presets'] = presets


def delete_export_preset(name):
    name = str(name or '')
    if name not in _settings.get('export_presets', {}):
        return False
    presets = dict(_settings['export_presets'])
    del presets[name]
    candidate = dict(_settings, export_presets=presets)
    _save_settings(candidate, strict=True)
    _settings['export_presets'] = presets
    return True

# ── Template armature loading ──────────────────────────────────

def load_template_armature(plugin_dir):
    """从 samples/skeleton.blend 加载模板骨架"""
    template_path = os.path.join(plugin_dir, 'samples', 'skeleton.blend')
    if not os.path.isfile(template_path):
        print(_("core.template.not_found", path=template_path))
        return None, None

    with bpy.data.libraries.load(template_path, link=False) as (data_from, data_to):
        data_to.objects = [name for name in data_from.objects]

    arm_obj = None
    arm_data = None
    for obj in data_to.objects:
        if obj.type == 'ARMATURE':
            arm_obj = obj
            arm_data = obj.data
            break

    if arm_obj is None:
        print(_("core.template.no_armature"))
        return None, None

    print(_("core.template.loaded", name=arm_obj.name, count=len(arm_data.bones)))
    return arm_obj, arm_data
