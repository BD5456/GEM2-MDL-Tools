"""Exact local MDL frames, independent of Blender's float32 world matrices."""
import hashlib
import json
import math


LOCAL_KEY = 'gem2_mdl_local_contract'


def pack_snapshot(data):
    payload = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return json.dumps({'data': data, 'sha256': hashlib.sha256(payload.encode('utf-8')).hexdigest()},
                      separators=(',', ':'), allow_nan=False)


def unpack_snapshot(value, label):
    try:
        snapshot = json.loads(value)
        data = snapshot['data']
        payload = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if snapshot['sha256'] != hashlib.sha256(payload.encode('utf-8')).hexdigest():
            raise ValueError('snapshot checksum mismatch')
        if not isinstance(data, dict) or data.get('version') != 1:
            raise ValueError('unsupported snapshot schema')
        return data
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError('Invalid %s; re-import the source MDL' % label) from error


def local_snapshot(flat, world_rows):
    bones = {name: {'parent': info.get('parent') or '', 'world': world_rows[name],
                    'transform': {field: info.get(field) for field in ('matrix', 'orientation', 'position')}}
             for name, info in flat.items()}
    return pack_snapshot({'version': 1, 'bones': bones})


def number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError('MDL transform/joint value must be a finite number')
    return format(value, '.17g')


def _vector(value, size):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError('Invalid stored local MDL transform dimensions')
    for component in value:
        number(component)


def _matrix(value, rows, columns):
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise ValueError('Invalid stored local MDL transform dimensions')
    for row in value:
        _vector(row, columns)


def preserved_local_transforms(value, world_rows, parents):
    """Use a local frame only while both endpoint world frames still match.

    Edited/reparented frames use the caller's current metadata instead. The
    snapshot is a precision cache, not a requirement for exporting a scene.
    """
    if not value:
        return {}
    try:
        bones = unpack_snapshot(value, 'local MDL contract').get('bones')
    except ValueError:
        return {}
    if not isinstance(bones, dict):
        raise ValueError('Invalid local MDL contract; re-import the source MDL')
    result = {}
    for name, info in bones.items():
        if not isinstance(name, str) or not isinstance(info, dict):
            raise ValueError('Invalid local MDL contract bone')
        _matrix(info.get('world'), 4, 4)
        parent = info.get('parent')
        transform = info.get('transform')
        if not isinstance(parent, str) or not isinstance(transform, dict):
            raise ValueError('Invalid local MDL contract frame')
        for field, rows, columns in (('matrix', 4, 3), ('orientation', 3, 3)):
            if transform.get(field) is not None:
                _matrix(transform[field], rows, columns)
        if transform.get('position') is not None:
            _vector(transform['position'], 3)
        if (name not in world_rows or (parents.get(name) or '') != parent
                or world_rows[name] != info['world']):
            continue
        if parent and (parent not in bones or world_rows.get(parent) != bones[parent]['world']):
            continue
        result[name] = transform
    return result
