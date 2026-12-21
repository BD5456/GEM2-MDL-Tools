"""Explicit legacy Max text import. Existing structured properties win."""
import re
import csv
import math

FIELDS = ('UDP3DSMAX', 'UserProperties', 'user_properties', 'MaxUserProperties', 'userprops')


def parse(text):
    flags, values = set(), {}
    for line in re.split(r'[\r\n;]+', text):
        line = line.strip()
        if not line:
            continue
        key, separator, value = line.partition('=')
        if separator:
            values.setdefault(key.strip().casefold(), []).append(value.strip())
        else:
            flags.add(key.casefold())
    return flags, values


def frame_range(value):
    match = re.fullmatch(r'\s*(-?\d+)\s*[-:]\s*(-?\d+)\s*', value)
    if not match:
        return None
    start, end = map(int, match.groups())
    return (start, end) if end >= start else None


def _animation_spec(key, value, name, index, fps, warnings):
    from .authored_animation import sequence_name
    simple = frame_range(value.strip('"'))
    if simple:
        sequence = name if index == 0 else name + '_' + str(index + 1)
        return dict(sequence=sequence_name(sequence), start=simple[0], end=simple[1],
                    speed=1., resume=key == 'animationresume', autostart=key == 'animationauto')
    try:
        parts = next(csv.reader([value], skipinitialspace=True, strict=True))
        parts = [part.strip() for part in parts]
    except csv.Error:
        parts = []
    frames = next((frame_range(part) for part in parts[2:] if frame_range(part)), None)
    if len(parts) < 3 or not parts[0] or frames is None:
        warnings.append({'reason': 'invalid', 'value': key + '=' + value})
        return None
    speed = 1.
    rate_token = next((part for part in reversed(parts[2:])
                       if re.fullmatch(r'[-+]?\d+(?:\.\d+)?', part)), None)
    if rate_token is not None:
        rate = float(rate_token)
        if rate > 0 and math.isfinite(rate):
            speed = fps / rate
        else:
            warnings.append({'reason': 'rate', 'value': key + '=' + value})
    return dict(sequence=sequence_name(parts[0]), legacy_file_stem=parts[1],
                start=frames[0], end=frames[1], speed=speed,
                resume=key == 'animationresume', autostart=key == 'animationauto')


def _clip_signature(row):
    return (row['start'], row['end'], row.get('speed', 1.),
            bool(row.get('resume')), bool(row.get('autostart')))


def _apply_animation(root, obj, spec, changes, warnings):
    from .authored_animation import add_mesh_clip, clips, _store
    old = next((row for row in clips(root)
                if row['sequence'].casefold() == spec['sequence'].casefold()), None)
    if old:
        if old.get('legacy_source') != 'MAX_TEXT':
            warnings.append({'reason': 'structured', 'value': spec['sequence']})
            return
        if old['kind'] != 'MESH' or _clip_signature(old) != _clip_signature(spec):
            warnings.append({'reason': 'conflict', 'value': spec['sequence']})
            return
        mesh_id = obj.get('gem2_animation_mesh_id')
        if mesh_id and mesh_id in old['objects']:
            return
        if not mesh_id:
            import uuid
            mesh_id = obj['gem2_animation_mesh_id'] = uuid.uuid4().hex
        old['objects'].append(mesh_id)
        _store(root, [old])
    else:
        row = add_mesh_clip(root, [obj], spec['sequence'], spec['start'], spec['end'])
        row.update(spec, legacy_source='MAX_TEXT')
        _store(root, [row])
    changes.append('Animation')


def apply(objects):
    from .native_binding_contract import model_root, resolve_root_armature, mesh_bone
    from .native_parts import parameter_id, set_bone_parameters
    from .native_rig_contract import export_frames
    import bpy
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    rows = []
    for obj in objects:
        flags, values = parse('\n'.join(str(obj.get(key, '')) for key in FIELDS))
        if not flags and not values:
            continue
        changes, warnings = [], []
        root = model_root(obj)
        # Native imports already have an explicit render/collision designation.
        if obj.type == 'MESH' and not any(key in obj for key in (
                'gem2_has_skin', 'gem2_vehicle_vol', 'gem2_vehicle_primitive_volume')):
            if 'volume' in flags:
                obj['gem2_vehicle_vol'] = True
                changes.append('Volume')
            elif flags & {'poly', 'commonmesh'}:
                obj['gem2_legacy_role'] = 'CommonMesh' if 'commonmesh' in flags else 'Poly'
                changes.append(obj['gem2_legacy_role'])
        if root is not None:
            rig = resolve_root_armature(root)
            bone = mesh_bone(obj, rig)
            if rig is not None and bone in rig.data.bones and values.get('id'):
                params = export_frames(rig)[2].get(bone, {}).get('p', '')
                if not parameter_id(params):
                    set_bone_parameters(rig, bone, role=values['id'][0].strip('"'))
                    changes.append('ID')
            index = 0
            for key in ('animation', 'animationresume', 'animationauto'):
                for value in values.get(key, []):
                    spec = _animation_spec(key, value, obj.name, index, fps, warnings)
                    index += 1
                    if spec is None:
                        continue
                    if obj.type != 'MESH' or not obj.data.shape_keys:
                        warnings.append({'reason': 'target', 'value': spec['sequence']})
                        continue
                    _apply_animation(root, obj, spec, changes, warnings)
        elif any(key in values for key in ('animation', 'animationresume', 'animationauto')):
            warnings.append({'reason': 'target', 'value': obj.name})
        rows.append({'object': obj.name, 'applied': changes, 'warnings': warnings})
    return rows
