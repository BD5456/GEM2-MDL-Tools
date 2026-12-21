"""Optional native vehicle clips; rest bones and existing Actions stay intact."""
import json
import math
import os
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

import bpy
from mathutils import Matrix

from . import anm_io
from .animation_tools import AnimationSnapshot
from .native_binding_contract import resolve_root_armature

REGISTRY = 'gem2_authored_clips'
OWNER = 'gem2_authoring_owner'
DIRECTIONS = ('front', 'fl', 'left', 'bl', 'back', 'br', 'right', 'fr')
_OUTPUT = ContextVar('gem2_authored_output', default=None)


@contextmanager
def output_scope(stage, destination):
    token = _OUTPUT.set((os.path.abspath(stage), os.path.abspath(destination)))
    try:
        yield
    finally:
        _OUTPUT.reset(token)


def _previous_dir(mdl):
    scope = _OUTPUT.get()
    if scope is None:
        return None
    stage, destination = scope
    directory = os.path.abspath(os.path.dirname(mdl))
    if os.path.commonpath((os.path.normcase(stage), os.path.normcase(directory))) != os.path.normcase(stage):
        return None
    return os.path.join(destination, os.path.relpath(directory, stage))


def clips(root):
    return json.loads(root.get(REGISTRY, '[]')) if root is not None else []


def _owner(root):
    if not root.get(OWNER):
        root[OWNER] = uuid.uuid4().hex
    return root[OWNER]


def sequence_name(value):
    from .multipart_export import _ascii_component
    return _ascii_component(str(value).strip(), 'clip', max_length=48)


def action_for(root, clip):
    return next((action for action in bpy.data.actions
                 if action.get(OWNER) == root.get(OWNER) and action.get('gem2_authored_clip') == clip['id']), None)


def _store(root, rows):
    old = clips(root)
    names = {row['sequence'].casefold() for row in rows}
    root[REGISTRY] = json.dumps([row for row in old if row['sequence'].casefold() not in names] + rows)


def bake_vehicle(root, *, barrel, hull='', turret='', antennas=(), antenna_mount='TURRET',
                 axis='X', stroke=.15, body_strength=1., antenna_strength=1., frames=25,
                 prefix='fire', frequency=2., damping=.35, mass=1.):
    rig = resolve_root_armature(root)
    chosen = set(filter(None, (barrel, hull, turret, *antennas)))
    if rig is None or not barrel or not chosen <= set(rig.data.bones.keys()):
        raise ValueError('Choose existing barrel, hull, turret and antenna bones')
    if len([name for name in (barrel, hull, turret) if name]) != len(set(filter(None, (barrel, hull, turret)))):
        raise ValueError('Barrel, hull and turret must use separate bones')
    frames = max(3, int(frames))
    owner, scene = _owner(root), bpy.context.scene
    from .spring_motion import response, acceleration
    fps = scene.render.fps / scene.render.fps_base
    kick = [(1 - math.exp(-55 * (i / (frames - 1)))) * math.exp(-12 * (i / (frames - 1)))
            * 1.8 * (1 - i / (frames - 1))**2 for i in range(frames)]
    drive = acceleration(kick, fps)
    hull_motion = response(drive, fps=fps, frequency=frequency, damping=damping, mass=mass)
    antenna_drive = [a + b for a, b in zip(drive, acceleration(hull_motion, fps))]
    antenna_motion = response(antenna_drive, fps=fps, frequency=frequency * .75, damping=damping, mass=mass)
    snapshot = AnimationSnapshot(rig, scene)
    context = anm_io._animation_bind_context(rig)
    locals_ = context['engine_local']
    rows, created = [], []
    try:
        for direction, suffix in enumerate(DIRECTIONS):
            angle = direction * math.pi / 4
            per_frame = {}
            for frame in range(frames):
                values = {name: locals_[name].copy() for name in chosen}
                offset = [0., 0., 0.]
                offset['XYZ'.index(axis[-1])] = -stroke * kick[frame] * (-1 if axis.startswith('-') else 1)
                values[barrel] @= Matrix.Translation(offset)
                if turret:
                    values[turret] @= Matrix.Rotation(angle, 4, 'Z')
                if hull:
                    tilt = math.radians(body_strength) * hull_motion[frame]
                    values[hull] @= (Matrix.Rotation(tilt * math.sin(angle), 4, 'X')
                                     @ Matrix.Rotation(-tilt * math.cos(angle), 4, 'Y'))
                for name in antennas:
                    theta = 0 if antenna_mount == 'TURRET' else angle
                    bend = math.radians(antenna_strength * 6) * antenna_motion[frame]
                    values[name] @= (Matrix.Rotation(-bend * math.sin(theta), 4, 'X')
                                     @ Matrix.Rotation(bend * math.cos(theta), 4, 'Y'))
                per_frame[frame] = values
            raw = anm_io._encode_frm2(sorted(chosen), per_frame)
            native = anm_io.AnmData('<authored vehicle>', raw)
            recorded = {}
            previous = {}
            for frame in per_frame:
                bases, animated, missing = anm_io._pose_bases_for_frame(rig, native, frame, context)
                for name in animated:
                    loc, rot, scale = bases[name].decompose()
                    if name in previous and rot.dot(previous[name]) < 0:
                        rot.negate()
                    previous[name] = rot.copy()
                    recorded.setdefault(name, []).append((frame, loc, rot, scale))
            sequence = sequence_name(prefix + '_' + suffix)
            action = bpy.data.actions.new('GEM2_' + sequence)
            created.append(action)
            rig.animation_data_create()
            anm_io._assign_action(rig.animation_data, action)
            for name, samples in recorded.items():
                bone = rig.pose.bones[name]
                for channel, size, column in (('location', 3, 1), ('rotation_quaternion', 4, 2), ('scale', 3, 3)):
                    for index in range(size):
                        anm_io._add_fcurve(action, rig, bone.path_from_id(channel), index,
                            [(sample[0], sample[column][index]) for sample in samples], name)
            clip_id = uuid.uuid4().hex
            action[OWNER], action['gem2_authored_clip'] = owner, clip_id
            action.use_fake_user = True
            rows.append({'id': clip_id, 'kind': 'ACTION', 'sequence': sequence,
                         'start': 0, 'end': frames - 1})
        _store(root, rows)
    except Exception:
        for action in created:
            bpy.data.actions.remove(action, do_unlink=True)
        raise
    finally:
        snapshot.restore(rig, scene)
    return rows


def add_mesh_clip(root, objects, sequence, start, end):
    from .native_binding_contract import model_root
    objects = [obj for obj in objects if obj.type == 'MESH' and model_root(obj) is root]
    if not objects or end < start:
        raise ValueError('Choose model meshes and a valid frame range')
    _owner(root)
    ids = []
    for obj in objects:
        if not obj.get('gem2_animation_mesh_id'):
            obj['gem2_animation_mesh_id'] = uuid.uuid4().hex
        ids.append(obj['gem2_animation_mesh_id'])
    row = {'id': uuid.uuid4().hex, 'kind': 'MESH', 'sequence': sequence_name(sequence),
           'start': int(start), 'end': int(end), 'objects': ids}
    _store(root, [row])
    return row


def merge_sequences(text, rows):
    """Replace just successful authored sequence declarations, retaining other clips."""
    from .engine_text import blocks, command, walk
    from .mdl_structure import quoted_argument
    edits = []
    by_name = {row['sequence'].casefold(): row for row in rows}
    animations = [node for node in walk(blocks(text)) if command(node) == 'animation']
    seen = set()
    for node in animations:
        if command(node) != 'animation':
            continue
        for child in node['children']:
            if command(child) != 'sequence':
                continue
            name = quoted_argument(text, child)
            if name and name.casefold() in by_name:
                row = by_name[name.casefold()]
                edits.append((child['start'], child['end'], '' if name.casefold() in seen else _declaration(row)))
                seen.add(name.casefold())
    remaining = [row for name, row in by_name.items() if name not in seen]
    if remaining and animations:
        end = animations[0]['end'] - 1
        edits.append((end, end, '\n' + '\n'.join(_declaration(row) for row in remaining) + '\n'))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    if remaining and not animations:
        text += '\n{Animation\n' + '\n'.join(_declaration(row) for row in remaining) + '\n}\n'
    return text


def _declaration(row):
    options = ''
    speed = row.get('speed', 1.)
    if abs(speed - 1.) > 1e-6:
        options += ' {Speed %.9g}' % speed
    if row.get('resume'):
        options += ' {Resume}'
    if row.get('autostart'):
        options += ' {Autostart}'
    return '{sequence "%s" {file "%s"}%s}' % (row['sequence'], row['file'], options)


def _retain_previous(previous, mdl, row):
    """Recover the same sequence from the previous output, never an empty clip."""
    if not previous:
        return None
    from .vehicle_io import _mdl_animation_references, _primary_volumeview_map
    from .mdl_resources import resource_read_path, read_resource_text
    from .export_files import relative_path, filesystem_path
    old_mdl = os.path.join(previous, os.path.basename(mdl))
    reference = next((ref for ref in _mdl_animation_references(old_mdl)
                      if ref['sequence'].casefold() == row['sequence'].casefold()), None)
    if reference is None:
        return None
    relative = relative_path(reference['file'].replace('\\', '/'))
    old_anm = resource_read_path(previous, reference['file'])
    with open(filesystem_path(old_anm), 'rb') as handle:
        raw = handle.read()
    native = anm_io.AnmData(old_anm, raw)
    mesh_bones = {key.bone for frame in native.frames.values() for key in frame.keys if key.mesh is not None}
    if mesh_bones:
        # Reusing old MESH bytes needs the same base PLY, including record order.
        old_views = _primary_volumeview_map(read_resource_text(old_mdl))
        new_views = _primary_volumeview_map(read_resource_text(mdl))
        for bone in mesh_bones:
            old_refs, new_refs = old_views.get(bone, []), new_views.get(bone, [])
            if len(old_refs) != 1 or len(new_refs) != 1:
                return None
            with open(filesystem_path(resource_read_path(previous, old_refs[0])), 'rb') as handle:
                old_ply = handle.read()
            with open(filesystem_path(resource_read_path(os.path.dirname(mdl), new_refs[0])), 'rb') as handle:
                if handle.read() != old_ply:
                    return None
    destination = os.path.join(os.path.dirname(mdl), relative)
    os.makedirs(filesystem_path(os.path.dirname(destination)), exist_ok=True)
    anm_io._write_atomic(destination, raw)
    return dict(row, file=relative)


def export_clips(mdl_path, root, recoveries, meshes=None, previous_dir=None):
    try:
        rows = clips(root)
    except (ValueError, TypeError) as error:
        recoveries.append({'route_recovery': 'animation_retained', 'object': root.name + ': ' + str(error)})
        return []
    if not rows:
        return []
    from .mdl_resources import read_resource_document
    from .export_files import filesystem_path
    rig = resolve_root_armature(root)
    if rig is None:
        recoveries.append({'route_recovery': 'animation_retained', 'object': root.name + ': missing rig'})
        return []
    text, encoding = read_resource_document(mdl_path)
    previous_dir = previous_dir or _previous_dir(mdl_path)
    success = []
    for row in rows:
        # Stable model-owned names avoid overwriting an unrelated original ANM.
        relative = '_gem2_clips/' + sequence_name(row['sequence']) + '_' + row['id'][:12] + '.anm'
        path = os.path.join(os.path.dirname(mdl_path), relative)
        original = None
        if os.path.isfile(filesystem_path(path)):
            with open(filesystem_path(path), 'rb') as handle:
                original = handle.read()
        try:
            os.makedirs(filesystem_path(os.path.dirname(path)), exist_ok=True)
            if row['kind'] == 'ACTION':
                action = action_for(root, row)
                if action is None:
                    raise ValueError('authored Action is missing')
                snapshot = AnimationSnapshot(rig, bpy.context.scene)
                pose_position = rig.data.pose_position
                try:
                    rig.data.pose_position = 'POSE'
                    for bone in rig.pose.bones:
                        bone.rotation_mode = 'QUATERNION'
                        bone.matrix_basis = Matrix.Identity(4)
                    anm_io.write_anm(path, rig, action=action,
                        report_warning=lambda message: recoveries.append(
                            {'route_recovery': 'animation_retained', 'object': row['sequence'] + ': ' + message}))
                finally:
                    rig.data.pose_position = pose_position
                    snapshot.restore(rig, bpy.context.scene)
            else:
                from .mesh_animation import write_clip
                write_clip(path, mdl_path, root, row, recoveries, meshes=meshes)
            # Read back before adding any reference to this newly written clip.
            native = anm_io.AnmData(path)
            if not native.frames:
                raise ValueError('empty authored animation')
            success.append(dict(row, file=relative))
        except (ValueError, RuntimeError, OSError) as error:
            if original is not None:
                anm_io._write_atomic(path, original)
            elif os.path.isfile(filesystem_path(path)):
                os.unlink(filesystem_path(path))
            try:
                retained = _retain_previous(previous_dir, mdl_path, row)
            except (ValueError, RuntimeError, OSError):
                retained = None
            if retained is not None:
                success.append(retained)
                recoveries.append({'route_recovery': 'animation_previous',
                                   'object': row['sequence'] + ': ' + str(error)})
                continue
            recoveries.append({'route_recovery': 'animation_retained',
                               'object': row['sequence'] + ': ' + str(error)})
    if success:
        text = merge_sequences(text, success)
        with open(filesystem_path(mdl_path), 'wb') as handle:
            handle.write(text.encode(encoding))
    return success
