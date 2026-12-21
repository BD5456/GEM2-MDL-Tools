# -*- coding: utf-8 -*-
"""GEM/GOH EANM animation import and export.

The Blender armature used by this add-on is an editable, right-handed bone rig,
while the MDL bind matrices kept in ``gem2_world_mats`` retain GEM's mirrored
matrix signs.  ANM keys therefore cannot be assigned directly to
``PoseBone.matrix_basis``.  Import reconstructs the complete GEM pose, derives
its bind-pose deformation delta, conjugates it from engine world through the
MDL mesh-parent ancestor into Blender/PLY model space, and applies it to the
Blender rest bones. Export performs the exact inverse mapping.
"""

import base64
import bisect
import hashlib
import json
import math
import os
import struct

from mathutils import Matrix, Quaternion, Vector

try:
    from .anm_engine_compat import require_frm2_unit_scale
    from .i18n import _
except ImportError:  # Support the module's standalone diagnostic import.
    from anm_engine_compat import require_frm2_unit_scale
    from i18n import _


B_POSITION = 0x0001
B_ORIENTATION = 0x0002
B_MIRRORED = 0x0004
B_VISIBLE_ON = 0x0008
B_VISIBLE_OFF = 0x0010
B_MESH = 0x0020
B_SCALE = 0x0040
KNOWN_FLAGS = (B_POSITION | B_ORIENTATION | B_MIRRORED |
               B_VISIBLE_ON | B_VISIBLE_OFF | B_MESH | B_SCALE)
MAX_FILE_SIZE = 512 * 1024 * 1024
MAX_DECLARED_FRAMES = 65536
# FRM2 stores uint16 frame numbers. There is no additional 20,000-frame
# restriction on a valid clip; import/export may use the complete format range.
MAX_BAKED_FRAMES = MAX_DECLARED_FRAMES
MAX_BONES = 255
MAX_BONE_NAME_SIZE = 4096
MAX_MESH_CHUNK_SIZE = 64 * 1024 * 1024
MAX_PORTABLE_SOURCE_KEYS_SIZE = 64 * 1024 * 1024
REST_MATRIX_EPSILON = 1e-4
REFLECT_Z_3 = Matrix(((1.0, 0.0, 0.0),
                      (0.0, 1.0, 0.0),
                      (0.0, 0.0, -1.0)))


class _Reader:
    def __init__(self, data, path):
        self.data = data
        self.path = path
        self.pos = 0

    def _need(self, size, label):
        if size < 0 or self.pos + size > len(self.data):
            raise ValueError(_('anm.codec.truncated', file=os.path.basename(self.path),
                               field=label, offset=hex(self.pos)))

    def read(self, size, label='data'):
        self._need(size, label)
        value = self.data[self.pos:self.pos + size]
        self.pos += size
        return value

    def peek(self, size=4):
        return self.data[self.pos:self.pos + size]

    def tag(self, expected=None):
        value = self.read(4, 'FourCC')
        if expected is not None and value != expected:
            raise ValueError(_('anm.codec.tag', expected=repr(expected), actual=repr(value),
                               offset=hex(self.pos - 4)))
        return value

    def u8(self):
        return self.read(1, 'uint8')[0]

    def u16(self):
        return struct.unpack('<H', self.read(2, 'uint16'))[0]

    def u32(self):
        return struct.unpack('<I', self.read(4, 'uint32'))[0]

    def f32x3(self):
        values = struct.unpack('<3f', self.read(12, 'float3'))
        _require_finite(values, 'float3')
        return values


def _require_finite(values, label):
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError(_('anm.codec.nonfinite', field=label))


def _quat_from_xyz(value):
    _require_finite(value, 'ANM quaternion XYZ')
    x, y, z = (float(value[0]), float(value[1]), float(value[2]))
    w2 = 1.0 - x * x - y * y - z * z
    if w2 < -1e-3:
        raise ValueError(_('anm.codec.quaternion_xyz', value=repr(value)))
    q = Quaternion((math.sqrt(max(0.0, w2)), x, y, z))
    if q.magnitude < 1e-12:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    q.normalize()
    return q


def _negated_quaternion(q):
    return Quaternion((-q.w, -q.x, -q.y, -q.z))


def _compose_local_matrix(pos=None, orient=None, scale=None, mirrored=False):
    if pos is not None:
        _require_finite(pos, 'ANM position')
    if orient is not None:
        _require_finite(orient, 'ANM quaternion')
    if scale is not None:
        _require_finite(scale, 'ANM scale')
    q = orient.copy() if orient is not None else Quaternion((1.0, 0.0, 0.0, 0.0))
    if q.magnitude < 1e-12:
        raise ValueError(_('anm.codec.quaternion_zero'))
    q.normalize()
    sx, sy, sz = scale if scale is not None else (1.0, 1.0, 1.0)
    if mirrored:
        sz = -sz
    stretch = Matrix.Diagonal((float(sx), float(sy), float(sz), 1.0))
    matrix = q.to_matrix().to_4x4() @ stretch
    if pos is not None:
        matrix.translation = Vector(pos)
    return matrix


def _matrix_to_components(matrix, tolerance=2e-4):
    """Return GEM position, quaternion, positive scale and mirror sign."""
    _require_finite((matrix[row][column]
                     for row in range(4) for column in range(4)),
                    'ANM matrix')
    linear = matrix.to_3x3()
    columns = [linear.col[i].copy() for i in range(3)]
    scale = Vector((columns[0].length, columns[1].length, columns[2].length))
    if min(scale) < 1e-8:
        raise ValueError(_('anm.codec.zero_scale'))
    ortho = Matrix((columns[0] / scale.x,
                    columns[1] / scale.y,
                    columns[2] / scale.z)).transposed()
    mirrored = ortho.determinant() < 0.0
    rotation = ortho @ REFLECT_Z_3 if mirrored else ortho
    check = rotation.transposed() @ rotation
    error = max(abs(float(check[r][c]) - (1.0 if r == c else 0.0))
                for r in range(3) for c in range(3))
    if error > tolerance or rotation.determinant() < 0.0:
        raise ValueError(_('anm.codec.shear', error='%.6g' % error))
    q = rotation.to_quaternion()
    q.normalize()
    if q.w < 0.0:
        q = _negated_quaternion(q)
    return (matrix.translation.copy(), q, scale, mirrored)


def _native_local_from_components(rest_local, values):
    """Apply native sparse components without decomposing an authored MDL shear.

    An orientation key replaces the MDL axes, so their orthogonality is not a
    prerequisite for importing it. Position-only tracks retain the original
    axes (including shear); scale-only tracks resize those same axes. This is
    deliberately separate from the strict TRS check used to encode new keys.
    """
    position = values['pos'] if values['pos'] is not None else rest_local.translation
    linear = rest_local.to_3x3()
    scales = Vector(tuple(linear.col[index].length for index in range(3)))
    if min(scales) < 1e-8:
        raise ValueError(_('anm.codec.zero_scale'))
    rest_mirrored = linear.determinant() < 0.0
    mirrored = values['mirrored'] if values['mirrored'] is not None else rest_mirrored
    if values['rot'] is not None:
        scale = values['scale'] if values['scale'] is not None else scales
        return _compose_local_matrix(position, values['rot'], scale, bool(mirrored))
    result = rest_local.copy()
    if values['scale'] is not None:
        for index in range(3):
            factor = values['scale'][index] / scales[index]
            for row in range(3):
                result[row][index] *= factor
    if bool(mirrored) != rest_mirrored:
        for row in range(3):
            result[row][2] = -result[row][2]
    result.translation = position
    return result


def _row43_matrix(values):
    rows = (values[0:3], values[3:6], values[6:9], values[9:12])
    return Matrix(((rows[0][0], rows[1][0], rows[2][0], rows[3][0]),
                   (rows[0][1], rows[1][1], rows[2][1], rows[3][1]),
                   (rows[0][2], rows[1][2], rows[2][2], rows[3][2]),
                   (0.0, 0.0, 0.0, 1.0)))


class AnmKey:
    __slots__ = ('bone', 'flags', 'pos', 'orient', 'scale', 'mesh', 'mesh_size', 'native_matrix')

    def __init__(self, bone, flags, pos=None, orient=None, scale=None,
                 mesh=None, mesh_size=0, native_matrix=None):
        self.bone = bone
        self.flags = int(flags)
        self.pos = pos
        self.orient = orient
        self.scale = scale
        self.mesh = mesh
        self.mesh_size = int(mesh_size)
        self.native_matrix = native_matrix

    def local_matrix(self):
        q = _quat_from_xyz(self.orient) if self.orient is not None else None
        return _compose_local_matrix(self.pos, q, self.scale,
                                     bool(self.flags & B_MIRRORED))


class AnmFrame:
    __slots__ = ('frame_no', 'keys')

    def __init__(self, frame_no, keys):
        self.frame_no = int(frame_no)
        self.keys = keys

    def key_of(self, bone):
        for key in self.keys:
            if key.bone == bone:
                return key
        folded = bone.casefold()
        for key in self.keys:
            if key.bone.casefold() == folded:
                return key
        return None


class AnmData:
    """Strict EANM parser with evaluated sparse local tracks."""

    def __init__(self, path, raw_bytes=None):
        self.path = os.path.abspath(path)
        if raw_bytes is None:
            with open(self.path, 'rb') as handle:
                raw_bytes = handle.read()
        self.raw_bytes = bytes(raw_bytes)
        self.source_sha256 = hashlib.sha256(self.raw_bytes).hexdigest()
        self.version = (0, 0)
        self.version_u32 = 0
        self.frame_max = 0
        self.bones = []
        self.frames = {}
        self.comment = ''
        self.comment_bytes = b''
        self.frame_format = ''
        self._tracks_cache = None
        self._parse()

    def _parse(self):
        reader = _Reader(self.raw_bytes, self.path)
        reader.tag(b'EANM')
        version_bytes = reader.read(4, 'version')
        self.version = struct.unpack('<HH', version_bytes)
        self.version_u32 = struct.unpack('<I', version_bytes)[0]
        reader.tag(b'FRMS')
        frame_count = reader.u32()
        if frame_count == 0:
            raise ValueError(_('anm.codec.frame_count', count=frame_count))
        if frame_count > MAX_DECLARED_FRAMES:
            raise ValueError(_('anm.codec.frame_count', count=frame_count))
        self.frame_max = frame_count - 1

        comments = []
        while reader.peek() == b'CMNT':
            reader.tag(b'CMNT')
            size = reader.u16()
            payload = reader.read(size, 'CMNT text')
            comments.append(payload)
        self.comment_bytes = b''.join(comments)
        self.comment = self.comment_bytes.decode('latin-1', 'replace')

        reader.tag(b'BMAP')
        bone_count = reader.u32()
        if bone_count > MAX_BONES:
            raise ValueError(_('anm.codec.bone_count', count=bone_count))
        for _bone in range(bone_count):
            size = reader.u32()
            if size == 0 or size > MAX_BONE_NAME_SIZE:
                raise ValueError(_('anm.codec.bone_name_size', count=size))
            self.bones.append(reader.read(size, 'bone name').decode('latin-1'))
        folded_names = [name.casefold() for name in self.bones]
        if len(set(folded_names)) != len(folded_names):
            raise ValueError(_('anm.codec.duplicate_bones', field='BMAP'))

        next_tag = reader.peek()
        if not next_tag and not self.bones:
            # Native GOH contains an intentional empty-animation placeholder.
            self.frame_format = 'EMPTY'
        elif next_tag == b'FRM2':
            self.frame_format = 'FRM2'
            self._parse_frm2(reader)
        elif next_tag == b'FRMN':
            self.frame_format = 'FRMN'
            self._parse_frmn(reader)
        elif next_tag == b'FRM3':
            raise ValueError(_('anm.codec.unsupported_format', format='FRM3', file=self.path))
        else:
            raise ValueError(_('anm.codec.unknown_chunk', chunk=repr(next_tag),
                               offset=hex(reader.pos)))
        if reader.pos != len(reader.data):
            raise ValueError(_('anm.codec.trailing', offset=hex(reader.pos)))
        if self.frame_format != 'EMPTY' and not self.frames:
            raise ValueError(_('anm.codec.no_frames', file=self.path))

    def _store_frame(self, frame_no, keys):
        if frame_no > self.frame_max:
            raise ValueError(_('anm.codec.frame_outside', frame=frame_no, maximum=self.frame_max))
        if frame_no in self.frames:
            raise ValueError(_('anm.codec.duplicate_frame', frame=frame_no))
        seen = set()
        for key in keys:
            folded = key.bone.casefold()
            if folded in seen:
                raise ValueError(_('anm.codec.duplicate_key', frame=frame_no, bone=key.bone))
            seen.add(folded)
        self.frames[frame_no] = AnmFrame(frame_no, keys)

    def _parse_frm2(self, reader):
        while reader.pos < len(reader.data):
            reader.tag(b'FRM2')
            frame_no = reader.u16()
            key_count = reader.u8()
            keys = []
            for _key in range(key_count):
                bone_index = reader.u8()
                if bone_index >= len(self.bones):
                    raise ValueError(_('anm.codec.bone_index', format='FRM2', index=bone_index))
                flags = reader.u16()
                unknown = flags & ~KNOWN_FLAGS
                if unknown:
                    raise ValueError(_('anm.codec.flags', value=hex(flags)))
                pos = reader.f32x3() if flags & B_POSITION else None
                orient = reader.f32x3() if flags & B_ORIENTATION else None
                scale = reader.f32x3() if flags & B_SCALE else None
                mesh = None
                mesh_size = 0
                if flags & B_MESH:
                    mesh_size = reader.u32()
                    mesh = reader.read(mesh_size, 'mesh animation')
                keys.append(AnmKey(self.bones[bone_index], flags, pos, orient,
                                   scale, mesh, mesh_size))
            self._store_frame(frame_no, keys)

    def _parse_frmn(self, reader):
        while reader.pos < len(reader.data):
            reader.tag(b'FRMN')
            frame_no = reader.u32()
            keys = []
            while reader.pos < len(reader.data) and reader.peek() != b'FRMN':
                reader.tag(b'BONE')
                bone_index = reader.u32()
                if bone_index >= len(self.bones):
                    raise ValueError(_('anm.codec.bone_index', format='FRMN', index=bone_index))
                matrix = None
                matrix_values = None
                visible = None
                mesh = None
                seen_chunks = set()
                while reader.pos < len(reader.data):
                    tag = reader.peek()
                    if tag in (b'BONE', b'FRMN'):
                        break
                    if tag not in (b'MATR', b'VISI', b'MESH'):
                        raise ValueError(_('anm.codec.unknown_chunk', chunk=repr(tag),
                                           offset=hex(reader.pos)))
                    if tag in seen_chunks:
                        raise ValueError(_('anm.codec.duplicate_chunk', chunk=repr(tag),
                                           offset=hex(reader.pos)))
                    seen_chunks.add(tag)
                    if tag == b'MATR':
                        reader.tag(b'MATR')
                        values = struct.unpack('<12f', reader.read(48, 'MATR'))
                        matrix_values = values
                        _require_finite(values, 'FRMN MATR')
                        matrix = _row43_matrix(values)
                    elif tag == b'VISI':
                        reader.tag(b'VISI')
                        visible_value = reader.u32()
                        if visible_value not in (0, 1):
                            raise ValueError(_('anm.codec.visibility'))
                        visible = bool(visible_value)
                    else:
                        reader.tag(b'MESH')
                        mesh_size = reader.u32()
                        mesh = reader.read(mesh_size, 'MESH')
                if not seen_chunks:
                    raise ValueError(_('anm.codec.empty_bone'))
                flags = 0
                pos = orient = scale = None
                if matrix is not None:
                    pos_v, q, scale_v, mirrored = _matrix_to_components(matrix)
                    pos = tuple(pos_v)
                    orient = (q.x, q.y, q.z)
                    flags |= B_POSITION | B_ORIENTATION
                    if mirrored:
                        flags |= B_MIRRORED
                    if max(abs(float(v) - 1.0) for v in scale_v) > 1e-5:
                        flags |= B_SCALE
                        scale = tuple(scale_v)
                if visible is not None:
                    flags |= B_VISIBLE_ON if visible else B_VISIBLE_OFF
                if mesh is not None:
                    flags |= B_MESH
                keys.append(AnmKey(self.bones[bone_index], flags, pos, orient,
                                   scale, mesh, len(mesh) if mesh else 0, matrix_values))
            self._store_frame(frame_no, keys)

    def _tracks(self):
        if self._tracks_cache is not None:
            return self._tracks_cache
        tracks = {bone: {'pos': [], 'rot': [], 'scale': [],
                         'mirror': [], 'visibility': []}
                  for bone in self.bones}
        for frame_no in sorted(self.frames):
            for key in self.frames[frame_no].keys:
                track = tracks[key.bone]
                if key.pos is not None:
                    track['pos'].append((frame_no, Vector(key.pos)))
                if key.orient is not None:
                    track['rot'].append((frame_no, _quat_from_xyz(key.orient)))
                if key.scale is not None:
                    track['scale'].append((frame_no, Vector(key.scale)))
                # Native invariant: every transform key repeats its current
                # matrix sign. Across all 1,592 GOH FRM2 files, mirrored
                # position/orientation-only keys are 0x05/0x06, and no bone
                # track mixes sign states. Visibility-only keys do not update it.
                if key.flags & (B_POSITION | B_ORIENTATION | B_SCALE |
                                B_MIRRORED):
                    track['mirror'].append((frame_no,
                                            bool(key.flags & B_MIRRORED)))
                if key.flags & B_VISIBLE_ON:
                    track['visibility'].append((frame_no, True))
                elif key.flags & B_VISIBLE_OFF:
                    track['visibility'].append((frame_no, False))
        self._tracks_cache = tracks
        return tracks

    @staticmethod
    def _sample(track, frame_no, quaternion=False, step=False):
        if not track:
            return None
        frames = [item[0] for item in track]
        index = bisect.bisect_left(frames, frame_no)
        if index < len(track) and frames[index] == frame_no:
            value = track[index][1]
            return value.copy() if hasattr(value, 'copy') else value
        if index == 0:
            value = track[0][1]
            return value.copy() if hasattr(value, 'copy') else value
        if index >= len(track) or step:
            value = track[index - 1][1]
            return value.copy() if hasattr(value, 'copy') else value
        frame_a, value_a = track[index - 1]
        frame_b, value_b = track[index]
        factor = float(frame_no - frame_a) / float(frame_b - frame_a)
        if quaternion:
            return value_a.slerp(value_b, factor)
        return value_a.lerp(value_b, factor)

    def evaluated_components(self, frame_no):
        """Evaluate sparse tracks at a declared frame using linear/slerp keys."""
        frame_no = max(0.0, min(float(frame_no), float(self.frame_max)))
        result = {}
        for bone, track in self._tracks().items():
            if not any(track.values()):
                continue
            result[bone] = {
                'pos': self._sample(track['pos'], frame_no),
                'rot': self._sample(track['rot'], frame_no, quaternion=True),
                'scale': self._sample(track['scale'], frame_no),
                'mirrored': self._sample(track['mirror'], frame_no, step=True),
                'visible': self._sample(track['visibility'], frame_no, step=True),
            }
        return result

    def frame_local_matrices(self, frame_no, base_frame=0):
        del base_frame
        matrices = {}
        for bone, values in self.evaluated_components(frame_no).items():
            matrices[bone] = _compose_local_matrix(
                values['pos'], values['rot'], values['scale'],
                bool(values['mirrored']))
        return matrices

    def _stream(self):
        """Compatibility view: evaluated state at stored FRM frame numbers."""
        stream = {}
        for frame_no in sorted(self.frames):
            state = {}
            for bone, values in self.evaluated_components(frame_no).items():
                q = values['rot']
                orient = (q.x, q.y, q.z) if q is not None else None
                scale = tuple(values['scale']) if values['scale'] is not None else None
                pos = tuple(values['pos']) if values['pos'] is not None else None
                state[bone] = (pos, orient, scale)
            stream[frame_no] = state
        return stream

    def __repr__(self):
        return '<AnmData %s v%s %s bones=%d frames=%d max=%d>' % (
            os.path.basename(self.path), self.version, self.frame_format,
            len(self.bones), len(self.frames), self.frame_max)


# -----------------------------------------------------------------------------
# Blender bind/pose conversion
# -----------------------------------------------------------------------------


def _casefold_map(names, label):
    result = {}
    for name in names:
        folded = name.casefold()
        if folded in result and result[folded] != name:
            raise ValueError(_('anm.codec.duplicate_bones', field=label + ': ' +
                               result[folded] + ' / ' + name))
        result[folded] = name
    return result


def _engine_world_metadata(arm):
    """Parse every stored MDL world matrix, including non-Blender helpers."""
    raw = arm.get('gem2_world_mats')
    if not raw:
        raise ValueError(_('anm.codec.missing_metadata', field='gem2_world_mats'))
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(_('anm.codec.metadata', field='gem2_world_mats')) from error
    else:
        try:
            payload = raw.to_dict()
        except AttributeError:
            try:
                payload = dict(raw)
            except (TypeError, ValueError) as error:
                raise ValueError(_('anm.codec.metadata', field='gem2_world_mats')) from error
    if not hasattr(payload, 'items'):
        raise ValueError(_('anm.codec.metadata', field='gem2_world_mats'))
    result = {}
    folded = set()
    for source_name, values in payload.items():
        if not isinstance(source_name, str) or not source_name:
            raise ValueError(_('anm.codec.bone_name', field='gem2_world_mats'))
        key = source_name.casefold()
        if key in folded:
            raise ValueError(_('anm.codec.duplicate_bones', field='gem2_world_mats: ' + source_name))
        folded.add(key)
        try:
            matrix = Matrix(values)
        except (TypeError, ValueError) as error:
            raise ValueError(_('anm.codec.matrix', bone=source_name)) from error
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError(_('anm.codec.matrix', bone=source_name))
        _require_finite((matrix[row][column]
                         for row in range(4) for column in range(4)),
                        'gem2_world_mats[%s]' % source_name)
        if abs(float(matrix.to_3x3().determinant())) < 1e-8:
            raise ValueError(_('anm.codec.singular_matrix', bone=source_name))
        result[source_name] = matrix
    return result


def _engine_rest_worlds(arm):
    payload = _engine_world_metadata(arm)
    from .native_rig_contract import renamed_bones, animation_rest_frames, RIG_KEY
    if (arm.get(RIG_KEY) or arm.get('gem2_human_rest_display_rest')
            or arm.get('mowas2_frame0_rest')):
        # Use precisely the bind written by MDL, including both human display
        # conventions, renames and new sockets. The legacy Y mirror must never
        # become an extra rest edit when an aligned character previews an ANM.
        return animation_rest_frames(arm)[0]
    names = renamed_bones(arm)
    actual = _casefold_map((bone.name for bone in arm.data.bones), 'Blender armature')
    result = {}
    for source_name, matrix in payload.items():
        target_name = actual.get(names.get(source_name, source_name).casefold())
        if target_name is not None:
            result[target_name] = matrix.copy()
    if not result:
        raise ValueError(_('anm.codec.no_matching_bones'))
    return result


def _model_to_engine_bridge(arm):
    """Return the MDL ancestor transform from PLY/model space to engine world.

    Skinned PLY coordinates exclude the VolumeView node's local attachment, but
    its ancestors still act on both mesh and skeleton in GEM. A root-level mesh
    parent therefore has an identity bridge even when its own local transform is
    non-identity: that local attachment has already been removed from the PLY.
    Human MDLs normally return the mirrored ``basis`` ancestor here; omitting it
    makes left weights rotate around right-side pivots.
    """
    # Complete native folders place PLYs, rigid parts and their one shared rig
    # in raw MDL world space. Their optional Blender display-root reflection is
    # already common to mesh and armature object matrices. Applying the PLY
    # ancestor bridge here a second time rotates weighted vertices around the
    # opposite-side pivots, although a self-inverse bone roundtrip looks fine.
    if (arm.get('gem2_vehicle_dir')
            and not arm.get('gem2_human_rest_display_rest')):
        return Matrix.Identity(4)
    mesh_parent = arm.get('gem2_mesh_parent')
    if mesh_parent is None or mesh_parent == '':
        return Matrix.Identity(4)
    if not isinstance(mesh_parent, str):
        raise ValueError(_('anm.codec.metadata', field='gem2_mesh_parent'))
    raw_parents = arm.get('gem2_parents')
    if not raw_parents:
        raise ValueError(_('anm.codec.missing_metadata', field='gem2_parents (mesh-parent)'))
    if isinstance(raw_parents, str):
        try:
            parents = json.loads(raw_parents)
        except (TypeError, ValueError) as error:
            raise ValueError(_('anm.codec.metadata', field='gem2_parents')) from error
    else:
        try:
            parents = raw_parents.to_dict()
        except AttributeError:
            try:
                parents = dict(raw_parents)
            except (TypeError, ValueError) as error:
                raise ValueError(_('anm.codec.metadata', field='gem2_parents')) from error
    if not hasattr(parents, 'items'):
        raise ValueError(_('anm.codec.metadata', field='gem2_parents'))

    all_world = _engine_world_metadata(arm)
    world_names = _casefold_map(all_world.keys(), 'gem2_world_mats')
    mesh_key = mesh_parent.casefold()
    if mesh_key not in world_names:
        raise ValueError(_('anm.codec.unknown_bone', bone=mesh_parent, field='gem2_world_mats'))

    parent_lookup = {}
    for child, parent in parents.items():
        if (not isinstance(child, str) or not child or
                not isinstance(parent, str)):
            raise ValueError(_('anm.codec.bone_name', field='gem2_parents'))
        folded = child.casefold()
        if folded in parent_lookup:
            raise ValueError(_('anm.codec.duplicate_bones', field='gem2_parents: ' + child))
        parent_lookup[folded] = parent
    if mesh_key not in parent_lookup:
        raise ValueError(_('anm.codec.unknown_bone', bone=mesh_parent, field='gem2_parents'))

    # Validate the complete declared ancestor chain and reject stale/cyclic
    # metadata. Only the immediate parent's absolute world matrix is the bridge.
    seen = set()
    current = mesh_key
    immediate_ancestor = None
    while True:
        if current in seen:
            raise ValueError(_('anm.codec.cycle', bone=mesh_parent))
        seen.add(current)
        if current not in parent_lookup:
            raise ValueError(_('anm.codec.unknown_bone', bone=world_names.get(current, current),
                               field='gem2_parents'))
        parent = parent_lookup[current]
        if not parent:
            break
        parent_name = world_names.get(parent.casefold())
        if parent_name is None:
            raise ValueError(_('anm.codec.unknown_bone', bone=parent, field='gem2_world_mats'))
        if immediate_ancestor is None:
            immediate_ancestor = parent_name
        current = parent_name.casefold()
    if immediate_ancestor is None:
        return Matrix.Identity(4)
    return all_world[immediate_ancestor].copy()


def _engine_rest_locals(arm, engine_world):
    result = {}
    for name, world in engine_world.items():
        bone = arm.data.bones.get(name)
        parent_name = bone.parent.name if bone and bone.parent else None
        if parent_name in engine_world:
            result[name] = engine_world[parent_name].inverted() @ world
        else:
            result[name] = world.copy()
    return result


def _orientation_bones_from_action(action):
    raw = action.get('gem2_anm_orientation_bones_json') if action is not None else None
    if raw is None:
        return None
    try:
        names = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(_('anm.codec.metadata', field='gem2_anm_orientation_bones_json')) from exc
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError(_('anm.codec.metadata', field='gem2_anm_orientation_bones_json'))
    return names


def _bone_has_bound_weights(arm, name):
    """Do not normalize a native affine bind used to deform actual vertices."""
    for scene in arm.users_scene:
        for obj in scene.objects:
            if obj.type != 'MESH':
                continue
            group = obj.vertex_groups.get(name)
            if group is None:
                continue
            if not (obj.parent == arm or any(mod.type == 'ARMATURE' and mod.object == arm
                                             for mod in obj.modifiers)):
                continue
            if any(weight.group == group.index and weight.weight > 0
                   for vertex in obj.data.vertices for weight in vertex.groups):
                return True
    return False


def _animation_bind_context(arm, orientation_bones=None):
    """Build immutable rest/space data once for multi-frame import or export."""
    engine_rest = _engine_rest_worlds(arm)
    engine_local = _engine_rest_locals(arm, engine_rest)
    reference = {name: matrix.copy() for name, matrix in engine_rest.items()}
    if orientation_bones is None:
        animation_data = arm.animation_data
        active_action = animation_data.action if animation_data is not None else None
        orientation_bones = _orientation_bones_from_action(active_action)
        if orientation_bones is None and active_action is None:
            raw = arm.get('gem2_anm_preview_orientation_bones_json', '[]')
            orientation_bones = json.loads(raw)
    from .native_rig_contract import renamed_bones
    names = renamed_bones(arm)
    oriented = {names.get(name, name).casefold() for name in (orientation_bones or [])}
    for name, local in engine_local.items():
        bone = arm.data.bones[name]
        if name.casefold() not in oriented or bone.children:
            continue
        try:
            _matrix_to_components(local)
            continue
        except ValueError:
            if _bone_has_bound_weights(arm, name):
                continue
        # Native leaf sockets can have affine MDL axes that a rotation key
        # replaces completely. Their Blender display rest is orthonormal;
        # using the raw shear as its inverse would invent a sheared pose basis.
        # Normalize only this animation reference, never MDL metadata or a
        # weighted bind. The inverse collector uses the same reference.
        position, rotation, scale, mirrored = _matrix_to_components(local, tolerance=float('inf'))
        local_reference = _compose_local_matrix(position, rotation, scale, mirrored)
        parent = bone.parent.name if bone.parent else None
        reference[name] = (engine_rest[parent] @ local_reference
                           if parent in engine_rest else local_reference)
    return {
        'engine_rest': engine_rest,
        'engine_reference': reference,
        'engine_local': engine_local,
        'model_to_engine': _model_to_engine_bridge(arm),
        'parent_of': {
            bone.name: bone.parent.name if bone.parent else None
            for bone in arm.data.bones
        },
    }


def _active_scene_for_arm(arm):
    """Return the active scene that owns *arm*, or reject an ambiguous call.

    ANM import/export evaluates pose constraints and advances a Blender scene
    timeline.  The low-level API accepts an explicit armature, so silently
    using ``bpy.context.scene`` when that armature belongs to another scene can
    bake the wrong frame state and leave the active scene modified.  Callers
    that need to work on another scene must make it active first.
    """
    import bpy

    context = getattr(bpy, 'context', None)
    scene = getattr(context, 'scene', None)
    if scene is not None:
        try:
            if not any(candidate is arm for candidate in scene.objects):
                raise RuntimeError(_('anm.codec.active_scene'))
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            raise RuntimeError(_('anm.codec.active_scene'))
        view_objects = getattr(getattr(context, 'view_layer', None), 'objects', None)
        if view_objects is None or not any(candidate is arm for candidate in view_objects):
            raise RuntimeError(_('anm.codec.active_layer'))
        return scene
    raise RuntimeError(_('anm.codec.active_scene'))


def _match_anm_bones(arm, anm):
    from .native_rig_contract import renamed_bones
    names = renamed_bones(arm)
    actual = _casefold_map((bone.name for bone in arm.data.bones), 'Blender armature')
    matches = {}
    missing = []
    for source_name in anm.bones:
        target_name = actual.get(names.get(source_name, source_name).casefold())
        if target_name is None:
            missing.append(source_name)
        else:
            matches[source_name] = target_name
    return matches, missing


def _pose_bases_for_frame(arm, anm, frame_no, bind_context=None):
    """Map a GEM pose onto Blender rest bones without changing their rest pose."""
    context = bind_context or _animation_bind_context(arm, _source_orientation_bones(anm))
    engine_rest = context['engine_rest']
    engine_local = context['engine_local']
    matches, missing = _match_anm_bones(arm, anm)
    values_by_source = anm.evaluated_components(frame_no)

    pose_local = {name: matrix.copy() for name, matrix in engine_local.items()}
    animated = set()
    for source_name, values in values_by_source.items():
        target_name = matches.get(source_name)
        if target_name is None or target_name not in pose_local:
            continue
        animated.add(target_name)
        if all(values[key] is None for key in ('pos', 'rot', 'scale', 'mirrored')):
            # Native helper/item tracks can control visibility alone. They do
            # not replace their MDL matrix, which may include authored stretch
            # or shear unrelated to skeletal animation.
            continue
        pose_local[target_name] = _native_local_from_components(
            engine_local[target_name], values)

    parent_of = context['parent_of']
    engine_pose = {}

    def resolve(name, visiting=None):
        if name in engine_pose:
            return engine_pose[name]
        if visiting is None:
            visiting = set()
        if name in visiting:
            raise ValueError(_('anm.codec.cycle', bone=name))
        visiting.add(name)
        parent_name = parent_of.get(name)
        if parent_name in pose_local:
            world = resolve(parent_name, visiting) @ pose_local[name]
        else:
            world = pose_local[name].copy()
        visiting.remove(name)
        engine_pose[name] = world
        return world

    for name in pose_local:
        resolve(name)

    model_to_engine = context['model_to_engine']
    engine_to_model = model_to_engine.inverted()
    desired = {}
    for name, gem_pose in engine_pose.items():
        bone = arm.data.bones.get(name)
        if bone is None:
            continue
        engine_delta = gem_pose @ context['engine_reference'][name].inverted()
        model_delta = engine_to_model @ engine_delta @ model_to_engine
        desired[name] = model_delta @ bone.matrix_local

    bases = {}
    for name, target_pose in desired.items():
        bone = arm.data.bones[name]
        if bone.parent and bone.parent.name in desired:
            parent_rest = bone.parent.matrix_local
            rest_relative = parent_rest.inverted() @ bone.matrix_local
            bases[name] = (rest_relative.inverted() @
                           desired[bone.parent.name].inverted() @ target_pose)
        else:
            bases[name] = bone.matrix_local.inverted() @ target_pose
    return bases, animated, missing


def apply_anm_frame(arm, anm, frame_no, reset_others=True):
    """Apply one evaluated ANM frame to an armature pose."""
    if not anm.bones or not anm.frames:
        raise ValueError(_('anm.codec.empty'))
    bases, animated, missing = _pose_bases_for_frame(arm, anm, frame_no)
    if not animated:
        raise ValueError(_('anm.codec.no_matching_animation'))
    arm['gem2_anm_preview_orientation_bones_json'] = json.dumps(
        _source_orientation_bones(anm), ensure_ascii=False)
    applied = 0
    for pose_bone in arm.pose.bones:
        if pose_bone.name in bases and (reset_others or pose_bone.name in animated):
            pose_bone.matrix_basis = bases[pose_bone.name]
            if pose_bone.name in animated:
                applied += 1
        elif reset_others:
            pose_bone.matrix_basis = Matrix.Identity(4)
    return {'applied': applied, 'missing': missing, 'mode': 'bind_delta'}


def _add_fcurve(action, datablock, data_path, index, values, group):
    curve = action.fcurve_ensure_for_datablock(
        datablock, data_path, index=index, group_name=group)
    if curve.keyframe_points:
        raise ValueError(_('anm.codec.duplicate_curve', path=data_path, index=index))
    curve.keyframe_points.add(len(values))
    flat = []
    for frame_no, value in values:
        flat.extend((float(frame_no), float(value)))
    curve.keyframe_points.foreach_set('co', flat)
    for point in curve.keyframe_points:
        point.interpolation = 'LINEAR'
    curve.update()
    return curve


def _action_channelbags(action):
    """Enumerate layered Action storage without the removed flat API."""
    for layer in getattr(action, 'layers', ()):
        for strip in getattr(layer, 'strips', ()):
            yield from getattr(strip, 'channelbags', ())


def _action_all_fcurves(action):
    """Read all slots of layered Actions, or the legacy flat collection."""
    if action is None:
        return []
    bags = list(_action_channelbags(action))
    if bags:
        return [curve for bag in bags for curve in bag.fcurves]
    return list(getattr(action, 'fcurves', ()))


def _action_all_groups(action):
    """Keep group state in the fingerprint on both Action APIs."""
    if action is None:
        return []
    bags = list(_action_channelbags(action))
    if bags:
        return [group for bag in bags for group in bag.groups]
    return list(getattr(action, 'groups', ()))


def _assign_action(animation_data, action):
    """Assign an Action and bind a Blender 4.4+ compatible object slot."""
    animation_data.action = action
    if action is None or not hasattr(animation_data, 'action_slot'):
        return
    suitable = list(getattr(animation_data, 'action_suitable_slots', ()))
    if suitable:
        current = getattr(animation_data, 'action_slot', None)
        if current not in suitable:
            animation_data.action_slot = suitable[0]
    elif list(getattr(action, 'slots', ())):
        raise ValueError(_('anm.codec.slot'))


def _action_fingerprint(action, bone_names=None):
    digest = hashlib.sha256()
    bone_names = bone_names or {}
    prefixes = [('pose.bones[' + json.dumps(name, ensure_ascii=False) + ']',
                 'pose.bones[' + json.dumps(source, ensure_ascii=False) + ']')
                for name, source in bone_names.items() if name != source]

    def native_path(path):
        for current, source in prefixes:
            if path.startswith(current + '.') or path.startswith(current + '['):
                return source + path[len(current):]
        return path

    def group_name(group):
        return bone_names.get(group.name, group.name)
    # Packed native channels are part of a portable imported Action too. Old
    # Actions without these fields keep their existing fingerprint convention.
    if hasattr(action, 'get'):
        for key in ('gem2_anm_transform_bones_json', 'gem2_anm_preserved_keys_json',
                    'gem2_anm_orientation_bones_json'):
            value = action.get(key)
            if value is not None:
                digest.update(key.encode('ascii'))
                digest.update(str(value).encode('utf-8'))
    for slot in getattr(action, 'slots', ()):
        digest.update(slot.identifier.encode('utf-8'))
        digest.update(slot.target_id_type.encode('ascii', 'replace'))
    for attr in ('use_frame_range', 'frame_start', 'frame_end',
                 'frame_range', 'curve_frame_range'):
        if hasattr(action, attr):
            value = getattr(action, attr)
            if not isinstance(value, (bool, int, float, str)):
                value = tuple(value)
            digest.update(attr.encode('ascii'))
            digest.update(repr(value).encode('ascii', 'replace'))
    for group in sorted(_action_all_groups(action), key=group_name):
        digest.update(group_name(group).encode('utf-8'))
        digest.update(bytes((bool(group.mute), bool(group.lock))))
    curves = sorted(_action_all_fcurves(action),
                    key=lambda fc: (native_path(fc.data_path), fc.array_index))
    for curve in curves:
        digest.update(native_path(curve.data_path).encode('utf-8'))
        digest.update(struct.pack('<i', int(curve.array_index)))
        digest.update(curve.extrapolation.encode('ascii', 'replace'))
        digest.update(bytes((bool(curve.mute),)))
        group = getattr(curve, 'group', None)
        digest.update((group_name(group) if group else '').encode('utf-8'))
        for point in curve.keyframe_points:
            digest.update(struct.pack(
                '<6d', float(point.co.x), float(point.co.y),
                float(point.handle_left.x), float(point.handle_left.y),
                float(point.handle_right.x), float(point.handle_right.y)))
            for attr in ('interpolation', 'handle_left_type',
                         'handle_right_type', 'easing', 'amplitude',
                         'back', 'period'):
                digest.update(attr.encode('ascii'))
                digest.update(repr(getattr(point, attr)).encode('ascii', 'replace'))
        for modifier in curve.modifiers:
            digest.update(modifier.type.encode('ascii', 'replace'))
            for prop in modifier.bl_rna.properties:
                if prop.identifier == 'rna_type' or prop.is_readonly:
                    continue
                try:
                    value = getattr(modifier, prop.identifier)
                except Exception:
                    continue
                if isinstance(value, (bool, int, float, str)):
                    digest.update(prop.identifier.encode('ascii', 'replace'))
                    digest.update(repr(value).encode('ascii', 'replace'))
    return digest.hexdigest()


def _action_bone_curve_fingerprints(arm, action):
    """Distinguish authored curves from the rest curves synthesized on import."""
    from types import SimpleNamespace
    from .native_rig_contract import bone_sources
    sources = bone_sources(arm)

    bags = list(_action_channelbags(action))
    slot = getattr(arm.animation_data, 'action_slot', None)
    if bags and slot is not None:
        curves = [curve for bag in bags if bag.slot_handle == slot.handle
                  for curve in bag.fcurves]
    else:
        curves = _action_all_fcurves(action)
    result = {}
    for bone in arm.pose.bones:
        prefix = bone.path_from_id()
        bone_curves = [curve for curve in curves
                       if (curve.data_path.startswith(prefix + '.') or
                           curve.data_path.startswith(prefix + '['))]
        if bone_curves:
            groups = {curve.group.name: curve.group for curve in bone_curves
                      if curve.group is not None}
            proxy = SimpleNamespace(fcurves=bone_curves,
                                    groups=list(groups.values()))
            result[bone.name] = _action_fingerprint(proxy, sources)
    return result


def _bone_bind_fingerprints(arm):
    """Invalidate native-key reuse when the rig's actual bind mapping changes."""
    worlds = _engine_rest_worlds(arm)
    from .native_rig_contract import bone_sources
    sources = bone_sources(arm)
    bridge = [list(row) for row in _model_to_engine_bridge(arm)]
    result = {}

    def resolve(bone):
        if bone.name not in result:
            parent = bone.parent
            payload = {
                'display': [list(row) for row in bone.matrix_local],
                'native': [list(row) for row in worlds[bone.name]] if bone.name in worlds else None,
                'bridge': bridge, 'parent': sources.get(parent.name, parent.name) if parent else None,
                'parent_bind': resolve(parent) if parent else None,
                'inherit': {name: getattr(bone, name, None) for name in
                            ('inherit_scale', 'use_inherit_rotation', 'use_local_location')},
            }
            result[bone.name] = hashlib.sha256(json.dumps(
                payload, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
        return result[bone.name]

    for bone in arm.data.bones:
        resolve(bone)
    return result


def _import_bind_baseline(action):
    raw = action.get('gem2_anm_import_bind_bones_json')
    if raw is None:
        return None
    try:
        baseline = json.loads(raw)
    except (TypeError, ValueError):
        return None  # Optional reuse optimization, never an export prerequisite.
    if (not isinstance(baseline, dict) or
            any(not isinstance(name, str) or not name or not _valid_sha256(value)
                for name, value in baseline.items())):
        return None
    return baseline


def _import_curve_baseline(action):
    """Old or stale comparison metadata means rebake, not refuse to save."""
    try:
        baseline = json.loads(action.get('gem2_anm_import_curve_bones_json', 'null'))
    except (TypeError, ValueError):
        return None
    if (not isinstance(baseline, dict) or
            any(not isinstance(name, str) or not name or not _valid_sha256(value)
                for name, value in baseline.items())):
        return None
    return baseline


def _action_export_bones(arm, action, source_bones, engine_rest, nonrest,
                         visibility):
    """Keep source/authored tracks and evaluated changes, not the entire rig.

    In particular a new arm animation must not inject an unkeyed ``skin``
    locator. Its name may also occur in a separately attached rigid model.
    Explicit rest keys, source tracks, root motion and visibility are retained.
    """
    fingerprints = _action_bone_curve_fingerprints(arm, action)
    names = _casefold_map(engine_rest, 'GEM armature')
    selected = set(nonrest)
    # A visibility-only item/socket channel must not acquire a new rest-pose
    # transform. Its event is serialized separately from baked bone matrices.
    drivers = list(getattr(arm.animation_data, 'drivers', ()))
    for bone in arm.pose.bones:
        prefix = bone.path_from_id()
        if (any(not constraint.mute and constraint.influence > 1e-8
                for constraint in bone.constraints) or
                any(not curve.mute and
                    (curve.data_path.startswith(prefix + '.') or
                     curve.data_path.startswith(prefix + '['))
                    for curve in drivers)):
            # Explicitly driven bones remain authored even for very small
            # changes or a constraint/driver that currently holds a rest pose.
            selected.add(bone.name)
    if source_bones is None:
        selected.update(fingerprints)
    else:
        selected.update(names[name.casefold()] for name in source_bones
                        if name.casefold() in names)
        baseline = _import_curve_baseline(action)
        if baseline is not None:
            from .native_rig_contract import renamed_bones
            renamed = renamed_bones(arm)
            baseline = {renamed.get(name, name): value for name, value in baseline.items()}
        if baseline is None:
            # Older saved Actions have no per-bone import baseline. Preserve
            # their curves conservatively rather than lose an explicit edit.
            selected.update(fingerprints)
        else:
            selected.update(name for name in set(baseline) | set(fingerprints)
                            if fingerprints.get(name) != baseline.get(name))
    result = [name for name in engine_rest if name in selected]
    if not result and not visibility and source_bones is None:
        raise ValueError(_('anm.codec.no_bone_tracks'))
    return result


def import_anm_action(arm, path, action_name=None, frame_step=1):
    """Bake all declared ANM frames into a quaternion Blender Action."""
    import bpy

    scene = _active_scene_for_arm(arm)
    anm = AnmData(path)
    if not anm.bones or not anm.frames:
        raise ValueError(_('anm.codec.empty'))
    step = max(1, int(frame_step))
    sample_count = anm.frame_max // step + 1
    if anm.frame_max % step:
        sample_count += 1
    if sample_count > MAX_BAKED_FRAMES:
        raise ValueError(_('anm.codec.frame_limit', count=sample_count, maximum=MAX_BAKED_FRAMES))
    if action_name is None:
        action_name = os.path.splitext(os.path.basename(path))[0]

    def sampled_frames():
        last = None
        for frame_no in range(0, anm.frame_max + 1, step):
            last = frame_no
            yield frame_no
        if last != anm.frame_max:
            yield anm.frame_max

    bind_context = _animation_bind_context(arm, _source_orientation_bones(anm))
    recorded = {}
    previous_quaternion = {}
    missing_union = set()
    animated_union = set()
    for frame_no in sampled_frames():
        bases, animated, missing = _pose_bases_for_frame(
            arm, anm, frame_no, bind_context=bind_context)
        animated_union.update(animated)
        missing_union.update(missing)
        for name, matrix in bases.items():
            location, rotation, scale = matrix.decompose()
            _require_finite((*location, *rotation, *scale),
                            'Blender Action pose')
            previous = previous_quaternion.get(name)
            if previous is not None and rotation.dot(previous) < 0.0:
                rotation = _negated_quaternion(rotation)
            previous_quaternion[name] = rotation.copy()
            recorded.setdefault(name, []).append(
                (frame_no, location.copy(), rotation.copy(), scale.copy()))
    if not animated_union:
        raise ValueError(_('anm.codec.no_matching_animation'))

    old_scene_state = (scene.frame_start, scene.frame_end,
                       scene.frame_current, scene.frame_subframe)
    had_animation_data = arm.animation_data is not None
    if not had_animation_data:
        arm.animation_data_create()
    animation_data = arm.animation_data
    old_action = animation_data.action
    old_slot = getattr(animation_data, 'action_slot', None)
    old_animation_state = {
        attr: getattr(animation_data, attr)
        for attr in ('use_nla', 'action_blend_type', 'action_influence')
        if hasattr(animation_data, attr)
    }
    old_rotation_modes = {bone.name: bone.rotation_mode
                          for bone in arm.pose.bones}
    action = bpy.data.actions.new(action_name)
    try:
        animation_data.use_nla = False
        animation_data.action_blend_type = 'REPLACE'
        animation_data.action_influence = 1.0
        # Blender 5.2 requires the Action to be assigned before using the
        # datablock-aware FCurve API, which creates and binds its object slot.
        _assign_action(animation_data, action)
        for pose_bone in arm.pose.bones:
            records = recorded.get(pose_bone.name)
            if not records:
                continue
            pose_bone.rotation_mode = 'QUATERNION'
            paths = (pose_bone.path_from_id('location'),
                     pose_bone.path_from_id('rotation_quaternion'),
                     pose_bone.path_from_id('scale'))
            for index in range(3):
                _add_fcurve(action, arm, paths[0], index,
                            [(f, loc[index])
                             for f, loc, _rot, _sca in records],
                            pose_bone.name)
            for index in range(4):
                _add_fcurve(action, arm, paths[1], index,
                            [(f, rot[index])
                             for f, _loc, rot, _sca in records],
                            pose_bone.name)
            for index in range(3):
                _add_fcurve(action, arm, paths[2], index,
                            [(f, sca[index])
                             for f, _loc, _rot, sca in records],
                            pose_bone.name)
        _assign_action(animation_data, action)
        if hasattr(animation_data, 'action_slot') and not animation_data.action_slot:
            raise ValueError(_('anm.codec.slot'))

        action['gem2_anm_source_path'] = anm.path
        action['gem2_anm_source_sha256'] = anm.source_sha256
        action['gem2_anm_source_version'] = int(anm.version_u32)
        action['gem2_anm_source_frame_max'] = int(anm.frame_max)
        action['gem2_anm_source_format'] = anm.frame_format
        action['gem2_anm_comment_b64'] = base64.b64encode(
            anm.comment_bytes).decode('ascii')
        visibility_events = [
            [frame_no, key.bone,
             key.flags & (B_VISIBLE_ON | B_VISIBLE_OFF)]
            for frame_no, frame in sorted(anm.frames.items())
            for key in frame.keys
            if key.flags & (B_VISIBLE_ON | B_VISIBLE_OFF)
        ]
        action['gem2_anm_visibility_json'] = json.dumps(
            visibility_events, ensure_ascii=False, separators=(',', ':'))
        action['gem2_anm_has_mesh'] = any(
            key.flags & B_MESH
            for frame in anm.frames.values() for key in frame.keys)
        action['gem2_anm_bones_json'] = json.dumps(anm.bones,
                                                  ensure_ascii=False)
        action['gem2_anm_missing_json'] = json.dumps(sorted(missing_union),
                                                     ensure_ascii=False)
        action['gem2_anm_transform_bones_json'] = json.dumps(
            _source_transform_bones(anm), ensure_ascii=False)
        action['gem2_anm_orientation_bones_json'] = json.dumps(
            _source_orientation_bones(anm), ensure_ascii=False)
        preserved = _preserved_source_keys(anm)
        packed_keys = _pack_preserved_keys(preserved)
        action['gem2_anm_source_keys_complete'] = packed_keys is not None
        if packed_keys is not None:
            action['gem2_anm_preserved_keys_json'] = packed_keys
        else:
            action['gem2_anm_portability_warning'] = _('anm.warn.portable_limit')
        from .native_rig_contract import bone_sources
        sources = bone_sources(arm)
        action['gem2_anm_import_curve_bones_json'] = json.dumps(
            {sources.get(name, name): value for name, value in
             _action_bone_curve_fingerprints(arm, action).items()}, ensure_ascii=False)
        action['gem2_anm_import_bind_bones_json'] = json.dumps(
            {sources.get(name, name): value for name, value in
             _bone_bind_fingerprints(arm).items()}, ensure_ascii=False)
        action['gem2_anm_import_fingerprint'] = _action_fingerprint(action, sources)
        action.use_fake_user = True
        scene.frame_start = 0
        scene.frame_end = anm.frame_max
        scene.frame_set(0)
    except Exception:
        try:
            for bone_name, rotation_mode in old_rotation_modes.items():
                arm.pose.bones[bone_name].rotation_mode = rotation_mode
            _assign_action(animation_data, old_action)
            if old_action is not None and old_slot is not None:
                animation_data.action_slot = old_slot
            for attr, value in old_animation_state.items():
                setattr(animation_data, attr, value)
            scene.frame_start, scene.frame_end = old_scene_state[:2]
            scene.frame_set(old_scene_state[2], subframe=old_scene_state[3])
        finally:
            # The caller never receives this Action if baking fails.  Even if
            # restoring the old slot or timeline also raises, release the
            # half-imported datablock so a preview batch can recover cleanly.
            try:
                action.use_fake_user = False
                bpy.data.actions.remove(action)
            finally:
                if not had_animation_data:
                    arm.animation_data_clear()
        raise
    return anm, action


# -----------------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------------


def collect_pose_matrices(arm, frame=None, bind_context=None):
    """Collect current Blender pose as absolute GEM parent-local matrices."""
    import bpy

    scene = _active_scene_for_arm(arm)
    if frame is not None:
        scene.frame_set(int(frame))
    bpy.context.view_layer.update()
    context = bind_context or _animation_bind_context(arm)
    engine_rest = context['engine_rest']
    model_to_engine = context['model_to_engine']
    engine_to_model = model_to_engine.inverted()
    engine_pose = {}
    for name, gem_rest in engine_rest.items():
        pose_bone = arm.pose.bones.get(name)
        bone = arm.data.bones.get(name)
        if pose_bone is None or bone is None:
            continue
        model_delta = pose_bone.matrix @ bone.matrix_local.inverted()
        engine_delta = model_to_engine @ model_delta @ engine_to_model
        engine_pose[name] = engine_delta @ context['engine_reference'][name]
    local = {}
    for name, pose_world in engine_pose.items():
        bone = arm.data.bones[name]
        parent_name = bone.parent.name if bone.parent else None
        if parent_name in engine_pose:
            local[name] = engine_pose[parent_name].inverted() @ pose_world
        else:
            local[name] = pose_world.copy()
    return local


def _source_visibility(anm):
    result = {}
    for frame_no, frame in anm.frames.items():
        for key in frame.keys:
            flags = key.flags & (B_VISIBLE_ON | B_VISIBLE_OFF)
            if flags:
                result[(frame_no, key.bone)] = flags
    return result


def _source_transform_bones(anm):
    transformed = {key.bone.casefold() for frame in anm.frames.values()
                   for key in frame.keys if key.flags & (
                       B_POSITION | B_ORIENTATION | B_SCALE | B_MIRRORED)}
    return [name for name in anm.bones if name.casefold() in transformed]


def _source_orientation_bones(anm):
    oriented = {key.bone.casefold() for frame in anm.frames.values()
                for key in frame.keys if key.flags & B_ORIENTATION}
    return [name for name in anm.bones if name.casefold() in oriented]


def _preserved_source_keys(anm, actual_names=None):
    """Keep original sparse keys, not only external sockets and opaque MESH."""
    return {(frame_no, key.bone): key
            for frame_no, frame in anm.frames.items() for key in frame.keys
            if actual_names is None or key.bone.casefold() not in actual_names or key.flags & B_MESH}


def _pack_preserved_keys(keys):
    # Keep large native MESH animations usable without ballooning a .blend.
    # This only limits the portable copy; the actual source is still exported.
    estimate = sum(256 + len(name.encode('utf-8')) +
                   (4 * ((len(key.mesh) + 2) // 3) if key.mesh is not None else 0)
                   for (_frame, name), key in keys.items())
    if estimate > MAX_PORTABLE_SOURCE_KEYS_SIZE:
        return None
    packed = json.dumps([
        [frame, name, key.flags, key.pos, key.orient, key.scale,
         base64.b64encode(key.mesh).decode('ascii') if key.mesh is not None else None,
         key.native_matrix]
        for (frame, name), key in sorted(keys.items())
    ], ensure_ascii=False, separators=(',', ':'))
    return packed if len(packed.encode('utf-8')) <= MAX_PORTABLE_SOURCE_KEYS_SIZE else None


def _unchanged_source_curve_bones(arm, action):
    """Return bones whose native sparse keys need no lossy TRS rebake."""
    baseline = _import_curve_baseline(action)
    if baseline is None or _has_evaluation_overrides(arm):
        return set()
    current = _action_bone_curve_fingerprints(arm, action)
    from .native_rig_contract import renamed_bones
    renamed = renamed_bones(arm)
    baseline = {renamed.get(name, name): value for name, value in baseline.items()}
    unchanged = {name for name, fingerprint in baseline.items()
                 if current.get(name) == fingerprint}
    bind_baseline = _import_bind_baseline(action)
    if bind_baseline is None:
        return set()
    bind_baseline = {renamed.get(name, name): value for name, value in bind_baseline.items()}
    current_bind = _bone_bind_fingerprints(arm)
    unchanged = {name for name in unchanged
                 if current_bind.get(name) == bind_baseline.get(name)}
    # FCurve modifiers are evaluated motion even when a user did not touch the
    # imported key points. Never substitute native data for those results.
    for bone in arm.pose.bones:
        prefix = bone.path_from_id()
        if any(curve.modifiers and (curve.data_path.startswith(prefix + '.') or
                                   curve.data_path.startswith(prefix + '['))
               for curve in _action_all_fcurves(action)):
            unchanged.discard(bone.name)
    return {name.casefold() for name in unchanged}


def _preserved_keys_from_metadata(action, bones, frame_max):
    raw = action.get('gem2_anm_preserved_keys_json')
    if raw is None:
        return None  # An older Action did not pack external source channels.
    try:
        rows = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(_('anm.codec.metadata', field='gem2_anm_preserved_keys_json')) from exc
    if not isinstance(rows, list):
        raise ValueError(_('anm.codec.metadata', field='gem2_anm_preserved_keys_json'))
    names = _casefold_map(bones, 'Action BMAP')
    result = {}
    for row in rows:
        if (not isinstance(row, list) or len(row) not in (7, 8)
                or type(row[0]) is not int or type(row[2]) is not int
                or not isinstance(row[1], str)):
            raise ValueError(_('anm.codec.metadata', field='gem2_anm_preserved_keys_json'))
        frame, name, flags, position, orientation, scale, mesh_b64 = row[:7]
        native_matrix = row[7] if len(row) == 8 else None
        name = names.get(name.casefold())
        if (name is None or not 0 <= frame <= frame_max or flags & ~KNOWN_FLAGS
                or (frame, name) in result):
            raise ValueError(_('anm.codec.key_range', field='gem2_anm_preserved_keys_json'))
        for value, flag in ((position, B_POSITION), (orientation, B_ORIENTATION),
                            (scale, B_SCALE)):
            if bool(flags & flag) != (value is not None):
                raise ValueError(_('anm.codec.key_fields', field='gem2_anm_preserved_keys_json'))
            if value is not None:
                if not isinstance(value, list) or len(value) != 3:
                    raise ValueError(_('anm.codec.float3', field='gem2_anm_preserved_keys_json'))
                try:
                    _require_finite(value, 'gem2_anm_preserved_keys_json')
                except (TypeError, ValueError) as exc:
                    raise ValueError(_('anm.codec.nonfinite', field='gem2_anm_preserved_keys_json')) from exc
        if bool(flags & B_MESH) != (mesh_b64 is not None):
            raise ValueError(_('anm.codec.key_fields', field='MESH'))
        try:
            mesh = base64.b64decode(mesh_b64, validate=True) if mesh_b64 is not None else None
        except (ValueError, TypeError) as exc:
            raise ValueError(_('anm.codec.metadata', field='MESH')) from exc
        if mesh is not None and len(mesh) > 0xffffffff:
            raise ValueError(_('anm.codec.mesh_size'))
        if native_matrix is not None:
            if (not isinstance(native_matrix, list) or len(native_matrix) != 12
                    or not flags & (B_POSITION | B_ORIENTATION)):
                raise ValueError(_('anm.codec.matrix12'))
            _require_finite(native_matrix, 'MATR')
        result[(frame, name)] = AnmKey(name, flags, position, orientation,
                                     scale, mesh, len(mesh) if mesh is not None else 0,
                                     native_matrix)
    return result


def _validate_bone_names(bones, label='BMAP'):
    if not isinstance(bones, (list, tuple)) or not bones:
        raise ValueError(_('anm.codec.bone_names', field=label))
    if len(bones) > MAX_BONES:
        raise ValueError(_('anm.codec.bone_count', count=len(bones)))
    folded = set()
    for name in bones:
        if not isinstance(name, str) or not name:
            raise ValueError(_('anm.codec.bone_name', field=label))
        try:
            encoded = name.encode('latin-1')
        except UnicodeEncodeError as error:
            raise ValueError(_('anm.codec.latin1', field=label, bone=name)) from error
        if len(encoded) > MAX_BONE_NAME_SIZE:
            raise ValueError(_('anm.codec.bone_name_limit', field=label, bone=name,
                               maximum=MAX_BONE_NAME_SIZE))
        key = name.casefold()
        if key in folded:
            raise ValueError(_('anm.codec.duplicate_bones', field=label + ': ' + name))
        folded.add(key)
    return list(bones)


def rewrite_bone_names(raw, names):
    """Rename BMAP labels, retaining original frame/key/visibility bytes."""
    if not names:
        return raw
    reader = _Reader(raw, 'ANM')
    reader.tag(b'EANM')
    reader.read(4, 'version')
    reader.tag(b'FRMS')
    reader.u32()
    while reader.peek() == b'CMNT':
        reader.tag(b'CMNT')
        reader.read(reader.u16(), 'CMNT text')
    reader.tag(b'BMAP')
    count = reader.u32()
    start = reader.pos
    bones = [reader.read(reader.u32(), 'bone name').decode('latin-1') for _ in range(count)]
    updated = [names.get(name, name) for name in bones]
    if updated == bones:
        return raw
    _validate_bone_names(updated)
    labels = bytearray()
    for name in updated:
        encoded = name.encode('latin-1')
        labels += struct.pack('<I', len(encoded)) + encoded
    return raw[:start] + bytes(labels) + raw[reader.pos:]


def _visibility_from_metadata(action, bones, frame_max):
    raw = action.get('gem2_anm_visibility_json', '[]')
    try:
        events = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(_('anm.codec.metadata', field='gem2_anm_visibility_json')) from error
    if not isinstance(events, list):
        raise ValueError(_('anm.codec.metadata', field='gem2_anm_visibility_json'))
    bone_lookup = _casefold_map(bones, 'Action BMAP')
    result = {}
    for event in events:
        if (not isinstance(event, list) or len(event) != 3 or
                not isinstance(event[0], int) or
                not isinstance(event[1], str) or
                not isinstance(event[2], int)):
            raise ValueError(_('anm.codec.metadata', field='gem2_anm_visibility_json'))
        frame_no, bone, flags = event
        matched_bone = bone_lookup.get(bone.casefold())
        if matched_bone is None or not 0 <= frame_no <= frame_max:
            raise ValueError(_('anm.codec.key_range', field='gem2_anm_visibility_json'))
        if (flags not in (B_VISIBLE_ON, B_VISIBLE_OFF) or
                (frame_no, matched_bone) in result):
            raise ValueError(_('anm.codec.key_range', field='gem2_anm_visibility_json'))
        result[(frame_no, matched_bone)] = flags
    return result


def _comment_from_metadata(action):
    raw = action.get('gem2_anm_comment_b64', '')
    if not isinstance(raw, str):
        raise ValueError(_('anm.codec.metadata', field='gem2_anm_comment_b64'))
    try:
        value = base64.b64decode(raw.encode('ascii'), validate=True)
    except (ValueError, UnicodeError) as error:
        raise ValueError(_('anm.codec.metadata', field='gem2_anm_comment_b64')) from error
    if len(value) > 65535:
        raise ValueError(_('anm.codec.comment_size'))
    return value


def _valid_sha256(value):
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _has_evaluation_overrides(arm):
    animation_data = arm.animation_data
    if animation_data is not None:
        if animation_data.drivers:
            return True
        if (getattr(animation_data, 'use_nla', False) and
                any(not track.mute and len(track.strips)
                    for track in animation_data.nla_tracks)):
            return True
        if (getattr(animation_data, 'action_blend_type', 'REPLACE') != 'REPLACE'
                or abs(float(getattr(animation_data,
                                     'action_influence', 1.0)) - 1.0) > 1e-8):
            return True
    for pose_bone in arm.pose.bones:
        for constraint in pose_bone.constraints:
            if (not constraint.mute and
                    float(getattr(constraint, 'influence', 1.0)) > 1e-8):
                return True
    return False


def _write_atomic(path, payload):
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary = path + '.gem2_tmp'
    try:
        with open(temporary, 'wb') as handle:
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _encode_frm2(bones, per_frame, version_u32=0x00060001,
                 comment_bytes=b'', visibility=None, preserved_keys=None):
    bones = _validate_bone_names(bones)
    if not per_frame:
        raise ValueError(_('anm.codec.no_frames', file='FRM2'))
    if min(per_frame) < 0 or max(per_frame) > 65535:
        raise ValueError(_('anm.codec.output_frames'))
    if max(per_frame) + 1 > 0xFFFFFFFF:
        raise ValueError(_('anm.codec.output_frames'))
    visibility = visibility or {}
    preserved_keys = preserved_keys or {}
    bone_index = {name: index for index, name in enumerate(bones)}
    for frame_no, name in set(visibility) | set(preserved_keys):
        if name not in bone_index or frame_no not in per_frame:
            raise ValueError(_('anm.codec.key_range', field='BMAP/FRMS'))

    output = bytearray(b'EANM')
    output += struct.pack('<I', int(version_u32))
    output += b'FRMS' + struct.pack('<I', max(per_frame) + 1)
    if comment_bytes:
        if len(comment_bytes) > 65535:
            raise ValueError(_('anm.codec.comment_size'))
        output += b'CMNT' + struct.pack('<H', len(comment_bytes)) + comment_bytes
    output += b'BMAP' + struct.pack('<I', len(bones))
    for name in bones:
        encoded = name.encode('latin-1')
        output += struct.pack('<I', len(encoded)) + encoded

    for frame_no in sorted(per_frame):
        matrices = per_frame[frame_no]
        unknown = set(matrices) - set(bone_index)
        if unknown:
            raise ValueError(_('anm.codec.unknown_bone', bone=', '.join(sorted(unknown)),
                               field='BMAP (%d)' % frame_no))
        key_names = [name for name in bones if name in matrices
                     or (frame_no, name) in preserved_keys
                     or (frame_no, name) in visibility]
        if len(key_names) > 255:
            raise ValueError(_('anm.codec.keys_per_frame', frame=frame_no))
        output += b'FRM2' + struct.pack('<H', frame_no)
        output += struct.pack('<B', len(key_names))
        for name in key_names:
            native_key = preserved_keys.get((frame_no, name))
            mesh = native_key.mesh if native_key is not None else None
            if name in matrices:
                position, rotation, scale, mirrored = _matrix_to_components(
                    matrices[name])
                # Newly baked FRM2 transforms keep the verified unit-scale
                # contract. Unedited native attachment records are copied,
                # never replaced with invented transforms or stripped fields.
                require_frm2_unit_scale(scale)
                orientation = (rotation.x, rotation.y, rotation.z)
                scale = None
                flags = B_POSITION | B_ORIENTATION
                if mirrored:
                    flags |= B_MIRRORED
                if mesh is not None:
                    flags |= B_MESH
            elif native_key is not None:
                position, orientation, scale = native_key.pos, native_key.orient, native_key.scale
                flags = native_key.flags
            else:
                position = orientation = scale = None
                flags = 0
            visible_flags = int(visibility.get((frame_no, name), 0))
            if (visible_flags & ~(B_VISIBLE_ON | B_VISIBLE_OFF) or
                    visible_flags == (B_VISIBLE_ON | B_VISIBLE_OFF)):
                raise ValueError(_('anm.codec.flags', value=hex(visible_flags)))
            if (frame_no, name) in visibility:
                flags &= ~(B_VISIBLE_ON | B_VISIBLE_OFF)
            flags |= visible_flags
            output += struct.pack('<BH', bone_index[name], flags)
            if flags & B_POSITION:
                output += struct.pack('<3f', *position)
            if flags & B_ORIENTATION:
                output += struct.pack('<3f', *orientation)
            if flags & B_SCALE:
                output += struct.pack('<3f', *scale)
            if flags & B_MESH:
                if mesh is None:
                    raise ValueError(_('anm.codec.missing_mesh'))
                output += struct.pack('<I', len(mesh)) + mesh
    return bytes(output)


def _encode_frmn(bones, per_frame, version_u32=0x00060001,
                 comment_bytes=b'', visibility=None, preserved_keys=None):
    """Retain legacy MATR records instead of inventing unreadable FRM2 scales."""
    bones = _validate_bone_names(bones)
    if not per_frame or min(per_frame) < 0 or max(per_frame) >= MAX_DECLARED_FRAMES:
        raise ValueError(_('anm.codec.output_frames'))
    visibility, preserved_keys = visibility or {}, preserved_keys or {}
    bone_index = {name: index for index, name in enumerate(bones)}
    for frame, name in set(visibility) | set(preserved_keys):
        if name not in bone_index or frame not in per_frame:
            raise ValueError(_('anm.codec.key_range', field='BMAP/FRMS'))
    output = bytearray(b'EANM' + struct.pack('<I', int(version_u32)))
    output += b'FRMS' + struct.pack('<I', max(per_frame) + 1)
    if comment_bytes:
        if len(comment_bytes) > 65535:
            raise ValueError(_('anm.codec.comment_size'))
        output += b'CMNT' + struct.pack('<H', len(comment_bytes)) + comment_bytes
    output += b'BMAP' + struct.pack('<I', len(bones))
    for name in bones:
        encoded = name.encode('latin-1')
        output += struct.pack('<I', len(encoded)) + encoded
    for frame, matrices in sorted(per_frame.items()):
        if set(matrices) - set(bone_index):
            raise ValueError(_('anm.codec.key_range', field='FRMN BMAP'))
        output += b'FRMN' + struct.pack('<I', frame)
        for name in bones:
            native = preserved_keys.get((frame, name))
            visible = visibility.get((frame, name), 0)
            if (visible & ~(B_VISIBLE_ON | B_VISIBLE_OFF)
                    or visible == B_VISIBLE_ON | B_VISIBLE_OFF):
                raise ValueError(_('anm.codec.flags', value=hex(visible)))
            matrix = matrices.get(name)
            values = None
            if matrix is not None:
                values = tuple(float(matrix[row][column]) for column in range(3) for row in range(3))
                values += tuple(matrix.translation)
                _require_finite(values, 'FRMN MATR')
            elif native is not None:
                values = native.native_matrix
                if values is None and native.flags & (B_POSITION | B_ORIENTATION | B_SCALE | B_MIRRORED):
                    matrix = native.local_matrix()
                    values = tuple(float(matrix[row][column]) for column in range(3) for row in range(3))
                    values += tuple(matrix.translation)
            mesh = native.mesh if native is not None else None
            if values is None and mesh is None and not visible:
                continue
            output += b'BONE' + struct.pack('<I', bone_index[name])
            if values is not None:
                output += b'MATR' + struct.pack('<12f', *values)
            if visible:
                output += b'VISI' + struct.pack('<I', int(bool(visible & B_VISIBLE_ON)))
            if mesh is not None:
                output += b'MESH' + struct.pack('<I', len(mesh)) + mesh
    return bytes(output)


try:
    from .support_diagnostics import trace_operation as _trace_operation
except ImportError:  # Keep standalone codec diagnostics available.
    def _trace_operation(_name):
        return lambda function: function


@_trace_operation('export_scene.gem2anm')
def write_anm(path, arm, action=None, report_warning=None):
    """Export a pose or Action using the inverse GEM bind-delta mapping.

    An unchanged imported Action may be copied byte-for-byte from its source. Once
    edited, untouched source channels retain their sparse native keys; only
    changed/driven bones are baked. NLA is disabled for deterministic sampling;
    active constraints and drivers are evaluated and baked with mirror signs.
    The source hash enables that optimization, but is not permission to save:
    after in-place saves or external source changes the Action's embedded native
    tracks remain authoritative. A pose snapshot (action=None) still includes
    the complete target skeleton.
    """
    import bpy

    scene = _active_scene_for_arm(arm)
    if action is not None and not _action_all_fcurves(action):
        raise ValueError(_('anm.codec.no_curves'))
    source_anm = None
    raw_source_path = action.get('gem2_anm_source_path') if action else None
    source_path = raw_source_path if isinstance(raw_source_path, str) else None
    source_hash = action.get('gem2_anm_source_sha256') if action else None
    imported_fingerprint = (action.get('gem2_anm_import_fingerprint')
                            if action else None)
    from .native_rig_contract import bone_sources, renamed_bones
    sources = bone_sources(arm)
    renamed = renamed_bones(arm)
    current_fingerprint = _action_fingerprint(action, sources) if action else None
    imported_action = bool(action and action.get('gem2_anm_bones_json'))
    embedded_source = bool(action and action.get('gem2_anm_source_keys_complete')
                           and action.get('gem2_anm_preserved_keys_json') is not None)
    source_verified = False
    if source_path and os.path.isfile(source_path):
        try:
            with open(source_path, 'rb') as handle:
                source_bytes = handle.read()
        except OSError:
            source_bytes = None  # A portable Action does not require its file.
        if source_bytes is not None:
            source_verified = (_valid_sha256(source_hash) and
                               hashlib.sha256(source_bytes).hexdigest() == source_hash)
        unchanged = (source_verified and _valid_sha256(imported_fingerprint) and
                     current_fingerprint == imported_fingerprint and
                     not any(curve.modifiers for curve in _action_all_fcurves(action)) and
                     not _has_evaluation_overrides(arm))
        bind_baseline = _import_bind_baseline(action)
        if unchanged:
            unchanged = (bind_baseline is not None and
                         bind_baseline == {sources.get(name, name): value for name, value
                                           in _bone_bind_fingerprints(arm).items()})
        if unchanged:
            source_anm = AnmData(source_path, source_bytes)
            _write_atomic(path, rewrite_bone_names(source_bytes, renamed))
            return len(source_anm.bones), source_anm.frame_max + 1
        if source_verified or (not embedded_source and source_bytes is not None):
            try:
                source_anm = AnmData(source_path, source_bytes)
            except (OSError, ValueError):
                if not embedded_source:
                    raise
            if source_anm is not None and not source_verified:
                warning = _('anm.warn.current_source_channels', file=source_path)
                if report_warning is not None:
                    report_warning(warning)
                else:
                    print('[ANM] ' + warning)

    requested_orientation = (_orientation_bones_from_action(action) if action is not None else None)
    bind_context = _animation_bind_context(
        arm, requested_orientation if requested_orientation is not None else ([] if action else None))
    engine_rest = bind_context['engine_rest']
    actual_by_folded = _casefold_map(engine_rest.keys(), 'GEM armature')
    source_bones = None
    source_transform_bones = None
    preserved_keys = {}
    source_format = 'FRM2'
    if source_anm is not None:
        source_format = source_anm.frame_format
        source_bones = source_anm.bones
        source_transform_bones = _source_transform_bones(source_anm)
        preserved_keys = _preserved_source_keys(source_anm)
        # Sample the complete rig to detect constraints and edits outside the
        # source BMAP. Select actual export tracks after evaluation below.
        bones = list(engine_rest.keys())
        visibility = _source_visibility(source_anm)
        version_u32 = (source_anm.version_u32
                       if source_anm.version_u32 in (0x00060000, 0x00060001)
                       else 0x00060001)
        comment_bytes = source_anm.comment_bytes
        frame_start = 0
        frame_end = source_anm.frame_max
    elif action and action.get('gem2_anm_bones_json'):
        source_format = action.get('gem2_anm_source_format', 'FRM2')
        try:
            source_bones = _validate_bone_names(
                json.loads(action['gem2_anm_bones_json']), 'Action BMAP')
        except (TypeError, ValueError) as error:
            raise ValueError(_('anm.codec.metadata', field='gem2_anm_bones_json')) from error
        frame_start = 0
        frame_end = int(action.get('gem2_anm_source_frame_max',
                                   math.ceil(action.frame_range[1])))
        preserved_keys = _preserved_keys_from_metadata(action, source_bones, frame_end)
        if preserved_keys is None:
            if imported_action and action.get('gem2_anm_has_mesh', False):
                raise ValueError(_('anm.codec.missing_native', field='MESH', file=source_path or 'ANM'))
            if any(name.casefold() not in actual_by_folded for name in source_bones):
                raise ValueError(_('anm.codec.missing_native', field='BMAP', file=source_path or 'ANM'))
            preserved_keys = {}
        raw_transforms = action.get('gem2_anm_transform_bones_json')
        try:
            source_transform_bones = (json.loads(raw_transforms) if raw_transforms is not None
                                      else list(source_bones))
            if (not isinstance(source_transform_bones, list)
                    or any(not isinstance(name, str) or name not in source_bones
                           for name in source_transform_bones)):
                raise ValueError(_('anm.codec.metadata', field='gem2_anm_transform_bones_json'))
        except (TypeError, ValueError) as exc:
            raise ValueError(_('anm.codec.metadata', field='gem2_anm_transform_bones_json')) from exc
        visibility = _visibility_from_metadata(action, source_bones, frame_end)
        bones = list(engine_rest.keys())
        version_u32 = int(action.get('gem2_anm_source_version', 0x00060001))
        if version_u32 not in (0x00060000, 0x00060001):
            version_u32 = 0x00060001
        comment_bytes = _comment_from_metadata(action)
    else:
        bones = list(engine_rest.keys())
        visibility = {}
        version_u32 = 0x00060001
        comment_bytes = b''
        if action is None:
            frame_start = frame_end = int(scene.frame_current)
        else:
            start_value, end_value = action.frame_range
            frame_start = int(math.floor(start_value))
            frame_end = int(math.ceil(end_value))

    if renamed:
        source_bones = [renamed.get(name, name) for name in source_bones] if source_bones is not None else None
        source_transform_bones = ([renamed.get(name, name) for name in source_transform_bones]
                                  if source_transform_bones is not None else None)
        visibility = {(frame, renamed.get(name, name)): flags for (frame, name), flags in visibility.items()}
        remapped = {}
        for (frame, name), key in preserved_keys.items():
            current = renamed.get(name, name)
            remapped[(frame, current)] = AnmKey(current, key.flags, key.pos, key.orient,
                key.scale, key.mesh, key.mesh_size, key.native_matrix)
        preserved_keys = remapped

    if action is not None and imported_action:
        # Extending or starting before frame zero is an ordinary Action edit.
        # Keep all original events and shift the whole output to a zero origin.
        start_value, end_value = action.frame_range
        frame_start = min(frame_start, int(math.floor(start_value)))
        frame_end = max(frame_end, int(math.ceil(end_value)))
    if frame_end < frame_start:
        raise ValueError(_('anm.codec.output_frames'))
    export_frame_count = frame_end - frame_start + 1
    if export_frame_count > MAX_BAKED_FRAMES:
        raise ValueError(_('anm.codec.frame_limit', count=export_frame_count,
                           maximum=MAX_BAKED_FRAMES))

    source_to_actual = {}
    missing = []
    for source_name in bones:
        actual_name = actual_by_folded.get(source_name.casefold())
        if actual_name is None:
            missing.append(source_name)
        else:
            source_to_actual[source_name] = actual_name
    if missing:
        raise ValueError(_('anm.codec.unknown_bone', bone=', '.join(missing[:12]),
                           field='GEM armature'))

    # Import at runtime: the preview module also uses this ANM codec. Capture
    # channels before creating animation data, and restore even on sample errors.
    from .animation_tools import AnimationSnapshot
    snapshot = AnimationSnapshot(arm, scene, include_object=True)
    animation_data = arm.animation_data
    if action is not None and animation_data is None:
        arm.animation_data_create()
        animation_data = arm.animation_data
    try:
        if action is not None:
            animation_data.use_nla = False
            animation_data.action_blend_type = 'REPLACE'
            animation_data.action_influence = 1.0
            _assign_action(animation_data, action)
            if _action_all_fcurves(action):
                active_slot = getattr(animation_data, 'action_slot', None)
                suitable_slots = list(getattr(animation_data,
                                              'action_suitable_slots', ()))
                if active_slot is None or active_slot not in suitable_slots:
                    raise ValueError(_('anm.codec.slot'))
        per_frame = {}
        nonrest = set()
        output_offset = frame_start
        for scene_frame in range(frame_start, frame_end + 1):
            sample_frame = scene_frame if action is not None else None
            local_actual = collect_pose_matrices(
                arm, sample_frame, bind_context=bind_context)
            if action is not None:
                for name, matrix in local_actual.items():
                    rest = bind_context['engine_local'][name]
                    # Parent inversions introduce small cancellation errors in
                    # native-unit coordinates. Do not export those as motion.
                    if any(abs(matrix[row][column] - rest[row][column]) >
                           REST_MATRIX_EPSILON
                           for row in range(4) for column in range(4)):
                        nonrest.add(name)
            output_frame = scene_frame - output_offset
            per_frame[output_frame] = {
                source_name: local_actual[actual_name]
                for source_name, actual_name in source_to_actual.items()
            }
        if action is not None:
            baked_bones = _action_export_bones(
                arm, action, source_transform_bones, engine_rest, nonrest, visibility)
            complete_source_keys = (source_anm is not None or
                                    action.get('gem2_anm_source_keys_complete', False))
            reusable = (_unchanged_source_curve_bones(arm, action)
                        if complete_source_keys and (embedded_source or source_verified)
                        else set())
            reusable &= {name.casefold() for name in (source_bones or [])}
            baked_bones = [name for name in baked_bones if name.casefold() not in reusable]
            preserved_keys = {(frame, name): key for (frame, name), key in preserved_keys.items()
                              if name.casefold() not in actual_by_folded or
                              name.casefold() in reusable or key.flags & B_MESH}
            # Retain original BMAP identity/order, including native attachment
            # channels that have no corresponding Blender bone. New authored
            # bones are appended; visibility-only channels stay visibility-only.
            bones = list(source_bones or [])
            output_names = _casefold_map(bones, 'ANM BMAP')
            for name in baked_bones + [name for _frame, name in visibility]:
                if name.casefold() not in output_names:
                    output_names[name.casefold()] = name
                    bones.append(name)
            per_frame = {frame: {output_names[name.casefold()]: matrices[name]
                                 for name in baked_bones}
                         for frame, matrices in per_frame.items()}
            visibility = {(frame - output_offset, output_names[name.casefold()]): flags
                          for (frame, name), flags in visibility.items()}
            preserved_keys = {(frame - output_offset, output_names[name.casefold()]): key
                              for (frame, name), key in preserved_keys.items()}
    finally:
        snapshot.restore(arm, scene)

    encoder = _encode_frmn if source_format == 'FRMN' else _encode_frm2
    payload = encoder(bones, per_frame, version_u32, comment_bytes, visibility, preserved_keys)
    _write_atomic(path, payload)
    return len(bones), len(per_frame)


# -----------------------------------------------------------------------------
# GOH properties.pak helpers
# -----------------------------------------------------------------------------


def list_goh_anm_in_pak(pak_path, keyword=''):
    """List ANM entries in a ZIP-compatible GOH properties package."""
    import zipfile
    with zipfile.ZipFile(pak_path) as archive:
        names = [name for name in archive.namelist()
                 if name.lower().endswith('.anm')]
        if keyword:
            keyword = keyword.lower()
            names = [name for name in names if keyword in name.lower()]
        return [(name, archive.getinfo(name).file_size) for name in names]


def _anm_extract_filename(entry):
    """Flatten archive names into portable leaf names, including on Windows."""
    import re

    relative = entry.replace('\\', '/')
    prefix = 'properties/animation/'
    if relative.casefold().startswith(prefix):
        relative = relative[len(prefix):]
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', relative).strip(' .')
    stem = os.path.splitext(name)[0] or 'animation'
    reserved = {'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$'}
    reserved.update('%s%d' % (kind, n) for kind in ('COM', 'LPT') for n in range(1, 10))
    if stem.split('.')[0].upper() in reserved:
        stem = '_' + stem
    if len(stem) > 160:
        stem = stem[:140] + '_' + hashlib.sha256(entry.encode('utf-8')).hexdigest()[:12]
    return stem + '.anm'


def extract_goh_anm(pak_path, keyword='', out_dir=None, limit=50):
    """Extract without overwriting existing files or escaping the output folder."""
    import shutil
    import zipfile

    entries = list_goh_anm_in_pak(pak_path, keyword)
    if not entries:
        return []
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(pak_path)),
                               'anm_extracted')
    os.makedirs(out_dir, exist_ok=True)
    output = []
    with zipfile.ZipFile(pak_path) as archive:
        for entry, size in entries[:max(0, int(limit))]:
            filename = _anm_extract_filename(entry)
            stem, extension = os.path.splitext(filename)
            destination = None
            created = False
            try:
                with archive.open(entry) as source:
                    suffix = 1
                    while True:
                        candidate = (filename if suffix == 1 else
                                     '%s__%d%s' % (stem, suffix, extension))
                        destination = os.path.join(out_dir, candidate)
                        try:
                            target = open(destination, 'xb')
                            created = True
                            break
                        except FileExistsError:
                            suffix += 1
                    with target:
                        shutil.copyfileobj(source, target)
                output.append((os.path.basename(destination), entry))
            except Exception as error:
                if created:
                    os.remove(destination)
                print('[ANM] Failed to extract %s: %s' % (entry, error))
    return output
