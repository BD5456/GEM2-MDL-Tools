"""Independent byte-layout validation for the local GOH 1.065.1 ANM reader.

The x64 editor's FRM2 reader at RVA 0x42ae20 consumes fields for bits 1, 2 and
0x20 only. It does NOT consume a 0x40 scale payload. See the static inspection
and exact index-185 reproduction in temp/anm_engine_compat_20260925.
No bpy, shared ANM parser, or matrix decomposition is used by this validator.
"""
import math
import hashlib
import struct
from pathlib import Path

try:
    from .i18n import _
except ImportError:
    _ = None  # Keep the independent command-line validator self-contained.


def _scale_message(key, fallback, **values):
    return _(key, **values) if _ is not None else fallback.format(**values)


class NativeAnmLayoutError(ValueError):
    pass


def require_frm2_unit_scale(scale, tolerance=1e-5):
    """Reject scale values that the native GOH FRM2 reader cannot consume.

    The add-on's matrix code can represent scale, but GOH's FRM2 reader only
    consumes position, orientation, mirror, visibility, and mesh fields.  A
    caller that is preparing an FRM2 record must fail before appending a
    0x40 payload, otherwise the next key is read at the wrong byte offset.
    """
    try:
        values = tuple(float(value) for value in scale)
    except (TypeError, ValueError, OverflowError) as error:
        raise NativeAnmLayoutError(_scale_message(
            'anm.codec.scale_vector', 'FRM2 scale must be a finite 3-vector')) from error
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise NativeAnmLayoutError(_scale_message(
            'anm.codec.scale_vector', 'FRM2 scale must be a finite 3-vector'))
    if max(abs(value - 1.0) for value in values) > float(tolerance):
        raise NativeAnmLayoutError(_scale_message(
            'anm.codec.frm2_scale',
            'GOH FRM2 does not support scale payloads (flag 0x40): {value}', value=repr(values)))
    return values


def validate_native_anm(source):
    data = bytes(source) if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    cursor = 0
    def take(size):
        nonlocal cursor
        if size < 0 or cursor + size > len(data):
            raise NativeAnmLayoutError('Truncated ANM at 0x%x' % cursor)
        value = data[cursor:cursor + size]; cursor += size
        return value
    def u8(): return take(1)[0]
    def u16(): return struct.unpack('<H', take(2))[0]
    def u32(): return struct.unpack('<I', take(4))[0]
    def tag(expected):
        actual = take(4)
        if actual != expected:
            raise NativeAnmLayoutError('Expected %r at 0x%x, found %r' % (expected, cursor-4, actual))
    def floats(count):
        values = struct.unpack('<%df' % count, take(4*count))
        if not all(math.isfinite(v) for v in values):
            raise NativeAnmLayoutError('Non-finite transform at 0x%x' % (cursor-4*count))
    tag(b'EANM'); version = u32(); tag(b'FRMS'); frame_count = u32()
    if not 1 <= frame_count <= 65536:
        raise NativeAnmLayoutError('Invalid frame count')
    while data[cursor:cursor+4] == b'CMNT': tag(b'CMNT'); take(u16())
    tag(b'BMAP'); bone_count = u32()
    if bone_count > 255: raise NativeAnmLayoutError('Too many BMAP bones')
    names = []
    for _ in range(bone_count):
        size = u32()
        if not 1 <= size <= 4096: raise NativeAnmLayoutError('Invalid bone name size')
        names.append(take(size).decode('latin1'))
    if len(set(n.casefold() for n in names)) != bone_count:
        raise NativeAnmLayoutError('Duplicate BMAP names')
    header_sha256 = hashlib.sha256(data[:cursor]).hexdigest()
    if cursor == len(data) and not bone_count:
        return {'format':'EMPTY', 'bones':0, 'frames':0, 'keys':0, 'bytes':len(data), 'header_sha256':header_sha256, 'declared_frames':frame_count}
    format_tag = data[cursor:cursor+4]
    if format_tag not in (b'FRM2', b'FRMN'):
        raise NativeAnmLayoutError('Unsupported native frame chunk %r' % format_tag)
    frames = set(); keys = 0; flags_seen = set()
    def check_index(index):
        if index >= bone_count:
            raise NativeAnmLayoutError('Invalid bone index %d >= %d at 0x%x' % (index,bone_count,cursor))
    while cursor < len(data):
        tag(format_tag); frame = u16() if format_tag == b'FRM2' else u32()
        if frame >= frame_count or frame in frames:
            raise NativeAnmLayoutError('Invalid/duplicate frame %d' % frame)
        frames.add(frame); frame_bones = set()
        if format_tag == b'FRM2':
            for _ in range(u8()):
                index = u8(); check_index(index); flags = u16(); flags_seen.add(flags)
                if index in frame_bones: raise NativeAnmLayoutError('Duplicate key')
                frame_bones.add(index)
                if flags & ~0x3f:
                    raise NativeAnmLayoutError('GOH FRM2 cannot read flags 0x%x on %s frame %d at 0x%x; scale payload would desynchronize bone indices' % (flags,names[index],frame,cursor-2))
                if flags & 1: floats(3)
                if flags & 2: floats(3)
                if flags & 32: take(u32())
                keys += 1
        else:
            while cursor < len(data) and data[cursor:cursor+4] != b'FRMN':
                tag(b'BONE'); index=u32(); check_index(index)
                if index in frame_bones: raise NativeAnmLayoutError('Duplicate legacy key')
                frame_bones.add(index); chunks=set()
                while cursor < len(data) and data[cursor:cursor+4] not in (b'BONE',b'FRMN'):
                    chunk=take(4)
                    if chunk in chunks: raise NativeAnmLayoutError('Duplicate legacy subchunk')
                    chunks.add(chunk)
                    if chunk==b'MATR':floats(12)
                    elif chunk==b'VISI':
                        if u32() not in (0,1):raise NativeAnmLayoutError('Invalid visibility')
                    elif chunk==b'MESH':take(u32())
                    else:raise NativeAnmLayoutError('Unknown legacy chunk %r'%chunk)
                if not chunks:raise NativeAnmLayoutError('Empty legacy bone record')
                keys+=1
    return {'format':format_tag.decode(), 'bones':bone_count,'frames':len(frames),
            'keys':keys,'bytes':len(data),'flags':sorted(flags_seen),'version':version,
            'header_sha256':header_sha256,'declared_frames':frame_count}
