"""Bounded native EPLY layout reader for template patches and resource lookup."""
import struct
import math


SKIN_DRAW_LIMIT = 25


class SkinDrawRecoveryError(ValueError):
    """The existing native PLY cannot be repaired in a single file."""


def skin_draws_need_repair(draws):
    """Oversized palettes and overlapping spans with different skin maps."""
    if any(len(palette) > SKIN_DRAW_LIMIT for palette, _ in draws):
        return True
    if len({tuple(palette) for palette, triangles in draws if triangles}) < 2:
        return False
    previous_end = -1
    for _, triangles in draws:
        if not triangles:
            continue
        if min(map(min, triangles)) <= previous_end:
            return True
        previous_end = max(map(max, triangles))
    return False


def limit_skin_draws(records, draws, slot_offset=16):
    """Split oversized palettes into draws with exclusive VERT spans.

    Each draw is (palette, triangles). Bone bytes address that draw's palette,
    not SKIN. Keep its slot 0 and every used slot, even zero-weight indices.
    Native multi-palette PLYs pack the records draw by draw. Equal local bone
    bytes are not a reason to share a record across those draws.
    """
    slots = [record[slot_offset:slot_offset + 4] for record in records]
    output, source_ids, groups = [], [], []

    def emit(draw, palette, triangles, translation=None):
        remap = {}
        for index in sorted({index for triangle in triangles for index in triangle}):
            old = slots[index]
            new = old.translate(translation) if translation is not None else old
            remap[index] = len(output)
            output.append(records[index][:slot_offset] + new + records[index][slot_offset + 4:]
                          if old != new else records[index])
            source_ids.append(index)
        groups.append((draw, palette, [tuple(remap[index] for index in tri) for tri in triangles]))

    for draw, (palette, triangles) in enumerate(draws):
        if len(palette) <= SKIN_DRAW_LIMIT:
            emit(draw, palette, triangles)
            continue

        def emit_batch(batch, used):
            selected = sorted(used)
            translation = bytearray(256)
            for local, previous in enumerate(selected):
                translation[previous] = local
            emit(draw, [palette[index] for index in selected], batch, bytes(translation))

        used, batch = {0}, []
        for triangle in triangles:
            needed = {slot for index in triangle for slot in slots[index]}
            if any(slot >= len(palette) for slot in needed):
                raise SkinDrawRecoveryError('Vertex addresses a missing local bone slot')
            if len(used | needed) > SKIN_DRAW_LIMIT:
                emit_batch(batch, used)
                used, batch = {0}, []
            batch.append(triangle)
            used.update(needed)
        emit_batch(batch, used)
    return output, source_ids, groups


def resolve_vertex_layout(fvfs, stride):
    """Accept UV-count subsets of one physical VERT layout, never XYZ/skin mixes.

    Native buildings use a shared two-UV stride with one-UV materials. Their
    prefix offsets are identical; the unused second UV remains source bytes.
    """
    from .fvf_layout import parse_fvf_layout
    fvfs = list(fvfs)
    if not fvfs:
        raise ValueError('Missing native EPLY vertex format')
    fvf = fvfs[0]
    if len(set(fvfs)) > 1:
        if (len({value & ~0xF00 for value in fvfs}) != 1 or
                any(not 1 <= (value >> 8) & 0xF <= 2 for value in fvfs)):
            raise ValueError('Native PLY contains mixed vertex layouts in one VERT block')
        fvf = max(fvfs, key=lambda value: (value >> 8) & 0xF)
    layout, has_skin, size = parse_fvf_layout(fvf)
    if not stride or size > stride:
        raise ValueError('Invalid native EPLY vertex stride')
    return fvf, layout, has_skin, size


def read_layout(raw):
    if raw[:8] != b'EPLYBNDS' or len(raw) < 32:
        raise ValueError('Unsupported native EPLY header')
    cursor = 32

    def take(size):
        nonlocal cursor
        end = cursor + size
        if size < 0 or end > len(raw):
            raise ValueError('EPLY chunk exceeds the file boundary')
        data = raw[cursor:end]
        cursor = end
        return data

    def number():
        return struct.unpack('<I', take(4))[0]

    def name():
        size = take(1)[0]
        return take(size).decode('ascii')

    skin = []
    has_skin_block = raw[cursor:cursor + 4] == b'SKIN'
    if has_skin_block:
        take(4)
        count = number()
        if count > len(raw) - cursor:
            raise ValueError('Invalid EPLY SKIN count')
        skin = [name() for _ in range(count)]
    meshes = []
    while raw[cursor:cursor + 4] == b'MESH':
        header_start = cursor
        take(4)
        flags_offset = cursor + 12
        fvf, first, count, flags = struct.unpack('<4I', take(16))
        if flags & 0x200:
            take(4)
        material_start = cursor
        material = name() if flags & 0x400 else ''
        material_span = (material_start, cursor) if flags & 0x400 else None
        header_end = cursor
        palette = []
        # A zero-count SKIN still has palettes on skinned MESH chunks.
        if skin or (has_skin_block and flags & 0x810):
            size = take(1)[0] if flags & 0x800 else struct.unpack('<H', take(2))[0]
            palette = list(take(size))
        meshes.append({'fvf': fvf, 'first': first, 'count': count,
                       'flags': flags, 'flags_offset': flags_offset,
                       'header_span': (header_start, header_end),
                       'material': material, 'material_span': material_span,
                       'palette': palette})
    if not meshes or take(4) != b'VERT':
        raise ValueError('Missing native EPLY MESH/VERT chunks')
    count, stride, flags = struct.unpack('<IHH', take(8))
    offset = cursor
    take(count * stride)
    if take(4) != b'INDX':
        raise ValueError('Missing native EPLY INDX chunk')
    index_count = number()
    if index_count % 3:
        raise ValueError('Invalid EPLY triangle count')
    indices = struct.unpack('<%dH' % index_count, take(2 * index_count))
    if indices and max(indices) >= count:
        raise ValueError('EPLY index exceeds its VERT count')
    if any(mesh['first'] + mesh['count'] > index_count // 3 for mesh in meshes):
        raise ValueError('EPLY MESH exceeds its INDX chunk')
    _fvf, layout, _has_skin, size = resolve_vertex_layout(
        [mesh['fvf'] for mesh in meshes], stride)
    return {'raw': raw, 'meshes': meshes, 'skin': skin, 'layout': layout,
            'fvf_size': size, 'count': count, 'stride': stride, 'flags': flags,
            'offset': offset, 'end': cursor, 'indices': indices, 'used': set(indices)}


def rewrite_skin_draws(raw, *, record_limit=65535):
    """Repair a native PLY without rebuilding its Blender mesh or MDL."""
    if raw[32:36] != b'SKIN':
        return raw
    layout = read_layout(raw)
    meshes = layout['meshes']
    if (not any(len(mesh['palette']) > SKIN_DRAW_LIMIT for mesh in meshes)
            and len({tuple(mesh['palette']) for mesh in meshes if mesh['count']}) < 2):
        return raw
    indices = layout['indices']
    triangles = list(zip(indices[::3], indices[1::3], indices[2::3]))
    draws = [(mesh['palette'], triangles[mesh['first']:mesh['first'] + mesh['count']])
             for mesh in meshes]
    if not skin_draws_need_repair(draws):
        return raw
    skin_field = layout['layout'].get('SKIN')
    if not skin_field or skin_field[1] != 8:
        raise SkinDrawRecoveryError('Unsupported native indexed skin layout')
    cursor = 0
    # Retain even unusual material ordering, but do not rewrite files with
    # overlapping or orphaned index ranges as if they were ordinary meshes.
    for mesh in sorted(meshes, key=lambda mesh: mesh['first']):
        if mesh['first'] != cursor:
            raise SkinDrawRecoveryError('Non-contiguous native MESH ranges')
        cursor += mesh['count']
    if cursor != len(triangles):
        raise SkinDrawRecoveryError('Native MESH ranges do not cover INDX')
    start, stride = layout['offset'], layout['stride']
    original = [raw[offset:offset + stride]
                for offset in range(start, start + layout['count'] * stride, stride)]
    records, _source_ids, groups = limit_skin_draws(original, draws, skin_field[0] + 4)
    if len(records) > record_limit:
        raise SkinDrawRecoveryError('Draw-owned records exceed the PLY record budget')
    # Preserve unused native padding when it fits. It must not sit inside
    # another draw's vertex interval after the rewrite.
    if len(records) + len(original) - len(layout['used']) <= record_limit:
        records.extend(record for index, record in enumerate(original) if index not in layout['used'])
    headers = [raw[:meshes[0]['header_span'][0]]]
    output_indices = []
    for draw, palette, faces in groups:
        mesh = meshes[draw]
        start, end = mesh['header_span']
        headers.extend((raw[start:start + 8],
                        struct.pack('<II', len(output_indices) // 3, len(faces)),
                        raw[start + 16:end],
                        struct.pack('<B' if mesh['flags'] & 0x800 else '<H', len(palette)),
                        bytes(palette)))
        output_indices.extend(index for face in faces for index in face)
    return b''.join((*headers, b'VERT', struct.pack('<IHH', len(records), stride, layout['flags']),
                    *records, b'INDX', struct.pack('<I', len(output_indices)),
                    struct.pack('<%dH' % len(output_indices), *output_indices),
                    raw[layout['end']:]))


def rewrite_skin_names(raw, names):
    """Rename SKIN labels without changing palette indices or mesh payloads."""
    if not names:
        return raw
    skin = read_layout(raw)['skin']
    updated = [names.get(name, name) for name in skin]
    if updated == skin:
        return raw
    encoded = []
    for name in updated:
        value = name.encode('ascii')
        if not value or len(value) > 255:
            raise ValueError('Skinned EPLY bone group name must contain 1-255 ASCII bytes: ' + name)
        encoded.append(bytes((len(value),)) + value)
    # SKIN follows EPLY+BNDS; its count and all subsequent chunks stay exact.
    start = 40
    end = start + sum(1 + len(name.encode('ascii')) for name in skin)
    return raw[:start] + b''.join(encoded) + raw[end:]


def validate_generated_payload(raw, expected=None, *, skin_names=None):
    """Validate this add-on's emitted EPLY, not arbitrary native dialects.

    Reuse the bounded reader, keeping source-template preservation permissive
    about unknown trailers/padding. Generated output has a known EOF contract,
    contiguous material ranges and one validated record/triangle write plan.
    """
    parsed = read_layout(raw)
    if raw[parsed['end']:] not in (b'', b'MROR'):
        raise ValueError('Unexpected generated EPLY trailer')
    if not 0 < parsed['count'] <= 65535:
        raise ValueError('Invalid generated EPLY vertex count')
    actual = {'records': parsed['count'], 'stride': parsed['stride'],
              'triangles': len(parsed['indices']) // 3,
              'materials': len(parsed['meshes'])}
    for key, value in (expected or {}).items():
        if key in actual and actual[key] != value:
            raise ValueError('Generated EPLY %s differs from its write plan: %s != %s'
                             % (key, actual[key], value))
    if skin_names is not None and parsed['skin'] != list(skin_names):
        raise ValueError('Generated EPLY SKIN differs from its write plan')
    cursor = 0
    for mesh in sorted(parsed['meshes'], key=lambda item: item['first']):
        if mesh['first'] != cursor:
            raise ValueError('Generated EPLY material ranges overlap or omit triangles')
        cursor += mesh['count']
    if cursor != actual['triangles']:
        raise ValueError('Generated EPLY material ranges do not cover INDX')

    layout, stride = parsed['layout'], parsed['stride']
    skin = layout.get('SKIN')
    if bool(skin) != bool(parsed['skin']) or (skin and skin[1] != 8):
        raise ValueError('Generated EPLY has an incompatible SKIN layout')
    bounds = struct.unpack_from('<6f', raw, 8)
    if (not all(math.isfinite(value) for value in bounds)
            or any(bounds[axis] > bounds[axis + 3] for axis in range(3))):
        raise ValueError('Generated EPLY has invalid bounds')
    offsets = set()
    for field in ('POSITION', 'NORMAL', 'PSIZE', 'TEX'):
        if field in layout:
            offset, size = layout[field]
            offsets.update(range(offset, offset + size, 4))
    if skin:
        offsets.add(skin[0])  # weight; the following bone bytes are not floats
    # Interpret only known float fields. Native diffuse/padding bytes and
    # authored packed integer colours must not be mistaken for NaNs.
    fields, cursor = ['<'], 0
    for offset in sorted(offsets):
        if offset > cursor:
            fields.append('%dx' % (offset - cursor))
        fields.append('f')
        cursor = offset + 4
    if stride > cursor:
        fields.append('%dx' % (stride - cursor))
    decoder = struct.Struct(''.join(fields))
    vertex_bytes = memoryview(raw)[parsed['offset']:parsed['offset'] + parsed['count'] * stride]
    for values in decoder.iter_unpack(vertex_bytes):
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Generated EPLY contains a non-finite vertex field')
        if any(not bounds[axis] - 1e-5 <= values[axis] <= bounds[axis + 3] + 1e-5
               for axis in range(3)):
            raise ValueError('Generated EPLY vertex exceeds its bounds')
        if skin and not 0 <= values[3] <= 1:
            raise ValueError('Generated EPLY has an invalid bone weight')
    if skin:
        for mesh in parsed['meshes']:
            palette = mesh['palette']
            if any(index > len(parsed['skin']) for index in palette):
                raise ValueError('Generated EPLY palette exceeds SKIN')
            first = mesh['first'] * 3
            used = set(parsed['indices'][first:first + mesh['count'] * 3])
            for index in used:
                start = parsed['offset'] + index * stride + skin[0] + 4
                if any(slot and (slot >= len(palette) or palette[slot] == 0)
                       for slot in raw[start:start + 4]):
                    raise ValueError('Generated EPLY bone byte exceeds its local palette')
    return parsed
