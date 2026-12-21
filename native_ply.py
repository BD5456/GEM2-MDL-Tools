"""Edit-aware preservation of imported native PLY records."""
import hashlib
from itertools import combinations_with_replacement
import json
import math
import struct

from mathutils import Matrix, Vector

from .i18n import _


def _matrix(obj, key, size=4):
    value = obj.get(key)
    try:
        value = json.loads(value) if isinstance(value, str) else value
        result = Matrix(value)
        if len(result) == size and all(len(row) == size for row in result):
            return result
    except (TypeError, ValueError, RuntimeError):
        pass
    return None


def _store_matrix(obj, key, value):
    obj[key] = json.dumps([list(row) for row in value])


def _attribute(mesh, name, domain):
    value = mesh.attributes.get(name)
    count = len(mesh.vertices) if domain == 'POINT' else len(mesh.loops)
    return value if value and value.domain == domain and len(value.data) == count else None


def _vectors(mesh, name, domain, values):
    attr = mesh.attributes.get(name) or mesh.attributes.new(name, 'FLOAT_VECTOR', domain)
    attr.data.foreach_set('vector', [v for row in values for v in row])


def _ints(mesh, name, domain, values):
    attr = mesh.attributes.get(name) or mesh.attributes.new(name, 'INT', domain)
    attr.data.foreach_set('value', values)


def store_uv_records(mesh, records, channel):
    if not records or len(records) != len(mesh.vertices):
        return
    bits = [struct.unpack('<II', raw) for raw in records]
    for component, axis in enumerate('uv'):
        _ints(mesh, 'gem2_uv%d_bits_%s' % (channel, axis), 'POINT',
              [row[component] if row[component] < 0x80000000
               else row[component] - 0x100000000 for row in bits])


def _uv_layer(obj, mesh, channel):
    if channel == 0:
        return mesh.uv_layers.active
    from .sphere_uv import sphere_uv_layer
    return sphere_uv_layer(mesh)


def _uv_valid(obj, mesh, channel):
    layer = _uv_layer(obj, mesh, channel)
    suffix = '' if channel == 0 else '1'
    reference = _attribute(mesh, 'gem2_import_uv' + suffix, 'CORNER')
    if not (layer and reference):
        return [0] * len(mesh.loops)
    if channel == 1:
        from .sphere_uv import secondary_uv_layers
        materials = {index: poly.material_index for poly in mesh.polygons for index in poly.loop_indices}
        layers = secondary_uv_layers(mesh, layer)
        values = [layers[materials[i]].data[i].uv for i in range(len(mesh.loops))]
    else:
        values = [uv.uv for uv in layer.data]
    return [sum(1 << axis for axis in range(2)
                if uv[axis] == reference.data[i].vector[axis]) for i, uv in enumerate(values)]


def _topology(mesh):
    mesh.calc_loop_triangles()
    data = bytearray()
    for tri in mesh.loop_triangles:
        data.extend(struct.pack('<III', *tri.vertices))
    return hashlib.sha256(data).hexdigest()


def model_matrix(obj, arm_obj):
    from .vehicle_io import native_world_matrix
    return native_world_matrix(arm_obj).inverted() @ native_world_matrix(obj)


def capture_import_state(obj, arm_obj):
    """Snapshot Blender's actual imported values, not approximate PLY coordinates."""
    import bpy
    from .mdl_io import mesh_parent_local_matrix
    bpy.context.view_layer.update()
    mesh = obj.data
    _vectors(mesh, 'gem2_import_position', 'POINT', [tuple(v.co) for v in mesh.vertices])
    _ints(mesh, 'gem2_import_unweighted', 'POINT',
          [int(not any(g.weight > 1e-6 for g in v.groups)) for v in mesh.vertices])
    _vectors(mesh, 'gem2_import_normal', 'CORNER', [tuple(loop.normal) for loop in mesh.loops])
    native = _attribute(mesh, 'gem2_nrm', 'POINT')
    import_normal = _matrix(obj, 'gem2_ply_import_normal_matrix', 3)
    if native is not None and import_normal is not None:
        # Keep donor provenance before Blender encodes split normals. This
        # CORNER layer survives Join even when the object's frame is replaced.
        _vectors(mesh, 'gem2_import_native_normal', 'CORNER',
                 [tuple(import_normal @ native.data[loop.vertex_index].vector)
                  for loop in mesh.loops])
    if mesh.uv_layers.active:
        _vectors(mesh, 'gem2_import_uv', 'CORNER',
                 [(uv.uv.x, uv.uv.y, 0.0) for uv in mesh.uv_layers.active.data])
        obj['gem2_import_uv_layer'] = mesh.uv_layers.active.name
    secondary = _uv_layer(obj, mesh, 1)
    if secondary:
        _vectors(mesh, 'gem2_import_uv1', 'CORNER',
                 [(uv.uv.x, uv.uv.y, 0.0) for uv in secondary.data])
        obj['gem2_import_uv1_layer'] = secondary.name
    relative = model_matrix(obj, arm_obj)
    attachment = mesh_parent_local_matrix(arm_obj)
    _store_matrix(obj, 'gem2_import_model_matrix', relative)
    _store_matrix(obj, 'gem2_import_attachment_matrix', attachment)
    _store_matrix(obj, 'gem2_import_mesh_to_ply', attachment.inverted() @ relative)
    obj['gem2_import_topology'] = _topology(mesh)


def _unchanged_normals(mesh):
    reference = _attribute(mesh, 'gem2_import_normal', 'CORNER')
    if reference is None:
        return [False] * len(mesh.loops)
    return [tuple(loop.normal) == tuple(reference.data[loop.index].vector)
            for loop in mesh.loops]


def _same_normal_direction(a, b, tolerance=0.001):
    if not all(math.isfinite(value) for value in (*a, *b)):
        return False
    if min(a.length_squared, b.length_squared) <= 1e-20:
        return False
    return (a.normalized() - b.normalized()).length_squared <= tolerance * tolerance


def normal_cache_state(obj, mesh):
    """Validate POINT cache provenance against the imported CORNER snapshot.

    Join retains only one object's import frame, while POINT attributes from
    other donors survive. An unchanged corner alone cannot authorize those
    native bytes. Allow Blender's split-normal encoding error here; actual
    authored edits still use the exact snapshot comparison above.
    """
    unchanged = _unchanged_normals(mesh)
    native = _attribute(mesh, 'gem2_nrm', 'POINT')
    reference = _attribute(mesh, 'gem2_import_normal', 'CORNER')
    native_reference = _attribute(mesh, 'gem2_import_native_normal', 'CORNER')
    import_matrix = _matrix(obj, 'gem2_ply_import_normal_matrix', 3)
    if native is None or reference is None or import_matrix is None:
        return [False] * len(mesh.loops), 0
    positions = _attribute(mesh, 'gem2_import_position', 'POINT')
    cached = [import_matrix @ item.vector for item in native.data]
    stale = 0
    for loop in mesh.loops:
        index, vertex = loop.index, loop.vertex_index
        if not unchanged[index]:
            continue
        if positions and tuple(mesh.vertices[vertex].co) != tuple(positions.data[vertex].vector):
            unchanged[index] = False
        else:
            expected = (native_reference.data[index].vector if native_reference
                        else reference.data[index].vector)
            # Old .blend files have no pre-encoding snapshot. Blender's corner
            # normal spaces near degenerate faces can differ by about 0.01 in
            # vector distance; this allowance never applies to actual edits,
            # which were already rejected by exact snapshot equality above.
            tolerance = 1e-5 if native_reference else .02
            matches = (tuple(cached[vertex]) == tuple(expected)
                       or _same_normal_direction(cached[vertex], expected, tolerance))
            if matches:
                continue
            unchanged[index] = False
            stale += 1
    return unchanged, stale


def _normal_recovery(obj, count):
    if not count:
        return []
    print(_('export_recovery.normals_current', count=count, names=obj.name))
    return [{'object': obj.name, 'normal_recovery': 'current_corners', 'normal_corners': count}]


def _unchanged_uvs(obj, mesh):
    reference = _attribute(mesh, 'gem2_import_uv', 'CORNER')
    layer = mesh.uv_layers.active
    return bool(reference and layer
                and all(tuple(uv.uv) == tuple(reference.data[i].vector[:2])
                        for i, uv in enumerate(layer.data)))


def transform_native_tangent(tangent, normal, linear):
    tangent = linear @ tangent
    projected = tangent - normal * tangent.dot(normal)
    # Native UV-degenerate faces can carry a tangent parallel to their normal.
    # Keep that authored placeholder instead of collapsing it to a zero vector.
    return (projected if projected.length_squared > 1e-12 else tangent).normalized()


def prepare_export_mesh(source, duplicate, arm_obj, transform):
    """Carry per-corner provenance through evaluated geometry, baking and Join."""
    from .mdl_io import mesh_parent_local_matrix
    mesh = duplicate.data
    secondary = source.data.get('gem2_secondary_uv_layer')
    if secondary:
        mesh['gem2_secondary_uv_layer'] = secondary
    from .export_recovery import KEY, recover_mesh, recover_material_indices
    if export_has_skin(source, arm_obj):
        duplicate['gem2_has_skin'] = True
    from .export_orientation import inspect_orientation
    orientation = inspect_orientation(source, mesh)
    orientation.apply(mesh)
    duplicate[KEY] = json.dumps(orientation.rows(source.name) + recover_mesh(source, duplicate, arm_obj))
    # Resolve stale face indices before per-material UV caches are indexed.
    # This also covers generic/legacy exports and native-part rebuilds.
    recover_material_indices(source, duplicate)
    for channel in range(2):
        _ints(mesh, 'gem2_export_uv%d_valid' % channel, 'CORNER',
              _uv_valid(source, mesh, channel))
    reference = _attribute(mesh, 'gem2_import_position', 'POINT')
    matrices_unchanged = (
        model_matrix(source, arm_obj) == _matrix(source, 'gem2_import_model_matrix')
        and mesh_parent_local_matrix(arm_obj) == _matrix(source, 'gem2_import_attachment_matrix'))
    local_positions = [bool(reference and
                            tuple(vertex.co) == tuple(reference.data[vertex.index].vector))
                 for vertex in mesh.vertices]
    positions = [value and matrices_unchanged for value in local_positions]
    normals, stale_normals = normal_cache_state(source, mesh)
    duplicate[KEY] = json.dumps(json.loads(duplicate[KEY]) + _normal_recovery(source, stale_normals))
    if reference is not None:
        normals = [
            value and local_positions[mesh.loops[index].vertex_index]
            for index, value in enumerate(normals)
        ]
    native = _attribute(mesh, 'gem2_nrm', 'POINT')
    import_normal = _matrix(source, 'gem2_ply_import_normal_matrix', 3)
    normal_transform = export_normal_matrix(transform)
    # Mesh.transform re-encodes custom split normals, including reflections.
    # Preserve the actual evaluated corner directions before that operation.
    _vectors(mesh, 'gem2_export_corner_normal', 'CORNER',
             [tuple(normal_transform @ loop.normal) for loop in mesh.loops])
    if native is not None and import_normal is not None:
        linear = normal_transform @ import_normal
        _vectors(mesh, 'gem2_export_authored_normal', 'POINT',
                 [tuple(linear @ point.vector) for point in native.data])
    else:
        normals = [False] * len(mesh.loops)
    tangents = (all(local_positions) and all(normals) and _unchanged_uvs(source, mesh)
                and _topology(mesh) == source.get('gem2_import_topology'))
    native_tangent = _attribute(mesh, 'gem2_tail', 'POINT')
    native_tangent_w = _attribute(mesh, 'gem2_tail_w', 'POINT')
    tangents = tangents and native_tangent is not None and native_tangent_w is not None
    if tangents:
        tangent_basis = transform.to_3x3() @ import_normal.inverted().transposed()
        _vectors(mesh, 'gem2_export_authored_tangent', 'POINT',
                 [tuple(tangent_basis @ point.vector) for point in native_tangent.data])
        sign = -1.0 if tangent_basis.determinant() < 0 else 1.0
        attribute = (mesh.attributes.get('gem2_export_authored_tangent_w') or
                     mesh.attributes.new('gem2_export_authored_tangent_w', 'FLOAT', 'POINT'))
        attribute.data.foreach_set('value', [sign * point.value for point in native_tangent_w.data])
    _ints(mesh, 'gem2_export_position_valid', 'POINT', [int(v) for v in positions])
    _ints(mesh, 'gem2_export_normal_valid', 'CORNER', [int(v) for v in normals])
    _ints(mesh, 'gem2_export_tangent_valid', 'CORNER', [int(tangents)] * len(mesh.loops))
    _ints(mesh, 'gem2_export_flip_winding', 'FACE',
          [int(transform.to_3x3().determinant() < 0.0)] * len(mesh.polygons))
    duplicate['gem2_export_model_space'] = True


def export_normal_matrix(transform):
    """Keep finite collapsed/scaled edits exportable, without changing positions.

    A zero-scale part has no unique inverse normal transform. The cofactor
    still describes remaining surface directions; fully collapsed geometry
    keeps source normals instead. Callers report this approximation.
    """
    linear = transform.to_3x3()
    try:
        return linear.inverted().transposed()
    except ValueError:
        cofactor = linear.adjugated().transposed()
        return cofactor if any(value for row in cofactor for value in row) else Matrix.Identity(3)


class NativeRecordState:
    def __init__(self, obj, mesh_to_ply, unit_scale=1.0):
        self.obj, self.mesh = obj, obj.data
        mesh = self.mesh
        self.normal_matrix = export_normal_matrix(mesh_to_ply)
        self.transform_sign = -1.0 if mesh_to_ply.to_3x3().determinant() < 0.0 else 1.0
        self.prepared = obj.get('gem2_export_model_space') is True
        self.position_valid = _attribute(mesh, 'gem2_export_position_valid', 'POINT') if self.prepared else None
        self.normal_valid = _attribute(mesh, 'gem2_export_normal_valid', 'CORNER') if self.prepared else None
        self.authored_normal = _attribute(mesh, 'gem2_export_authored_normal', 'POINT') if self.prepared else None
        self.corner_normal = _attribute(mesh, 'gem2_export_corner_normal', 'CORNER') if self.prepared else None
        self.position_reference = _attribute(mesh, 'gem2_import_position', 'POINT')
        self.native_normal = _attribute(mesh, 'gem2_nrm', 'POINT')
        self.import_normal_matrix = _matrix(obj, 'gem2_ply_import_normal_matrix', 3)
        self.normals_unchanged, stale_normals = (normal_cache_state(obj, mesh)
                                               if not self.prepared else ([], 0))
        self.recovery = _normal_recovery(obj, stale_normals)
        if self.prepared:
            attachment = _matrix(obj, 'gem2_import_attachment_matrix')
            self.position_matrix_unchanged = bool(
                attachment is not None and mesh_to_ply == attachment.inverted())
        else:
            self.position_matrix_unchanged = mesh_to_ply == _matrix(obj, 'gem2_import_mesh_to_ply')
        self.position_matrix_unchanged = self.position_matrix_unchanged and unit_scale == 1.0
        tangent_valid = _attribute(mesh, 'gem2_export_tangent_valid', 'CORNER') if self.prepared else None
        self.tangents_transformable = bool(
            (all(point.value == 1 for point in tangent_valid.data) if tangent_valid else
             not self.prepared and self.position_reference is not None
             and all(tuple(v.co) == tuple(self.position_reference.data[v.index].vector)
                     for v in mesh.vertices)
             and all(self.normals_unchanged) and _unchanged_uvs(obj, mesh)
             and _topology(mesh) == obj.get('gem2_import_topology')))
        self.tangents_unchanged = bool(self.position_matrix_unchanged and self.tangents_transformable
            and (not self.prepared or self.position_valid is not None
                 and all(point.value == 1 for point in self.position_valid.data)))
        self.tangent_matrix = mesh_to_ply.to_3x3()
        self.position_bits = [_attribute(mesh, 'gem2_pos_bits_' + axis, 'POINT') for axis in 'xyz']
        self.normal_bits = [_attribute(mesh, 'gem2_nrm_bits_' + axis, 'POINT') for axis in 'xyz']
        self.uv_bits = [[_attribute(mesh, 'gem2_uv%d_bits_%s' % (channel, axis), 'POINT')
                         for axis in 'uv'] for channel in range(2)]
        self.uv_valid = []
        for channel in range(2):
            valid = _attribute(mesh, 'gem2_export_uv%d_valid' % channel, 'CORNER') if self.prepared else None
            self.uv_valid.append([point.value for point in valid.data] if valid else
                                 _uv_valid(obj, mesh, channel) if not self.prepared else
                                 [0] * len(mesh.loops))

    def tangent_sign(self, loop_index, sign, normal_record):
        # Tangent calculation can use Blender's re-encoded normal after a
        # reflected bake; reconcile its frame with the normal actually written.
        calculated_normal = self.normal_matrix @ self.mesh.loops[loop_index].normal
        written_normal = Vector(struct.unpack('<fff', normal_record))
        frame_sign = -1.0 if calculated_normal.dot(written_normal) < 0.0 else 1.0
        return sign * self.transform_sign * frame_sign

    def tangent_record(self, vertex_index, normal_record):
        tangent = self.mesh.attributes['gem2_tail'].data[vertex_index].vector.copy()
        sign = self.mesh.attributes['gem2_tail_w'].data[vertex_index].value
        if self.tangents_unchanged:
            return struct.pack('<4f', *tangent, sign)
        linear = self.tangent_matrix
        if self.prepared:
            tangent = self.mesh.attributes['gem2_export_authored_tangent'].data[vertex_index].vector.copy()
            sign = self.mesh.attributes['gem2_export_authored_tangent_w'].data[vertex_index].value
        elif self.import_normal_matrix is not None:
            linear = linear @ self.import_normal_matrix.inverted().transposed()
        normal = Vector(struct.unpack('<3f', normal_record)).normalized()
        tangent = transform_native_tangent(tangent, normal, linear)
        sign *= -1.0 if linear.determinant() < 0 else 1.0
        return struct.pack('<4f', *tangent, sign)

    @staticmethod
    def _raw_bits(attributes, index):
        if not all(attributes):
            return None
        return struct.pack('<III', *(int(attr.data[index].value) & 0xffffffff for attr in attributes))

    def position_record(self, index, position):
        if not self.position_matrix_unchanged:
            return None
        if self.prepared:
            unchanged = bool(self.position_valid and self.position_valid.data[index].value == 1)
        else:
            unchanged = bool(self.position_reference and
                tuple(self.mesh.vertices[index].co) == tuple(self.position_reference.data[index].vector))
        raw = self._raw_bits(self.position_bits, index) if unchanged else None
        # The snapshot proves no edit occurred; this bound only rejects an
        # unrelated attachment/frame, not edits smaller than a tolerance.
        if raw is not None and all(abs(a - b) <= 1e-5 for a, b in zip(position, struct.unpack('<fff', raw))):
            return raw
        return None

    def normal_record(self, loop_index):
        loop = self.mesh.loops[loop_index]
        index = loop.vertex_index
        unchanged = (bool(self.normal_valid and self.normal_valid.data[loop_index].value == 1)
                     if self.prepared else self.normals_unchanged[loop_index])
        native = self.native_normal
        if unchanged and native is not None:
            if self.prepared and self.authored_normal is not None:
                normal = self.normal_matrix @ self.authored_normal.data[index].vector
            elif self.import_normal_matrix is not None:
                normal = self.normal_matrix @ (self.import_normal_matrix @ native.data[index].vector)
            else:
                normal = self.normal_matrix @ loop.normal
        elif self.prepared and self.corner_normal is not None:
            normal = self.normal_matrix @ self.corner_normal.data[loop_index].vector
        else:
            normal = self.normal_matrix @ loop.normal
        raw = self._raw_bits(self.normal_bits, index) if unchanged else None
        point_unchanged = (bool(self.position_valid and self.position_valid.data[index].value == 1)
                           if self.prepared else bool(self.position_reference and
                           tuple(self.mesh.vertices[index].co) == tuple(self.position_reference.data[index].vector)))
        if (raw is not None and native and self.position_matrix_unchanged and point_unchanged
                and tuple(struct.unpack('<fff', raw)) == tuple(native.data[index].vector)
                and _same_normal_direction(normal, Vector(struct.unpack('<fff', raw)), 1e-6)):
            return raw
        if raw is not None and all(abs(a - b) <= 1e-7 for a, b in zip(normal, struct.unpack('<fff', raw))):
            return raw
        if normal.length_squared > 1e-20:
            normal.normalize()
        return struct.pack('<fff', *normal)

    def uv_record(self, loop_index, uv, channel=0):
        index = self.mesh.loops[loop_index].vertex_index
        attributes = self.uv_bits[channel]
        valid = self.uv_valid[channel][loop_index]
        reference = _attribute(self.mesh, 'gem2_import_uv' + ('' if channel == 0 else '1'), 'CORNER')
        result = bytearray()
        for axis in range(2):
            if (valid & (1 << axis) and attributes[axis] is not None and reference
                    and uv[axis] == reference.data[loop_index].vector[axis]):
                raw = struct.pack('<I', int(attributes[axis].data[index].value) & 0xffffffff)
                value = struct.unpack('<f', raw)[0]
                imported = struct.unpack('<f', struct.pack('<f', value if axis == 0 else 1.0 - value))[0]
                # Topology modifiers interpolate POINT attributes; their bit
                # patterns are usable only if they still describe this corner.
                if imported == reference.data[loop_index].vector[axis]:
                    result.extend(raw)
                    continue
            result.extend(struct.pack('<f', uv[axis] if axis == 0 else 1.0 - uv[axis]))
        return result


def triangle_record_order(indices, sources, raw_values, reverse_winding):
    """Only restore a cyclic start corner, never authored flips or seam records."""
    if reverse_winding:
        indices = (indices[0], indices[2], indices[1])
        sources = (sources[0], sources[2], sources[1]) if sources is not None else None
    if sources is not None and raw_values is not None and len(set(sources)) == 3:
        for offset in range(3):
            if sources[offset:] + sources[:offset] == raw_values:
                return indices[offset:] + indices[:offset]
    return indices


def native_mror(obj):
    return bool(obj.get('gem2_ply_mror') is True or any(
        material and material.get('gem2_ply_mror') is True for material in obj.data.materials))


def native_palettes(obj, skin_names, armature=None):
    """Remap and extend local slots using the caller's export SKIN snapshot."""
    if (obj.get('gem2_ply_native_skin_order') is not True
            and not any(material and material.get('gem2_ply_skin_names')
                        for material in obj.data.materials)):
        return None
    try:
        from .native_rig_contract import renamed_bones
        names_live = renamed_bones(armature or obj.get('gem2_ply_armature'))
        original_names = json.loads(obj.get('gem2_ply_skin_names', '[]'))
        name_indices = {name: i + 1 for i, name in enumerate(skin_names)}
        missing_names = set()
        result = []
        for material in obj.data.materials:
            names = material.get('gem2_ply_skin_names') if material else None
            names = json.loads(names) if isinstance(names, str) else names
            names = names if isinstance(names, (tuple, list)) else original_names
            value = material.get('gem2_ply_palette') if material else None
            palette = json.loads(value) if isinstance(value, str) else value
            if palette is None or palette == []:
                result.append([0] + list(range(1, len(skin_names) + 1)))
                continue
            if not isinstance(palette, (tuple, list)) or not 0 < len(palette) <= 255:
                return None
            remapped = []
            for index in palette:
                index = int(index)
                if index == 0:
                    remapped.append(0)
                elif 0 < index <= len(names):
                    name = names[index - 1]
                    name = names_live.get(name, name)
                    if name not in name_indices:
                        missing_names.add(name)
                    remapped.append(name_indices.get(name, 0))
                else:
                    return None
            result.append(remapped)
        if missing_names:
            print(_('skin.warn.missing_palette_names',
                    names=', '.join(sorted(missing_names, key=str.casefold))))
        for tri in obj.data.loop_triangles:
            palette = result[tri.material_index]
            for index in tri.vertices:
                for influence in obj.data.vertices[index].groups:
                    bone = name_indices.get(obj.vertex_groups[influence.group].name)
                    if influence.weight > 1e-6 and bone is not None and bone not in palette:
                        if len(palette) >= 255:
                            raise ValueError('Native MESH bone palette exceeds 255 slots after weight edits')
                        palette.append(bone)
        return result or None
    except (TypeError, KeyError, json.JSONDecodeError):
        return None


def validate_export_layout(obj):
    """Generic reconstruction must not silently discard unsupported fields."""
    if obj.get('gem2_ply_native_vert') is not True:
        return
    fvfs = [int(obj.get('gem2_ply_fvf', 0) or 0)]
    fvfs.extend(int(mat.get('gem2_ply_fvf', 0) or 0) for mat in obj.data.materials if mat)
    for fvf in fvfs:
        if fvf and ((fvf & 0xe) not in (2, 8) or fvf & 0xa0 or ((fvf >> 8) & 0xf) > 2
                    or fvf & 0xffff0000):
            raise ValueError('Unsupported native PLY layout 0x%x; generic export cannot preserve all fields' % fvf)


def export_has_skin(obj, arm_obj):
    if not arm_obj or not arm_obj.data.bones:
        return False
    from .vehicle_io import RIGID_MOD_KEY
    if obj.get(RIGID_MOD_KEY):
        from .native_binding_contract import rigid_skin_bones
        return bool(rigid_skin_bones(obj, arm_obj))
    if obj.get('gem2_has_skin') is False:
        return any(g.weight > 1e-6 for v in obj.data.vertices for g in v.groups)
    return bool(obj.vertex_groups or obj.get('gem2_has_skin') is True or any(
        modifier.type == 'ARMATURE' and modifier.object is arm_obj for modifier in obj.modifiers))


def native_vert_flags(obj):
    values = {int(mat['gem2_ply_vert_flags']) for mat in obj.data.materials
              if mat and 'gem2_ply_vert_flags' in mat}
    return values.pop() if len(values) == 1 else int(obj.get('gem2_vert_flags', 7)) if not values else 7


def validate_skin_groups(obj, arm_obj):
    bones = {bone.name for bone in arm_obj.data.bones}
    unknown = {obj.vertex_groups[g.group].name for v in obj.data.vertices for g in v.groups
               if g.weight > 1e-6 and obj.vertex_groups[g.group].name not in bones}
    if unknown:
        print(_('skin.warn.ignored_orphan_groups', count=len(unknown),
                names=', '.join(sorted(unknown, key=str.casefold))))


def native_mesh_flags(material, flags):
    if material and 'gem2_ply_mesh_flags' in material:
        original = int(material['gem2_ply_mesh_flags'])
        # Culling, blend, skin layout and bump are editable contracts. Retain
        # other source bits, including lightmap and uniform specular colour.
        flags = (original & ~0xd53) | (flags & 0xd53) | 0x400
        if flags & 0x200 and 'gem2_ply_mesh_specular' not in material:
            raise ValueError('Native MESH specular colour is missing; re-import the source PLY')
    return flags


class NativeSkinState:
    """Shared raw/representable skin encoding for both native writers."""
    def __init__(self, mesh):
        self.weight = _attribute(mesh, 'gem2_skin_weight_bits', 'POINT')
        self.slots = _attribute(mesh, 'gem2_skin_slots_bits', 'POINT')
        self.unweighted = _attribute(mesh, 'gem2_import_unweighted', 'POINT')

    def opaque_record(self, index):
        if self.weight and self.slots and self.unweighted and self.unweighted.data[index].value == 1:
            return (struct.pack('<I', int(self.weight.data[index].value) & 0xffffffff),
                    struct.pack('<I', int(self.slots.data[index].value) & 0xffffffff))
        return None

    def record(self, index, influences, palette, allow_edit=False):
        total = sum(weight for weight, _group in influences)
        current = {group: weight / total for weight, group in influences} if total else {}
        if not current:
            return self.opaque_record(index)
        if self.weight and self.slots:
            raw = struct.pack('<II', int(self.weight.data[index].value) & 0xffffffff,
                              int(self.slots.data[index].value) & 0xffffffff)
            weight, *slots = struct.unpack('<f4B', raw)
            valid = [slot for slot in slots if slot]
            if 0 <= weight <= 1 and valid:
                values = [1.0] if len(valid) == 1 else [weight] + [(1 - weight) / (len(valid) - 1)] * (len(valid) - 1)
                expected = {}
                for slot, value in zip(valid, values):
                    if value <= 1e-6:
                        continue
                    if palette and slot >= len(palette):
                        break
                    group = palette[slot] - 1 if palette else slot - 1
                    if group < 0:
                        break
                    expected[group] = expected.get(group, 0) + value
                else:
                    if expected.keys() == current.keys() and all(abs(current[g] - w) <= 1e-7 for g, w in expected.items()):
                        return raw[:4], raw[4:]
        if not allow_edit or not 2 < len(current) <= 4:
            return None
        # One stored weight plus equal tail shares can express some three/four
        # bone edits, including repeated local slots. Others use the old Top2.
        for first in current:
            other = sorted(current.keys() - {first})
            for count in range(len(other), 4):
                for tail in combinations_with_replacement(other, count):
                    if set(tail) != set(other):
                        continue
                    weight = struct.unpack('<f', struct.pack('<f', current[first]))[0]
                    if any(abs((1 - weight) * tail.count(g) / count - current[g]) > 1e-7 for g in other):
                        continue
                    lookup = {bone - 1: slot for slot, bone in enumerate(palette) if bone} if palette else None
                    groups = [first, *tail]
                    slots = [lookup[g] if lookup is not None else g + 1 for g in groups]
                    return struct.pack('<f', weight), bytes(slots + [0] * (4 - len(slots)))
        return None
