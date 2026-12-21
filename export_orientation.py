"""Check local face orientation before baking object transforms or joining parts."""
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .i18n import _


def _array(collection, key, size=1, dtype=np.int32):
    values = np.empty(len(collection) * size, dtype=dtype)
    collection.foreach_get(key, values)
    return values.reshape((-1, size)) if size > 1 else values


@dataclass
class Orientation:
    flipped: set = field(default_factory=set)
    normals: set = field(default_factory=set)
    suspect: set = field(default_factory=set)
    signs: tuple = (1., 1., 1.)

    def rows(self, name):
        return [dict(object=name, orientation=kind, faces=len(indices),
                     face_indices=sorted(indices)[:6])
                for kind, indices in (('winding', self.flipped), ('corners', self.normals),
                                      ('suspect', self.suspect)) if indices]

    def apply(self, mesh):
        """The caller owns this disposable mesh. UVs and corner data follow flip()."""
        if not (self.flipped or self.normals):
            return
        normals = _array(mesh.corner_normals, 'vector', 3, np.float32)
        if len(self.flipped) == len(mesh.polygons):
            mesh.flip_normals()
        else:
            for index in self.flipped:
                mesh.polygons[index].flip()
        mesh.update()
        reference = _array(mesh.attributes['gem2_import_normal'].data, 'vector', 3, np.float32)
        reference *= self.signs
        for index in self.flipped | self.normals:
            face = mesh.polygons[index]
            start = face.loop_start
            for loop in range(start, start + face.loop_total):
                if index in self.flipped or normals[loop] @ reference[loop] < 0:
                    normals[loop] = reference[loop]
        mesh.normals_split_custom_set(normals.tolist())
        mesh.update()


def inspect_orientation(source, mesh):
    """Only a matching native triangle and unchanged positions authorize repair."""
    from .native_ply import _matrix
    result = Orientation()
    if not mesh.polygons:
        return result
    attrs = mesh.attributes
    ids = attrs.get('gem2_source_vertex_index')
    pos = attrs.get('gem2_import_position')
    ref = attrs.get('gem2_import_normal')
    raw = [attrs.get('gem2_source_triangle_i' + str(i)) for i in range(3)]
    basis = _matrix(source, 'gem2_ply_import_normal_matrix', 3)
    if (basis is not None and source.get('gem2_source_triangle_index_space') == 'SOURCE'
            and ids and ids.domain == 'POINT' and pos and pos.domain == 'POINT'
            and ref and ref.domain == 'CORNER' and all(a and a.domain == 'FACE' for a in raw)
            and len(mesh.loops) == 3 * len(mesh.polygons)
            and len(mesh.corner_normals) == len(mesh.loops)):
        vi = _array(mesh.loops, 'vertex_index')
        actual = _array(ids.data, 'value')[vi].reshape((-1, 3))
        expected = np.column_stack([_array(a.data, 'value') for a in raw])
        original = _array(pos.data, 'vector', 3, np.float32)
        xyz = _array(mesh.vertices, 'co', 3, np.float32)
        # Apply Scale can bake the reflection into vertex coordinates and
        # reverse loop order. Trust it only if the entire mesh agrees.
        if not np.array_equal(original, xyz):
            signs = np.where((original * xyz).sum(axis=0) < 0, -1., 1.)
            if np.array_equal(original * signs, xyz):
                result.signs = tuple(signs)
                original *= signs
        # Import swaps corners 1/2 for GEM's winding, except when the
        # attachment transform already reflected the geometry.
        if basis.determinant() * np.prod(result.signs) > 0:
            expected = expected[:, [0, 2, 1]]
        offset = (actual[:, :1] == expected).argmax(axis=1)
        expected = np.take_along_axis(expected, (offset[:, None] + np.arange(3)) % 3, axis=1)
        same = (actual == expected).all(axis=1)
        reverse = ~same & (actual == expected[:, [0, 2, 1]]).all(axis=1)
        stable = (original == xyz).all(axis=1)[vi].reshape((-1, 3)).all(axis=1)
        stable &= (actual != np.roll(actual, 1, axis=1)).all(axis=1)
        ref_n = _array(ref.data, 'vector', 3, np.float32)
        ref_n *= result.signs
        stable &= (np.einsum('ij,ij->i', ref_n, ref_n) > .5).reshape((-1, 3)).all(axis=1)
        current = _array(mesh.corner_normals, 'vector', 3, np.float32)
        inverted = (np.einsum('ij,ij->i', ref_n, current) < 0).reshape((-1, 3)).any(axis=1)
        result.flipped.update(np.flatnonzero(stable & reverse).tolist())
        result.normals.update(np.flatnonzero(stable & same & inverted).tolist())
        if np.all(stable & (same | reverse)):
            return result
    result.suspect = _suspect_faces(mesh) - result.flipped - result.normals
    return result


def _suspect_faces(mesh):
    """Without native evidence, warn only. Open sheets have no absolute outside."""
    import bmesh
    bm = bmesh.new()
    suspect = set()
    try:
        bm.from_mesh(mesh)
        bm.faces.index_update()
        parity = bytearray(len(bm.faces))
        for start in bm.faces:
            if start.tag:
                continue
            start.tag = True
            component = [start]
            closed = True
            for face in component:
                for edge in face.edges:
                    if not edge.is_manifold:
                        closed = False
                        continue
                    a, b = edge.link_faces
                    other = b if a == face else a
                    if not other.tag:
                        other.tag = True
                        parity[other.index] = parity[face.index] ^ (not edge.is_contiguous)
                        component.append(other)
            # Propagate edge orientation so a single bad face does not
            # implicate every correctly wound neighbour.
            minority = sum(parity[f.index] for f in component) > len(component) / 2
            if closed and len(component) >= 4:
                origin = start.verts[0].co
                volume3 = sum(face.calc_area() * face.normal.dot(face.verts[0].co - origin)
                              * (-1 if parity[face.index] else 1)
                              for face in component)
                minority = volume3 < 0
            suspect.update(face.index for face in component if parity[face.index] != minority)
    finally:
        bm.free()
    if mesh.has_custom_normals and len(mesh.corner_normals) == len(mesh.loops):
        normals = _array(mesh.corner_normals, 'vector', 3, np.float32)
        starts = _array(mesh.polygons, 'loop_start')
        mean = np.add.reduceat(normals, starts, axis=0)
        geom = _array(mesh.polygons, 'normal', 3, np.float32)
        dot = np.einsum('ij,ij->i', mean, geom)
        suspect.update(np.flatnonzero(dot < -.5 * np.diff(np.r_[starts, len(normals)])).tolist())
    return suspect


def messages(rows):
    seen = set()
    for row in rows:
        kind = row.get('orientation')
        if kind and (row['object'], kind) not in seen:
            seen.add((row['object'], kind))
            yield _('export_recovery.orientation_' + kind, name=row['object'], count=row['faces'],
                    faces=', '.join(map(str, row['face_indices'])))


def selection_notice(context, use_selection):
    from .multipart_export import collect_mesh_objects
    if use_selection and getattr(context, 'selected_objects', None) is None:
        # File Browser contexts may not expose the 3D view's selection.
        objects = [obj for obj in context.view_layer.objects if obj.select_get()]
        from types import SimpleNamespace
        context = SimpleNamespace(selected_objects=objects)
    try:
        objects = collect_mesh_objects(context, use_selection=use_selection)
    except RuntimeError:
        return ''  # The export operator handles missing or invalid selections.
    lines = []
    for obj in objects:
        if obj.mode == 'EDIT':
            obj.update_from_editmode()
        result = inspect_orientation(obj, obj.data)
        for row in result.rows(obj.name):
            lines.extend((obj.name, _('export_recovery.preview_' + row['orientation'], count=row['faces'])))
    return '\n'.join(lines)


@contextmanager
def oriented_object(source, check):
    import bpy
    if not (check.flipped or check.normals):
        yield source
        return
    copy = source.copy()
    mesh = copy.data = source.data.copy()
    try:
        check.apply(mesh)
        yield copy
    finally:
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.meshes.remove(mesh)
