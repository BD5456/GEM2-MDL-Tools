"""GOH-only tight clothing consistency during KK lower-body shape adjustment.

The garment keeps its modeled offset from the body and follows the body's
spatial displacement field. No skin weights, UVs, normals, or topology change.
Loose garments and the MOWAS2 route retain their existing behavior.
"""
from mathutils import Vector
from mathutils.bvhtree import BVHTree

VERSION = 1
BODY_CURVE_VERSION = 12


def enabled(source_mode, route):
    return source_mode == 'kk' and str(route).upper() in {'GOH', 'CUSTOM'}


def _smooth(value):
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def _barycentric(point, a, b, c):
    u, v, w = b - a, c - a, point - a
    uu, uv, vv = u.dot(u), u.dot(v), v.dot(v)
    denominator = uu * vv - uv * uv
    if abs(denominator) < 1e-18:
        return None
    beta = (vv * w.dot(u) - uv * w.dot(v)) / denominator
    gamma = (uu * w.dot(v) - uv * w.dot(u)) / denominator
    weights = [max(0.0, 1.0 - beta - gamma), max(0.0, beta), max(0.0, gamma)]
    total = sum(weights)
    return tuple(value / total for value in weights)


def build_plan(mesh, body_vertices, follow_vertices, protected, fit_gains,
               min_z, max_z):
    """Match close lower-body cloth to body triangles before either moves.

    fit_gains comes from the existing material/clearance classifier. A local
    distance gate prevents an otherwise fitted material from pulling a loose
    flap to a distant body surface. Only the geometric lower-body displacement
    will be transferred; arm and upper-body corrections remain independent.
    """
    body = set(body_vertices) - set(protected)
    tight = {i for i in follow_vertices if fit_gains.get(i, 0.0) >= 1.0 - 1e-6}
    tight -= body | set(protected)
    if not body or not tight:
        return {'matches': [], 'reason': 'no tight lower-body layer'}
    world = [mesh.matrix_world @ vertex.co for vertex in mesh.data.vertices]
    candidates = [i for i in sorted(tight) if min_z <= world[i].z <= max_z]
    if not candidates:
        return {'matches': [], 'reason': 'outside lower-body region'}
    mesh.data.calc_loop_triangles()
    faces = [tuple(triangle.vertices) for triangle in mesh.data.loop_triangles
             if all(i in body for i in triangle.vertices)
             and min(world[i].z for i in triangle.vertices) <= max_z
             and max(world[i].z for i in triangle.vertices) >= min_z]
    if not faces:
        return {'matches': [], 'reason': 'no body surface'}
    lower = Vector((min(p.x for p in world), min(p.y for p in world), min(p.z for p in world)))
    upper = Vector((max(p.x for p in world), max(p.y for p in world), max(p.z for p in world)))
    limit = max(1e-6, (upper - lower).length * 0.012)
    tree = BVHTree.FromPolygons(world, faces, all_triangles=True)
    matches = []
    for index in candidates:
        point, _normal, face_index, distance = tree.find_nearest(world[index], limit)
        if point is None or distance is None:
            continue
        ids = faces[face_index]
        barycentric = _barycentric(point, *(world[i] for i in ids))
        if barycentric is None:
            continue
        gain = 1.0 - _smooth((distance / limit - 0.5) * 2.0)
        if gain > 1e-7:
            matches.append((index, ids, barycentric, gain))
    return {'matches': matches, 'distance_limit': limit,
            'candidate_vertices': len(candidates), 'body_triangles': len(faces)}


def apply_plan(mesh, plan, lower_displacements):
    """Replace only the lower-body delta; retain each cloth vertex's offset."""
    inverse_linear = mesh.matrix_world.inverted_safe().to_3x3()
    replacements = []
    zero = Vector((0.0, 0.0, 0.0))
    for index, ids, weights, gain in plan.get('matches', ()):
        target = sum((lower_displacements.get(i, zero) * weight
                      for i, weight in zip(ids, weights)), zero.copy())
        correction = (target - lower_displacements.get(index, zero)) * gain
        if correction.length > 1e-8:
            replacements.append((index, inverse_linear @ correction, correction.length))
    # Plan all corrections against the unmodified body field first.
    for index, correction, _length in replacements:
        mesh.data.vertices[index].co += correction
    return {'version': VERSION, 'matched_vertices': len(plan.get('matches', ())),
            'changed': len(replacements),
            'maximum_correction': max((r[2] for r in replacements), default=0.0),
            'changed_indices': [r[0] for r in replacements],
            'policy': 'tight_lower_cloth_follows_body_displacement_no_weight_change'}
