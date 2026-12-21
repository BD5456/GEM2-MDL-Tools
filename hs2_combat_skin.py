"""HS2 native two-bone joint gradients and close garment correspondence.

Run once on a fresh target bind. Keep coverage, rest bones and source data;
the mesh-aware popliteal pass corrects the compact knee transition.
A close garment follows the *surface triangle*, not an arbitrary nearest
vertex. Remote/rigid accessories keep their authored skin.
"""
import json

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

PROPERTY = 'gem2_hs2_combat_skin'
VERSION = 8


def _roles(material):
    if material is None:
        return False, False
    from .close_fit import layer_kind
    metadata = material.get('hs2_source_metadata', '')
    try:
        md = json.loads(metadata) if metadata else {}
    except (TypeError, ValueError):
        md = {}
    shader = str(material.get('hs2_shader') or md.get('ShaderName') or '')
    semantic = str(material.get('mowas2_material_semantic_name', material.name)).casefold()
    # Explicit shader identity takes precedence over e.g. a garment called body.
    skin = ('skin' in shader.casefold() and 'body' in semantic and
            not any(s in semantic for s in ('liquid', 'eyeshadow', 'hair')))
    if not shader:
        skin = semantic.startswith(('cf_m_skin_body', 'cm_m_skin_body'))
    kind = layer_kind(material)
    garment = not skin and kind in {'clothing', 'inner', 'inner_sheer', 'overlay'}
    return skin, garment


def _reduce(rows):
    order = np.argsort(-rows, axis=1, kind='stable')[:, :2]
    reduced = np.zeros_like(rows)
    np.put_along_axis(reduced, order, np.take_along_axis(rows, order, 1), 1)
    reduced[reduced <= 1e-6] = 0.
    total = reduced.sum(1)
    valid = total > 0.
    reduced[valid] /= total[valid, None]
    return reduced


def _joint_gradient(rows, names, positions, triangles, selected, target):
    """Relax only existing elbow/knee pairs; never recenter source patellae.

    The target pivot is a search region, not a planar replacement for the
    source's directional joint anatomy. Keep every outside/foreign support
    fixed. No shoulder remap: its three-segment approximation is different.
    """
    from .hs2_skin_weights import surface_seam_graph
    canonical, edges, seams = surface_seam_graph(positions, triangles, rows)
    representatives = canonical == np.arange(len(rows))
    report = {'surface_seams': seams}
    for side in ('l', 'r'):
        for proximal, distal, fraction in (('foot1', 'foot2', .18), ('hand1', 'hand2', .20)):
            a, b = proximal + side, distal + side
            if any(n not in names or n not in target.data.bones for n in (a, b)):
                continue
            ca, cb = names.index(a), names.index(b)
            head = np.array(target.matrix_world @ target.data.bones[a].head_local)
            joint = np.array(target.matrix_world @ target.data.bones[b].head_local)
            axis = joint - head
            length = np.linalg.norm(axis)
            if length < 1e-6:
                continue
            axis /= length
            radius = length * fraction
            distance = np.abs((positions - joint) @ axis)
            mass = rows[:, ca] + rows[:, cb]
            mask = (selected & (mass > .999) & (np.abs(rows.sum(1)-mass) < 1e-8)
                    & (distance < radius * 1.8))
            # Do not diffuse into the rigid ends of an authored knee. This
            # previously spread a small tibial influence into pure thigh
            # rings, producing a long dent instead of a local flexion crease.
            if proximal == 'foot1':
                mask &= (rows[:, ca] > 1e-6) & (rows[:, cb] > 1e-6)
            active = mask & representatives
            # Include fixed boundary neighbors. Pruning them would create a
            # new discontinuity at the search radius or another bone support.
            region = edges[mask[edges].any(1)]
            region = np.vstack((region, region[:, ::-1]))
            original_value = rows[:, cb].copy()
            value = original_value.copy()
            size = np.linalg.norm(positions[region[:, 0]] - positions[region[:, 1]], axis=1)
            kernel = np.exp(-size ** 2 / (radius * .6) ** 2)
            count = np.bincount(region[:, 0], weights=kernel, minlength=len(rows))
            for _ in range(8):
                total = np.bincount(region[:, 0], weights=kernel * value[region[:, 1]], minlength=len(rows))
                fitted = np.divide(total, count, out=value.copy(), where=count > 0.)
                value[active] = .5 * value[active] + .5 * fitted[active]
            if proximal == 'foot1':
                # Remove local noise without replacing the source patella's
                # directional anatomy with the graph's broad average.
                value = np.clip(value, original_value-.08, original_value+.08)
            value = value[canonical]
            rows[mask, cb] = np.clip(value[mask], 0., 1.)
            rows[mask, ca] = 1. - rows[mask, cb]
            report[a] = int(mask.sum())
    return report


def _barycentric(point, vertices):
    a, b, c = vertices
    v0, v1, v2 = b - a, c - a, point - a
    aa, ab, bb = v0 @ v0, v0 @ v1, v1 @ v1
    denom = aa * bb - ab * ab
    if abs(denom) < 1e-18:
        return None
    y = (bb * (v2 @ v0) - ab * (v2 @ v1)) / denom
    z = (aa * (v2 @ v1) - ab * (v2 @ v0)) / denom
    weights = np.clip([1. - y - z, y, z], 0., 1.)
    return weights / weights.sum()


def wrist_surface_sampler(obj, positions, rows, names):
    """Optional nonmutating final-position glove correction for v2 binds.

    The game writer expands close-fit shells AFTER binding. At a sharp wrist
    weight gradient, sampling before expansion leaves the glove following a
    different hand/forearm mixture. Query the actual final point in either
    writer's coordinate frame. Only an existing, matching forearm/palm pair
    is eligible. This intentionally does not capture rigid details, abdomen,
    hips, fingers or generic old/native/PMX results.
    """
    from .hs2_skin_weights import applies
    if not applies(obj): return None
    try:
        version = json.loads(obj.get(PROPERTY, '{}')).get('version', 0)
    except (TypeError, ValueError, AttributeError):
        return None
    if version < 2: return None
    from .close_fit import is_overlay_material
    mesh = obj.data
    skins = {i for i,m in enumerate(mesh.materials) if _roles(m)[0]}
    overlays = {i for i,m in enumerate(mesh.materials)
                if _roles(m)[1] and is_overlay_material(m)}
    if not skins or not overlays: return None
    positions = np.asarray(positions, dtype=float)
    rows = np.asarray(rows, dtype=float)
    pairs = [{names.index(a), names.index(b)}
             for side in ('l','r') for a,b in [('hand2'+side,'palm1'+side)]
             if a in names and b in names]
    eligible = {}
    for i,row in enumerate(rows):
        support = set(np.flatnonzero(row>1e-6))
        if support in pairs: eligible[i] = support
    if not eligible: return None
    mesh.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in mesh.loop_triangles if t.material_index in skins],dtype=int)
    if not len(triangles): return None
    tree = BVHTree.FromPolygons(positions.tolist(), triangles.tolist(), all_triangles=True)
    limit = float(np.linalg.norm(np.ptp(positions[np.unique(triangles)],axis=0)))*.008
    cache = {}

    def sample(material, vertex, point):
        if material not in overlays or vertex not in eligible: return None
        key = (material, vertex)
        if key in cache: return cache[key]
        result = None
        hit, normal, face, distance = tree.find_nearest(Vector(point), limit)
        if hit is not None and face is not None and distance <= limit:
            triangle = triangles[face]
            bc = _barycentric(np.asarray(hit), positions[triangle])
            if bc is not None:
                donor = bc @ rows[triangle]
                support = set(np.flatnonzero(donor>1e-6))
                if support <= eligible[vertex] and np.minimum(rows[vertex],donor).sum() >= .85:
                    donor[donor<=1e-6] = 0.
                    total = donor.sum()
                    if total > 1e-8: result = donor/total
        cache[key] = result
        return result
    sample.cache = cache
    return sample


def fit(mesh, target):
    """Fresh-bound HS2 only; an export never reapplies this smoothing."""
    if not mesh.get('gem2_hs2_aligned') or mesh.get('mowas2_source_mode') != 'hs2':
        return dict(skipped='not HS2')
    if PROPERTY in mesh:
        return json.loads(mesh[PROPERTY])
    names = [g.name for g in mesh.vertex_groups]
    positions = np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices], dtype=float)
    rows = np.zeros((len(positions), len(names)), dtype=float)
    for vertex in mesh.data.vertices:
        for assignment in vertex.groups:
            rows[vertex.index, assignment.group] = assignment.weight
    original = rows.copy()
    mesh.data.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles], dtype=int)
    materials = np.array([t.material_index for t in mesh.data.loop_triangles])
    skin_slots, garment_slots = [], []
    for i, material in enumerate(mesh.data.materials):
        skin, garment = _roles(material)
        if skin: skin_slots.append(i)
        if garment: garment_slots.append(i)
    skin_triangles = triangles[np.isin(materials, skin_slots)]
    report = dict(version=VERSION, policy='seam_continuous_anatomical_surface_v7',
                  skin_slots=skin_slots, garments={}, joints={}, changed_vertices=0)
    if not len(skin_triangles):
        report['skipped'] = 'no identified body skin'
        mesh[PROPERTY] = json.dumps(report, sort_keys=True)
        return report
    skin_vertices = np.unique(skin_triangles)
    selected = np.zeros(len(rows), bool)
    selected[skin_vertices] = True
    report['joints'] = _joint_gradient(rows, names, positions, skin_triangles, selected, target)
    from .hs2_skin_weights import refine_joint_pairs
    bones = {b.name: dict(head=target.matrix_world @ b.head_local,
                         tail=target.matrix_world @ b.tail_local) for b in target.data.bones}
    rows, report['profiles'] = refine_joint_pairs(rows, names, positions, bones, selected)
    from .hs2_knee_support import support, apply_geometry
    before_knee_rows = rows.copy()
    fitted_positions, rows, jacobians, report['knee_support'] = support(
        positions, rows, names, bones, selected, skin_triangles)
    # Close clothing follows the same body surface displacement, rather
    # than evaluating a different field at an offset shell position.
    old_tree = BVHTree.FromPolygons(positions.tolist(), skin_triangles.tolist(), all_triangles=True)
    span = float(np.linalg.norm(np.ptp(positions[skin_vertices], axis=0)))
    distance_limit = span*.008
    delta = fitted_positions-positions
    follow = {}
    for slot in garment_slots:
        moved = 0
        for i in np.unique(triangles[materials == slot]):
            if selected[i]:
                continue
            hit, normal, face, distance = old_tree.find_nearest(Vector(positions[i]), distance_limit)
            if hit is None or face is None or distance > distance_limit:
                continue
            triangle = skin_triangles[face]
            if not (np.linalg.norm(delta[triangle], axis=1) > 1e-10).any():
                continue
            bc = _barycentric(np.asarray(hit), positions[triangle])
            if bc is None or np.minimum(before_knee_rows[i], bc@before_knee_rows[triangle]).sum() < .70:
                continue
            fitted_positions[i] += bc@delta[triangle]
            moved += 1
        follow[mesh.data.materials[slot].name] = moved
    report['knee_garment_follow'] = follow
    apply_geometry(mesh, positions, fitted_positions, jacobians)
    positions = fitted_positions
    tree = BVHTree.FromPolygons(positions.tolist(), skin_triangles.tolist(), all_triangles=True)
    span = float(np.linalg.norm(np.ptp(positions[skin_vertices], axis=0)))
    distance_limit = span * .008
    for slot in garment_slots:
        ids = np.unique(triangles[materials == slot])
        candidates, compatible = [], []
        for i in ids:
            if selected[i]:
                continue
            # Deliberately rigid details retain their mechanical attachment.
            rigid = np.flatnonzero(rows[i] > 1e-6)
            hit, normal, face, distance = tree.find_nearest(Vector(positions[i]), distance_limit)
            if hit is None or face is None or distance > distance_limit:
                continue
            triangle = skin_triangles[face]
            bc = _barycentric(np.array(hit), positions[triangle])
            if bc is None:
                continue
            donor = bc @ rows[triangle]
            # A distant body part (e.g. forearm near torso) must not capture
            # this surface. Require substantial common named-bone support.
            overlap = np.minimum(rows[i], donor).sum()
            if overlap < .70:
                continue
            if len(rigid)==1:
                # A source forearm/sleeve may have an abrupt rigid endpoint
                # inside the elbow transition. Only extend that existing
                # anatomical pair; never capture rigid torso/accessory rows.
                donor_names={names[c] for c in np.flatnonzero(donor>1e-6)}
                pairs=[{p+'1'+s,p+'2'+s} for p in ('hand','foot') for s in ('l','r')]
                if overlap<.85 or not any(donor_names<=pair and names[rigid[0]] in pair for pair in pairs):
                    continue
            candidates.append(int(i)); compatible.append(donor)
        if candidates:
            rows[candidates] = _reduce(np.array(compatible))
        report['garments'][mesh.data.materials[slot].name] = len(candidates)
    changed = np.flatnonzero(np.max(np.abs(rows - original), axis=1) > 1e-7)
    groups = list(mesh.vertex_groups)
    for i in changed:
        old = set(np.flatnonzero(original[i] > 0.))
        current = set(np.flatnonzero(rows[i] > 0.))
        for column in old - current:
            groups[int(column)].remove([int(i)])
        for column in current:
            groups[int(column)].add([int(i)], float(rows[i, column]), 'REPLACE')
    report['changed_vertices'] = len(changed)
    report['maximum_search'] = distance_limit
    mesh[PROPERTY] = json.dumps(report, sort_keys=True)
    mesh.data.update()
    return report
