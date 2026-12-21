"""NZ-only two-influence shoulder and elevated-heel skin correction.

Keep the visible native garment and immutable animation rest. The shoulder fit uses
diverse sampled GOH joint deltas to reduce surface strain, rather than treating
an authored NZ collar as half torso / half arm everywhere. No ANM/game path is
needed at runtime. This is a static skin approximation, not pose correctives.
"""
import json
import heapq
from pathlib import Path

import numpy as np

VERSION = 3
SHOULDER_PROPERTY = 'gem2_nz_shoulder_anatomy'
ANKLE_PROPERTY = 'gem2_nz_ankle_anatomy'
OVERLAP_PROPERTY = 'gem2_nz_native_overlaps'


def _smooth(a, b, values):
    t = np.clip((values-a)/max(b-a, 1e-12), 0., 1.)
    return t*t*(3.-2.*t)


def _read(mesh):
    names = [g.name for g in mesh.vertex_groups]
    points = np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices], dtype=float)
    rows = np.zeros((len(points), len(names)))
    for vertex in mesh.data.vertices:
        for assignment in vertex.groups:
            rows[vertex.index, assignment.group] = assignment.weight
    return points, rows, names


def _write_pairs(mesh, before, after, names):
    changed = np.max(np.abs(after-before), axis=1) > 1e-7
    for i in np.flatnonzero(changed):
        for col in np.flatnonzero(np.abs(after[i]-before[i]) > 1e-7):
            if after[i, col] > 1e-7:
                mesh.vertex_groups[names[col]].add([int(i)], float(after[i, col]), 'REPLACE')
            else:
                mesh.vertex_groups[names[col]].remove([int(i)])
    return int(changed.sum())


def capture_native_overlaps(mesh, arm):
    """Remember authored garment coverage before posing or changing skin.

    These are nearby, separate open rims, not a UV seam to weld. Match only
    similarly oriented surfaces on different connected components with close
    native shoulder support. A neck, detached ornament or overlapping reverse
    layer must not acquire a new deform chain. Distances scale with the native
    upper arm; no character vertex list or material-name rule is shipped.
    """
    points, rows, names = _read(mesh)
    mesh.data.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles], dtype=int)
    edges = np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    sizes = [float((arm.matrix_world @ arm.data.bones['Elbow_'+s].head_local
                    - arm.matrix_world @ arm.data.bones['Arm_'+s].head_local).length)
             for s in ('L', 'R')]
    tolerance = max(min(sizes)*3e-6, 1e-8)
    _, inverse = np.unique(np.round(points/tolerance), axis=0, return_inverse=True)
    parent = np.arange(int(inverse.max())+1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for a, b in inverse[edges]:
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)
    components = np.array([root(i) for i in inverse])
    _, first, count = np.unique(np.sort(inverse[edges], axis=1), axis=0,
                                return_index=True, return_counts=True)
    boundary = np.unique(edges[first[count == 1]])
    tri = points[triangles]
    face_normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals = np.zeros_like(points)
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-20)
    pairs = set()
    if 'UpperBody2' not in names:
        report = dict(version=2, vertices=len(points), pairs=[],
                      surface_controls=[], rim_band=[],
                      warning='No native chest support; kept the original surfaces')
        mesh[OVERLAP_PROPERTY] = json.dumps(report, sort_keys=True)
        return report
    if 'UpperBody2' in names:
        chest = rows[:, names.index('UpperBody2')]
        for side, size in zip(('L', 'R'), sizes):
            support = [names.index(n+'_'+side) for n in ('Shoulder', 'Arm', 'ArmTwist')
                       if n+'_'+side in names]
            arm_mass = rows[:, support].sum(1)
            candidates = boundary[(chest[boundary] > .45) & (arm_mass[boundary] > .02)]
            for i in candidates:
                distances = np.linalg.norm(points[candidates]-points[i], axis=1)
                valid = ((components[candidates] != components[i])
                         & (distances < size*.115)
                         & (normals[candidates] @ normals[i] > .2)
                         & (np.max(np.abs(rows[candidates]-rows[i]), axis=1) < .30))
                if valid.any():
                    j = int(candidates[np.argmin(np.where(valid, distances, np.inf))])
                    pairs.add(tuple(sorted((int(i), j))))
    # The free garment rim is an authored contour, not an unconstrained
    # interior edge. Preserve its native skin gradient over a short geodesic
    # band. Averaging connected contact points flattened that gradient and
    # left an abrupt change against the independently optimized shoulder cap.
    from .hs2_skin_weights import surface_seam_graph
    canonical, graph_edges, _ = surface_seam_graph(points, triangles, rows)
    arms = [names.index(n+'_'+s) for s in ('L', 'R')
            for n in ('Shoulder', 'Arm', 'ArmTwist') if n+'_'+s in names]
    arm_mass = rows[:, arms].sum(1)
    chest = rows[:, names.index('UpperBody2')]
    rims = boundary[(chest[boundary] > .2) & (arm_mass[boundary] > 1e-5)]
    radius = min(sizes)*.22
    adjacent = [[] for _ in points]
    for a, b in graph_edges:
        length = float(np.linalg.norm(points[a]-points[b]))
        adjacent[a].append((int(b), length))
        adjacent[b].append((int(a), length))
    distances = np.full(len(points), np.inf)
    queue = [(0., int(i)) for i in np.unique(canonical[rims])]
    for _, i in queue:
        distances[i] = 0.
    heapq.heapify(queue)
    while queue:
        distance, i = heapq.heappop(queue)
        if distance > distances[i] or distance >= radius:
            continue
        for j, step in adjacent[i]:
            candidate = distance+step
            if candidate < min(distances[j], radius):
                distances[j] = candidate
                heapq.heappush(queue, (candidate, j))
    fade = 1.-_smooth(0., radius, distances[canonical])
    band = np.flatnonzero(fade > 1e-7)

    # A loose sleeve has distal arm support on its connected component; the
    # body's open upper rim does not. Capture the body-to-garment surface
    # correspondence before any per-bone stretch, without relying on material
    # names or on nearest vertices sharing the same tessellation.
    elbows = [names.index('Elbow_'+s) for s in ('L', 'R') if 'Elbow_'+s in names]
    distal = rows[:, elbows].sum(1)
    component_distal = np.zeros(len(parent))
    np.maximum.at(component_distal, components, distal)
    controls = []
    for i in np.unique(np.asarray(sorted(pairs), dtype=int).reshape(-1)):
        if component_distal[components[i]] > .02:
            continue
        donor = ((component_distal[components[triangles[:, 0]]] > .5)
                 & (components[triangles[:, 0]] != components[i])
                 & ((chest[triangles] > .2).all(1)))
        ids = np.flatnonzero(donor)
        if not len(ids):
            continue
        index, bary, nearest = _closest_surface(points[triangles[ids]], points[i])
        face = int(ids[index])
        if np.linalg.norm(points[i]-nearest) >= min(sizes)*.115:
            continue
        normal = face_normals[face]/max(np.linalg.norm(face_normals[face]), 1e-20)
        if normal @ normals[i] <= .2:
            continue
        frame = _surface_frame(points[triangles[face]])
        if abs(np.linalg.det(frame)) < 1e-12:
            continue
        controls.append(dict(vertex=int(i), triangle=triangles[face].tolist(),
            barycentric=bary.tolist(), offset=np.linalg.solve(frame, points[i]-nearest).tolist(),
            # Unit normal thickness follows the longitudinal uniform scale.
            native_area=float(np.linalg.norm(face_normals[face]))))
    report = dict(version=2, vertices=len(points), pairs=sorted(pairs),
                  rim_band=[[int(i), float(fade[i])] for i in band],
                  surface_controls=controls, native_upper_arm=float(min(sizes)),
                  policy='native_free_rim_and_under_garment_surface')
    mesh[OVERLAP_PROPERTY] = json.dumps(report, sort_keys=True)
    return report


def _preserve_overlaps(rows, original, names, canonical, edges, captured):
    """Retain the native free-edge weight gradient, not a contact-group mean."""
    if captured.get('vertices') != len(rows):
        return dict(pairs=0, warning='No matching native open-rim capture')
    pairs = np.asarray(captured.get('pairs', []), dtype=int).reshape(-1, 2)
    fade = np.zeros(len(rows))
    for i, value in captured.get('rim_band', []):
        fade[int(i)] = value
    report = dict(pairs=0, sides={})
    for side in 'lr':
        a, b = names.index('ik_updown'), names.index('hand1'+side)
        region = ((original[:, a]+original[:, b] > .99999)
                  & (np.abs(original.sum(1)-original[:, a]-original[:, b]) < 1e-8))
        use = pairs[region[pairs].all(1)]
        if not len(use):
            report['sides'][side] = dict(pairs=0, vertices=0)
            continue
        values = rows[:, b]+fade*(original[:, b]-rows[:, b])
        values = values[canonical]
        changed = region & (np.abs(values-rows[:, b]) > 1e-8)
        before_gap = float(np.max(np.abs(rows[use[:, 0], b]-rows[use[:, 1], b])))
        rows[changed, b] = values[changed]
        rows[changed, a] = 1.-values[changed]
        report['sides'][side] = dict(pairs=len(use), vertices=int(changed.sum()),
            maximum_rim_weight_gap_before=before_gap,
            maximum_rim_weight_gap_after=float(np.max(np.abs(rows[use[:, 0], b]-rows[use[:, 1], b]))))
        report['pairs'] += len(use)
    return report


def _surface_frame(triangle):
    a, b = triangle[1]-triangle[0], triangle[2]-triangle[0]
    n = np.cross(a, b)
    n /= max(np.linalg.norm(n), 1e-20)
    return np.column_stack((a, b, n))


def _closest_surface(triangles, point):
    """Closest point on triangles, including their edges, with barycentrics."""
    a, u, v = triangles[:, 0], triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
    relative = point-a
    uu, uv, vv = (u*u).sum(1), (u*v).sum(1), (v*v).sum(1)
    ru, rv = (relative*u).sum(1), (relative*v).sum(1)
    det = uu*vv-uv*uv
    s = (ru*vv-rv*uv)/np.maximum(det, 1e-20)
    t = (rv*uu-ru*uv)/np.maximum(det, 1e-20)
    bary = np.column_stack((1.-s-t, s, t))
    inside = (bary >= 0.).all(1) & (det > 1e-20)
    candidates = [bary]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        axis = triangles[:, j]-triangles[:, i]
        z = np.clip(((point-triangles[:, i])*axis).sum(1)/np.maximum((axis*axis).sum(1), 1e-20), 0., 1.)
        edge_bary = np.zeros_like(bary)
        edge_bary[:, i], edge_bary[:, j] = 1.-z, z
        candidates.append(edge_bary)
    candidates = np.stack(candidates)
    locations = np.einsum('ktv,tvj->ktj', candidates, triangles)
    distances = ((locations-point)**2).sum(2)
    distances[0, ~inside] = np.inf
    kind, index = np.unravel_index(np.argmin(distances), distances.shape)
    return int(index), candidates[kind, index], locations[kind, index]


def _restore_overlap_surface(mesh, points, rows, names, canonical, edges, captured):
    """Undo differential rim stretch on the covered body, leaving cloth intact.

    Use the native closest triangle and offset; carry that offset in the
    garment's final local frame. Follow the same triangle's skin gradient.
    Fade through the body's first adjacent ring, never weld independent layers
    or extend a visible garment edge. UVs and the accepted shoulder cap stay.
    """
    controls = captured.get('surface_controls', [])
    if captured.get('vertices') != len(points) or not controls:
        return dict(vertices=0)
    fitted = points.copy()
    original_rows = rows.copy()
    delta, total = np.zeros_like(points), np.zeros(len(points))
    weight_delta = np.zeros_like(rows)
    rim = []
    for control in controls:
        i = int(canonical[control['vertex']])
        ids = np.array(control['triangle'], dtype=int)
        bary = np.array(control['barycentric'])
        frame = _surface_frame(points[ids])
        area = np.linalg.norm(np.cross(frame[:, 0], frame[:, 1]))
        frame[:, 2] *= np.sqrt(area/max(control['native_area'], 1e-20))
        desired = bary @ points[ids]+frame @ np.array(control['offset'])
        desired_weights = bary @ rows[ids]
        # Both layers must have the same two-influence chain at the rim.
        # Do not change a foreign chain or discard a third supporting bone.
        support = np.flatnonzero((desired_weights > 1e-6) | (rows[i] > 1e-6))
        support_names = {names[k] for k in support}
        if (len(support) > 2 or 'ik_updown' not in support_names
                or not any(support_names <= {'ik_updown', 'hand1'+s} for s in 'lr')):
            continue
        delta[i] += desired-points[i]
        weight_delta[i] += desired_weights-rows[i]
        total[i] += 1.
        rim.append(i)
    rim = np.unique(rim)
    if not len(rim):
        return dict(vertices=0)
    delta[rim] /= total[rim, None]
    weight_delta[rim] /= total[rim, None]
    # Only topological neighbors on the inner surface participate. The outer
    # sleeve's matching positions are deliberately not graph neighbors.
    touching = edges[np.isin(edges, rim).any(1)]
    neighbor_delta, neighbor_weight, count = np.zeros_like(points), np.zeros_like(rows), np.zeros(len(rows))
    for a, b in touching:
        if a in rim and b not in rim:
            source, dest = a, b
        elif b in rim and a not in rim:
            source, dest = b, a
        else:
            continue
        if not np.array_equal(rows[dest] > 1e-6, rows[source] > 1e-6):
            continue
        neighbor_delta[dest] += delta[source]
        neighbor_weight[dest] += weight_delta[source]
        count[dest] += 1.
    neighbors = np.flatnonzero(count)
    delta[neighbors] = .5*neighbor_delta[neighbors]/count[neighbors, None]
    weight_delta[neighbors] = .5*neighbor_weight[neighbors]/count[neighbors, None]
    delta, weight_delta = delta[canonical], weight_delta[canonical]
    fitted += delta
    rows += weight_delta
    changed = np.linalg.norm(delta, axis=1) > 1e-7
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
    affected = triangles[changed[triangles].any(1)]
    old, new = points[affected], fitted[affected]
    old_normals = np.cross(old[:, 1]-old[:, 0], old[:, 2]-old[:, 0])
    new_normals = np.cross(new[:, 1]-new[:, 0], new[:, 2]-new[:, 0])
    if (not np.isfinite(fitted).all()
            or ((old_normals*new_normals).sum(1) <= 0.).any()):
        rows[:] = original_rows
        return dict(vertices=0, warning='Native under-cloth repair would fold a face; kept original geometry')
    _transport_patch_normals(mesh, points, fitted, changed)
    inverse = mesh.matrix_world.inverted_safe()
    from mathutils import Vector
    for i in np.flatnonzero(changed):
        mesh.data.vertices[int(i)].co = inverse @ Vector(fitted[i])
    mesh.data.update()
    return dict(vertices=int(changed.sum()), controls=len(rim),
                indices=[int(i) for i in np.flatnonzero(changed)],
                maximum_move=float(np.linalg.norm(delta, axis=1).max()),
                cloth_geometry_unchanged=True, policy='native_under_garment_surface_offset')


def _transport_patch_normals(mesh, before, after, changed):
    """Transport authored split normals only on the repaired inner patch."""
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
    use = changed[triangles].any(1)
    faces = triangles[use]
    old = np.array([_surface_frame(t) for t in before[faces]])
    new = np.array([_surface_frame(t) for t in after[faces]])
    valid = np.abs(np.linalg.det(old)) > 1e-10
    maps = new[valid] @ np.linalg.inv(old[valid])
    matrices, count = np.zeros((len(before), 3, 3)), np.zeros(len(before))
    for corner in range(3):
        np.add.at(matrices, faces[valid, corner], maps)
        np.add.at(count, faces[valid, corner], 1.)
    active = changed & (count > 0.)
    matrices[active] /= count[active, None, None]
    matrices[~active] = np.eye(3)
    matrices[np.abs(np.linalg.det(matrices)) < 1e-8] = np.eye(3)
    loops = np.array([l.vertex_index for l in mesh.data.loops])
    normals = np.array([n.vector[:] for n in mesh.data.corner_normals])
    # Fresh freezes are world-space identity. Keep the general normal frame
    # here for callers that retain a nonidentity object matrix.
    world = np.array(mesh.matrix_world.to_3x3())
    mapped = np.einsum('ni,nij->nj', normals @ np.linalg.inv(world), np.linalg.inv(matrices)[loops]) @ world
    mapped /= np.maximum(np.linalg.norm(mapped, axis=1)[:, None], 1e-20)
    normals[active[loops]] = mapped[active[loops]]
    mesh.data.normals_split_custom_set(normals.tolist())


def _fit_pair(points, foot, edges, active, rotations, offsets, prior, smoothing, scale):
    """Bounded Gauss-Newton on real surface edge lengths over fixed motions.

    Only one normalized two-bone scalar is solved per vertex. Include fixed
    boundary neighbors; graph regularization keeps the field coherent across
    the sleeve. A seam graph is constructed before this solve by the caller.
    """
    D = np.einsum('pij,nj->pni', rotations-np.eye(3), points)+offsets[:, None, :]
    ii, jj = edges.T
    length = np.linalg.norm(points[ii]-points[jj], axis=1)
    valid = length > 1e-4*scale
    ii, jj, length = ii[valid], jj[valid], length[valid]
    kernel = smoothing/np.maximum(length, .15*scale)
    original = foot.copy()
    value = original.copy()
    count = len(points)

    def energy(v):
        posed = points+D*v[None, :, None]
        residual = np.linalg.norm(posed[:, ii]-posed[:, jj], axis=2)-length
        return float(np.sum(residual*residual)+prior*np.sum((v-original)**2)
                     +np.sum(kernel*(v[ii]-v[jj])**2))

    initial = energy(value)
    for _ in range(15):
        posed = points+D*value[None, :, None]
        edge = posed[:, ii]-posed[:, jj]
        size = np.linalg.norm(edge, axis=2)
        unit = edge/np.maximum(size[:, :, None], 1e-10)
        ga = np.sum(unit*D[:, ii], axis=2)*active[ii]
        gb = -np.sum(unit*D[:, jj], axis=2)*active[jj]
        residual = size-length
        aa = np.sum(ga*ga, axis=0)+kernel*active[ii]
        bb = np.sum(gb*gb, axis=0)+kernel*active[jj]
        ab = np.sum(ga*gb, axis=0)-kernel*active[ii]*active[jj]
        diagonal = (prior+np.bincount(ii, weights=aa, minlength=count)
                    +np.bincount(jj, weights=bb, minlength=count))
        rhs = (-np.bincount(ii, weights=np.sum(ga*residual, axis=0), minlength=count)
               -np.bincount(jj, weights=np.sum(gb*residual, axis=0), minlength=count)
               +prior*(original-value))
        difference = kernel*(value[ii]-value[jj])
        rhs += (-np.bincount(ii, weights=difference, minlength=count)
                +np.bincount(jj, weights=difference, minlength=count))
        rhs[~active] = 0.

        def matrix(x):
            return (diagonal*x+np.bincount(ii, weights=ab*x[jj], minlength=count)
                    +np.bincount(jj, weights=ab*x[ii], minlength=count))

        step = np.zeros(count)
        residual_cg = rhs.copy()
        z = residual_cg/diagonal
        direction = z.copy()
        rz = residual_cg@z
        for _ in range(45):
            product = matrix(direction)
            alpha = rz/max(direction@product, 1e-20)
            step += alpha*direction
            residual_cg -= alpha*product
            if np.linalg.norm(residual_cg) < 1e-6*scale*scale:
                break
            z = residual_cg/diagonal
            next_rz = residual_cg@z
            direction = z+next_rz/max(rz, 1e-20)*direction
            rz = next_rz
        step = np.clip(step, -.08, .08)
        step[~active] = 0.
        current = energy(value)
        for fraction in (1., .5, .25, .125):
            candidate = np.clip(value+fraction*step, 0., 1.)
            if energy(candidate) < current:
                value = candidate
                break
    if not np.isfinite(value).all():
        return original, dict(warning='Nonfinite joint fit; kept native weights')
    return value, dict(initial_energy=initial, fitted_energy=energy(value),
                       maximum_weight_change=float(np.max(np.abs(value-original))))


def fit_shoulders(mesh, target):
    if SHOULDER_PROPERTY in mesh:
        return json.loads(mesh[SHOULDER_PROPERTY])
    from .hs2_skin_weights import surface_seam_graph
    points, rows, names = _read(mesh)
    original = rows.copy()
    mesh.data.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
    canonical, edges, seams = surface_seam_graph(points, triangles, rows)
    profile = json.loads((Path(__file__).parent/'samples/nz_shoulder_motion_profile.json').read_text('utf8'))
    head = lambda name: np.array(target.matrix_world @ target.data.bones[name].head_local)
    up = np.array((target.matrix_world @ target.data.bones['ik_updown'].matrix_local)[:3])[:, 1]
    up /= np.linalg.norm(up)
    lateral = head('hand1l')-head('hand1r')
    lateral -= up*(lateral@up)
    lateral /= np.linalg.norm(lateral)
    frame = np.column_stack((np.cross(lateral, up), lateral, up))
    report = dict(version=VERSION, policy='native_two_bone_shoulder_strain_v1',
                  geometry_unchanged=True, target_rest_unchanged=True,
                  surface_seams=seams, sides={})
    for side in 'lr':
        a, b = names.index('ik_updown'), names.index('hand1'+side)
        mass = rows[:, a]+rows[:, b]
        region = (mass > .99999) & (np.abs(rows.sum(1)-mass) < 1e-8)
        active = region & (rows[:, a] > 1e-6) & (rows[:, b] > 1e-6)
        joint = head('hand1'+side)
        length = float(np.linalg.norm(head('hand2'+side)-joint))
        if length < 1e-5 or not active.any():
            report['sides'][side] = dict(vertices=0)
            continue
        reference = profile['sides'][side]
        scale = length/reference['reference_length']
        rotations = frame @ np.array(reference['rotations']) @ frame.T
        offsets = joint-rotations@joint+length*(np.array(reference['pivot_offsets'])@frame.T)
        local_edges = edges[region[edges].all(1) & active[edges].any(1)]
        values, entry = _fit_pair(points, rows[:, b], local_edges, active,
            rotations, offsets, prior=3.*scale*scale, smoothing=2.*scale**3, scale=scale)
        values = values[canonical]
        rows[active, b] = values[active]
        rows[active, a] = 1.-values[active]
        entry['vertices'] = int((np.abs(rows[:, b]-original[:, b]) > 1e-7).sum())
        entry['motions'] = len(rotations)
        report['sides'][side] = entry
    captured = json.loads(mesh.get(OVERLAP_PROPERTY, '{}'))
    report['native_coverage'] = _preserve_overlaps(rows, original, names, canonical, edges, captured)
    report['native_surface'] = _restore_overlap_surface(mesh, points, rows, names, canonical, edges, captured)
    report['geometry_unchanged'] = report['native_surface']['vertices'] == 0
    report['vertices'] = _write_pairs(mesh, original, rows, names)
    mesh[SHOULDER_PROPERTY] = json.dumps(report, sort_keys=True)
    return report


def fit_ankles(mesh, target):
    """Move an elevated native heel's skin transition toward the GOH pivot.

    Unlike the retired mixed-only smoothing, pure shin/foot rows inside this
    local band can participate. Shoe soles below the pivot remain rigid. Use
    one spatial field on all coincident surfaces, including separate shoe skin.
    """
    if ANKLE_PROPERTY in mesh:
        return json.loads(mesh[ANKLE_PROPERTY])
    proportions = json.loads(mesh.get('gem2_hs2_ankle_proportions', '{}'))
    points, rows, names = _read(mesh)
    original = rows.copy()
    report = dict(version=VERSION, policy='target_pivot_heel_transition_v3',
                  geometry_unchanged=True, target_pivot_unchanged=True, sides={})
    for side in 'lr':
        source = proportions.get('sides', {}).get(side.upper(), {})
        if 'grounded_ankle' not in source:
            report['sides'][side] = dict(skipped='No captured native ankle')
            continue
        a, b = names.index('foot2'+side), names.index('foot3'+side)
        ankle = np.array(target.matrix_world @ target.data.bones['foot3'+side].head_local)
        knee = np.array(target.matrix_world @ target.data.bones['foot2'+side].head_local)
        axis = knee-ankle
        length = float(np.linalg.norm(axis))
        if length < 1e-5:
            continue
        axis /= length
        distance = (points-ankle)@axis
        gap = float((np.array(source['grounded_ankle'])-ankle)@axis)
        blend = float(_smooth(.04, .20, gap/length))
        # Keep flexion near the ankle instead of curving the whole lower calf.
        # A shorter smooth ramp is a compromise between the upright/prone
        # silhouette and the heel-up foot in a deep crouch. The pivot and rigid
        # sole remain fixed; this does not turn a high heel into a flat shoe.
        transition = .26*length
        value = 1.-_smooth(0., transition, distance)
        value = rows[:, b]+blend*(value-rows[:, b])
        mass = rows[:, a]+rows[:, b]
        active = ((mass > .99999) & (np.abs(rows.sum(1)-mass) < 1e-8)
                  & (distance >= 0.) & (distance < .6*length)
                  & (points[:, 2] >= ankle[2]))
        rows[active, b] = value[active]
        rows[active, a] = 1.-value[active]
        report['sides'][side] = dict(pivot_gap=gap, native_ankle=source['grounded_ankle'],
            target_ankle=ankle.tolist(), blend=blend, transition_length=transition,
            vertices=int((np.abs(rows[:, b]-original[:, b]) > 1e-7).sum()))
    report['vertices'] = _write_pairs(mesh, original, rows, names)
    report['maximum_weight_change'] = float(np.max(np.abs(rows-original)))
    mesh[ANKLE_PROPERTY] = json.dumps(report, sort_keys=True)
    return report


def fit(mesh, target):
    """Once per fresh NZ bind; HS2, PMX and ordinary exports do not enter."""
    if mesh.get('gem2_source_game') != 'nz':
        return dict(skipped='Not an NZ result')
    return dict(shoulders=fit_shoulders(mesh, target), ankles=fit_ankles(mesh, target))
