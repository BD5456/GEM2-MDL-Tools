"""A mesh-aware, scale-invariant native two-bone popliteal fit."""
import numpy as np

VERSION = 4
# Compact flexion probes covering native standing, prone, squat and kneel.
# Multiplicity represents the sampled poses, not any character geometry.
ANGLES = {
    'l': ((32.2, 3.), (35.8, 3.), (48.9, 1.), (103.2, 3.), (116.4, 3.), (122.9, 2.), (125.4, 3.)),
    'r': ((32.8, 3.), (36.4, 3.), (57.1, 2.), (109.8, 1.), (115.6, 3.), (132.7, 3.), (136.6, 3.)),
}

def smooth(a, b, x):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)

def rotation(axis, angle):
    x, y, z = axis
    k = np.array(((0., -z, y), (z, 0., -x), (-y, x, 0.)))
    return np.eye(3)+np.sin(angle)*k+(1.-np.cos(angle))*(k@k)


def _flexion_artifacts(points, weights, faces, forward, down, side, reference):
    """Face/edge identities, so one repaired fold cannot hide a new one."""
    reference_normal = np.cross(reference[faces[:, 1]]-reference[faces[:, 0]],
                                reference[faces[:, 2]]-reference[faces[:, 0]])
    edge_faces = {}
    for i, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(i)
    pairs = np.array([v for v in edge_faces.values() if len(v) == 2], dtype=int).reshape((-1, 2))
    flips, sharp = set(), set()
    for probe, (angle, _) in enumerate(ANGLES[side]):
        r = rotation(-np.cross(down, forward), np.deg2rad(angle))
        posed = points@r.T+weights[:, None]*(points-points@r.T)
        n = np.cross(posed[faces[:, 1]]-posed[faces[:, 0]], posed[faces[:, 2]]-posed[faces[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-20)
        mean = weights[faces].mean(1)
        expected = reference_normal*mean[:, None]+(reference_normal@r.T)*(1.-mean[:, None])
        expected /= np.maximum(np.linalg.norm(expected, axis=1)[:, None], 1e-20)
        flips.update((probe, int(i)) for i in np.flatnonzero(np.einsum('ij,ij->i', n, expected) < -.1))
        cosine = np.einsum('ij,ij->i', n[pairs[:, 0]], n[pairs[:, 1]])
        sharp.update((probe, int(i)) for i in np.flatnonzero(cosine < 0.))
    return flips, sharp


def _fair_thigh(points, old, faces, forward, down, *, side='l', reference=None):
    """Fair the proximal lip of the accepted 171 bridge, by weights only.

    A chord between neighboring posterior meridians measures the local
    convex lip and adjacent shallow dent under flexion. Do not flatten the whole thigh or change its
    rest geometry. Fixed rigid endpoints and a compact surface diffusion
    prevent a sharp new band or calf influence leaking up a pure thigh.
    """
    fitted = old.copy()
    report = dict(policy='posterior_thigh_signed_chord_weights', changed_weights=0,
                  maximum_weight_change=0., geometry_unchanged=True, safety_scale=0.)
    h, depth = -points@down, points@forward
    across = np.cross(down, forward)
    angle = np.arctan2(points@across, -depth)
    low = np.flatnonzero((h > .025) & (h < .07) & (depth < 0.))
    high = np.flatnonzero((h > .27) & (h < .34) & (depth < 0.))
    # Prefer the nearest stable rings; sparse meshes retain the wider 172
    # anchor search rather than silently losing the contour correction.
    if not len(low):
        low = np.flatnonzero((h > .025) & (h < .09) & (depth < 0.))
    if not len(high):
        high = np.flatnonzero((h > .27) & (h < .39) & (depth < 0.))
    active = ((h > .07) & (h < .36) & (depth < 0.)
              & (old > 1e-6) & (old < 1.-1e-6))
    if not len(low) or not len(high) or not active.any():
        return fitted, report
    envelope = (smooth(.07, .13, h)*(1.-smooth(.26, .36, h))
                *(1.-smooth(-.055, .015, depth)))
    r = rotation(-np.cross(down, forward), np.deg2rad(120.))
    rotated = points@r.T
    derivative = points-rotated
    posed = rotated+old[:, None]*derivative
    correction = np.zeros(len(points))
    for i in np.flatnonzero(active):
        anchors = []
        for candidates in (low, high):
            separation = np.arctan2(np.sin(angle[candidates]-angle[i]),
                                     np.cos(angle[candidates]-angle[i]))
            kernel = np.exp(-(separation/.28)**2)
            if kernel.max(initial=0.) < .05:
                break
            anchors.append(kernel@posed[candidates]/kernel.sum())
        if len(anchors) != 2:
            continue
        lower, upper = anchors
        span = -(upper-lower)@down
        if span < .1:
            continue
        slope = (upper-lower)@forward/span
        normal = forward+slope*down
        response = normal@derivative[i]
        if response >= -.08:
            continue
        protrusion = (lower-posed[i])@normal
        # Both signs are necessary: shaving only the lip leaves its adjacent
        # hollow in place. Bound the change before seam-shared diffusion.
        correction[i] = np.clip(protrusion/response, -.16, .16)*envelope[i]
    if not np.any(correction):
        return fitted, report
    edges = np.unique(np.sort(np.vstack((faces[:, :2], faces[:, 1:], faces[:, ::2])), axis=1), axis=0)
    edges = np.vstack((edges, edges[:, ::-1]))
    size = np.linalg.norm(points[edges[:, 0]]-points[edges[:, 1]], axis=1)
    kernel = np.exp(-(size/.07)**2)
    count = np.bincount(edges[:, 0], weights=kernel, minlength=len(points))
    initial = correction.copy()
    for _ in range(12):
        total = np.bincount(edges[:, 0], weights=kernel*correction[edges[:, 1]], minlength=len(points))
        average = np.divide(total, count, out=np.zeros_like(total), where=count > 0.)
        correction[active] = .55*initial[active]+.45*average[active]
    # Preserve already-good 171 face identities at every existing probe.
    ref = points if reference is None else reference
    original_flips, original_sharp = _flexion_artifacts(points, old, faces, forward, down, side, ref)
    for scale in (1., .5, .25, .125, .0625):
        candidate = np.clip(old+scale*correction, 0., 1.)
        flips, sharp = _flexion_artifacts(points, candidate, faces, forward, down, side, ref)
        if not (flips-original_flips or sharp-original_sharp):
            fitted = candidate
            report['safety_scale'] = scale
            break
    report['changed_weights'] = int((abs(fitted-old) > 1e-10).sum())
    report['maximum_weight_change'] = float(abs(fitted-old).max(initial=0.))
    return fitted, report


def _fit(points, old, faces, forward, down, *, side='l', iterations=700):
    """One normalized knee. No animation files or model-specific data."""
    h = -points@down
    depth = points@forward
    envelope = smooth(-.48, -.34, h)*(1.-smooth(.22, .36, h))
    mixed = envelope > 0.
    desired = smooth(-.21, .21, h+.35*depth)
    weight = old+.7*envelope*(desired-old)
    weight[~mixed] = old[~mixed]
    posterior = 1.-smooth(-.08, .08, depth)
    fill = smooth(-.40, -.24, h)*(1.-smooth(.10, .28, h))
    p = points-.02*(posterior*fill)[:, None]*forward
    initial = p.copy(); initial_weight = weight.copy()
    edges = np.unique(np.sort(np.vstack((faces[:, :2], faces[:, 1:], faces[:, ::2])), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    face_edges = {}
    for i, f in enumerate(faces):
        for a, b in zip(f, np.roll(f, -1)):
            face_edges.setdefault(tuple(sorted((int(a), int(b)))), []).append(i)
    pairs = np.array([v for v in face_edges.values() if len(v) == 2], dtype=int).reshape((-1, 2))
    pairs = pairs[envelope[faces[pairs]].max(axis=(1, 2)) > 0.]
    reference_normal = np.cross(points[faces[:, 1]]-points[faces[:, 0]], points[faces[:, 2]]-points[faces[:, 0]])
    face_area = np.linalg.norm(reference_normal, axis=1)
    area_floor = max(float(np.median(face_area))*.01, 1e-12)
    diagonal = np.zeros(len(points))
    for corner in range(3):
        np.add.at(diagonal, faces[:, corner], 1./np.maximum(face_area, area_floor))
    precondition = 1./np.maximum(diagonal, 1e-12)
    precondition /= np.median(precondition)
    precondition = np.clip(precondition, .02, 20.)
    axis = -np.cross(down, forward)
    matrices = [(rotation(axis, np.deg2rad(angle)), importance) for angle, importance in ANGLES[side]]
    count = len(points)

    def loss_grad(coords, weights, gradient=True):
        loss = 0.; g = np.zeros_like(coords); gw = np.zeros(count)
        flip_count = 0; sharp_count = 0
        for r, importance in matrices:
            A = r[None]+weights[:, None, None]*(np.eye(3)-r)[None]
            pp = np.einsum('nij,nj->ni', A, coords)
            normal = np.cross(pp[faces[:, 1]]-pp[faces[:, 0]], pp[faces[:, 2]]-pp[faces[:, 0]])
            area = np.maximum(np.linalg.norm(normal, axis=1), 1e-20)
            normal /= area[:, None]
            cosine = np.einsum('ij,ij->i', normal[pairs[:, 0]], normal[pairs[:, 1]])
            excess = np.maximum(.98-cosine, 0.)
            loss += importance*float(excess@excess)
            sharp_count += int((cosine < 0.).sum())
            mean = weights[faces].mean(1)
            rotated_reference = reference_normal@r.T
            ref = reference_normal*mean[:, None]+rotated_reference*(1.-mean[:, None])
            ref_size = np.maximum(np.linalg.norm(ref, axis=1)[:, None], 1e-20)
            ref /= ref_size
            oriented = np.einsum('ij,ij->i', normal, ref)
            bad = np.maximum(.15-oriented, 0.)
            loss += importance*6.*float(bad@bad)
            flip_count += int((oriented < -.1).sum())
            if not gradient:
                continue
            gn = (-12.*bad)[:, None]*(ref-oriented[:, None]*normal)/area[:, None]
            active = np.flatnonzero(excess > 1e-9)
            f0, f1 = pairs[active, 0], pairs[active, 1]
            dc = -2.*excess[active]
            np.add.at(gn, f0, dc[:, None]*(normal[f1]-cosine[active, None]*normal[f0])/area[f0, None])
            np.add.at(gn, f1, dc[:, None]*(normal[f0]-cosine[active, None]*normal[f1])/area[f1, None])
            gn *= importance
            gp = np.zeros_like(coords)
            np.add.at(gp, faces[:, 0], np.cross(pp[faces[:, 1]]-pp[faces[:, 2]], gn))
            np.add.at(gp, faces[:, 1], np.cross(pp[faces[:, 2]]-pp[faces[:, 0]], gn))
            np.add.at(gp, faces[:, 2], np.cross(pp[faces[:, 0]]-pp[faces[:, 1]], gn))
            g += np.einsum('ni,nij->nj', gp, A)
            gw += np.einsum('ij,ij->i', gp, coords-coords@r.T)
            dr = reference_normal-rotated_reference
            dr = (dr-ref*np.einsum('ij,ij->i', ref, dr)[:, None])/ref_size
            reference_gradient = -4.*importance*bad*np.einsum('ij,ij->i', normal, dr)
            for corner in range(3):
                np.add.at(gw, faces[:, corner], reference_gradient)
        delta = coords-initial
        loss += 7.*float((delta*delta).sum()); g += 14.*delta
        difference = delta[edges[:, 0]]-delta[edges[:, 1]]
        loss += 8.8*float((difference*difference).sum())
        np.add.at(g, edges[:, 0], 17.6*difference)
        np.add.at(g, edges[:, 1], -17.6*difference)
        dw = weights-initial_weight
        loss += .7*float(dw@dw); gw += 1.4*dw
        g *= envelope[:, None]
        gw *= envelope*mixed*10.6
        return loss, g, gw, flip_count, sharp_count

    step = .0043
    accepted_steps = 0
    for iteration in range(iterations):
        value, g, gw, flips, sharp = loss_grad(p, weight)
        g *= precondition[:, None]
        gw *= precondition
        maximum = max(np.linalg.norm(g, axis=1).max(initial=0.), abs(gw).max(initial=0.), 1e-9)
        accepted = False
        for _ in range(14):
            candidate = p-g/maximum*step
            delta = candidate-initial
            size = np.linalg.norm(delta, axis=1)
            candidate = initial+delta*np.minimum(1., .085*envelope/np.maximum(size, 1e-12))[:, None]
            cw = np.clip(weight-gw/maximum*step, 0., 1.)
            new_value, _, _, new_flips, new_sharp = loss_grad(candidate, cw, False)
            if new_value < value:
                p, weight = candidate, cw
                step = min(step*1.12, .0085)
                accepted = True; accepted_steps += 1
                break
            step *= .5
        if not accepted:
            break
    final = loss_grad(p, weight, False)
    return p, weight, dict(iterations=iteration+1, accepted_steps=accepted_steps,
                          fold_samples=final[3], sharp90_samples=final[4], loss=final[0])

def support(positions, weights, names, bones, selected, triangles):
    points = np.asarray(positions, dtype=float)
    rows = np.asarray(weights, dtype=float)
    selected = np.asarray(selected, dtype=bool)
    triangles = np.asarray(triangles, dtype=int)
    if (points.ndim != 2 or points.shape[1] != 3 or rows.shape != (len(points), len(names))
            or selected.shape != (len(points),) or triangles.ndim != 2 or triangles.shape[1] != 3):
        raise ValueError('HS2 knee fitting requires matching positions, named weights and triangles')
    if not np.isfinite(points).all() or not np.isfinite(rows).all() or (rows < 0.).any():
        raise ValueError('HS2 knee fitting requires finite positions and nonnegative weights')
    result, fitted = points.copy(), rows.copy()
    # Bind weights are eventually stored in Blender/native float32 records.
    # Fit that same contract, so a reopened 167 baseline and a fresh bind do
    # not take different optimizer paths because of discarded sub-float32 bits.
    sample_rows = rows.astype(np.float32).astype(float)
    report = dict(version=VERSION, policy='mesh_aware_popliteal_bridge', sides={})
    index = {name: i for i, name in enumerate(names)}
    toes = [np.asarray(bones[n]['tail'], dtype=float)-np.asarray(bones[n]['head'], dtype=float)
            for n in ('foot3l', 'foot3r') if n in bones]
    toe_directions = [v/np.linalg.norm(v) for v in toes if np.isfinite(v).all() and np.linalg.norm(v) > 1e-6]
    body_forward = np.sum(toe_directions, axis=0) if toe_directions else None
    body_lateral = (np.asarray(bones['foot1l']['head'], dtype=float)-np.asarray(bones['foot1r']['head'], dtype=float)
                    if all(n in bones for n in ('foot1l', 'foot1r')) else None)
    if body_lateral is not None and (not np.isfinite(body_lateral).all() or np.linalg.norm(body_lateral) < 1e-6):
        body_lateral = None
    for side in ('l', 'r'):
        thigh, calf, foot = ('foot'+str(n)+side for n in (1, 2, 3))
        if any(n not in bones for n in (thigh, calf, foot)) or any(n not in index for n in (thigh, calf)):
            continue
        a, b = index[thigh], index[calf]
        joint = np.asarray(bones[calf]['head'], dtype=float)
        down = joint-np.asarray(bones[thigh]['head'], dtype=float)
        length = np.linalg.norm(down)
        if not np.isfinite(length) or length < 1e-6:
            continue
        down /= length
        forward = (np.cross(down, body_lateral) if body_lateral is not None else
                   body_forward.copy() if body_forward is not None else
                   np.asarray(bones[foot]['tail'], dtype=float)-np.asarray(bones[foot]['head'], dtype=float))
        if body_forward is not None and forward@body_forward < 0.:
            forward *= -1.
        forward -= down*(forward@down)
        size = np.linalg.norm(forward)
        if not np.isfinite(size) or size < 1e-6:
            continue
        forward /= size
        local = (points-joint)/length
        h = -local@down
        mass = rows[:, a]+rows[:, b]
        sample_mass = sample_rows[:, a]+sample_rows[:, b]
        valid = selected & (mass > .999) & (abs(rows.sum(1)-mass) < 1e-8)
        ff = triangles[valid[triangles].all(1)]
        ff = ff[(h[ff].mean(1) > -.53) & (h[ff].mean(1) < .41)]
        if not len(ff):
            continue
        used = np.unique(ff)
        # UV and split-normal seam records share one motion, but not foreign
        # coincident layers: named skin and exact position enter the key.
        signature = np.column_stack((np.round(local[used], 6), np.round(sample_rows[used, a]/sample_mass[used], 6)))
        _, first, inverse = np.unique(signature, axis=0, return_index=True, return_inverse=True)
        lookup = np.full(len(points), -1, int); lookup[used] = inverse
        canonical_faces = lookup[ff]
        source = used[first]
        pp, ww, detail = _fit(local[source], sample_rows[source, a]/sample_mass[source], canonical_faces, forward, down, side=side)
        ww, detail['thigh_contour'] = _fair_thigh(pp, ww, canonical_faces, forward, down,
                                               side=side, reference=local[source])
        flips, sharp = _flexion_artifacts(pp, ww, canonical_faces, forward, down, side, local[source])
        detail['fold_samples'], detail['sharp90_samples'] = len(flips), len(sharp)
        delta = pp-local[source]
        moved = np.linalg.norm(delta[inverse], axis=1) > 1e-12
        result[used[moved]] += delta[inverse[moved]]*length
        changed_weight = abs(ww[inverse]-rows[used, a]/mass[used]) > 1e-10
        ids = used[changed_weight]
        fitted[ids, a] = ww[inverse[changed_weight]]*mass[ids]
        fitted[ids, b] = (1.-ww[inverse[changed_weight]])*mass[ids]
        report['sides'][side] = dict(**detail, vertices=len(used), unique_vertices=len(source),
                                    maximum_move=float(np.linalg.norm(result[used]-points[used], axis=1).max(initial=0.)))
    changed = np.linalg.norm(result-points, axis=1) > 1e-9
    report['changed_positions'] = int(changed.sum())
    report['changed_weights'] = int((np.max(abs(fitted-rows), axis=1) > 1e-7).sum())
    return result, fitted, None, report


def deformation_jacobians(before, after, triangles):
    """Local triangle deformation transport; retain authored split normals.

    This is a mesh differential, not an analytic Jacobian of the optimizer.
    Unmoved fans have the identity, and matching seam copies share the fit.
    """
    changed = np.linalg.norm(after-before, axis=1) > 1e-10
    fan = changed.copy()
    fan[np.unique(triangles[changed[triangles].any(1)])] = True
    faces = triangles[fan[triangles].any(1)]
    e0 = before[faces[:, 1]]-before[faces[:, 0]]
    e1 = before[faces[:, 2]]-before[faces[:, 0]]
    f0 = after[faces[:, 1]]-after[faces[:, 0]]
    f1 = after[faces[:, 2]]-after[faces[:, 0]]
    normal0 = np.cross(e0, e1); normal1 = np.cross(f0, f1)
    area0 = np.linalg.norm(normal0, axis=1); area1 = np.linalg.norm(normal1, axis=1)
    valid = (area0 > 1e-16) & (area1 > 1e-16)
    faces = faces[valid]
    e0, e1, f0, f1 = (v[valid] for v in (e0, e1, f0, f1))
    normal0 = normal0[valid]/area0[valid, None]
    normal1 = normal1[valid]/area1[valid, None]
    frame0 = np.stack((e0, e1, normal0), axis=2)
    frame1 = np.stack((f0, f1, normal1), axis=2)
    fitted = frame1@np.linalg.inv(frame0)
    # Separate overlapping layers with different displacement, but reunite
    # UV/normal seams that have the same position and geometric correction.
    signature = np.column_stack((np.round(before, 5), np.round(after-before, 7)))
    _, canonical = np.unique(signature, axis=0, return_inverse=True)
    count = int(canonical.max(initial=-1))+1
    mass = np.zeros(count); total = np.zeros((count, 3, 3))
    for corner in range(3):
        ids = canonical[faces[:, corner]]
        np.add.at(mass, ids, area0[valid])
        np.add.at(total, ids, (fitted-np.eye(3))*area0[valid, None, None])
    differential = np.repeat(np.eye(3)[None], count, axis=0)
    available = mass > 1e-16
    differential[available] += total[available]/mass[available, None, None]
    return differential[canonical]


def apply_geometry(mesh, before, after, jacobians=None):
    """Transport affected authored normals; preserve distant encoded data."""
    changed = np.linalg.norm(after-before, axis=1) > 1e-10
    if not changed.any():
        return
    mesh.data.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles], dtype=int)
    if jacobians is None:
        jacobians = deformation_jacobians(before, after, triangles)
    loops = np.array([loop.vertex_index for loop in mesh.data.loops], dtype=int)
    normals = np.array([n.vector[:] for n in mesh.data.corner_normals])
    encoded = mesh.data.attributes.get('custom_normal')
    original_encoded = None
    if encoded is not None and encoded.data_type == 'INT16_2D':
        original_encoded = np.empty(len(loops)*2, dtype=np.int16)
        encoded.data.foreach_get('value', original_encoded)
        original_encoded = original_encoded.reshape((-1, 2))
    # Changing one face also changes its stationary neighbors' normal space.
    # Only those fans need re-encoding. Re-encoding distant 16-bit normals
    # needlessly quantizes them again (including face/hair/shoulder normals).
    fan = changed.copy()
    fan[np.unique(triangles[changed[triangles].any(1)])] = True
    affected = changed[loops]
    linear = np.array(mesh.matrix_world.to_3x3())
    inverse_linear = np.linalg.inv(linear)
    world_normals = normals[affected]@inverse_linear
    mapped = np.einsum('ni,nij->nj', world_normals, np.linalg.inv(jacobians[loops[affected]]))@linear
    mapped /= np.maximum(np.linalg.norm(mapped, axis=1)[:, None], 1e-20)
    normals[affected] = mapped
    local = (after-np.array(mesh.matrix_world.translation))@inverse_linear.T
    coords = np.array([v.co[:] for v in mesh.data.vertices])
    coords[changed] = local[changed]
    mesh.data.vertices.foreach_set('co', coords.ravel())
    mesh.data.update()
    mesh.data.normals_split_custom_set(normals.tolist())
    if original_encoded is not None:
        encoded = mesh.data.attributes['custom_normal']
        current = np.empty(len(loops)*2, dtype=np.int16)
        encoded.data.foreach_get('value', current)
        current = current.reshape((-1, 2))
        current[~fan[loops]] = original_encoded[~fan[loops]]
        encoded.data.foreach_set('value', current.ravel())
        mesh.data.update()
