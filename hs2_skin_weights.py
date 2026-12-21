"""HS2 shoulder projection to GOH's actual two-influence skin contract.

GOH vs_in.inc has a scalar BLENDWEIGHT and vs.hlsl uses indices 0/1 only.
Keeping arbitrary three-way torso/collar/upper-arm rows in the preview, then
dropping their smallest column at export makes the support jump between
adjacent vertices. The resulting displacement discontinuity folds axillae.

Use one linear shoulder projection before limiting: replace the collar's mass
with equal shares on its proximal/distal deform chain. This is an explicit
two-bone approximation, not identical three-bone skinning. It is continuous,
pose independent, normalized, and idempotent; geometry/rest/UV are untouched.
Only the explicitly identified HS2 route opts in. Native/PMX weights are not
reinterpreted and no additional animation bones or engine changes are needed.
"""
import numpy as np

VERSION = 1
PROPERTY = 'gem2_hs2_skin_projection'
POLICY = 'continuous_torso_upper_shoulder_v1'
NARROW_PROPERTY = 'gem2_hs2_narrow_shoulder_weights'


def applies(obj):
    return bool(obj.get('gem2_hs2_aligned')
                and obj.get('mowas2_source_mode') == 'hs2')


def project(weights, names):
    """Return independent native two-bone rows; never mutate the input."""
    out = np.asarray(weights, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[1] != len(names):
        raise ValueError('HS2 skin projection requires a named weight matrix')
    if not np.isfinite(out).all() or (out < 0).any():
        raise ValueError('HS2 skin weights must be finite and nonnegative')
    index = {name: i for i, name in enumerate(names)}
    report = dict(version=VERSION, policy=POLICY, sides={})
    for side, collar in (('l', 'clavicle_left'), ('r', 'clavicle_right')):
        required = ('ik_updown', collar, 'hand1'+side)
        if not all(name in index for name in required):
            report['sides'][side] = dict(vertices=0, reason='no mapped shoulder chain')
            continue
        torso, clavicle, upper = [index[name] for name in required]
        mass = out[:, clavicle].copy()
        out[:, torso] += .5*mass
        out[:, upper] += .5*mass
        out[:, clavicle] = 0.
        report['sides'][side] = dict(vertices=int(np.count_nonzero(mass > 1e-6)))
    # Stable ties, the same 1e-6 cutoff as the game writer, and explicit sums
    # prevent preview-only residual weights and dependence on group ordering.
    out[out <= 1e-6] = 0.
    order = np.argsort(-out, axis=1, kind='stable')[:, :2]
    reduced = np.zeros_like(out)
    np.put_along_axis(reduced, order, np.take_along_axis(out, order, 1), 1)
    sums = reduced.sum(axis=1)
    valid = sums > 0
    reduced[valid] /= sums[valid, None]
    report['vertices'] = int(np.count_nonzero(np.max(np.abs(reduced-weights), axis=1) > 1e-7))
    report['unweighted'] = int(np.count_nonzero(~valid))
    return reduced, report


def mesh_rows(obj, names):
    index = {name: i for i, name in enumerate(names)}
    groups = {g.index: index[g.name] for g in obj.vertex_groups if g.name in index}
    weights = np.zeros((len(obj.data.vertices), len(names)))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in groups:
                weights[v.index, groups[g.group]] = g.weight
    return project(weights, names)


def influences(rows):
    """Sparse (weight, named-column-index) rows shared by both PLY writers."""
    return [sorted(((float(row[i]), int(i)) for i in np.flatnonzero(row > 0)),
                   key=lambda item: (-item[0], item[1])) for row in rows]


def surface_seam_graph(positions, triangles, rows):
    """Rejoin split boundary adjacency for skin operations, without welding.

    Both endpoints of two oppositely directed boundary edges must agree in
    position AND authored skin weights. Ignore isolated contacts, overlapping
    same-facing faces and reverse-facing layers. UVs, normals, indices and
    independent skin records are never changed. This graph is made BEFORE a
    neighborhood filter can make two copies of the same surface disagree.
    """
    positions = np.asarray(positions, dtype=float)
    triangles = np.asarray(triangles, dtype=int)
    rows = np.asarray(rows, dtype=float)
    mapping = np.arange(len(positions))
    edge = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    face = np.tile(np.arange(len(triangles)), 3)
    _, first, count = np.unique(np.sort(edge, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = first[count == 1]
    # Absolute tolerance is far below a skin texel in GOH world units. The
    # skin signature prevents an intentionally independent coincident part
    # from acquiring neighbors from another deform chain.
    signature = np.column_stack([np.round(positions, 5), np.round(rows, 6)])
    _, canonical = np.unique(signature, axis=0, return_inverse=True)
    tri = positions[triangles]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-20)
    candidates = {}
    for index in boundary:
        a, b = canonical[edge[index]]
        if a != b:
            candidates.setdefault(tuple(sorted((int(a), int(b)))), []).append(int(index))

    def root(v):
        while mapping[v] != v:
            mapping[v] = mapping[mapping[v]]
            v = mapping[v]
        return int(v)

    paired = 0
    for indices in candidates.values():
        if len(indices) != 2:
            continue
        i, j = indices
        if not np.array_equal(canonical[edge[i]], canonical[edge[j, ::-1]]):
            continue
        if normals[face[i]] @ normals[face[j]] <= -.2:
            continue
        for a, b in zip(edge[i], edge[j, ::-1]):
            ra, rb = root(a), root(b)
            mapping[max(ra, rb)] = min(ra, rb)
        paired += 1
    mapping = np.array([root(i) for i in range(len(mapping))])
    edges = np.unique(np.sort(mapping[edge], axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    return mapping, edges, dict(paired_edges=paired,
        merged_vertices=int(np.count_nonzero(mapping != np.arange(len(mapping)))))


def refine_joint_pairs(weights, names, positions, bones, selected):
    """Fresh-bind anatomical profiles, not a projection to repeat at export.

    Reprofile an EXISTING pure pair, keeping both rigid endpoints. Shoulders
    keep their midpoint with symmetric contrast (unlike the retired medial
    bias below). Knees/ elbows keep a firmer convex side and a softer flexion
    crease. Retain the source's circumferential weight variation: projecting
    every vertex onto one target-joint plane destroyed that anatomy.

    ``bones`` contains world-space rest head/tail vectors. Toe direction
    supplies the character's forward axis; it is projected into each joint's
    radial plane, so rotating/translating the whole model changes no weights.
    Body selection, foreign support and missing/degenerate axes are respected.
    The owning fresh-bind pass is responsible for its once-only marker.
    """
    out = np.asarray(weights, dtype=float).copy()
    positions = np.asarray(positions, dtype=float)
    selected = np.asarray(selected, dtype=bool)
    if (out.ndim != 2 or out.shape[1] != len(names)
            or positions.shape != (len(out), 3) or selected.shape != (len(out),)):
        raise ValueError('HS2 pair profiles require matching named weights and positions')
    if not np.isfinite(out).all() or (out < 0).any() or not np.isfinite(positions).all():
        raise ValueError('HS2 pair profile inputs must be finite and weights nonnegative')
    index = {name: i for i, name in enumerate(names)}
    report = {}
    for side in ('l', 'r'):
        for kind, a, b, outer, inner in (
                ('shoulder', 'ik_updown', 'hand1'+side, 1.3, 1.3),
                ('elbow', 'hand1'+side, 'hand2'+side, 1.5, .7),
                ('knee', 'foot1'+side, 'foot2'+side, 1.3, .7)):
            if a not in index or b not in index:
                continue
            ca, cb = index[a], index[b]
            mass = out[:, ca] + out[:, cb]
            # A tiny foreign third bone is still foreign support. Do not
            # turn a 0.9995 pair into 1.0 and leave its other 0.0005 behind.
            mask = selected & (mass > .999) & (np.abs(out.sum(1)-mass) < 1e-8)
            if not mask.any():
                continue
            exponent = outer
            fade = 1.
            if kind == 'shoulder':
                if any(name not in bones for name in (a, b)):
                    continue
                joint = np.asarray(bones[b]['head'], dtype=float)
                axis = np.asarray(bones[a]['tail'], dtype=float)-np.asarray(bones[a]['head'], dtype=float)
                size = np.linalg.norm(axis)
                length = np.linalg.norm(np.asarray(bones[b]['tail'], dtype=float)-joint)
                if not np.isfinite(size+length) or min(size,length) < 1e-6:
                    continue
                axis /= size
                # Keep the chest/underarm field. The upper shoulder cap can
                # be firmer without biasing the entire torso toward one arm.
                height = (positions[mask]-joint) @ axis / length
                blend = np.clip((height+.10)/.25, 0., 1.)
                fade = blend*blend*(3-2*blend)
            else:
                if any(name not in bones for name in (a, b, 'foot3'+side)):
                    continue
                joint = np.asarray(bones[b]['head'], dtype=float)
                axis = joint - np.asarray(bones[a]['head'], dtype=float)
                length = np.linalg.norm(axis)
                if not np.isfinite(length) or length < 1e-6:
                    continue
                axis /= length
                toe = bones['foot3'+side]
                forward = np.asarray(toe['tail'], dtype=float)-np.asarray(toe['head'], dtype=float)
                forward -= axis*(forward @ axis)
                size = np.linalg.norm(forward)
                if not np.isfinite(size) or size < 1e-6:
                    continue
                forward /= size
                distance = (positions[mask]-joint) @ forward
                if kind == 'elbow': distance *= -1.
                radius = length*(.085 if kind == 'knee' else .12)
                blend = np.clip(.5+distance/(2*radius), 0., 1.)
                exponent = inner+(outer-inner)*blend*blend*(3-2*blend)
            old = out[mask, cb]/mass[mask]
            distal = old**exponent
            value = distal/(distal+(1.-old)**exponent)
            value = old+(value-old)*fade
            if kind == 'knee':
                # The front of the patella follows the femur; its transition
                # into the tibia lies below the kneecap. Merely increasing
                # symmetric contrast leaves the .5 ring collapsing at the
                # pivot and makes a sharp point during deep flexion. A smooth
                # convex-side odds bias shifts that crease without a hard
                # boundary, moving vertices or touching the rigid endpoints.
                odds = np.exp(-.9*blend*blend*(3.-2.*blend))
                value = value*odds/(1.-value+value*odds)
            out[mask, cb] = value*mass[mask]
            out[mask, ca] = (1.-value)*mass[mask]
            report[kind+'_'+side] = dict(vertices=int(np.count_nonzero(np.abs(value-old)>1e-7)),
                                        convex_power=outer, concave_power=inner)
            if kind == 'knee':
                report[kind+'_'+side]['patella_front_bias'] = .9
    return out, report


def balance_narrow_pairs(weights, names, factor):
    """Retired v10 experiment; NOT used by alignment or either PLY writer.

    Kept only for historical differential tests. This mathematical remap
    passed fold-angle checks but damaged the posed anatomical silhouette.

    Like the KKS medial shoulder guard, the inner girdle should follow the
    torso more than the arm. At stronger geometric insets its unchanged
    weight gradient is compressed and can fold during native animations.
    Remap only torso/upper-arm pairs, continuously fixing both endpoints:
    pure torso and pure arm, the elbow/arm pair and every other row stay put.
    This does not add clavicle/third influences or change any rest matrix.
    """
    out = np.asarray(weights, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[1] != len(names):
        raise ValueError('HS2 narrow shoulder balance requires named weight rows')
    if not np.isfinite(out).all() or (out < 0).any():
        raise ValueError('HS2 skin weights must be finite and nonnegative')
    power = 1. + float(np.clip((.78-float(factor))/(.78-.55), 0., 1.))
    report = dict(version=1, policy='continuous_narrow_girdle_pairs_v1',
                  factor=float(factor), power=power, vertices=0, sides={})
    if power <= 1. or 'ik_updown' not in names:
        return out, report
    torso = names.index('ik_updown')
    two = np.count_nonzero(out > 1e-6, axis=1) <= 2
    for side in ('l', 'r'):
        name = 'hand1'+side
        if name not in names:
            continue
        upper = names.index(name)
        selected = two & (out[:, torso] > 1e-6) & (out[:, upper] > 1e-6)
        old = out[selected, upper].copy()
        new = old**power
        out[selected, upper] = new
        out[selected, torso] += old-new
        count = int(np.count_nonzero(old-new > 1e-7))
        report['sides'][side] = count
        report['vertices'] += count
    return out, report


def fit_narrow_shoulders(obj, factor):
    """Apply once after a fresh bind, not every time a PLY is exported."""
    import json

    previous = json.loads(obj.get(NARROW_PROPERTY, '{}'))
    if previous.get('version') == 1 and abs(previous.get('factor', -1.)-float(factor)) < 1e-7:
        return previous
    names = [g.name for g in obj.vertex_groups]
    rows = np.zeros((len(obj.data.vertices), len(names)))
    for v in obj.data.vertices:
        for g in v.groups:
            rows[v.index, g.group] = g.weight
    fitted, report = balance_narrow_pairs(rows, names, factor)
    changed = np.argwhere(np.abs(fitted-rows) > 1e-8)
    for vertex, group in changed:
        obj.vertex_groups[int(group)].add([int(vertex)], float(fitted[vertex, group]), 'REPLACE')
    obj[NARROW_PROPERTY] = json.dumps(report, sort_keys=True)
    if len(changed):
        obj.data.update()
    return report
