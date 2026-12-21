"""Native NZ palm orientation and high-heel ankle skin, before game export.

Only disposable NZ solver objects enter here. Target rest, original source,
materials and topology remain unchanged. In particular an arm's garment roll
is not evidence for the anatomical palm sign.
"""
import json
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector


def align_hands(arm):
    """Pronate each native wrist without turning a torso-connected wide sleeve."""
    frames = {}
    for side in ('L', 'R'):
        point = lambda name: arm.matrix_world @ arm.pose.bones[name+'_'+side].head
        wrist, elbow, shoulder = [point(n) for n in ('Wrist', 'Elbow', 'Arm')]
        axis = (wrist-elbow).normalized()
        # Cross-product handedness comes from native digit identity. In the
        # accepted HS2 hands the thumb is on the forward side, not behind it.
        inward = (point('MiddleFinger1')-wrist).cross(
            point('IndexFinger1')-point('LittleFinger1')).normalized()
        if side == 'R':
            inward.negate()
        desired = Vector((0., 0., -1.))
        inward = (inward-axis*inward.dot(axis)).normalized()
        desired = (desired-axis*desired.dot(axis)).normalized()
        angle = math.atan2(axis.dot(inward.cross(desired)), inward.dot(desired))
        rotation = (Matrix.Translation(wrist) @ Matrix.Rotation(angle, 4, axis)
                    @ Matrix.Translation(-wrist))
        bone = arm.pose.bones['Wrist_'+side]
        bone.matrix = arm.matrix_world.inverted() @ rotation @ arm.matrix_world @ bone.matrix
        bpy.context.view_layer.update()
        frames[side] = dict(rotation=rotation, angle=angle, axis=axis,
                            pivot=wrist, elbow=elbow, shoulder=shoulder)
    return frames


def prepare_freeze(mesh, arm, frames):
    """Keep the pre-roll surface and normalized native branch contributions."""
    branches, hands = {}, {}
    for group in mesh.vertex_groups:
        bone = arm.data.bones.get(group.name)
        while bone and bone.name not in {
                n+'_'+s for n in ('Wrist', 'Elbow', 'Arm') for s in ('L', 'R')}:
            bone = bone.parent
        if bone:
            branches[group.index] = bone.name[-1]
            if bone.name.startswith('Wrist_'):
                hands[group.index] = bone.name[-1]
    count = len(mesh.data.vertices)
    parent = np.arange(count)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for edge in mesh.data.edges:
        a, b = map(root, edge.vertices)
        parent[b] = a
    # Rejoin coincident UV seams only when their authored skin also matches.
    # An overlapping independent sleeve must not capture the glove component.
    seams = {}
    for vertex in mesh.data.vertices:
        key = (tuple(round(c, 5) for c in vertex.co),
               tuple(sorted((g.group, round(g.weight, 5)) for g in vertex.groups
                            if g.weight > 1e-7)))
        if key in seams:
            parent[root(vertex.index)] = root(seams[key])
        else:
            seams[key] = vertex.index
    roots = np.array([root(i) for i in range(count)])
    total, arm_mass, hand_mass = np.zeros(count), np.zeros(count), np.zeros(count)
    side_mass = {side: np.zeros(count) for side in ('L', 'R')}
    undo = np.zeros((count, 3))
    to_arm = arm.matrix_world.inverted() @ mesh.matrix_world
    inverses = {side: frame['rotation'].inverted() for side, frame in frames.items()}
    deforms = {g.index: arm.matrix_world @ arm.pose.bones[g.name].matrix
               @ arm.data.bones[g.name].matrix_local.inverted()
               for g in mesh.vertex_groups if g.index in hands}
    for vertex in mesh.data.vertices:
        i = vertex.index
        total[i] = sum(g.weight for g in vertex.groups
                       if g.group < len(mesh.vertex_groups)
                       and mesh.vertex_groups[g.group].name in arm.data.bones)
        point = to_arm @ vertex.co
        for assignment in vertex.groups:
            index, weight = assignment.group, assignment.weight/max(total[i], 1e-12)
            if index in branches:
                side_mass[branches[index]][i] += weight
                arm_mass[i] += weight
            if index in hands:
                side = hands[index]
                current = deforms[index] @ point
                undo[i] += np.array(current-inverses[side] @ current)*weight
                hand_mass[i] += weight
    component_total = np.bincount(roots, weights=np.minimum(total, 1.))
    component_arm = np.bincount(roots, weights=arm_mass)
    component_hand = np.bincount(roots, weights=hand_mass)
    pure_arm = component_arm/np.maximum(component_total, 1e-12) > .99
    eligible = pure_arm[roots] | (component_hand[roots] > 1e-4)
    # A connected bare body is still eligible through its own arm weights;
    # a torso-connected garment without hand skin keeps its authored frame.
    for side in side_mass:
        side_mass[side] *= eligible
    evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    normal_matrix = evaluated.matrix_world.to_3x3().inverted().transposed()
    normals = np.array([normal_matrix @ n.vector for n in evaluated.data.corner_normals])
    posed = np.array([evaluated.matrix_world @ v.co for v in evaluated.data.vertices])
    return dict(undo=undo, mass=side_mass, frames=frames, posed=posed,
                normals=normals, protected_vertices=int((~eligible & (arm_mass > 1e-6)).sum()))


def _field(points, mass, frame):
    """Twist under the upper sleeve; the exposed forearm/glove turns rigidly."""
    shoulder, elbow, pivot, axis = [np.array(frame[n])
                                    for n in ('shoulder', 'elbow', 'pivot', 'axis')]
    upper = elbow-shoulder
    length = np.linalg.norm(upper)
    upper /= max(length, 1e-12)
    u = np.clip(((points-shoulder) @ upper/length-.18)/.60, 0., 1.)
    angle = frame['angle']*(u*u*(3.-2.*u))*np.clip(mass, 0., 1.)
    relative = points-pivot
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return (relative*c + np.cross(axis, relative)*s
            + axis*(relative @ axis)[:, None]*(1.-c) + pivot)


def finish_freeze(mesh, prepared):
    """Bake the selected surface frame exactly once, retaining authored normals."""
    current = np.array([v.co[:] for v in mesh.data.vertices])
    baseline = current-prepared['undo']
    fitted = baseline.copy()
    selected = np.zeros(len(current), bool)
    for side, frame in prepared['frames'].items():
        mass = prepared['mass'][side]
        active = mass > 1e-7
        selected |= active
        fitted[active] = _field(baseline, mass, frame)[active]
    if not np.isfinite(fitted).all():
        raise RuntimeError('NZ palm surface contains nonfinite coordinates')
    # Transport evaluated split normals through the complete source-pose to
    # final-surface change, including the existing continuous segment fit.
    # Average local frame maps, not normals, so authored hard edges survive.
    mesh.data.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
    before, after = prepared['posed'][triangles], fitted[triangles]
    def frames(q):
        a, b = q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]
        normal = np.cross(a, b)
        area = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(area[:, None], 1e-20)
        return np.stack((a, b, normal), axis=2), area
    old_frames, areas = frames(before)
    new_frames, _ = frames(after)
    valid = (areas > 1e-10) & selected[triangles].any(1)
    maps = new_frames[valid] @ np.linalg.inv(old_frames[valid])
    jacobian, support = np.zeros((len(current), 3, 3)), np.zeros(len(current))
    for corner in range(3):
        np.add.at(jacobian, triangles[valid, corner], maps*areas[valid, None, None])
        np.add.at(support, triangles[valid, corner], areas[valid])
    use = selected & (support > 1e-12)
    jacobian[use] /= support[use, None, None]
    jacobian[~use] = np.eye(3)
    invertible = np.abs(np.linalg.det(jacobian)) > 1e-8
    jacobian[~invertible] = np.eye(3)
    loops = np.array([loop.vertex_index for loop in mesh.data.loops])
    normals = np.array([n.vector[:] for n in mesh.data.corner_normals])
    changed = use[loops]
    mapped = np.einsum('ni,nij->nj', prepared['normals'], np.linalg.inv(jacobian)[loops])
    mapped /= np.maximum(np.linalg.norm(mapped, axis=1)[:, None], 1e-20)
    normals[changed] = mapped[changed]
    for vertex, point in zip(mesh.data.vertices, fitted):
        vertex.co = point
    mesh.data.update()
    mesh.data.normals_split_custom_set(normals.tolist())
    report = dict(policy='native_palm_and_separate_garment_frames_v1',
                  protected_sleeve_vertices=prepared['protected_vertices'],
                  changed_vertices=int((np.linalg.norm(fitted-current, axis=1) > 1e-6).sum()),
                  wrist_roll_degrees={s: math.degrees(f['angle'])
                                      for s, f in prepared['frames'].items()},
                  normal_transport='evaluated_split_normals_local_surface_frames')
    mesh['gem2_nz_hand_anatomy'] = json.dumps(report, sort_keys=True)
    return report


def fit_ankle_weights(mesh, target):
    """Compatibility entry point for the current target-pivot heel skin."""
    from .nz_joint_skin import fit_ankles
    return fit_ankles(mesh, target)
