"""Restore native trunk/leg balance without scaling the accepted lateral fit.

The GOH landmark solve lengthens the legs and trunk by different factors.
Compare lengths relative to their OWN hip centres (not absolute heights),
then compensate only that discrepancy on the disposable frozen geometry.
The retained FBX and animation rest are never edited.
"""
import json

import numpy as np
from mathutils import Vector


def _profile(value):
    """Mostly linear stretch, with C1 joins to fixed hip and translated neck."""
    t = np.clip(value, 0., 1.)
    edge = .1
    return np.where(t < edge, t*t/(2.*edge*(1.-edge)),
        np.where(t > 1.-edge, 1.-(1.-t)**2/(2.*edge*(1.-edge)),
                 (t-edge*.5)/(1.-edge)))


def _ownership(mesh, arm):
    """Head/arm/hand ancestry, including all native helpers and attachments."""
    roots = {'Neck':'head', 'Head':'head'}
    for side in ('L','R'):
        for bone in ('Shoulder','Arm','Elbow'):
            roots[bone+'_'+side] = side
        roots['Wrist_'+side] = 'hands'
    groups = {}
    for group in mesh.vertex_groups:
        bone = arm.data.bones.get(group.name)
        while bone and bone.name not in roots:
            bone = bone.parent
        groups[group.index] = roots[bone.name] if bone else ''
    return {name:np.array([min(1.,sum(g.weight for g in v.groups if groups[g.group]==name))
                          for v in mesh.data.vertices]) for name in ('head','L','R','hands')}


def _arm_follow(points, arm, side):
    """C1 shoulder-to-wrist displacement, exactly zero on the hand anchor."""
    a,c = [np.array(arm.matrix_world @ arm.pose.bones[n+'_'+side].head)
           for n in ('Arm','Wrist')]
    # The solved A-pose arm is almost straight. One chord projection avoids
    # the nearest-segment branch jump on the inside of a slightly bent elbow.
    axis = c-a
    s = np.clip((points-a)@axis/max(float(axis@axis),1e-12),0.,1.)
    return 1.-s*s*(3.-2.*s)


def _surface_gradient(mesh, points, values):
    """Area-weighted differential of the ACTUAL per-vertex displacement.

    Includes changing native ownership across collars/armholes. Treating the
    ownership as locally constant when differentiating an analytic field
    misses those normal changes. Only the tangent derivative is required to
    transport the existing split normals; do not recalculate/smooth them.
    """
    mesh.calc_loop_triangles()
    tri = np.array([f.vertices[:] for f in mesh.loop_triangles])
    a, b = points[tri[:,1]]-points[tri[:,0]], points[tri[:,2]]-points[tri[:,0]]
    normal = np.cross(a, b)
    area = np.linalg.norm(normal, axis=1)
    d1, d2 = values[tri[:,1]]-values[tri[:,0]], values[tri[:,2]]-values[tri[:,0]]
    gradient = (d1[:,None]*np.cross(b,normal)+d2[:,None]*np.cross(normal,a))
    gradient /= np.maximum(area*area, 1e-20)[:,None]
    result, total = np.zeros_like(points), np.zeros(len(points))
    for column in range(3):
        np.add.at(result, tri[:,column], gradient*area[:,None])
        np.add.at(total, tri[:,column], area)
    return result/np.maximum(total, 1e-20)[:,None]


def fit_native_torso_height(mesh, arm, reference, settings):
    """Restore hip-to-neck / hip-to-ankle ratio on each fresh alignment.

    Neck/head follows as an intact unit; sleeves/arms use one continuous
    shoulder-to-wrist field. Hands stay on their animation/weapon anchors.
    A descending A-pose hand must not move according to its world height.
    No new weights, target-rest edits, XY scaling or material edits occur.
    """
    report = dict(policy='native_trunk_leg_ratio_v1',
                  enabled=bool(settings.preserve_torso_ratio), extra_height=0.)
    if not report['enabled']:
        mesh['gem2_hs2_torso_height'] = json.dumps(report)
        return report
    source = reference['joints']
    solved = {n: np.array(arm.matrix_world @ arm.pose.bones[n].head) for n in source}
    hip = lambda ref: (ref['Leg_L']+ref['Leg_R'])*.5
    ankle = lambda ref: (ref['Ankle_L']+ref['Ankle_R'])*.5
    a, b = hip(source), hip(solved)
    native_leg, fitted_leg = a[2]-ankle(source)[2], b[2]-ankle(solved)[2]
    native_torso, fitted_torso = source['Neck'][2]-a[2], solved['Neck'][2]-b[2]
    if min(native_leg, fitted_leg, native_torso, fitted_torso) <= 1e-5:
        report.update(warning='Native trunk/leg heights unavailable; retained previous vertical fit')
        mesh['gem2_hs2_torso_height'] = json.dumps(report)
        return report
    leg_scale = fitted_leg/native_leg
    desired_torso = native_torso*leg_scale
    delta = desired_torso-fitted_torso
    report.update(native_leg_height=float(native_leg), fitted_leg_height=float(fitted_leg),
                  native_torso_height=float(native_torso), fitted_torso_height=float(fitted_torso),
                  leg_scale=float(leg_scale), desired_torso_height=float(desired_torso),
                  extra_height=float(delta), torso_height_scale=float(desired_torso/fitted_torso),
                  xy_unchanged=True, target_rest_unchanged=True)
    if abs(delta) < 1e-6:
        mesh['gem2_hs2_torso_height'] = json.dumps(report)
        return report
    points = np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices])
    ownership = _ownership(mesh, arm)
    for weights in ownership.values():
        weights[weights > 1.-1e-6] = 1.
    trunk = np.clip(1.-sum(ownership.values()),0.,1.)
    fraction = _profile((points[:,2]-b[2])/fitted_torso)*trunk+ownership['head']
    for side in ('L','R'):
        if ownership[side].max() > 0.:
            fraction += _arm_follow(points,arm,side)*ownership[side]
    report['hand_anchors_fixed'] = True
    offset = delta*fraction
    active = np.abs(offset) > 1e-8
    fitted = points.copy()
    fitted[:,2] += offset
    gradient = _surface_gradient(mesh.data, points, offset)
    determinant = 1.+gradient[:,2]
    if not np.isfinite(fitted).all() or determinant.min() <= 0.:
        # A malformed/extreme card should remain usable, not delete its old
        # result or silently apply only half of the proportional correction.
        report.update(warning='Trunk correction would fold the surface; retained previous vertical fit',
                      requested_extra_height=float(delta), extra_height=0., applied=False)
        mesh['gem2_hs2_torso_height'] = json.dumps(report)
        return report
    loops = np.array([l.vertex_index for l in mesh.data.loops])
    normals = np.array([n.vector[:] for n in mesh.data.corner_normals])
    matrix = np.array(mesh.matrix_world.to_3x3())
    world_normals = normals @ np.linalg.inv(matrix)
    # J = I + up * grad(offset)^T; Sherman-Morrison gives J^-T.
    transported = world_normals-world_normals[:,2,None]*gradient[loops]/determinant[loops,None]
    transported = transported @ matrix
    transported /= np.maximum(np.linalg.norm(transported,axis=1)[:,None],1e-20)
    normal_active = np.linalg.norm(gradient[loops],axis=1) > 1e-10
    normals[normal_active] = transported[normal_active]
    inverse = mesh.matrix_world.inverted_safe()
    for i in np.flatnonzero(active):
        mesh.data.vertices[int(i)].co = inverse @ Vector(fitted[i])
    mesh.data.update()
    mesh.data.normals_split_custom_set(normals.tolist())
    report.update(applied=True, vertices=int(active.sum()),
                  minimum_jacobian=float(determinant.min()),
                  maximum_move=float(np.abs(offset).max()))
    mesh['gem2_hs2_torso_height'] = json.dumps(report)
    print('[hs2-torso-height]', json.dumps(report))
    return report
