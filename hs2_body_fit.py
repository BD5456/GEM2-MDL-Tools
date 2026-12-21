"""Native HS2 body cage: deform anatomy, not corrective-bone overlaps.

All positions are sampled on the untouched working FBX before the PMX solver.
The cage maps original leg/spine stations to the immutable GOH landmarks.
It is shared by skin and garments, independent of their different HS2 weights.
"""
import json

import numpy as np
from mathutils import Vector


JOINTS = ('Leg', 'Knee', 'Ankle')
TORSO = ('Waist', 'UpperBody', 'UpperBody2', 'Neck')


def _smooth(a, b, values):
    t = np.clip((values-a)/max(float(b-a),1e-8),0.,1.)
    return t*t*(3.-2.*t)


def _curve(x, y, values):
    """Monotone cubic Hermite interpolation; exact landmarks, no height kinks."""
    x,y,values = np.asarray(x),np.asarray(y),np.asarray(values)
    h = np.diff(x)
    slopes = np.diff(y)/h
    tangents = np.empty_like(y)
    tangents[0],tangents[-1] = slopes[0],slopes[-1]
    for i in range(1,len(y)-1):
        if slopes[i-1]*slopes[i] <= 0.:
            tangents[i] = 0.
        else:
            w1,w2 = 2.*h[i]+h[i-1],h[i]+2.*h[i-1]
            tangents[i] = (w1+w2)/(w1/slopes[i-1]+w2/slopes[i])
    i = np.clip(np.searchsorted(x,values,side='right')-1,0,len(x)-2)
    t = np.clip((values-x[i])/h[i],0.,1.)
    result = ((2.*t**3-3.*t**2+1.)*y[i]+(t**3-2.*t**2+t)*h[i]*tangents[i]
              +(-2.*t**3+3.*t**2)*y[i+1]+(t**3-t**2)*h[i]*tangents[i+1])
    # Linear continuation avoids flattening a shoe/hem outside the cage.
    result = np.where(values<x[0],y[0]+(values-x[0])*tangents[0],result)
    return np.where(values>x[-1],y[-1]+(values-x[-1])*tangents[-1],result)


def capture_native(mesh, arm):
    """Small per-vertex reference; never store/freeze the old aligned result."""
    joints = {name+'_'+side: np.array(arm.matrix_world @ arm.pose.bones[name+'_'+side].head)
              for name in JOINTS for side in ('L','R')}
    joints.update({n: np.array(arm.matrix_world @ arm.pose.bones[n].head) for n in TORSO})
    deforms = {b.name: np.array(arm.matrix_world @ b.matrix @ b.bone.matrix_local.inverted())
               for b in arm.pose.bones}
    protected_roots = {'Head','Neck','Shoulder_L','Shoulder_R',
                       'Arm_L','Arm_R','Wrist_L','Wrist_R','Ankle_L','Ankle_R'}
    groups,protected = {},{}
    for g in mesh.vertex_groups:
        b = arm.data.bones.get(g.name)
        if b and b.use_deform:
            groups[g.index] = g.name
        while b and b.name not in protected_roots:
            b = b.parent
        protected[g.index] = bool(b)
    protection = np.array([min(1.,sum(g.weight for g in v.groups if protected[g.group]))
                           for v in mesh.data.vertices])
    return dict(points=np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices]),
                joints=joints,deforms=deforms,groups=groups,protected=protection)


def native_field(arm, reference, settings):
    """Return one C1 anatomical field in the original world-space hip frame."""
    native = reference['joints']
    solved = {n: np.array(arm.matrix_world @ arm.pose.bones[n].head) for n in native}
    origin = (native['Leg_L']+native['Leg_R'])*.5
    lateral = native['Leg_R']-native['Leg_L']
    lateral[2] = 0.
    lateral /= np.linalg.norm(lateral)
    up = np.array([0.,0.,1.])
    frame = np.column_stack((np.cross(lateral,up),lateral,up))
    native = {n:(pt-origin)@frame for n,pt in native.items()}
    solved = {n:(pt-origin)@frame for n,pt in solved.items()}
    names = ('Ankle','Knee','Leg')
    source_centers = np.array([(native[n+'_L']+native[n+'_R'])*.5 for n in names]
                              +[native[n] for n in TORSO])
    target_centers = np.array([(solved[n+'_L']+solved[n+'_R'])*.5 for n in names]
                              +[solved[n] for n in TORSO])
    heights = source_centers[:,2]
    if np.min(np.diff(heights)) <= 1e-6 or np.min(np.diff(target_centers[:,2])) <= 1e-6:
        raise RuntimeError('HS2 leg/spine heights are not anatomically ordered')
    source_half = np.array([abs(native[n+'_R'][1]-native[n+'_L'][1])*.5 for n in names])
    target_half = np.array([abs(solved[n+'_R'][1]-solved[n+'_L'][1])*.5 for n in names])
    ratios = target_half/np.maximum(source_half,1e-8)
    balance = float(settings.body_balance)
    # Keep the accepted bounded waist/chest contour. The hip socket plane
    # below uses the complete span ratio so the pelvic ring and both femoral
    # roots remain part of one native cross-section.
    gain = float(np.clip(ratios[-1]-1.,-.3,.6))*balance*.65
    # The pelvis is the shared parent of BOTH femoral sockets. Previously the
    # trunk used the reduced body gain while a lateral two-centre displacement
    # spread the thighs to the full GOH hip span. At the socket plane this was
    # non-affine: the inner pelvis stretched more than the outer hip, and depth
    # still followed the smaller torso gain. Fit that cross-section as one unit
    # to the actual socket span, tapering back to the accepted waist contour.
    # Residual two-centre motion remains for legs/extreme or reduced settings.
    source_span = native['Leg_R']-native['Leg_L']
    target_span = solved['Leg_R']-solved['Leg_L']
    socket_ratio = float(np.linalg.norm(target_span)/max(np.linalg.norm(source_span),1e-8))
    socket_scale = 1.+float(np.clip(socket_ratio-1.,-.3,.6))*balance
    socket_swing = Vector(source_span).rotation_difference(Vector(target_span))
    socket_rotation = np.array(socket_swing.to_matrix())
    socket_residual = target_span-source_span@socket_rotation.T*socket_scale
    # A card's retained pelvis can be slightly yawed/tilted. Align the entire
    # native socket section to the real target line, including fore/aft and
    # height, instead of projecting both roots onto an averaged horizontal line.
    socket_band = max(float(np.max(np.abs([native['Leg_L'][2],native['Leg_R'][2]]))),
                      min(.25,.08*(heights[3]-heights[2])))+1e-4
    width = np.array([1.,1.+gain*.35,socket_scale]+[1.+gain]*3+[1.])
    depth = np.array([1.,1.+gain*.10,socket_scale]+[1.+gain*.5]*3+[1.])
    source_half = np.append(source_half,np.repeat(source_half[-1],len(TORSO)))
    target_half = np.append(target_half,np.repeat(target_half[-1],len(TORSO)))

    def field(points):
        points = np.asarray(points)
        z = points[:,2]
        src = np.column_stack([_curve(heights,source_centers[:,a],z) for a in range(2)])
        dst = np.column_stack([_curve(heights,target_centers[:,a],z) for a in range(2)])
        a = _curve(heights,source_half,z)
        b = _curve(heights,target_half,z)
        sx = _curve(heights,depth,z)
        sy = _curve(heights,width,z)
        rel = points[:,1]-src[:,1]
        side = 2.*_smooth(-1.,1.,rel/np.maximum(a,1e-8))-1.
        result = points.copy()
        result[:,0] = dst[:,0]+(points[:,0]-src[:,0])*sx
        leg_follow = 1.-_smooth(0.,heights[3],z)
        result[:,1] = dst[:,1]+rel*sy+side*(b-a*sy)*leg_follow
        result[:,2] = _curve(heights,target_centers[:,2],z)
        ring = (points-source_centers[2])@socket_rotation.T*socket_scale+target_centers[2]
        # Reduced/manual body balance and bounded extreme cards must still
        # reach the immutable joint pivots; only their contour gain is weaker.
        socket_side = 2.*_smooth(-1.,1.,(points[:,1]-source_centers[2,1])
                                /max(float(source_half[2]),1e-8))-1.
        ring += socket_side[:,None]*socket_residual*.5
        ring_weight = (_smooth(heights[1],heights[2]-socket_band,z)
                       *(1.-_smooth(heights[2]+socket_band,heights[3],z)))
        result += (ring-result)*ring_weight[:,None]
        return result

    def strength(points):
        # Reconstruct the WHOLE torso from the retained native contour, not
        # from the KK/GFA chest/waist solve. Only the collar/neck transition
        # rejoins the posed arms/head, whose original frames are protected.
        return 1.-_smooth(heights[-2],heights[-1],np.asarray(points)[:,2])

    report = dict(policy='native_anatomical_cage_v3',source_heights=heights.tolist(),
                  target_heights=target_centers[:,2].tolist(),
                  joint_span_ratios=ratios.tolist(),width_scales=width.tolist(),
                  depth_scales=depth.tolist(),torso_width_scale=float(width[3]),
                  torso_depth_scale=float(depth[3]),native_torso_reconstructed=True,
                  pelvis_policy='shared_socket_cross_section',
                  pelvis_socket_scale=float(socket_scale),
                  pelvis_socket_swing_degrees=float(np.degrees(socket_swing.angle)))
    return field,strength,frame,origin,report


def fit_native_lower_body(mesh, arm, reference, settings):
    """Replace leg AND torso weighted-pivot distortion at the freeze boundary.

    Split normals use the composite field's Jacobian, including the spatial
    torso transition, rather than simply recalculating/smoothing all normals.
    """
    field,strength,frame,origin,report = native_field(arm,reference,settings)
    points = (reference['points']-origin)@frame
    baseline = (np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices])-origin)@frame
    protection = reference['protected']
    weight = strength(points)*(1.-protection)
    active = weight>1e-8
    if not active.any():
        return dict(report,vertices=0)
    # Local derivative of the already solved LBS field, in native coordinates.
    transforms = {index: np.array(arm.matrix_world @ arm.pose.bones[name].matrix
                                  @ arm.data.bones[name].matrix_local.inverted())
                         @ np.linalg.inv(reference['deforms'][name])
                  for index,name in reference['groups'].items()}
    linear = np.zeros((len(points),3,3))
    for v in mesh.data.vertices:
        total = sum(g.weight for g in v.groups if g.group in transforms)
        if total>1e-8:
            for g in v.groups:
                if g.group in transforms:
                    linear[v.index] += transforms[g.group][:3,:3]*(g.weight/total)
        else:
            linear[v.index] = np.eye(3)
    linear = np.einsum('ij,njk,kl->nil',frame.T,linear,frame)
    fitted = baseline+(field(points)-baseline)*weight[:,None]
    jacobian = np.repeat(np.eye(3)[None,:,:],len(points),axis=0)
    h = .001
    for axis in range(3):
        offset = np.zeros(3); offset[axis] = h
        delta = linear[:,:,axis]*h
        plus = baseline+delta
        minus = baseline-delta
        plus += (field(points+offset)-plus)*(strength(points+offset)*(1.-protection))[:,None]
        minus += (field(points-offset)-minus)*(strength(points-offset)*(1.-protection))[:,None]
        jacobian[active,:,axis] = ((plus-minus)/(2.*h))[active]
    minimum = float(np.linalg.det(jacobian[active]).min())
    if not np.isfinite(fitted).all() or minimum<=0.:
        raise RuntimeError('HS2 native lower-body cage folded; reduce body balance')
    loops = np.array([l.vertex_index for l in mesh.data.loops])
    changed_loops = active[loops]
    normals = np.array([n.vector[:] for n in mesh.data.corner_normals])
    matrix = np.array(mesh.matrix_world.to_3x3())
    # Transport the frozen split normals by J_new @ J_pose^-1. Rebuilding
    # them from native normals for a tiny cage weight changed otherwise
    # stationary shoe/garment normals (LBS blends normals differently).
    # This correction is identity as cage influence tends to zero.
    old_normals = normals@np.linalg.inv(matrix)@frame
    correction_inverse = np.einsum('nij,njk->nik',linear,np.linalg.inv(jacobian))
    mapped = np.einsum('ni,nij->nj',old_normals,correction_inverse[loops])
    mapped = mapped@frame.T@matrix
    mapped /= np.maximum(np.linalg.norm(mapped,axis=1)[:,None],1e-20)
    normals[changed_loops] = mapped[changed_loops]
    inverse = mesh.matrix_world.inverted_safe()
    for index in np.flatnonzero(active):
        mesh.data.vertices[int(index)].co = inverse@Vector(fitted[index]@frame.T+origin)
    mesh.data.update()
    mesh.data.normals_split_custom_set(normals.tolist())
    report.update(vertices=int(active.sum()),minimum_jacobian=minimum,
                  maximum_move=float(np.linalg.norm(fitted-baseline,axis=1).max()))
    mesh['gem2_hs2_lower_body'] = json.dumps(report)
    return report


def fit_ankle_proportions(mesh, arm, target, reference, settings):
    """Balance the exposed lower calf with the fitted pelvis/leg proportions.

    Feet and shoes keep their rigid shape. Derive the actual grounded ankle
    from native foot-bound points, not GOH's lower flat-shoe pivot. One shared
    spatial field expands skin and fitted garments ABOVE the shoe opening,
    fades to zero before the knee, and transports existing split normals.
    """
    from .close_fit import is_blocker_material
    from .hs2_combat_skin import _roles
    points = np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices], dtype=float)
    mesh.data.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
    materials = np.array([t.material_index for t in mesh.data.loop_triangles])
    eligible = np.zeros(len(points), bool)
    shoes = np.zeros(len(points), bool)
    for slot, material in enumerate(mesh.data.materials):
        ids = np.unique(triangles[materials == slot])
        if is_blocker_material(material):
            shoes[ids] = True
        elif any(_roles(material)):
            eligible[ids] = True
    eligible &= ~shoes
    source = reference['joints']
    hip = lambda d: (d['Leg_L'] + d['Leg_R']) * .5
    solved = {n: np.array(arm.matrix_world @ arm.pose.bones[n].head) for n in source}
    original_span = np.linalg.norm(source['Leg_L'] - source['Leg_R'])
    fitted_span = np.linalg.norm(solved['Leg_L'] - solved['Leg_R'])
    original_leg = (hip(source) - (source['Ankle_L']+source['Ankle_R'])*.5)[2]
    fitted_leg = (hip(solved) - (solved['Ankle_L']+solved['Ankle_R'])*.5)[2]
    lateral = solved['Leg_L'] - solved['Leg_R']; lateral[2] = 0.
    span = np.linalg.norm(lateral)
    report = dict(policy='grounded_ankle_girth_v2', sides={}, vertices=0)
    if min(original_span, original_leg, fitted_leg, span) < 1e-6:
        report['skipped'] = 'missing native leg dimensions'
        return report
    lateral /= span
    gain = 1. + float(np.clip(np.sqrt((fitted_span/original_span)*(fitted_leg/original_leg))-1., 0., .25)) * float(settings.body_balance)
    # The calf's area/length balance is insufficient at the narrow ankle:
    # the pelvis/limbs have also grown laterally. Match that lateral ratio
    # locally, merging back to the accepted calf gain before mid-calf.
    ankle_gain = max(gain, 1.+float(np.clip(fitted_span/original_span-1.,0.,.4))*float(settings.body_balance))
    report.update(width_scale=gain, depth_scale=1.+(gain-1.)*.6,
                  ankle_width_scale=ankle_gain, ankle_depth_scale=1.+(ankle_gain-1.)*.6)
    fields = []
    for side in ('L', 'R'):
        groups = set()
        for group in mesh.vertex_groups:
            bone = arm.data.bones.get(group.name)
            while bone and bone.name != 'Ankle_' + side:
                bone = bone.parent
            if bone: groups.add(group.index)
        core = np.array([v.index for v in mesh.data.vertices
            if sum(g.weight for g in v.groups if g.group in groups) > .9999], dtype=int)
        if not len(core):
            continue
        # At the default foot scale these are a rigid translation; use their
        # median to keep tiny source seam weights from moving the anchor.
        ankle = source['Ankle_'+side] + np.median(points[core]-reference['points'][core], axis=0)
        knee = solved['Knee_'+side]
        axis = knee-ankle; length = np.linalg.norm(axis)
        if length < 1e-6: continue
        axis /= length
        side_shoes = np.flatnonzero(shoes & (((points-ankle) @ lateral) * (1. if side=='L' else -1.) > -span*.4))
        opening = max(float(ankle[2]), float(points[side_shoes,2].max())+.02 if len(side_shoes) else float(ankle[2]))
        # Long boots already cover the whole area; preserve their silhouette.
        if opening >= knee[2]-length*.25:
            report['sides'][side] = dict(skipped='covered by tall footwear')
            continue
        fields.append((ankle, knee, axis, length, opening))
        report['sides'][side] = dict(grounded_ankle=ankle.tolist(), shoe_opening=opening)

    def deform(q):
        result = q.copy()
        if not fields: return result
        distances = []
        for ankle, knee, axis, length, opening in fields:
            t = (q-ankle) @ axis
            distances.append(np.linalg.norm(q-(ankle+t[:,None]*axis), axis=1))
        ownership = np.argmin(distances, axis=0)
        for index, (ankle, knee, axis, length, opening) in enumerate(fields):
            t = (q-ankle) @ axis
            radius = q-(ankle+t[:,None]*axis)
            radius[:,2] = 0.
            # A .16-calf-length ramp left the narrowest exposed section
            # almost unchanged. Reach full girth just above the shoe cuff;
            # the cuff, foot, shoe and sole remain exactly fixed.
            strength = (_smooth(opening, opening+max(length*.045,.12), q[:,2])
                        * (1.-_smooth(.35,.78,t/length))
                        * (1.-_smooth(length*.32,length*.48,distances[index])))
            strength *= eligible & (ownership == index)
            local_gain = gain-1.+(ankle_gain-gain)*(1.-_smooth(.18,.4,t/length))
            width = (radius @ lateral)[:,None]*lateral
            result += (width+(radius-width)*.6)*(local_gain*strength)[:,None]
        return result

    fitted = deform(points)
    active = np.linalg.norm(fitted-points, axis=1) > 1e-8
    jacobian = np.repeat(np.eye(3)[None],len(points),axis=0)
    for axis in range(3):
        offset = np.eye(3)[axis]*.001
        jacobian[:,:,axis] = (deform(points+offset)-deform(points-offset))/.002
    minimum = float(np.linalg.det(jacobian).min())
    if not np.isfinite(fitted).all() or minimum <= 0.:
        report.update(warning='Retained ankle shape: local girth field would fold the surface',applied=False)
        return report
    loops = np.array([loop.vertex_index for loop in mesh.data.loops])
    normals = np.array([n.vector[:] for n in mesh.data.corner_normals])
    encoded = mesh.data.attributes.get('custom_normal')
    packed = None
    if encoded is not None and encoded.data_type == 'INT16_2D':
        packed = np.empty(len(loops)*2, dtype=np.int32)
        encoded.data.foreach_get('value', packed)
    matrix = np.array(mesh.matrix_world.to_3x3())
    moved = np.einsum('ni,nij->nj',normals @ np.linalg.inv(matrix),np.linalg.inv(jacobian)[loops]) @ matrix
    moved /= np.maximum(np.linalg.norm(moved,axis=1)[:,None],1e-20)
    affected = np.max(np.abs(jacobian-np.eye(3)),axis=(1,2)) > 1e-8
    normals[affected[loops]] = moved[affected[loops]]
    inverse = mesh.matrix_world.inverted_safe()
    for index in np.flatnonzero(active):
        mesh.data.vertices[int(index)].co = inverse @ Vector(fitted[index])
    mesh.data.update();mesh.data.normals_split_custom_set(normals.tolist())
    if packed is not None:
        # Blender stores split normals as quantized angles in per-vertex
        # normal spaces. Re-encoding the entire mesh adds rounding drift to
        # distant face/torso/shoe normals. Keep their original packed values;
        # only the moved vertices' one-ring normal spaces need re-encoding.
        neighborhood = np.zeros(len(points),bool)
        neighborhood[np.unique(triangles[active[triangles].any(axis=1)])] = True
        encoded = mesh.data.attributes.get('custom_normal')
        changed = np.empty(len(loops)*2,dtype=np.int32)
        encoded.data.foreach_get('value', changed)
        changed = changed.reshape((-1,2))
        fixed = ~neighborhood[loops]
        changed[fixed] = packed.reshape((-1,2))[fixed]
        encoded.data.foreach_set('value', changed.ravel())
        mesh.data.update()
    report.update(vertices=int(active.sum()),maximum_move=float(np.linalg.norm(fitted-points,axis=1).max()),
                  minimum_jacobian=minimum,shoes_unchanged=bool(np.array_equal(fitted[shoes],points[shoes])))
    mesh['gem2_hs2_ankle_proportions'] = json.dumps(report)
    return report
