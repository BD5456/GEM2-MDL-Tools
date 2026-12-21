"""PMX arm skinning (standard MMD and KK) with continuous anatomical joint endpoints.

The temporary PMX pose may translate Elbow independently of Arm. Baking that
pose stretches only their weight overlap. Construct complete affine skin
segments instead, without propagating nonuniform scale through twist/hand bones.
The animation rig and the solved palm/finger transforms remain unchanged.
"""
import json
import math

from mathutils import Matrix, Vector


ARM_SKIN_VERSION = 6


def thickness_segments(mesh, tgt):
    """Recover frozen PMX thickness axes independently, using target rest next."""
    warnings = []
    try:
        frames = json.loads(mesh.get('mowas2_frozen_arm_geometry_frame', '{}'))
        if not isinstance(frames, dict):
            raise ValueError('expected side records')
    except (TypeError, ValueError):
        frames = {}
        warnings.append('Arm thickness: unreadable frozen axes; using available target axes')

    def point(value):
        if value is None:
            return None
        try:
            result = Vector(value)
            if len(result) == 3 and all(math.isfinite(v) for v in result):
                return result
        except (TypeError, ValueError):
            pass
        return None

    def target(name, tail=False):
        bone = tgt.data.bones.get(name)
        return (tgt.matrix_world @ (bone.tail_local if tail else bone.head_local)
                if bone else None)

    segments = {}
    for side in ('l', 'r'):
        frame = frames.get(side)
        frame = frame if isinstance(frame, dict) else {}
        h1, h2, wrist = [target(prefix + side)
                         for prefix in ('hand1', 'hand2', 'hand_rot1')]
        palm = next((target(prefix + side, tail=True)
                     for prefix in ('palm3', 'palm2', 'palm1')
                     if prefix + side in tgt.data.bones), wrist)
        missing = [prefix + side for prefix in ('hand1', 'hand2', 'hand_rot1')
                   if prefix + side not in tgt.data.bones]
        if missing:
            warnings.append('%s arm thickness: missing target joints %s; '
                            'using available segment axes' % (side, ', '.join(missing)))
        segment = {'available': []}
        for kind, start_key, end_key, start, end in (
                ('upper', 'upper_head', 'upper_end', h1, h2),
                ('fore', 'fore_head', 'wrist', h2, wrist),
                ('palm', 'wrist', 'palm_end', wrist, palm)):
            frozen_start, frozen_end = point(frame.get(start_key)), point(frame.get(end_key))
            if (frozen_start is not None and frozen_end is not None
                    and (frozen_end - frozen_start).length > 1e-6):
                start, end = frozen_start, frozen_end
            else:
                warnings.append('%s %s thickness: frozen axis unavailable; %s' % (
                    side, kind, 'using target rest axis' if start is not None
                    and end is not None and (end - start).length > 1e-6
                    else 'keeping affected vertices at their current shape'))
            axis = end - start if start is not None and end is not None else Vector()
            length = axis.length
            if length > 1e-6:
                segment['available'].append(kind)
            segment[kind + '_o'] = start if start is not None else Vector()
            segment[kind + '_a'] = axis.normalized()
            segment[kind + '_l'] = length
        segments[side] = segment
    return segments, warnings


def segment_transform(old, source_head, source_end, target_head, target_end):
    """Swing and extend a skin segment; preserve every transverse vector."""
    source_axis = old.to_3x3() @ (source_end - source_head)
    target_axis = target_end - target_head
    if min(source_axis.length, target_axis.length) < 1e-6:
        raise RuntimeError('PMX arm has a degenerate anatomical segment')
    ratio = target_axis.length / source_axis.length
    rotation = source_axis.rotation_difference(target_axis).to_matrix().to_4x4()
    transformed = (Matrix.Scale(ratio, 4, target_axis.normalized())
                   @ rotation @ old)
    transformed.translation += target_head - transformed @ source_head
    error = max((transformed @ source_head - target_head).length,
                (transformed @ source_end - target_end).length)
    if not math.isfinite(error) or error > max(2e-4, target_axis.length * 1e-5):
        raise RuntimeError('PMX arm skin endpoint solve failed')
    return transformed, {
        'gap_before': float((old @ source_end - target_end).length),
        'gap_after': float(error),
        'longitudinal_scale': float(ratio),
        'swing_degrees': math.degrees(source_axis.angle(target_axis)),
    }


def prepare_arm_skinning(mesh, src, tgt, mirrored=False,
                         align_shoulders=False):
    """Return world-space corrections while original vertices/weights exist."""
    warnings = json.loads(src.get('mowas2_standard_mmd_arm_pose_warnings', '[]'))
    def warn(name, reason):
        message = '%s: %s; keeping the fitted source pose' % (name, reason)
        warnings.append(message)
        print('[arm-skin] WARNING:', message)

    modifiers = [m for m in mesh.modifiers
                 if m.type == 'ARMATURE' and m.object is src and m.show_viewport]
    if len(modifiers) != 1 or modifiers[0].use_deform_preserve_volume:
        warn(mesh.name, 'continuous correction needs one linear Armature modifier')
        return {}, {}, {'version': ARM_SKIN_VERSION, 'segments': {},
                        'vertices': 0, 'maximum_move': 0.0,
                        'policy': 'evaluated_source_pose', 'warnings': warnings}
    deform = {b.name: src.matrix_world @ b.matrix @ b.bone.matrix_local.inverted()
              for b in src.pose.bones}
    transforms, report, frames = {}, {}, {}
    for source_side in ('L', 'R'):
        side = (('r' if source_side == 'L' else 'l')
                if mirrored else source_side.lower())
        arm, elbow_name, wrist_name = [n + '_' + source_side
                                      for n in ('Arm', 'Elbow', 'Wrist')]

        def target_head(prefix):
            bone = tgt.data.bones.get(prefix + side)
            return tgt.matrix_world @ bone.head_local if bone else None

        shoulder = (src.matrix_world @ src.pose.bones[arm].head
                    if arm in src.pose.bones else target_head('hand1'))
        elbow, wrist = target_head('hand2'), target_head('hand_rot1')

        def fallback(root, reason):
            # Block inheritance even when this anatomical joint is missing.
            transforms[root] = None
            report[root] = {'fallback': 'fitted_source_pose', 'reason': reason}
            warn(root, reason)

        def solve(root, end, start, finish):
            try:
                transforms[root], report[root] = segment_transform(
                    deform[root], src.data.bones[root].head_local,
                    end, start, finish)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                # None is an inheritance barrier: descendants retain their
                # own evaluated deformation, never a parent's replacement.
                fallback(root, str(exc))

        for root, end, start, finish, target_joints in (
                (arm, elbow_name, shoulder, elbow, ('hand2',)),
                (elbow_name, wrist_name, elbow, wrist, ('hand2', 'hand_rot1'))):
            missing = [n for n in (root, end) if n not in src.data.bones]
            missing += [n + side for n in target_joints
                        if n + side not in tgt.data.bones]
            if missing:
                fallback(root, 'missing joints ' + ', '.join(missing))
                continue
            # Use the next anatomical joint, never a PMX display tail or local Y.
            solve(root, src.data.bones[end].head_local, start, finish)
        if align_shoulders and arm in src.data.bones:
            # Standard PMX restores the source cap after fitting its width.
            # The weighted clavicle still uses its earlier pose, so merely
            # correcting Arm/Elbow leaves two different shoulder endpoints.
            # Keep each inner root and transverse volume; meet the already
            # solved cap. Never add a second lateral offset to the arm/elbow.
            ancestors = {b.name for b in src.data.bones[arm].parent_recursive}
            source_cap = src.data.bones[arm].head_local
            for prefix in ('Shoulder', 'ShoulderP'):
                name = prefix + '_' + source_side
                if name not in ancestors:
                    continue
                head = src.data.bones[name].head_local
                if (head - source_cap).length < 1e-6:
                    transforms[name] = transforms[arm]
                    continue
                solve(name, source_cap, deform[name] @ head, shoulder)

        def segment_frame(root, end, start, finish):
            bone = src.data.bones.get(root)
            if bone is None:
                return start, finish
            matrix = transforms.get(root)
            if matrix is None:
                matrix = deform[root]
            endpoint = src.data.bones.get(end)
            return (matrix @ bone.head_local,
                    matrix @ (endpoint.head_local if endpoint else bone.tail_local))

        # A recovered segment records its evaluated axis, not an absent or
        # unachieved target. Intact segments keep their corrected endpoints.
        upper_head, upper_end = segment_frame(arm, elbow_name, shoulder, elbow)
        fore_head, fore_end = segment_frame(elbow_name, wrist_name, elbow, wrist)
        if all(p is not None for p in (upper_head, upper_end, fore_head, fore_end)):
            palm = next((n + side for n in ('palm3', 'palm2', 'palm1')
                         if n + side in tgt.data.bones), None)
            frames[side] = {
                'upper_head': list(upper_head), 'upper_end': list(upper_end),
                'fore_head': list(fore_head), 'wrist': list(fore_end),
                'palm_end': list(tgt.matrix_world @ tgt.data.bones[palm].tail_local
                                 if palm else fore_end),
            }
    groups = {}
    deform_ids = set()
    for group in mesh.vertex_groups:
        bone = src.data.bones.get(group.name)
        if bone is None or not bone.use_deform:
            continue
        deform_ids.add(group.index)
        while bone:
            # Palm, finger and their accessory branches retain the solved hand.
            if bone.name.startswith('Wrist_'):
                break
            root = bone.name
            if root.startswith('ShoulderC_'):
                root = 'Arm_' + root.rsplit('_', 1)[-1]
            if root in transforms:
                if transforms[root] is not None:
                    groups[group.index] = (deform[group.name], transforms[root], root)
                break
            bone = bone.parent
    to_source = src.matrix_world.inverted() @ mesh.matrix_world
    deltas = {}
    maximum = 0.0
    for vertex in mesh.data.vertices:
        contributions = [g for g in vertex.groups
                         if g.group in groups and g.weight > 0.0]
        if not contributions:
            continue
        total = sum(g.weight for g in vertex.groups if g.group in deform_ids)
        if total <= 1e-8:
            continue
        point = to_source @ vertex.co
        delta = Vector()
        for assignment in contributions:
            old, new, root = groups[assignment.group]
            move = new @ point - old @ point
            delta += move * (assignment.weight / total)
        deltas[vertex.index] = delta
        maximum = max(maximum, delta.length)
    return deltas, frames, {
        'version': ARM_SKIN_VERSION, 'segments': report, 'warnings': warnings,
        'vertices': len(deltas), 'maximum_move': float(maximum),
        'shoulder_field': ('continuous_clavicle_to_arm'
                           if align_shoulders else 'disabled'),
        'policy': ('continuous_shoulder_arm_endpoints'
                   if align_shoulders
                   else 'continuous_endpoints_preserve_transverse_shape'),
    }


def freeze_arm_skinning(mesh, src, tgt, mirrored, freeze,
                        align_shoulders=False):
    """Apply one correction at the freeze boundary, before geometric sliders."""
    if mesh.get('mowas2_frozen'):
        raise RuntimeError('Continuous arm skinning needs the original PMX; '
                           'run step 3 again to rebuild the aligned mesh')
    deltas, frames, report = prepare_arm_skinning(
        mesh, src, tgt, mirrored, align_shoulders=align_shoulders)
    count = len(mesh.data.vertices)
    freeze(mesh)
    if len(mesh.data.vertices) != count:
        raise RuntimeError('Source topology changed during arm freeze')
    # freeze() writes world coordinates into an identity-transformed mesh.
    for index, delta in deltas.items():
        mesh.data.vertices[index].co += delta
    mesh.data.update()
    mesh['mowas2_frozen_arm_geometry_frame'] = json.dumps(frames, sort_keys=True)
    mesh['mowas2_continuous_arm_report'] = json.dumps(report, sort_keys=True)
    mesh['mowas2_continuous_arm_version'] = ARM_SKIN_VERSION
    print('[arm-skin] continuous anatomical skin segments:', report)
    return report
