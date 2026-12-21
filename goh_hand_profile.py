"""GOH-only hand profiles; arm/IK transforms and shared mapping stay unchanged.

SOURCE preserves the incoming PMX finger pose. BALANCED v3 restores anatomical grip prepose and uses a continuous
palm-pivot weight field for each source digit and preserves palm thickness.
ANATOMICAL adds a gentle curl using physical joint directions.
These simplified-palm profiles do not add independent finger animation.
"""
import re

VERSION = 3
LEGACY = 'LEGACY'
SOURCE = 'SOURCE'
BALANCED = 'BALANCED'
ANATOMICAL = 'ANATOMICAL'
CURL_DEGREES = 16.0
PALM2_SHARE = 0.20
PROPERTY = 'gem2_goh_hand_profile'
_FINGER = re.compile(r'^(?:Index|Middle|Ring|Little)Finger[123]_([LR])$')


def _require_active_source(src):
    """Reject pose/evaluated-mesh work for a source outside the active view layer.

    These helpers accept an explicit armature, but Blender's pose coordinates
    and evaluated dependency graph are still resolved through ``bpy.context``.
    Without this guard a direct API caller could curl or sample a source from a
    different scene while the active scene supplied the update/depsgraph.
    """
    import bpy

    if getattr(src, 'type', None) != 'ARMATURE':
        raise ValueError('GOH hand profile requires an armature source')
    scene = getattr(getattr(bpy, 'context', None), 'scene', None)
    if scene is None or not any(candidate is src for candidate in scene.objects):
        raise RuntimeError(
            'GOH hand profile requires the source armature in the active scene')
    view_layer = getattr(getattr(bpy.context, 'view_layer', None), 'objects', None)
    if view_layer is None or not any(candidate is src for candidate in view_layer):
        raise RuntimeError(
            'GOH hand profile requires the source armature in the active view layer')
    return scene


def effective_profile(route, split_hands, profile):
    if str(route).upper() != 'GOH' or not split_hands:
        return LEGACY
    return profile if profile in {SOURCE, BALANCED, ANATOMICAL} else LEGACY


def signature(profile):
    version = VERSION if profile == BALANCED else 1
    return '' if profile == LEGACY else '%s:v%d' % (profile, version)


def needs_rebuild(mesh, profile):
    return str(mesh.get(PROPERTY, '')) != signature(profile)


def finger_mapping(canonical, profile, mirrored=False):
    """Override only real finger chains. Wrist, thumb, arm and helpers keep mapping."""
    if profile not in {BALANCED, ANATOMICAL}:
        return None
    match = _FINGER.fullmatch(canonical or '')
    if match is None:
        return None
    side = match.group(1).lower()
    if mirrored:
        side = 'r' if side == 'l' else 'l'
    return [('palm1' + side, 1.0 - PALM2_SHARE),
            ('palm2' + side, PALM2_SHARE)]


def stamp_source_meshes(src, meshes, profile):
    value = signature(profile)
    for mesh in meshes:
        if mesh.type != 'MESH' or not any(
                mod.type == 'ARMATURE' and mod.object == src
                for mod in mesh.modifiers):
            continue
        if value:
            mesh[PROPERTY] = value
        elif PROPERTY in mesh:
            del mesh[PROPERTY]


def curl_source_fingers(src):
    """Gentle source-pose curl around anatomical hinges, never the PMX roll axis.

    The sign is selected in the original horizontal PMX hand frame. It is not
    reselected from the posed normal, which can reverse as a wrist turns.
    Missing/degenerate chains keep their source pose.
    """
    import math
    import bpy
    from mathutils import Matrix, Vector
    _require_active_source(src)
    report = {}
    for side in ('L', 'R'):
        landmarks = ('Wrist', 'IndexFinger1', 'MiddleFinger1', 'LittleFinger1')
        if not all(name + '_' + side in src.pose.bones for name in landmarks):
            report[side] = {'fallback': 'preserve source; missing hand landmarks'}
            continue

        def point(name, rest=False):
            bone = src.pose.bones[name + '_' + side]
            return src.matrix_world @ (bone.bone.head_local if rest else bone.head)

        rest_normal = (point('MiddleFinger1', True) - point('Wrist', True)).cross(
            point('IndexFinger1', True) - point('LittleFinger1', True))
        inward = (point('MiddleFinger1') - point('Wrist')).cross(
            point('IndexFinger1') - point('LittleFinger1'))
        native_nz = src.get('gem2_source_game') == 'nz'
        if min(rest_normal.length, inward.length) < 1e-7 or (not native_nz and abs(
                rest_normal.normalized().z) < 0.1):
            report[side] = {'fallback': 'preserve source; ambiguous palm plane'}
            continue
        inward.normalize()
        if native_nz:
            from .nz_rig import palm_reference
            reverse = rest_normal.dot(src.matrix_world.to_3x3() @ palm_reference(src, side)) < 0.
        else:
            reverse = rest_normal.z > 0.
        if reverse:
            inward.negate()
        changed = []
        for finger in ('IndexFinger', 'MiddleFinger', 'RingFinger', 'LittleFinger'):
            chain = [finger + str(i) + '_' + side for i in (1, 2, 3)
                     if finger + str(i) + '_' + side in src.pose.bones]
            for index, name in enumerate(chain):
                bone = src.pose.bones[name]
                pivot = src.matrix_world @ bone.head
                end = src.matrix_world @ (
                    src.pose.bones[chain[index + 1]].head
                    if index + 1 < len(chain) else bone.tail)
                direction = end - pivot
                if direction.length < 1e-6:
                    continue
                axis = direction.normalized().cross(inward)
                if axis.length < 1e-6:
                    continue
                angle = CURL_DEGREES * (0.55 if index == len(chain) - 1 else 1.0)
                rotation = Matrix.Rotation(math.radians(angle), 4, axis.normalized())
                world = src.matrix_world @ bone.matrix
                bone.matrix = src.matrix_world.inverted() @ (
                    Matrix.Translation(pivot) @ rotation
                    @ Matrix.Translation(-pivot) @ world)
                bpy.context.view_layer.update()
                changed.append(name)
        report[side] = {'changed': changed, 'degrees': CURL_DEGREES,
                        'palm_direction': list(inward)}
    return report


# Conservative on the authored 106-degree right-palm pose. This is a response
# limit, not a static curl angle or a replacement for independent finger bones.
PIVOT_PALM2_MAX = 0.12


def preserves_palm_shape(profile):
    return profile == BALANCED


def pivot_finger_shares(positions, source_mass, total_source_mass, pivot, next_pivot,
                        maximum=PIVOT_PALM2_MAX):
    """Continuous weights across each digit, avoiding source-group boundaries.

    The hinge comes from target rest; each digit's distal extent comes from its
    source-weighted surface. The field starts slightly before the hinge and has
    zero derivative at both ends. No animation frame or model name is baked in.
    Returns None for an unsupported/degenerate hand so the caller can report it.
    """
    import numpy as np
    axis = np.asarray(next_pivot, dtype=float) - np.asarray(pivot, dtype=float)
    hinge_length = float(np.linalg.norm(axis))
    if not np.isfinite(hinge_length) or hinge_length < 1e-6:
        return None
    support = source_mass / np.maximum(total_source_mass, 1e-12) > 0.20
    if not np.any(support):
        return None
    distance = (positions - np.asarray(pivot)) @ (axis / hinge_length)
    extent = max(float(np.quantile(distance[support], 0.97)), hinge_length)
    if not np.isfinite(extent):
        return None
    u = np.clip((distance + 0.20 * extent) / (1.20 * extent), 0.0, 1.0)
    return float(maximum) * u * u * (3.0 - 2.0 * u)


def refine_pivot_weights(source_weights, source_names, target_weights, target_names,
                         positions, pivots, profile, mirrored=False):
    """Replace only four-finger mapping contributions before normalization.

    Wrist, thumb and non-hand weights are untouched. Input source names must be
    canonical. Each digit retains the sum of its original source influences;
    the only resulting pair is palm1/palm2, compatible with two-weight PLY.
    """
    import numpy as np
    if profile != BALANCED:
        return {'changed_vertices': 0, 'policy': 'unchanged'}
    total = source_weights[:, [i for i, name in enumerate(source_names)
                              if not name.startswith('mmd_')]].sum(axis=1)
    changed = np.zeros(len(positions), dtype=bool)
    report = {'policy': 'continuous_palm_pivot_v2', 'digits': {},
              'palm2_max': PIVOT_PALM2_MAX}
    for side in ('L', 'R'):
        target_side = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        pair = ('palm1' + target_side, 'palm2' + target_side)
        hinge = ('palm2' + target_side, 'palm3' + target_side)
        if not all(name in target_names for name in pair) or not all(
                name in pivots for name in hinge):
            report['digits'][side] = {'fallback': 'missing target palm chain'}
            continue
        ti1, ti2 = (target_names.index(name) for name in pair)
        for finger in ('IndexFinger', 'MiddleFinger', 'RingFinger', 'LittleFinger'):
            wanted = {finger + str(i) + '_' + side for i in (1, 2, 3)}
            columns = [i for i, name in enumerate(source_names) if name in wanted]
            if not columns:
                continue
            mass = source_weights[:, columns].sum(axis=1)
            shares = pivot_finger_shares(positions, mass, total,
                                         pivots[hinge[0]], pivots[hinge[1]])
            key = finger + '_' + side
            if shares is None:
                report['digits'][key] = {'fallback': 'degenerate digit or hinge'}
                continue
            # finger_mapping supplies v1 allocation before this local refinement.
            moved = mass * (shares - PALM2_SHARE)
            target_weights[:, ti1] -= moved
            target_weights[:, ti2] += moved
            affected = mass > 1e-8
            changed |= affected
            report['digits'][key] = {
                'vertices': int(affected.sum()),
                'palm2_min': float(shares[affected].min()),
                'palm2_max': float(shares[affected].max()),
                'palm2_std': float(shares[affected].std()),
            }
    report['changed_vertices'] = int(changed.sum())
    return report


GRIP_REFERENCE = 'gem2_goh_grip_reference_world'
GRIP_ANGLES = (35.0, 55.0, 30.0)


def prepare_grip_reference(src, meshes):
    """Keep the uncurled evaluated positions through freeze and binding.

    A curled fingertip can return behind palm2. Recomputing its longitudinal
    coordinate after curl would incorrectly remove its animation response.
    """
    import bpy
    _require_active_source(src)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    count = 0
    for mesh in meshes:
        if mesh.type != 'MESH' or not any(
                mod.type == 'ARMATURE' and mod.object == src
                for mod in mesh.modifiers):
            continue
        evaluated = mesh.evaluated_get(depsgraph)
        if len(evaluated.data.vertices) != len(mesh.data.vertices):
            raise RuntimeError('Grip reference requires unchanged source topology')
        # The evaluated mesh may carry an object-level transform produced by
        # constraints, drivers, or a parent chain.  Its vertex coordinates
        # must therefore be transformed with the evaluated object's matrix;
        # mixing evaluated coordinates with the original object's matrix can
        # store a grip reference in the wrong world space.
        positions = [evaluated.matrix_world @ v.co
                     for v in evaluated.data.vertices]
        attr = mesh.data.attributes.get(GRIP_REFERENCE)
        if attr is None:
            attr = mesh.data.attributes.new(
                name=GRIP_REFERENCE, type='FLOAT_VECTOR', domain='POINT')
        for item, position in zip(attr.data, positions):
            item.vector = position
        count += 1
    return count


def grip_source_fingers(src):
    """Restore export-time grip using anatomical target flexion, not PMX roll.

    This is the legacy pre-grip responsibility, not an independent finger IK
    solver. Wrist/thumb/arm stay unchanged. Existing source flexion is measured
    and only the missing bend is added; repeated invocation cannot stack curl.
    """
    import math
    import bpy
    from mathutils import Matrix, Vector
    _require_active_source(src)
    report = {}
    for side in ('L', 'R'):
        def point(name, rest=False):
            bone = src.pose.bones[name + '_' + side]
            return src.matrix_world @ (bone.bone.head_local if rest else bone.head)
        landmarks = ('Wrist', 'IndexFinger1', 'MiddleFinger1', 'LittleFinger1')
        if not all(name + '_' + side in src.pose.bones for name in landmarks):
            report[side] = {'fallback': 'missing palm landmarks'}
            continue
        rest_normal = (point('MiddleFinger1', True) - point('Wrist', True)).cross(
            point('IndexFinger1', True) - point('LittleFinger1', True))
        inward = (point('MiddleFinger1') - point('Wrist')).cross(
            point('IndexFinger1') - point('LittleFinger1'))
        native_nz = src.get('gem2_source_game') == 'nz'
        if min(rest_normal.length, inward.length) < 1e-7 or (not native_nz and abs(
                rest_normal.normalized().z) < 0.1):
            report[side] = {'fallback': 'ambiguous palm plane'}
            continue
        inward.normalize()
        if native_nz:
            from .nz_rig import palm_reference
            reverse = rest_normal.dot(src.matrix_world.to_3x3() @ palm_reference(src, side)) < 0.
        else:
            reverse = rest_normal.z > 0.
        if reverse:
            inward.negate()
        digits = {}
        for finger in ('IndexFinger', 'MiddleFinger', 'RingFinger', 'LittleFinger'):
            chain = [finger + str(i) + '_' + side for i in (1, 2, 3)]
            if not all(name in src.pose.bones for name in chain):
                digits[finger] = {'fallback': 'incomplete three-joint digit'}
                continue
            # Select ONE physical hinge axis before curling this digit.
            direction = point(finger + '2') - point(finger + '1')
            tangent = direction - inward * direction.dot(inward)
            if tangent.length < 1e-7:
                digits[finger] = {'fallback': 'ambiguous digit direction'}
                continue
            tangent.normalize()
            axis = tangent.cross(inward).normalized()
            applied, before_angles, after_angles = [], [], []
            for index, name in enumerate(chain):
                bone = src.pose.bones[name]
                start = src.matrix_world @ bone.head
                end = src.matrix_world @ (
                    src.pose.bones[chain[index + 1]].head
                    if index < 2 else bone.tail)
                direction = end - start
                reference = (tangent if index == 0 else
                             start - (src.matrix_world @ src.pose.bones[chain[index - 1]].head))
                direction -= axis * direction.dot(axis)
                reference -= axis * reference.dot(axis)
                if min(direction.length, reference.length) < 1e-7:
                    applied.append(0.0)
                    continue
                direction.normalize(); reference.normalize()
                current = math.degrees(math.atan2(
                    axis.dot(reference.cross(direction)), reference.dot(direction)))
                target = GRIP_ANGLES[index] * (0.8 if finger == 'IndexFinger' else 1.0)
                # Modest source hyperextension is corrected to the target once.
                # Grossly reversed joint axes are preserved, not spun around.
                delta = max(0.0, target - current) if current >= -45.0 else 0.0
                rotation = Matrix.Rotation(math.radians(delta), 4, axis)
                world = src.matrix_world @ bone.matrix
                bone.matrix = src.matrix_world.inverted() @ (
                    Matrix.Translation(start) @ rotation
                    @ Matrix.Translation(-start) @ world)
                bpy.context.view_layer.update()
                before_angles.append(current); applied.append(delta)
                after_angles.append(current + delta)
            digits[finger] = {'before_degrees': before_angles,
                              'added_degrees': applied,
                              'after_degrees': after_angles}
        report[side] = {'digits': digits, 'palm_direction': list(inward)}
    return report
