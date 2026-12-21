"""Evaluated multi-clip geometry diagnostics and explicit weight baselines."""
import hashlib
import json
import math

from .i18n import _
from .support_diagnostics import scene_key, store_result, scene_results, trace_operation

BASELINES = {}
MAX_BASELINES = 16
MAX_VERTICES = 500000
TRANSFORM_CHANNELS = ('location', 'rotation_euler', 'rotation_quaternion',
                      'rotation_axis_angle', 'scale', 'delta_location',
                      'delta_rotation_euler', 'delta_rotation_quaternion', 'delta_scale')


def targets(context):
    from .multipart_export import resolve_shared_armature
    meshes = [obj for obj in context.selected_objects if obj.type == 'MESH']
    if not meshes and context.object and context.object.type == 'ARMATURE':
        meshes = [obj for obj in context.view_layer.objects if obj.type == 'MESH'
                  and obj.visible_get() and obj.find_armature() == context.object]
    if not meshes or any(obj.mode != 'OBJECT' for obj in meshes):
        raise ValueError(_('support.deform.err.mesh'))
    arm = resolve_shared_armature(meshes)
    if arm is None or arm.mode != 'OBJECT':
        raise ValueError(_('support.deform.err.armature'))
    if sum(len(obj.data.vertices) for obj in meshes) > MAX_VERTICES:
        raise ValueError(_('support.deform.err.limit'))
    return sorted(meshes, key=lambda obj: obj.name), arm


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def geometry_identity(meshes, arm):
    return _digest({'meshes': [{
        'object': obj.as_pointer(), 'data': obj.data.as_pointer(),
        'vertices': [tuple(vertex.co) for vertex in obj.data.vertices],
        'faces': [tuple(poly.vertices) for poly in obj.data.polygons]}
        for obj in meshes], 'rig': [
            (bone.name, bone.parent.name if bone.parent else '', [list(row) for row in bone.matrix_local])
            for bone in arm.data.bones]})


def weight_snapshot(meshes, arm):
    snapshots = []
    names = set(arm.data.bones.keys())
    for obj in meshes:
        groups = {group.index: group.name for group in obj.vertex_groups if group.name in names}
        values = {name: [] for name in groups.values()}
        for vertex in obj.data.vertices:
            for item in vertex.groups:
                if item.group in groups:
                    values[groups[item.group]].append((vertex.index, float(item.weight)))
        snapshots.append({'object': obj, 'values': values})
    return snapshots


def weight_identity(meshes, arm):
    return _digest([(row['object'].name, row['values']) for row in weight_snapshot(meshes, arm)])


def timeline_samples(arm, maximum=48):
    ad = arm.animation_data
    samples = []
    tracks = list(ad.nla_tracks) if ad and ad.use_nla else []
    solo = any(track.is_solo for track in tracks)
    # NLA solo bypasses the active Action. With NLA disabled, Blender evaluates
    # the Action directly and does not apply its NLA blending influence.
    if ad and ad.action and not solo and (not ad.use_nla or ad.action_influence > 0):
        first, last = ad.action.frame_range
        samples.extend((float(frame), ad.action.name) for frame in (first, (first + last) / 2, last))
    if ad and ad.use_nla:
        for track in tracks:
            if track.mute or (solo and not track.is_solo):
                continue
            for strip in track.strips:
                # Unanimated strip influence is computed by Blender at each
                # frame; its cached RNA value can be zero on an enabled strip.
                if strip.mute or strip.type != 'CLIP' or not strip.action:
                    continue
                first, last = float(strip.frame_start), float(strip.frame_end)
                # Stay inside the strip, rather than sampling an exclusive end.
                inset = min(0.01, max(0., last - first) / 100)
                samples.extend((frame, track.name + '/' + strip.name)
                               for frame in (first + inset, (first + last) / 2, last - inset))
    if not samples or any(not math.isfinite(frame) for frame, _name in samples):
        raise ValueError(_('support.deform.err.animation'))
    samples = sorted(set(samples))
    total = len(samples)
    if total > maximum:
        indices = {round(index * (total - 1) / (maximum - 1)) for index in range(maximum)}
        samples = [samples[index] for index in sorted(indices)]
    return samples, total


def _set_frame(scene, value):
    whole = math.floor(value)
    scene.frame_set(whole, subframe=value - whole)


def _transform_state(owner):
    # Matrix decomposition loses authored Euler turns and quaternion signs.
    # Retain inactive rotation channels and object delta transforms as well.
    return {'rotation_mode': owner.rotation_mode, **{
        name: tuple(getattr(owner, name)) for name in TRANSFORM_CHANNELS
        if hasattr(owner, name)}}


def _restore_transform(owner, values):
    for name, value in values.items():
        setattr(owner, name, value)


def _evaluated_mesh(obj, depsgraph):
    import numpy as np
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if len(mesh.vertices) > MAX_VERTICES:
            raise ValueError(_('support.deform.err.limit'))
        points = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get('co', points)
        points = points.reshape((-1, 3))
        matrix = np.array(evaluated.matrix_world, dtype=float)
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        faces = [tuple(poly.vertices) for poly in mesh.polygons]
        edges = {tuple(sorted(edge.vertices)) for edge in mesh.edges}
        mesh.calc_loop_triangles()
        for triangle in mesh.loop_triangles:
            a, b, c = triangle.vertices
            edges.update((tuple(sorted(pair)) for pair in ((a, b), (b, c), (c, a))))
        return points, faces, np.array(sorted(edges), dtype=np.int64).reshape((-1, 2))
    finally:
        evaluated.to_mesh_clear()


@trace_operation('gem2.check_deformation')
def check(context, maximum=48, stretch_limit=4.0):
    """Read Blender's real evaluated poses; restore frame and all target state."""
    import numpy as np
    if not 3 <= maximum <= 120 or not math.isfinite(stretch_limit) or stretch_limit <= 1:
        raise ValueError(_('support.deform.err.settings'))
    meshes, arm = targets(context)
    samples, total = timeline_samples(arm, maximum)
    identity = geometry_identity(meshes, arm)
    scene = context.scene
    frame, subframe, position = scene.frame_current, scene.frame_subframe, arm.data.pose_position
    bases = [(bone, _transform_state(bone)) for bone in arm.pose.bones]
    transforms = [(obj, _transform_state(obj)) for obj in [arm] + meshes]
    shape_values = [(obj.data.shape_keys, obj.data.shape_keys.eval_time,
                     [(key, key.value) for key in obj.data.shape_keys.key_blocks])
                    for obj in meshes if obj.data.shape_keys]
    rows, rest_signatures, pose_signatures = [], [], []
    problems = {obj.name: set() for obj in meshes}
    selection_supported = {obj.name: True for obj in meshes}
    try:
        for at, clip in samples:
            _set_frame(scene, at)
            # Shape keys, object animation and other modifiers can vary across
            # clips. Sample their unposed geometry at this same frame so a
            # candidate comparison cannot confuse such changes with weights.
            arm.data.pose_position = 'REST'
            context.view_layer.update()
            depsgraph = context.evaluated_depsgraph_get()
            rest, evaluated_total = {}, 0
            for obj in meshes:
                points, faces, edges = _evaluated_mesh(obj, depsgraph)
                evaluated_total += len(points)
                if evaluated_total > MAX_VERTICES:
                    raise ValueError(_('support.deform.err.limit'))
                if len(points) == 0 or not np.isfinite(points).all():
                    raise ValueError(_('support.deform.err.rest', name=obj.name))
                extent = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-10)
                lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
                rest[obj.name] = (points, faces, edges, lengths, extent)
                selection_supported[obj.name] &= (len(points) == len(obj.data.vertices)
                    and faces == [tuple(poly.vertices) for poly in obj.data.polygons]
                    and not any(mod.type != 'ARMATURE' and mod.show_viewport for mod in obj.modifiers))
            rest_signatures.append([at, {name: [hashlib.sha256(item[0].tobytes()).hexdigest(), item[1]]
                                        for name, item in rest.items()}])
            arm.data.pose_position = 'POSE'
            context.view_layer.update()
            depsgraph = context.evaluated_depsgraph_get()
            evaluated_arm = arm.evaluated_get(depsgraph)
            pose_signatures.append([at, clip, [list(row) for row in evaluated_arm.matrix_world],
                                    [[list(row) for row in bone.matrix] for bone in evaluated_arm.pose.bones],
                                    [[list(row) for row in obj.evaluated_get(depsgraph).matrix_world] for obj in meshes]])
            evaluated_total = 0
            for obj in meshes:
                points, faces, _unused_edges = _evaluated_mesh(obj, depsgraph)
                evaluated_total += len(points)
                if evaluated_total > MAX_VERTICES:
                    raise ValueError(_('support.deform.err.limit'))
                original, original_faces, edges, lengths, extent = rest[obj.name]
                row = {'object': obj.name, 'clip': clip, 'frame': at,
                       'topology_comparable': faces == original_faces and len(points) == len(original)}
                if not row['topology_comparable']:
                    row.update(status='topology_changed', finite=bool(np.isfinite(points).all()))
                    rows.append(row)
                    continue
                finite = bool(np.isfinite(points).all())
                row.update(finite=finite)
                if not finite:
                    problems[obj.name].update(np.flatnonzero(~np.isfinite(points).all(axis=1)).tolist())
                    row['status'] = 'nonfinite'
                    rows.append(row)
                    continue
                deformed_lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
                valid = lengths > extent * 1e-5
                ratios = deformed_lengths[valid] / lengths[valid]
                growth = np.maximum(0., deformed_lengths - lengths) / extent
                bad = valid & (deformed_lengths > lengths * stretch_limit) & (growth > 1e-5)
                displacement = np.linalg.norm(points - original, axis=1)
                moved = displacement > extent * 1e-5
                local = valid & (moved[edges[:, 0]] | moved[edges[:, 1]])
                row.update(edge_stretch_p99=float(np.percentile(ratios, 99)) if len(ratios) else 1.,
                           severe_edge_fraction=float(bad[valid].mean()) if valid.any() else 0.,
                           local_severe_edge_fraction=float(bad[local].mean()) if local.any() else 0.,
                           max_edge_growth_fraction=float(growth.max()) if len(growth) else 0.,
                           moved_vertices=int(moved.sum()), checked_edges=int(valid.sum()),
                           problem_vertices=len(set(edges[bad].flatten().tolist())),
                           status='suspicious' if bad.any() else 'ok')
                problems[obj.name].update(edges[bad].flatten().tolist())
                rows.append(row)
    finally:
        arm.data.pose_position = position
        scene.frame_set(frame, subframe=subframe)
        for obj, values in transforms:
            _restore_transform(obj, values)
        for bone, values in bases:
            _restore_transform(bone, values)
        for keys, evaluation, values in shape_values:
            keys.eval_time = evaluation
            for key, value in values:
                key.value = value
        context.view_layer.update()
    signature = _digest({'source': identity, 'frames': samples, 'threshold': stretch_limit,
                         'rest': rest_signatures,
                         'poses': pose_signatures})
    result = {'schema_version': 1, 'method': 'blender_evaluated_timeline', 'source_identity': identity,
              'comparison_signature': signature, 'weight_identity': weight_identity(meshes, arm),
              'meshes': [obj.name for obj in meshes], 'armature': arm.name,
              'sample_count': len(samples), 'available_samples': total, 'samples': rows,
              'stretch_limit': stretch_limit, 'problem_indices': {name: sorted(values) for name, values in problems.items()},
              'selection_supported': selection_supported,
              'suspicious_samples': sum(row['status'] != 'ok' for row in rows),
              'game_runtime_tested': False, 'weights_changed': False, 'diagnostic_only': True}
    baseline = BASELINES.get(scene_key(scene))
    if baseline:
        result['comparison'] = compare_reports(baseline['report'], result)
    store_result(scene, 'deformation', result)
    return result


def compare_reports(baseline, candidate):
    if baseline['comparison_signature'] != candidate['comparison_signature']:
        return {'comparable': False, 'status': 'different_inputs', 'regressions': []}
    regressions, improved = [], False
    for old, new in zip(baseline['samples'], candidate['samples']):
        if not new.get('topology_comparable') or not new.get('finite'):
            regressions.append({'object': new['object'], 'clip': new['clip'], 'frame': new['frame'], 'field': 'geometry'})
            continue
        if not old.get('topology_comparable') or not old.get('finite'):
            return {'comparable': False, 'status': 'invalid_baseline', 'regressions': []}
        for field in ('edge_stretch_p99', 'severe_edge_fraction', 'local_severe_edge_fraction', 'max_edge_growth_fraction'):
            a, b = old[field], new[field]
            if b > a + 1e-5:
                regressions.append({'object': new['object'], 'clip': new['clip'], 'frame': new['frame'], 'field': field})
            improved |= b < a - 1e-5
    return {'comparable': True, 'status': 'worse' if regressions else 'improved' if improved else 'unchanged',
            'regressions': regressions}


def capture_baseline(context, **options):
    meshes, arm = targets(context)
    result = check(context, **options)
    if any(not row.get('topology_comparable') or not row.get('finite') for row in result['samples']):
        raise ValueError(_('support.deform.err.baseline'))
    key = scene_key(context.scene)
    # Baselines contain RNA object references and a full weight snapshot.  A
    # session can create many temporary scenes, so keep the same bounded
    # lifetime as support_diagnostics.RESULTS instead of retaining every scene
    # forever until add-on unload.
    if key not in BASELINES and len(BASELINES) >= MAX_BASELINES:
        BASELINES.pop(next(iter(BASELINES)))
    BASELINES[key] = {'report': result, 'weights': weight_snapshot(meshes, arm)}
    result.pop('comparison', None)
    store_result(context.scene, 'deformation', result)
    return result


def _write_weights(obj, values, bones, skip=()):
    indices = list(range(len(obj.data.vertices)))
    for group in obj.vertex_groups:
        if group.name in bones and group.name not in skip:
            group.remove(indices)
    for name, entries in values.items():
        if name in skip:
            continue
        group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        for index, value in entries:
            group.add([index], value, 'REPLACE')


def restore_baseline(context):
    meshes, arm = targets(context)
    baseline = BASELINES.get(scene_key(context.scene))
    if not baseline or geometry_identity(meshes, arm) != baseline['report']['source_identity']:
        raise ValueError(_('support.deform.err.stale'))
    if any(obj.data.users > 1 or obj.library or obj.override_library or obj.data.library for obj in meshes):
        raise ValueError(_('support.deform.err.shared'))
    current = weight_snapshot(meshes, arm)
    locked = {}
    group_names = {obj.name: set(obj.vertex_groups.keys()) for obj in meshes}
    for before, after in zip(baseline['weights'], current):
        obj = after['object']
        if before['object'] != obj:
            raise ValueError(_('support.deform.err.stale'))
        locked[obj.name] = [group.name for group in obj.vertex_groups if group.lock_weight]
        if any(before['values'].get(name, []) != after['values'].get(name, []) for name in locked[obj.name]):
            raise ValueError(_('support.deform.err.locked'))
    bones = set(arm.data.bones.keys())
    try:
        for row in baseline['weights']:
            obj = row['object']
            _write_weights(obj, row['values'], bones, locked[obj.name])
    except Exception:
        for row in current:
            obj = row['object']
            _write_weights(obj, row['values'], bones, locked[obj.name])
            for group in list(obj.vertex_groups):
                if group.name not in group_names[obj.name]:
                    obj.vertex_groups.remove(group)
        raise
    context.view_layer.update()
    scene_results(context.scene).pop('deformation', None)
    return len(meshes)


def select_problems(context):
    from .weight_tools import select_problem_vertices
    meshes, arm = targets(context)
    result = scene_results(context.scene).get('deformation')
    obj = context.object
    if (not valid_selection_report(result)
            or geometry_identity(meshes, arm) != result['source_identity']
            or weight_identity(meshes, arm) != result['weight_identity']):
        raise ValueError(_('support.deform.err.stale'))
    if obj not in meshes or not result['selection_supported'].get(obj.name):
        raise ValueError(_('support.deform.err.select'))
    select_problem_vertices(obj, result['problem_indices'][obj.name])


def valid_selection_report(result):
    """Failed checks have an error record, not selectable vertex results."""
    return (isinstance(result, dict) and not result.get('error')
            and all(key in result for key in ('source_identity', 'weight_identity'))
            and isinstance(result.get('selection_supported'), dict)
            and isinstance(result.get('problem_indices'), dict))
