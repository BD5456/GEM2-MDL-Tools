"""Collapse garment/joint helper skinning onto supported source deform bones.

Only weights owned by identifiable garment or knee-armour helper chains are
replaced. Body, face, hair, wings, and ordinary source joint weights are inputs,
never projection targets. Geometry and the destination animation rest stay intact.
"""
import json
import re
from collections import defaultdict

from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .bone_mapping_v2 import resolve_pmx_bone, GFA_TO_GEM2_TARGET

VERSION = 1
MARKER = 'gem2_attachment_weight_version'
REPORT = 'gem2_attachment_weight_report'
_GARMENT = re.compile(r'(?:skirt|jacket|shirt|coat|dress|hem|スカート|裙|下摆|下擺|裾)', re.I)
_TORSO_DETAIL = re.compile(r'(?:necklace|tag|corset|lacing|belt)', re.I)
_KNEE = re.compile(r'(?:armor|armour|kneepad|knee|patella|hiza|膝|ひざ)', re.I)
_EXCLUDE = re.compile(r'(?:hair|wing|tail|horn|earring|sleeve|髪|髮|翼|尻尾|袖)', re.I)
_TORSO = {'LowerBody', 'UpperBody', 'UpperBody2'}


def kk_bone_identity_changes(src):
    """Resolve KK body/accessory name collisions from ancestry and PMX identity.

    An accessory may contain its own humanoid rig. Its ``Head`` must follow
    the attachment slot, while MMD Tools may have renamed the real 頭 to
    ``Head.001``. Never strip numeric suffixes without native-bone evidence.
    """
    if src is None or sum(b.name.startswith('cf_') for b in src.data.bones) < 6:
        return []
    attached = {}

    def is_attachment(bone):
        if bone.name not in attached:
            attached[bone.name] = bool(
                re.fullmatch(r'ca_slot\d+(?:[.*+]\d+)?', bone.name)
                or (bone.parent and is_attachment(bone.parent)))
        return attached[bone.name]

    changes = []
    available = set(src.data.bones.keys())
    for bone in src.data.bones:
        if is_attachment(bone) and resolve_pmx_bone(bone.name):
            name = 'gem2_attachment_' + bone.name
            while name in available:
                name += '_'
            changes.append((bone.name, name))
            available.discard(bone.name)
            available.add(name)
    for bone in src.data.bones:
        if is_attachment(bone):
            continue
        match = re.fullmatch(r'(.+)\.\d{3,}', bone.name)
        if not match or match[1] in available:
            continue
        canonical = resolve_pmx_bone(match[1])
        pose = src.pose.bones.get(bone.name)
        native = getattr(pose, 'mmd_bone', None)
        identity = resolve_pmx_bone(getattr(native, 'name_j', ''))
        if canonical and identity == canonical:
            changes.append((bone.name, match[1]))
            available.add(match[1])
    return changes


def normalize_kk_bone_identities(src, meshes):
    """Rename only proven collisions, preserving rest, parent links and mass."""
    changes = kk_bone_identity_changes(src)
    for old, new in changes:
        groups = [mesh.vertex_groups.get(old) for mesh in meshes]
        src.data.bones[old].name = new
        # Blender normally renames groups through the source Armature modifier.
        # Explicit references also cover imported meshes not yet parented to it.
        for group in groups:
            if group is not None and group.name != new:
                group.name = new
    if changes:
        print('[kk-bone-identity] restored body names / isolated accessory bones:', changes)
    return changes


def preserve_kk_rigid_arm_details(mesh, source):
    """Keep thin, single-bone arm attachments rigid through body fitting.

    Source world points already include the character's uniform import scale.
    Fit only rotation/translation to the retargeted location, so shoulder
    lettering cannot inherit per-vertex arm-length/radius corrections. Soft
    attachments, body groups and non-arm slots are deliberately excluded.
    """
    import numpy as np

    if source is None or sum(b.name.startswith('cf_') for b in source.data.bones) < 6:
        return {'changed': 0, 'groups': 0}
    original = mesh.data.attributes.get('gem2_source_body_world')
    if original is None:
        return {'changed': 0, 'groups': 0}
    key = 'gem2_kk_rigid_arm_detail'
    labels = mesh.data.attributes.get(key)
    if labels is None:
        eligible = set()
        deform = set()
        for group in mesh.vertex_groups:
            bone = source.data.bones.get(group.name)
            if bone is None or not bone.use_deform:
                continue
            deform.add(group.index)
            current = bone
            while current and not re.fullmatch(r'ca_slot\d+(?:[.*+]\d+)?', current.name):
                current = current.parent
            owner = _mapped_bone(current.parent) if current and current.parent else None
            mapping = GFA_TO_GEM2_TARGET.get(resolve_pmx_bone(owner.name)) if owner else ()
            if any(name in {'hand1l', 'hand1r'} for name, _weight in mapping or ()):
                eligible.add(group.index)
        groups, mixed = defaultdict(list), set()
        for vertex in mesh.data.vertices:
            skin = [a for a in vertex.groups if a.group in deform and a.weight > 1e-6]
            if len(skin) == 1 and skin[0].group in eligible and skin[0].weight >= .9999:
                groups[skin[0].group].append(vertex.index)
            else:
                mixed.update(a.group for a in skin if a.group in eligible)
        selected = []
        for group, indices in groups.items():
            if group in mixed or len(indices) < 6:
                continue
            points = np.array([original.data[i].vector[:] for i in indices])
            singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
            if singular[0] > 1e-6 and singular[1] / singular[0] > .05 and singular[2] / singular[0] < .10:
                selected.append(indices)
        if not selected:
            return {'changed': 0, 'groups': 0}
        labels = mesh.data.attributes.new(name=key, type='INT', domain='POINT')
        for ordinal, indices in enumerate(selected, 1):
            for index in indices:
                labels.data[index].value = ordinal
    groups = defaultdict(list)
    for index, item in enumerate(labels.data):
        if item.value > 0:
            groups[item.value].append(index)
    world, inverse = mesh.matrix_world.copy(), mesh.matrix_world.inverted_safe()
    changed = 0
    for indices in groups.values():
        if len(indices) < 3:
            continue
        points = np.array([original.data[i].vector[:] for i in indices])
        current = np.array([(world @ mesh.data.vertices[i].co)[:] for i in indices])
        centre, destination = points.mean(axis=0), current.mean(axis=0)
        u, _s, vh = np.linalg.svd((points - centre).T @ (current - destination))
        rotation = u @ vh
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vh
        fitted = (points - centre) @ rotation + destination
        for index, target, old in zip(indices, fitted, current):
            if np.linalg.norm(target - old) > 1e-6:
                mesh.data.vertices[index].co = inverse @ Vector(target)
                changed += 1
    if changed:
        mesh.data.update()
    return {'changed': changed, 'groups': len(groups)}


def _mapped_bone(bone):
    seen = set()
    while bone is not None and bone.name not in seen:
        seen.add(bone.name)
        canonical = resolve_pmx_bone(bone.name)
        if GFA_TO_GEM2_TARGET.get(canonical):
            return bone
        bone = bone.parent
    return None


def _helper_kind(bone):
    """Require both a semantic helper name and the expected anatomical parent."""
    # MMD Tools creates dummy/shadow constraint bones named after real joints.
    # These are not skinning helpers, even when their names contain "knee".
    if not bone.use_deform:
        return None
    if GFA_TO_GEM2_TARGET.get(resolve_pmx_bone(bone.name)):
        return None
    owner = _mapped_bone(bone)
    if owner is None:
        return None
    canonical = resolve_pmx_bone(owner.name)
    chain = []
    current = bone
    while current is not None and current != owner:
        chain.append(current.name)
        current = current.parent
    text = ' '.join(chain)
    if _EXCLUDE.search(text):
        return None
    if _KNEE.search(text) and canonical in {'Knee_L', 'KneeD_L', 'Knee_R', 'KneeD_R'}:
        return 'knee_' + canonical[-1]
    if _GARMENT.search(text) and canonical in _TORSO:
        return 'garment'
    if _TORSO_DETAIL.search(text) and canonical in _TORSO:
        return 'torso_detail'
    return None


def _normalized(row):
    row = {name: float(weight) for name, weight in row.items() if weight > 1e-8}
    total = sum(row.values())
    return {name: weight / total for name, weight in row.items()} if total else {}


def _barycentric(point, a, b, c):
    u, v, w = b - a, c - a, point - a
    uu, uv, vv = u.dot(u), u.dot(v), v.dot(v)
    denominator = uu * vv - uv * uv
    if abs(denominator) <= 1e-20:
        return (1.0, 0.0, 0.0)
    beta = (vv * w.dot(u) - uv * w.dot(v)) / denominator
    gamma = (uu * w.dot(v) - uv * w.dot(u)) / denominator
    values = [max(0.0, 1.0 - beta - gamma), max(0.0, beta), max(0.0, gamma)]
    total = sum(values)
    return tuple(value / total for value in values)


def _record_prepared(mesh, result):
    result['version'] = VERSION
    result['geometry_changed'] = False
    mesh[MARKER] = VERSION
    mesh[REPORT] = json.dumps(result, ensure_ascii=False, sort_keys=True)
    return result


def prepare_source_attachment_weights(mesh, source):
    """Repair helper contributions before alignment/casting, once per source mesh.

    Close torso helpers sample only anatomically valid body triangles. Far or
    uncovered regions use the source spine landmarks. Below the pelvis all
    torso mass belonging to a garment-helper vertex stays on LowerBody; it must
    never follow the animated chest or a remote knee/foot. Knee armour samples
    only the corresponding leg's thigh/calf, excluding its own helper vertices.
    Frozen, unbound snapshots use posed anchors with their baked coordinates.
    Already target-bound meshes require a fresh source; their helper identity
    has been discarded and cannot be safely inferred from target weights.
    """
    if int(mesh.get(MARKER, 0)) >= VERSION:
        return {'changed': 0, 'reason': 'already prepared'}
    groups = {group.index: group.name for group in mesh.vertex_groups}
    if not groups or not source:
        return {'changed': 0, 'reason': 'missing source groups'}
    # KK source helpers have a different, intentional parent-collapse contract.
    if sum(b.name.casefold().startswith('cf_') for b in source.data.bones) >= 6:
        return {'changed': 0, 'reason': 'KK source'}
    bones = source.data.bones
    helper_groups = {index: _helper_kind(bones[name])
                     for index, name in groups.items() if name in bones}
    helper_groups = {index: kind for index, kind in helper_groups.items() if kind}
    if not helper_groups:
        if needs_source_attachment_rebuild(mesh, source):
            return {'changed': 0, 'reason': 'source helper identity unavailable'}
        # A checked source with no applicable weights is current, not legacy.
        return _record_prepared(mesh, {
            'changed': 0, 'reason': 'no garment or knee helpers', 'helpers': []})

    preferred = {}
    for bone in bones:
        canonical = resolve_pmx_bone(bone.name)
        if canonical:
            preferred.setdefault(canonical, bone.name)
    if not all(name in preferred for name in _TORSO):
        return {'changed': 0, 'reason': 'missing source spine landmarks'}
    pelvis, waist, chest = (preferred[name] for name in
                            ('LowerBody', 'UpperBody', 'UpperBody2'))
    frozen = bool(mesh.get('mowas2_frozen'))

    def head(name):
        bone = source.pose.bones[name] if frozen else bones[name]
        return source.matrix_world @ (bone.head if frozen else bone.head_local)

    hip, mid, top = (head(name) for name in (pelvis, waist, chest))
    axis = top - hip
    span = axis.length
    if span < 1e-7:
        return {'changed': 0, 'reason': 'degenerate source spine'}
    axis /= span
    waist_height = max(0.0, min(span * 0.75, (mid - hip).dot(axis)))
    positions = [mesh.matrix_world @ vertex.co for vertex in mesh.data.vertices]
    raw_rows, donor_rows, helper_mass = [], [], []
    owner_by_group = {}
    for index, name in groups.items():
        owner = _mapped_bone(bones.get(name))
        if owner:
            owner_by_group[index] = owner.name
    for vertex in mesh.data.vertices:
        raw = {groups[a.group]: float(a.weight) for a in vertex.groups
               if a.group in groups and a.weight > 1e-8}
        row = defaultdict(float)
        mass = defaultdict(float)
        for assignment in vertex.groups:
            if assignment.weight <= 1e-8:
                continue
            if assignment.group in helper_groups:
                mass[helper_groups[assignment.group]] += assignment.weight
            elif assignment.group in owner_by_group:
                row[owner_by_group[assignment.group]] += assignment.weight
        raw_rows.append(raw)
        donor_rows.append(_normalized(row))
        helper_mass.append(dict(mass))

    from .close_fit import is_body_material
    body_materials = {i for i, mat in enumerate(mesh.data.materials)
                      if mat and is_body_material(mat)}
    mesh.data.calc_loop_triangles()
    triangles = list(mesh.data.loop_triangles)
    trees = {}
    allowed_by_kind = {'garment': {pelvis, waist, chest},
                       'torso_detail': {pelvis, waist, chest}}
    for side in ('L', 'R'):
        allowed_by_kind['knee_' + side] = {
            name for canonical, name in preferred.items()
            if canonical in {'Leg_' + side, 'LegD_' + side,
                             'Knee_' + side, 'KneeD_' + side}}
    for kind, allowed in allowed_by_kind.items():
        faces = []
        for triangle in triangles:
            if kind in {'garment', 'torso_detail'} and triangle.material_index not in body_materials:
                continue
            if all(not helper_mass[i] and
                   sum(donor_rows[i].get(name, 0.0) for name in allowed) > 0.85
                   for i in triangle.vertices):
                faces.append(tuple(triangle.vertices))
        if faces:
            trees[kind] = (BVHTree.FromPolygons(positions, faces, all_triangles=True), faces)

    def torso_fallback(point):
        height = (point - hip).dot(axis)
        if height <= 0.0:
            return {pelvis: 1.0}
        # Source LowerBody and UpperBody pivots can be almost coincident.
        # Span a smooth transition instead of binding the whole hem to chest.
        transition = max(waist_height, span * 0.35)
        if height <= transition:
            t = height / transition
            return _normalized({pelvis: 1.0 - t, waist: t})
        t = min(1.0, (height - transition) / max(span - transition, 1e-8))
        return _normalized({waist: 1.0 - t, chest: t})

    def sample(kind, point):
        if kind == 'garment' and (point - hip).dot(axis) <= 0.0:
            return {pelvis: 1.0}, 'pelvis'
        if kind in trees:
            tree, faces = trees[kind]
            hit, _normal, face_id, distance = tree.find_nearest(point)
            # Knee armour may sit further off the surface than thin cloth.
            limit = span * (0.75 if kind.startswith('knee_') else
                            0.35 if kind == 'torso_detail' else 0.6)
            if hit is not None and distance <= limit:
                ids = faces[face_id]
                factors = _barycentric(hit, *(positions[i] for i in ids))
                row = defaultdict(float)
                for i, factor in zip(ids, factors):
                    for name, weight in donor_rows[i].items():
                        if name in allowed_by_kind[kind]:
                            row[name] += factor * weight
                if row:
                    return _normalized(row), 'surface'
        if kind == 'garment':
            return torso_fallback(point), 'spine'
        return None, 'unresolved'

    replacements = []
    stats = defaultdict(int)
    helper_names = {groups[index] for index in helper_groups}
    torso_group_names = {groups[index] for index, owner in owner_by_group.items()
                         if resolve_pmx_bone(owner) in _TORSO}
    for i, masses in enumerate(helper_mass):
        if not masses:
            continue
        row = dict(raw_rows[i])
        changed = False
        for kind, mass in masses.items():
            replacement, policy = sample(kind, positions[i])
            if not replacement:
                stats[kind + '_unresolved'] += 1
                continue
            for index, group_kind in helper_groups.items():
                if group_kind == kind:
                    row.pop(groups[index], None)
            for name, weight in replacement.items():
                row[name] = row.get(name, 0.0) + mass * weight
            if kind == 'garment' and policy == 'pelvis':
                # Keep explicit thigh weights, but prevent residual source
                # chest/spine weights from lifting the lower hem.
                for name in torso_group_names - {pelvis}:
                    row[pelvis] = row.get(pelvis, 0.0) + row.pop(name, 0.0)
            stats[kind] += 1
            stats[policy] += 1
            changed = True
        if changed:
            replacements.append((i, row))
    # Plan every replacement against the original donor field before mutation.
    # Preserve MMD metadata groups verbatim and keep explicit source mass.
    for _i, row in replacements:
        for name in row:
            if mesh.vertex_groups.get(name) is None:
                mesh.vertex_groups.new(name=name)
    for i, row in replacements:
        for name in raw_rows[i].keys() - row.keys():
            mesh.vertex_groups[name].remove([i])
        for name, weight in row.items():
            if abs(weight - raw_rows[i].get(name, 0.0)) > 1e-8:
                mesh.vertex_groups[name].add([i], weight, 'REPLACE')
    result = {'changed': len(replacements),
              'policies': dict(stats),
              'helpers': sorted(helper_names)}
    print('[attachment-weights] changed=%d policies=%s'
          % (len(replacements), dict(stats)))
    return _record_prepared(mesh, result)


def needs_source_attachment_rebuild(mesh, source):
    """A target-only saved mesh no longer identifies its source helper weights."""
    # Match prepare_source_attachment_weights(): KK keeps parent collapse.
    if source is not None and sum(
            b.name.casefold().startswith('cf_') for b in source.data.bones) >= 6:
        return False
    return bool(mesh is not None and source is not None
                and int(mesh.get(MARKER, 0)) < VERSION
                and mesh.get('mowas2_frozen')
                and any(_helper_kind(bone) for bone in source.data.bones)
                and not any(group.name in source.data.bones
                            and _helper_kind(source.data.bones[group.name])
                            for group in mesh.vertex_groups))
