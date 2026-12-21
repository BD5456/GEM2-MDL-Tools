"""NZ2021 native humanoid identities; never rename the retained source rig."""
import json

VERSION = 3
LABEL = 'NZ'
PREFIX = 'NZ_'


def anchors():
    result = dict(b_Root='ParentNode', Bip01='Center', b_Hips='LowerBody',
                  b_Spine='Waist', b_Spine1='UpperBody', b_Spine2='UpperBody2',
                  b_Neck='Neck', b_head='Head')
    for native_side, side in (('Left', 'L'), ('Right', 'R')):
        for native, canonical in (
                ('Clav', 'Shoulder'), ('Arm', 'Arm'), ('ForeArm', 'Elbow'),
                ('Hand', 'Wrist'), ('ArmRoll', 'ArmTwist'),
                ('ForeArmRoll', 'HandTwist'), ('LegUpper', 'Leg'),
                ('Leg', 'Knee'), ('Ankle', 'Ankle'), ('Toe', PREFIX+'Toes01')):
            result['b_'+native_side+native] = canonical+'_'+side
        for native, canonical in (('Thumb', 'Thumb'), ('Index', 'IndexFinger'),
                                  ('Middle', 'MiddleFinger'), ('Ring', 'RingFinger'),
                                  ('Pinky', 'LittleFinger')):
            for segment in (1, 2, 3):
                index = segment-1 if native == 'Thumb' else segment
                result[f'b_{native_side}{native}{segment}'] = f'{canonical}{index}_{side}'
    return result


REQUIRED = {'ParentNode', 'Center', 'LowerBody', 'Waist', 'UpperBody', 'UpperBody2',
            'Neck', 'Head'} | {name+'_'+side for side in ('L', 'R')
                              for name in ('Shoulder', 'Arm', 'Elbow', 'Wrist', 'Leg', 'Knee', 'Ankle')}


def prepare_solver_hierarchy(arm):
    """Separate neck-owned native clavicles on the disposable solver rig.

    UE3's Neck may parent both clavicles. The anatomical solver fits the
    head/neck unit independently after fitting the limbs, so that native
    hierarchy would move both solved arms a second time. Rest frames and
    skin stay identical; only the working clavicles follow the upper chest.
    The retained native rig and the target animation rig are never edited.
    """
    import bpy
    roots = []
    for side in ('L', 'R'):
        bone = arm.data.bones['Shoulder_' + side]
        if any(parent.name in {'Neck', 'Head'} for parent in bone.parent_recursive):
            roots.append((bone.name, bone.parent.name))
    if not roots:
        return []
    bpy.ops.object.select_all(action='DESELECT')
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        for name, _parent in roots:
            bone = arm.data.edit_bones[name]
            matrix, length = bone.matrix.copy(), bone.length
            bone.use_connect = False
            bone.parent = arm.data.edit_bones['UpperBody2']
            bone.matrix, bone.length = matrix, length
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    return [dict(bone=name, native_parent=parent, solver_parent='UpperBody2')
            for name, parent in roots]


def palm_reference(arm, side):
    """Recover the inward palm normal from native NZ metacarpal landmarks.

    NZ A-pose palms are nearly vertical, unlike the horizontal KKS T-pose.
    The NZ left/right joint identities determine the cross-product sign;
    world Z and arbitrary FBX bone rolls cannot determine this anatomy.
    Returns an armature-space rest direction, or None for incomplete hands.
    """
    bones = arm.data.bones
    names = [name + '_' + side for name in
             ('Wrist', 'MiddleFinger1', 'IndexFinger1', 'LittleFinger1')]
    if not all(name in bones for name in names):
        return None
    wrist, middle, index, little = [bones[name].head_local for name in names]
    normal = (middle - wrist).cross(index - little)
    if normal.length < 1e-8:
        return None
    normal.normalize()
    return normal if side == 'L' else -normal


def identify(objects):
    candidates = []
    for obj in objects:
        if obj.type != 'ARMATURE':
            continue
        mapping = {old: new for old, new in anchors().items() if old in obj.data.bones}
        if REQUIRED <= set(mapping.values()):
            candidates.append((obj, mapping, PREFIX))
    if len(candidates) != 1:
        raise RuntimeError('NZ native rig: expected one b_Hips/b_LeftArm humanoid, found '+str(len(candidates)))
    return candidates[0]


def audit(mesh, arm):
    """Account for every nonzero helper weight before the ancestor merge."""
    from .bone_mapping_v2 import resolve_pmx_bone, GFA_TO_GEM2_TARGET
    direct = {b.name for b in arm.data.bones if GFA_TO_GEM2_TARGET.get(resolve_pmx_bone(b.name))}
    destinations, merges, unresolved = {}, {}, {}
    for group in mesh.vertex_groups:
        bone = arm.data.bones.get(group.name)
        while bone and bone.name not in direct:
            bone = bone.parent
        destinations[group.index] = bone.name if bone else None
    unweighted = 0
    for vertex in mesh.data.vertices:
        total = 0.
        for item in vertex.groups:
            if item.weight <= 1e-8:
                continue
            total += item.weight
            name = mesh.vertex_groups[item.group].name
            dest = destinations[item.group]
            if dest is None:
                unresolved[name] = unresolved.get(name, 0.)+item.weight
            elif name != dest:
                row = merges.setdefault(name, dict(target=dest, mass=0., vertices=0))
                row['mass'] += item.weight
                row['vertices'] += 1
        unweighted += total <= 1e-8
    report = dict(version=VERSION, original_vertices=len(mesh.data.vertices),
                  unweighted_vertices=unweighted, unresolved_mass=unresolved,
                  helper_policy='nearest_mapped_ancestor_after_native_segment_fit', merges=merges)
    if unresolved or unweighted:
        raise RuntimeError('NZ source has unresolved skin: '+json.dumps(report, ensure_ascii=False))
    return report
