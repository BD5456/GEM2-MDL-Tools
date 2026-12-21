"""HS2 FBX -> GOH: isolated source, anatomical frames, alignment and export.

Only disposable working bones are renamed/reframed.  The retained FBX and the
animation target rest are never used as editable alignment proxies.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import bpy
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Vector

from .i18n import _
from .import_transaction import (snapshot_datablocks, remove_new_datablocks,
                                 restore_selection)
from . import mowas2_pipeline as pmx
from .bone_mapping_v2 import resolve_pmx_bone, GFA_TO_GEM2_TARGET


VERSION = 22
OWNER = 'gem2_hs2_owner'
ALIGN_FIELDS = ('head_follow_body', 'head_scale', 'head_neck_ratio', 'shoulder_width',
                'body_balance', 'preserve_torso_ratio', 'torso_width', 'torso_depth', 'arm_thickness', 'hand_thickness', 'hand_profile',
                'thigh_thickness', 'calf_thickness', 'foot_scale', 'ground_z')
FBX_IMPORT_SETTINGS = dict(
    use_manual_orientation=False, axis_forward='-Z', axis_up='Y', global_scale=1.0,
    bake_space_transform=False, use_custom_normals=True, colors_type='SRGB',
    use_image_search=True, use_alpha_decals=False, decal_offset=0.0,
    use_anim=False, anim_offset=1.0, use_subsurf=False, use_custom_props=True,
    use_custom_props_enum_as_string=True, ignore_leaf_bones=False,
    force_connect_children=False, automatic_bone_orientation=False,
    primary_bone_axis='Y', secondary_bone_axis='X', use_prepost_rot=True,
    mtl_name_collision_mode='MAKE_UNIQUE')


def anchors(prefix='cf_J_'):
    result = {prefix + native: name for native, name in (
        ('Root', 'ParentNode'), ('Hips', 'Center'), ('Kosi01', 'LowerBody'),
        ('Spine01', 'Waist'), ('Spine02', 'UpperBody'),
        ('Spine03', 'UpperBody2'), ('Neck', 'Neck'), ('Head', 'Head'))}
    for side in ('L', 'R'):
        for native, name in (('Shoulder', 'Shoulder'), ('ArmUp00', 'Arm'),
                            ('ArmLow01', 'Elbow'), ('Hand', 'Wrist'),
                            ('LegUp00', 'Leg'), ('LegLow01', 'Knee'),
                            ('Foot01', 'Ankle'), ('Eye_t', 'Eye')):
            result[prefix + native + '_' + side] = name + '_' + side
        for finger, name in (('Thumb', 'Thumb'), ('Index', 'IndexFinger'),
                             ('Middle', 'MiddleFinger'), ('Ring', 'RingFinger'),
                             ('Little', 'LittleFinger')):
            for segment in (1, 2, 3):
                index = segment - 1 if finger == 'Thumb' else segment
                result[f'{prefix}Hand_{finger}{segment:02d}_{side}'] = f'{name}{index}_{side}'
    return result


REQUIRED = {'Center', 'LowerBody', 'Waist', 'UpperBody', 'UpperBody2',
            'Neck', 'Head'} | {name + '_' + side for side in ('L', 'R')
                            for name in ('Shoulder', 'Arm', 'Elbow', 'Wrist',
                                         'Leg', 'Knee', 'Ankle')}


def _path(value):
    return os.path.normcase(os.path.realpath(bpy.path.abspath(value))) if value else ''


def _file_stamp(path):
    try:
        stat = os.stat(path)
        return str((stat.st_size, stat.st_mtime_ns))
    except OSError:
        return ''


def _object_mode():
    if bpy.context.mode != 'OBJECT':
        raise RuntimeError(_('hs2.err.object_mode'))


def _identify(objects):
    candidates = []
    for obj in objects:
        if obj.type != 'ARMATURE':
            continue
        for prefix in ('cf_J_', 'cm_J_'):
            found = {old: new for old, new in anchors(prefix).items()
                     if old in obj.data.bones}
            if REQUIRED <= set(found.values()):
                candidates.append((obj, found, prefix))
    if len(candidates) != 1:
        raise RuntimeError(_('hs2.err.rig', count=len(candidates)))
    return candidates[0]


def _rigid_bone(obj, arm):
    current = obj
    seen = set()
    while current and current.as_pointer() not in seen:
        seen.add(current.as_pointer())
        if current.parent is arm and current.parent_type == 'BONE':
            return current.parent_bone
        current = current.parent
    return ''


def _source_meshes(objects, arm):
    meshes, rigid = [], {}
    for obj in objects:
        if obj.type != 'MESH':
            continue
        rigs = {m.object for m in obj.modifiers if m.type == 'ARMATURE' and m.object}
        bone = _rigid_bone(obj, arm)
        if rigs == {arm}:
            meshes.append(obj)
        elif not rigs and bone in arm.data.bones:
            meshes.append(obj)
            rigid[obj.name] = bone
        elif len(obj.data.polygons):
            # A second rig/loose prop cannot silently disappear from the export.
            raise RuntimeError(_('hs2.err.mesh_binding', name=obj.name))
    if not meshes or not any(len(obj.data.polygons) for obj in meshes):
        raise RuntimeError(_('hs2.err.no_mesh'))
    return meshes, rigid


def _remove_owned(collection):
    if not collection or not collection.get(OWNER):
        return
    if collection.get('source_kind') == 'SCENE':
        # These are borrowed references, NOT disposable imported objects.
        # ID references survive save/reload and renaming; never own or delete
        # the user's existing objects, meshes, armature or materials.
        for state in collection.get('scene_visibility', {}).values():
            obj = state.get('object')
            if obj is None:
                continue
            if state.get('applied'):
                obj.hide_render = state['render']
                if obj.name in bpy.context.view_layer.objects:
                    obj.hide_set(state['hidden'])
            if obj.name in collection.objects:
                collection.objects.unlink(obj)
        if not collection.objects and not collection.children:
            bpy.data.collections.remove(collection)
        return
    owner = collection[OWNER]
    data = []
    for obj in list(collection.objects):
        if obj.get(OWNER) != owner:
            continue
        data.append(obj.data)
        bpy.data.objects.remove(obj, do_unlink=True)
    for block in data:
        if block is None or block.users:
            continue
        if isinstance(block, bpy.types.Mesh):
            bpy.data.meshes.remove(block)
        elif isinstance(block, bpy.types.Armature):
            bpy.data.armatures.remove(block)
    for mat in list(bpy.data.materials):
        if mat.get(OWNER) == owner and not mat.users:
            bpy.data.materials.remove(mat)
    if not collection.objects and not collection.children:
        bpy.data.collections.remove(collection)


def _ancestor(obj, parent):
    while obj:
        if obj is parent:
            return True
        obj = obj.parent
    return False


def _scene_rigs(scene):
    rigs = []
    for obj in scene.objects:
        if obj.type == 'ARMATURE' and not obj.get(OWNER):
            try:
                _identify([obj])
                rigs.append(obj)
            except RuntimeError:
                pass
    return rigs


def _selected_rigs(rigs):
    selected = list(bpy.context.selected_objects)
    return [arm for arm in rigs if any(
        not obj.get(OWNER) and (obj is arm or _ancestor(obj, arm)
            or (obj.type == 'EMPTY' and _ancestor(arm, obj))
            or any(m.type == 'ARMATURE' and m.object is arm for m in obj.modifiers))
        for obj in selected)]


def _scene_fbx_path(objects):
    """Infer only local provenance; never apply a stale path from another card."""
    paths = set()
    for obj in objects:
        for key in ('gem2_hs2_fbx', 'hs2_fbx_path'):
            value = obj.get(key)
            if isinstance(value, str) and value:
                paths.add(_path(value))
        for collection in obj.users_collection:
            value = collection.get('fbx_path')
            if value and not collection.get(OWNER):
                paths.add(_path(value))
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            for node in mat.node_tree.nodes:
                if node.type != 'TEX_IMAGE' or not node.image or not node.image.filepath:
                    continue
                folder = Path(_path(node.image.filepath)).parent
                if folder.suffix.casefold() == '.fbm':
                    paths.add(str(folder.with_suffix('.fbx')))
    paths = {_path(p) for p in paths if p.lower().endswith('.fbx') and os.path.isfile(p)}
    if not paths and bpy.data.filepath:
        sibling = str(Path(bpy.data.filepath).with_suffix('.fbx'))
        if os.path.isfile(sibling):
            paths.add(_path(sibling))
    return next(iter(paths)) if len(paths) == 1 else ''


def use_scene_source(scene, *, _defer_cleanup=False):
    """Borrow one native rig and its meshes; no re-import, data copy or edits."""
    _object_mode()
    rigs = _scene_rigs(scene)
    chosen = _selected_rigs(rigs) or rigs
    if len(chosen) != 1:
        raise RuntimeError(_('hs2.err.scene_rig', count=len(chosen)))
    arm = chosen[0]
    scope = [obj for obj in scene.objects if not obj.get(OWNER) and (
        obj is arm or _ancestor(obj, arm)
        or any(m.type == 'ARMATURE' and m.object is arm for m in obj.modifiers))]
    root = arm
    while root.parent and root.parent.type == 'EMPTY':
        root = root.parent
    if root is not arm and not any(other is not arm and _ancestor(other, root) for other in rigs):
        scope.extend(obj for obj in scene.objects if not obj.get(OWNER) and _ancestor(obj, root))
    if _selected_rigs(rigs):
        # Explicitly selected loose props cannot disappear from the user's
        # requested set. Unrelated/unselected scenery is not part of the card.
        scope.extend(obj for obj in bpy.context.selected_objects
                     if obj.type == 'MESH' and not obj.get(OWNER))
    meshes, _rigid = _source_meshes(set(scope), arm)
    objects = [arm, *sorted(meshes, key=lambda obj: obj.name)]
    props = scene.gem2_hs2
    old_source, old_result = props.source, props.result
    if (old_source and old_source.get('source_kind') == 'SCENE'
            and set(old_source.objects) == set(objects)):
        props.report = _('hs2.scene_used', meshes=len(meshes), bones=len(arm.data.bones))
        return old_source
    # Reject invalid membership/binding before creating anything or replacing
    # a valid result. Material recovery occurs only on working material copies.
    collection = bpy.data.collections.new('HS2 | scene original (references)')
    try:
        collection[OWNER] = uuid.uuid4().hex
        collection['source_kind'] = 'SCENE'
        collection['fbx_path'] = _scene_fbx_path(objects)
        collection['anchor_count'] = len(_identify([arm])[1])
        collection['source_meshes'] = len(meshes)
        collection['source_vertices'] = sum(len(obj.data.vertices) for obj in meshes)
        previous = {s.get('object'): s for s in old_source.get('scene_visibility', {}).values()
                    if s.get('object')} if old_source else {}
        collection['scene_visibility'] = {str(index): dict(
            object=obj, hidden=bool(previous[obj]['hidden']) if obj in previous else obj.hide_get(),
            render=bool(previous[obj]['render']) if obj in previous else obj.hide_render, applied=False)
            for index, obj in enumerate(objects)}
        for obj in objects:
            collection.objects.link(obj)
        scene.collection.children.link(collection)
    except Exception:
        bpy.data.collections.remove(collection)
        raise
    props.source = collection
    props.report = _('hs2.scene_used', meshes=len(meshes), bones=len(arm.data.bones))
    if not _defer_cleanup:
        props.result, props.mesh, props.target = None, None, None
        _remove_owned(old_result)
        _remove_owned(old_source)
    return collection


def _ensure_source(scene, *, _defer_cleanup=False):
    props = scene.gem2_hs2
    rigs = _scene_rigs(scene)
    if _selected_rigs(rigs) or (not props.source and rigs):
        return use_scene_source(scene, _defer_cleanup=_defer_cleanup)
    source = props.source
    if source and source.get('source_kind') == 'SCENE':
        return source
    if source:
        path = _path(source.get('fbx_path', ''))
        stamp = _file_stamp(path)
        if ((not props.fbx_path or _path(props.fbx_path) == path)
                and (not stamp or source.get('fbx_stamp') == stamp)):
            return source
    if os.path.isfile(_path(props.fbx_path)):
        return import_source(scene, props.fbx_path, _defer_cleanup=_defer_cleanup)
    raise RuntimeError(_('hs2.err.scene_rig', count=0))


def _hide_source(source):
    if source.get('source_kind') in {'SCENE', 'FILE'}:
        for state in source.get('scene_visibility', {}).values():
            obj = state.get('object')
            if obj is not None:
                if obj.name in bpy.context.view_layer.objects:
                    obj.hide_set(True)
                obj.hide_render = True
                state['applied'] = True
    source.hide_viewport = source.hide_render = True


def import_source(scene, filepath, *, _defer_cleanup=False):
    """Import only this file; keep old source/result usable on any failure."""
    _object_mode()
    filepath = _path(filepath)
    if not os.path.isfile(filepath) or not filepath.lower().endswith('.fbx'):
        raise RuntimeError(_('hs2.err.file'))
    before = snapshot_datablocks()
    selected, active = list(bpy.context.selected_objects), bpy.context.object
    props = scene.gem2_hs2
    try:
        collection = bpy.data.collections.new('HS2 | FBX original')
        collection[OWNER] = uuid.uuid4().hex
        scene.collection.children.link(collection)
        with bpy.context.temp_override(collection=collection):
            status = bpy.ops.import_scene.fbx(filepath=filepath, **FBX_IMPORT_SETTINGS)
        if 'FINISHED' not in status:
            raise RuntimeError(_('hs2.err.file'))
        objects = [obj for obj in bpy.data.objects
                   if obj.as_pointer() not in before['objects']]
        arm, mapping, _prefix = _identify(objects)
        meshes, _rigid = _source_meshes(objects, arm)
        from .hs2_fbx_materials import restore_fbx_coverage
        material_set = {slot.material for obj in meshes for slot in obj.material_slots if slot.material}
        collection['coverage_materials'] = restore_fbx_coverage(filepath, material_set)
        for mat in material_set:
            if mat.as_pointer() not in before['materials']:
                mat[OWNER] = collection[OWNER]
        collection['coverage_unavailable'] = any(
            '_skin_' in mat.name.casefold() and not mat.get('gem2_hs2_alpha_coverage')
            for mat in material_set)
        for obj in objects:
            obj[OWNER] = collection[OWNER]
            if obj.name not in collection.objects:
                collection.objects.link(obj)
            for other in list(obj.users_collection):
                if other is not collection:
                    other.objects.unlink(obj)
        collection['fbx_path'] = filepath
        collection['source_kind'] = 'FILE'
        collection['fbx_stamp'] = _file_stamp(filepath)
        collection['anchor_count'] = len(mapping)
        collection['source_meshes'] = len(meshes)
        collection['source_vertices'] = sum(len(o.data.vertices) for o in meshes)
        old_source, old_result = props.source, props.result
        props.source = collection
        props.fbx_path = filepath
        props.report = _('hs2.imported', meshes=len(meshes),
                         vertices=collection['source_vertices'], bones=len(arm.data.bones))
        if collection['coverage_unavailable']:
            props.report += '\n' + _('hs2.coverage_unavailable')
        if not _defer_cleanup:
            props.result, props.mesh, props.target = None, None, None
            _remove_owned(old_result)
            _remove_owned(old_source)
        bpy.ops.object.select_all(action='DESELECT')
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        return collection
    except Exception:
        remove_new_datablocks(before)
        restore_selection(selected, active, 'OBJECT')
        raise


@contextmanager
def _solver_scene(collection, settings):
    """Give legacy math its own settings and scene, without changing PMX presets."""
    scene = bpy.data.scenes.new('HS2 solver (temporary)')
    scene.collection.children.link(collection)
    window = bpy.context.window
    previous_scene = window.scene if window else None
    previous_layer = window.view_layer if window else None
    pmx._mowas2_settings_restore_depth += 1
    try:
        p = scene.mowas2_props
        p.remember_settings = False
        p.export_route = 'GOH'
        p.mdl_path = _path(settings.mdl_path)
        p.goh_hand_split = True
        p.goh_hand_profile = settings.hand_profile
        p.goh_finger_curl = True
        p.goh_shoulder_mode = 'GEOMETRY'
        p.goh_kk_shoulder_pad_fraction = 0.0
        p.goh_kk_chest_lift_scale = 1.0
        # HS2 uses its continuous body/arm field, not KK's rigid forearm inset.
        p.goh_shoulder_inset = 1.0
        p.goh_arm_thickness = settings.arm_thickness
        p.goh_hand_thickness = settings.hand_thickness
        p.goh_upper_arm_thickness = 1.0
        p.goh_thigh_thickness = settings.thigh_thickness
        p.goh_calf_thickness = settings.calf_thickness
        p.goh_foot_scale = settings.foot_scale
        p.goh_foot1_spacing = p.goh_thigh_width = p.goh_calf_width = 1.0
        # HS2 computes its head/body ratio AFTER the native body landmarks
        # are solved. Do not also apply KK's fixed/clamped head enlargement.
        p.goh_enlarge_head = False
        p.goh_head_scale = 1.0
        p.goh_fix_pupil_depth = False
        # Source Spine02 carries most of HS2's mid trunk, whereas this GOH
        # joint is a short yaw helper below the chest. Retaining its full
        # source weight folds the trunk during procedural aim. Use the
        # existing native-compatible transfer; neutral shape/rest stay put.
        p.goh_torso_ik_merge = True
        p.goh_iklr_keep = .05
        p.source_normal_encoding = 'auto'
        p.toon_shader = settings.toon_shader
        p.ground_z = settings.ground_z
        # Some Blender operators consult the window's live view layer even
        # inside a scene-only override (notably mode_set during MDL import).
        if window:
            window.scene = scene
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0],
                                       collection=collection):
            yield scene
    finally:
        pmx._mowas2_settings_restore_depth -= 1
        if window:
            window.scene = previous_scene
            window.view_layer = previous_layer
        bpy.data.scenes.remove(scene)


def _working_copy(collection, source, adapter=None):
    originals = list(source.objects)
    raw_arm, mapping, prefix = (adapter.identify(originals) if adapter else _identify(originals))
    meshes, rigid = _source_meshes(originals, raw_arm)
    arm = raw_arm.copy()
    arm.data = raw_arm.data.copy()
    arm.animation_data_clear()
    arm.parent = None
    arm.matrix_world = raw_arm.matrix_world.copy()
    label = adapter.LABEL if adapter else 'HS2'
    arm.name = label + ' | source bones'
    arm[OWNER] = collection[OWNER]
    arm.hide_viewport = arm.hide_render = False
    collection.objects.link(arm)
    for pb in arm.pose.bones:
        for constraint in list(pb.constraints):
            pb.constraints.remove(constraint)
        pb.matrix_basis.identity()
    copies, material_copies = [], {}
    for original in meshes:
        obj = original.copy()
        obj.data = original.data.copy()
        obj.animation_data_clear()
        obj.name = original.name + ' | ' + label + ' work'
        obj[OWNER] = collection[OWNER]
        obj.hide_viewport = obj.hide_render = False
        collection.objects.link(obj)
        world = original.matrix_world.copy()
        obj.parent = arm
        obj.parent_type = 'OBJECT'
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_world = world
        for modifier in obj.modifiers:
            if modifier.type == 'ARMATURE':
                modifier.object = arm
        if original.name in rigid:
            obj.vertex_groups.clear()
            group = obj.vertex_groups.new(name=rigid[original.name])
            group.add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')
            obj.modifiers.new('HS2 rigid attachment', 'ARMATURE').object = arm
        for slot in obj.material_slots:
            mat = slot.material
            if mat is not None:
                if mat not in material_copies:
                    material_copies[mat] = mat.copy()
                    material_copies[mat][OWNER] = collection[OWNER]
                    material_copies[mat]['gem2_hs2_material_name'] = (
                        mat.get('gem2_nz_material', mat.get('gem2_hs2_fbx_material', mat.name)) + '_' + label)
                    material_copies[mat]['mowas2_material_semantic_name'] = mat.name
                slot.material = material_copies[mat]
        copies.append(obj)
    collection['coverage_materials'] = source.get('coverage_materials', 0)
    if adapter:
        adapter.prepare_working(source, material_copies, collection)
    elif source.get('source_kind') in {'SCENE', 'FILE'}:
        # Ordinary FBX import cannot retain shader coverage/surface nodes.
        # Restore only the newly copied materials, and preserve already-authored
        # Hybrid/verified graphs and deliberate edits on the original model.
        pending = {mat for mat in material_copies.values()
                   if not mat.get('gem2_hs2_alpha_coverage')
                   and not (mat.use_nodes and mat.node_tree
                            and mat.node_tree.nodes.get('Portable unlit albedo + alpha'))}
        path = source.get('fbx_path', '')
        if pending and path and os.path.isfile(path):
            from .hs2_fbx_materials import restore_fbx_coverage
            try:
                collection['coverage_materials'] = restore_fbx_coverage(path, pending)
            except Exception as exc:
                collection['material_warning'] = _('hs2.scene_material_warning', error=str(exc))
        elif pending and not path:
            collection['material_warning'] = _('hs2.scene_material_missing')
    # Legacy retained FILE materials may already carry coverage but predate
    # the per-material no-caster contract. Apply it on working copies only;
    # an object-level visible_shadow flag is lost when meshes are joined.
    from .eye_shadow_surface import configure_shadow_overlay
    for mat in material_copies.values():
        if mat.get('hs2_shadow_overlay') and mat.use_nodes:
            shader = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if shader is not None:
                configure_shadow_overlay(mat, shader)
    collection['coverage_unavailable'] = any(
        '_skin_' in mat.name.casefold() and not mat.get('gem2_hs2_alpha_coverage')
        and not (mat.use_nodes and mat.node_tree
                 and mat.node_tree.nodes.get('Portable unlit albedo + alpha'))
        for mat in material_copies.values())
    for old, new in mapping.items():
        if new in arm.data.bones and new != old:
            raise RuntimeError(_('hs2.err.collision', name=new))
        arm.data.bones[old].name = new
        for obj in copies:
            group = obj.vertex_groups.get(old)
            if group:
                if obj.vertex_groups.get(new):
                    raise RuntimeError(_('hs2.err.collision', name=new))
                group.name = new
    bpy.ops.object.select_all(action='DESELECT')
    for obj in copies:
        obj.select_set(True)
    mesh = max(copies, key=lambda obj: len(obj.data.vertices))
    bpy.context.view_layer.objects.active = mesh
    joined_data = [obj.data for obj in copies if obj is not mesh]
    bpy.ops.object.join()
    for data in joined_data:
        if not data.users:
            bpy.data.meshes.remove(data)
    mesh.name = label + ' | aligned mesh'
    if adapter:
        adapter.prepare_rig(arm, mesh, collection)
    bpy.context.view_layer.update()
    return arm, mesh, prefix, len(mapping), len(meshes)


def _finger_tip_frames(mesh, arm):
    """Recover FBX terminal-finger directions from their own skin, not tails.

    FBX display tails point vertically even for horizontal fingers. The v3
    anatomical curl measures the last phalanx from that tail; leaving it alone
    reports a reversed joint and skips the distal curl. Only disposable source
    display frames change. Native joint heads, skin and animation rest do not.
    """
    import numpy as np
    wanted = {f'{finger}Finger3_{side}': f'{finger}Finger2_{side}'
              for side in ('L', 'R') for finger in ('Index', 'Middle', 'Ring', 'Little')}
    groups = {g.index: g.name for g in mesh.vertex_groups if g.name in wanted}
    samples = {name: [] for name in groups.values()}
    to_arm = arm.matrix_world.inverted() @ mesh.matrix_world
    for v in mesh.data.vertices:
        for assignment in v.groups:
            if assignment.group in groups and assignment.weight > .25:
                samples[groups[assignment.group]].append((to_arm @ v.co, assignment.weight))
    frames, report = {}, {}
    for name, previous in wanted.items():
        bone, parent = arm.data.bones.get(name), arm.data.bones.get(previous)
        if not bone or not parent:
            report[name] = {'fallback': 'missing distal joint'}
            continue
        axis = bone.head_local-parent.head_local
        if axis.length < 1e-7:
            report[name] = {'fallback': 'degenerate distal segment'}
            continue
        axis.normalize()
        rows = samples.get(name, [])
        if len(rows) < 4:
            report[name] = {'fallback': 'insufficient distal skin samples'}
            continue
        points = np.array([p[:] for p, _ in rows])
        weights = np.array([w for _, w in rows])
        distance = (points-np.array(bone.head_local)) @ np.array(axis)
        distal = distance >= np.quantile(distance, .75)
        tip = Vector(np.average(points[distal], axis=0, weights=weights[distal]))
        if (tip-bone.head_local).dot(axis) <= 1e-6:
            report[name] = {'fallback': 'skin does not extend beyond distal joint'}
            continue
        frames[name] = tip
        report[name] = {'policy': 'distal_skin_centroid', 'samples': len(rows),
                        'length': float((tip-bone.head_local).length)}
    arm['gem2_hs2_finger_tip_report'] = json.dumps(report)
    return frames


def _reframe(arm, prefix, mesh=None, hand_profile='LEGACY'):
    """FBX display-length tails are not anatomical bone lengths."""
    links = {'Center': 'Waist', 'LowerBody': prefix + 'Kosi02',
             'Waist': 'UpperBody', 'UpperBody': 'UpperBody2',
             'UpperBody2': 'Neck', 'Neck': 'Head'}
    for side in ('L', 'R'):
        for start, end in (('Shoulder', 'Arm'), ('Arm', 'Elbow'),
                           ('Elbow', 'Wrist'), ('Wrist', 'MiddleFinger1'),
                           ('Leg', 'Knee'), ('Knee', 'Ankle')):
            links[start + '_' + side] = end + '_' + side
        links['Ankle_' + side] = prefix + 'Toes01_' + side
        for finger in ('Thumb', 'IndexFinger', 'MiddleFinger', 'RingFinger', 'LittleFinger'):
            seq = (0, 1, 2) if finger == 'Thumb' else (1, 2, 3)
            for a, b in zip(seq, seq[1:]):
                links[finger + str(a) + '_' + side] = finger + str(b) + '_' + side
    tips = _finger_tip_frames(mesh, arm) if mesh and hand_profile == 'BALANCED' else {}
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    count = 0
    try:
        for name, end in links.items():
            bone, next_bone = arm.data.edit_bones.get(name), arm.data.edit_bones.get(end)
            if not bone or not next_bone or (next_bone.head - bone.head).length < 1e-6:
                continue
            old_z = bone.matrix.to_3x3() @ Vector((0, 0, 1))
            bone.tail = next_bone.head
            bone.align_roll(old_z)
            count += 1
        for name, tip in tips.items():
            bone = arm.data.edit_bones[name]
            old_z = bone.matrix.to_3x3() @ Vector((0, 0, 1))
            bone.tail = tip
            bone.align_roll(old_z)
            count += 1
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    return count


def _orient(arm, target):
    source_line = (arm.matrix_world @ arm.data.bones['Shoulder_R'].head_local
                   - arm.matrix_world @ arm.data.bones['Shoulder_L'].head_local)
    target_line = (target.matrix_world @ target.data.bones['clavicle_right'].head_local
                   - target.matrix_world @ target.data.bones['clavicle_left'].head_local)
    source_line.z = target_line.z = 0
    if min(source_line.length, target_line.length) < 1e-6:
        raise RuntimeError(_('hs2.err.shoulder_axis'))
    angle = math.atan2(source_line.cross(target_line).z, source_line.dot(target_line))
    arm.matrix_world = Matrix.Rotation(angle, 4, 'Z') @ arm.matrix_world
    bpy.context.view_layer.update()
    return math.degrees(angle)


def _leg_reference(arm):
    """Native skin segments BEFORE the PMX pose moves child pivots separately."""
    return {name + '_' + side:
            (arm.matrix_world @ arm.pose.bones[name + '_' + side].matrix
             @ arm.data.bones[name + '_' + side].matrix_local.inverted()).copy()
            for side in ('L', 'R') for name in ('Leg', 'Knee')}


def _leg_anchors(arm, target, mirrored, reference):
    # A posed hip/knee gap is NOT the skin segment's actual length. GFA can
    # already have moved Knee while leaving thigh helpers unscaled. Measuring
    # that gap again made the old ratio 1: only knee-blend vertices stretched.
    # Solve from the native bind segment, like the continuous arm skin route.
    from .standard_arm_skinning import segment_transform
    inverse = arm.matrix_world.inverted()
    report = {}
    for side in ('L', 'R'):
        ts = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        for name, end, dest, dest_end in (('Leg', 'Knee', 'foot1', 'foot2'),
                                         ('Knee', 'Ankle', 'foot2', 'foot3')):
            pb = arm.pose.bones[name + '_' + side]
            a, b = pmx._rest_wpos(target, dest + ts), pmx._rest_wpos(target, dest_end + ts)
            deform, detail = segment_transform(
                reference[pb.name], pb.bone.head_local,
                arm.data.bones[end + '_' + side].head_local, a, b)
            # The lower leg receives its OWN axial fit. Do not multiply it by
            # its parent's thigh stretch a second time. All twist/shape helpers
            # within each segment still inherit that segment's complete fit.
            if name == 'Knee':
                pb.bone.inherit_scale = 'NONE'
                bpy.context.view_layer.update()
            pb.matrix = inverse @ deform @ pb.bone.matrix_local
            bpy.context.view_layer.update()
            actual = arm.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted()
            detail['evaluated_endpoint_error'] = max(
                (actual @ pb.bone.head_local - a).length,
                (actual @ arm.data.bones[end + '_' + side].head_local - b).length)
            if detail['evaluated_endpoint_error'] > 2e-4:
                raise RuntimeError('HS2 native leg skin segment could not be preserved: ' + pb.name)
            report[pb.name] = detail
        for name, dest in (('Leg', 'foot1'), ('Knee', 'foot2'), ('Ankle', 'foot3')):
            pb = arm.pose.bones[name + '_' + side]
            world = arm.matrix_world @ pb.matrix
            world.translation = pmx._rest_wpos(target, dest + ts)
            pb.matrix = inverse @ world
            bpy.context.view_layer.update()
    return report


def _native_appendage_reference(arm):
    """Capture native collar/foot frames before KK's pose heuristics run."""
    return {name + '_' + side: (arm.matrix_world @ arm.pose.bones[name + '_' + side].matrix).copy()
            for side in ('L', 'R') for name in ('Shoulder', 'Ankle')}


def _proportion_reference(arm):
    """Native transverse proportions after rigid scale, before limb fitting."""
    return {name: (arm.matrix_world @ arm.pose.bones[name].head).copy()
            for name in ('Leg_L', 'Leg_R')}


def _fit_head_proportions(arm, reference, settings):
    """Keep native head/chest balance, then apply the explicit head fine-tune.

    The anatomical cage is the authoritative body gain. Uniformly scale the
    disposable source head/neck unit about the solved neck root. Scaling just
    Head leaves the neck at 1x and pushes the enlarged chin into the collar.
    Native matrices preserve the original head/neck proportions and posture,
    including helpers, hair and accessories. The animation rest is untouched.
    """
    from .hs2_body_fit import native_field
    *_, body = native_field(arm, reference, settings)
    follow = bool(settings.head_follow_body)
    automatic = body['torso_width_scale']*float(settings.torso_width) if follow else 1.0
    factor = automatic*float(settings.head_scale)
    bone, neck = arm.pose.bones['Head'], arm.pose.bones['Neck']
    native_neck = Matrix(reference['deforms']['Neck'].tolist()) @ neck.bone.matrix_local
    native_head = Matrix(reference['deforms']['Head'].tolist()) @ bone.bone.matrix_local
    neck_root = (arm.matrix_world @ neck.matrix).copy()
    old_head = (arm.matrix_world @ bone.head).copy()
    native_length = (native_head.translation-native_neck.translation).length
    if settings.head_neck_ratio:
        rotation = (neck_root.to_quaternion() @ native_neck.to_quaternion().inverted()).to_matrix().to_4x4()
        transform = (Matrix.Translation(neck_root.translation) @ rotation
                     @ Matrix.Scale(factor, 4) @ Matrix.Translation(-native_neck.translation))
        inverse = arm.matrix_world.inverted()
        neck.matrix = inverse @ transform @ native_neck
        bpy.context.view_layer.update()
        # Parent-first: assign the full native head frame, not another local
        # scale on top of its now-enlarged neck parent (which would square it).
        bone.matrix = inverse @ transform @ native_head
    else:
        bone.scale = Vector(tuple(value*factor for value in bone.scale))
    bpy.context.view_layer.update()
    measured_length = ((arm.matrix_world @ bone.head)-(arm.matrix_world @ neck.head)).length
    report = dict(policy='native_head_follows_torso', follow_body=follow,
                  torso_width_scale=body['torso_width_scale'],
                  torso_width_adjustment=float(settings.torso_width),
                  automatic_scale=float(automatic), fine_tune=float(settings.head_scale),
                  effective_scale=float(factor), preserve_native_neck=bool(settings.head_neck_ratio),
                  neck_policy=('native_head_neck_unit_fixed_root' if settings.head_neck_ratio else 'legacy_head_only'),
                  native_neck_length=float(native_length), neck_length=float(measured_length),
                  measured_neck_scale=float(measured_length/max(native_length, 1e-8)),
                  neck_base_error=float(((arm.matrix_world @ neck.head)-neck_root.translation).length),
                  head_translation=float(((arm.matrix_world @ bone.head)-old_head).length))
    print('[hs2-head]', json.dumps(report))
    return report


def _proportion_field(arm, target, reference, settings):
    """A single spatial field for skin, clothes and attachments (world units).

    Native body proportions are reconstructed at the freeze boundary by the
    anatomical cage. This field ONLY applies explicit torso fine-tuning and
    the collar/arm inset; never apply a second automatic chest/waist gain.
    """
    import numpy as np

    up = Vector((0., 0., 1.))
    left, right = [arm.matrix_world @ arm.pose.bones['Leg_' + s].head
                   for s in ('L', 'R')]
    origin = (left + right) * .5
    lateral = right - left
    lateral.z = 0.
    lateral.normalize()
    depth = lateral.cross(up).normalized()
    frame = np.array([depth[:], lateral[:], up[:]]).T
    origin_array = np.array(origin)

    def local(point):
        return (np.array(point) - origin_array) @ frame

    def joint(name):
        return local(arm.matrix_world @ arm.pose.bones[name].head)

    hip_span = abs((right - left).dot(lateral))
    native_span = abs((reference['Leg_R'] - reference['Leg_L']).dot(lateral))
    ratio = hip_span / max(native_span, 1e-6)
    waist, chest, neck = [joint(n) for n in ('Waist', 'UpperBody2', 'Neck')]
    middle = joint('UpperBody')
    knee_z = (joint('Knee_L')[2] + joint('Knee_R')[2]) * .5
    shoulder_z = (joint('Arm_L')[2] + joint('Arm_R')[2]) * .5
    half_span = (abs(joint('Arm_L')[1]) + abs(joint('Arm_R')[1])) * .5
    bottom = knee_z * .35  # hip is z=0 in this coordinate frame.
    knots = np.array([bottom, 0., waist[2], chest[2], neck[2]])
    # Strictly increasing even for unusually short ABMX torsos.
    knots = np.maximum.accumulate(knots + np.arange(5) * 1e-5)
    width_values = np.zeros(5)
    depth_values = np.zeros(5)
    taper = np.array([0., 1., 1., 1., 0.])
    width_values += taper * (float(settings.torso_width) - 1.)
    depth_values += taper * (float(settings.torso_depth) - 1.)
    center_knots = np.array([bottom, 0., waist[2], middle[2], chest[2], neck[2]])
    center_points = np.array([[0., 0., bottom], [0., 0., 0.], waist, middle, chest, neck])
    center_knots = np.maximum.accumulate(center_knots + np.arange(6) * 1e-5)

    def smooth(a, b, value):
        t = np.clip((value - a) / max(float(b - a), 1e-6), 0., 1.)
        return t * t * (3. - 2. * t)

    def profile(z, heights, values):
        index = np.clip(np.searchsorted(heights, z, side='right') - 1, 0, len(heights) - 2)
        t = np.clip((z - heights[index]) / (heights[index+1] - heights[index]), 0., 1.)
        t = t * t * (3. - 2. * t)
        return values[index] * (1. - t) + values[index+1] * t

    arm_paths = [(joint('Arm_' + side), joint('Elbow_' + side), joint('Wrist_' + side))
                 for side in ('L', 'R')]
    factor = float(settings.shoulder_width)

    def segment(points, a, b):
        axis = b - a
        t = np.clip((points - a) @ axis / max(float(axis @ axis), 1e-6), 0., 1.)
        distance = np.linalg.norm(points - (a + t[:,None] * axis), axis=1)
        return t, 1. - smooth(half_span * .32, half_span * .65, distance)

    def deform(points, protected=None):
        points = np.asarray(points, dtype=float)
        z = points[:,2]
        center_d = profile(z, center_knots, center_points[:,0])
        center_l = profile(z, center_knots, center_points[:,1])
        rel = points[:,1] - center_l
        delta = np.zeros_like(points)

        if abs(factor - 1.) > 1e-7:
            band = smooth(chest[2], shoulder_z, z) * (1. - smooth(shoulder_z, neck[2], z))
            arm_strength = np.zeros(len(points))
            for a,b,c in arm_paths:
                t, tube = segment(points,a,b)
                # Restore the 1.3.156 shape, not the aggressive KKS-like field.
                upper = tube * (1. - .75 * smooth(0.,1.,t))
                t, tube = segment(points,b,c)
                lower = tube * .25 * (1. - smooth(0.,1.,t))
                # Only the arm side of the axilla enters the tube field.
                side_rel = rel * (1. if a[1] > 0. else -1.)
                tube = np.maximum(upper,lower) * smooth(0.,half_span*1.4,side_rel)
                arm_strength = np.maximum(arm_strength,tube)
            strength = band + arm_strength - band*arm_strength
            # Linear narrowing across the collar, constant displacement beyond
            # the arm root: no sharp lateral influence ramp at the deltoid.
            pivot = np.clip(rel,min(p[0][1] for p in arm_paths),max(p[0][1] for p in arm_paths))
            delta[:,1] += (factor-1.) * pivot * strength
        # Compose, do not ADD two contractions evaluated at the old points.
        # Additive shoulder + torso narrowing nearly collapsed the collar at
        # valid minimum UI controls on the newly restored native silhouette.
        rel = points[:,1] + delta[:,1] - center_l
        radial = 1. - smooth(half_span * .85, half_span * 1.6, np.abs(rel))
        width_gain = profile(z, knots, width_values) * radial
        depth_gain = profile(z, knots, depth_values) * radial
        leg_follow = 1. - smooth(0., waist[2], z)
        side = 2. * smooth(-hip_span * .4, hip_span * .4, rel) - 1.
        pivot = side * hip_span * .5 * leg_follow
        delta[:,1] += (rel - pivot) * width_gain
        delta[:,0] = (points[:,0] - center_d) * depth_gain
        if protected is not None:
            delta *= (1. - protected[:,None])
        return points + delta

    report = dict(hip_span_ratio=float(ratio), native_hip_span=float(native_span),
                  target_hip_span=float(hip_span), shoulder_half_span=float(half_span),
                  shoulder_width=factor, body_balance=float(settings.body_balance),
                  torso_width=float(settings.torso_width), torso_depth=float(settings.torso_depth),
                  width_profile=(1.+width_values).tolist(), depth_profile=(1.+depth_values).tolist(),
                  shoulder_arm_policy='restored-1.3.156-shoulder-arm-field',
                  automatic_body_policy='native_cage_not_post_lbs_gain')
    return deform, frame, origin_array, report


def _fit_body_proportions(mesh, arm, target, reference, settings):
    """Apply once to a fresh frozen source; transport split normals by J^-T."""
    import numpy as np
    deform, frame, origin, report = _proportion_field(arm,target,reference,settings)
    weights = {}
    protected_bones = {'Head','Neck','Wrist_L','Wrist_R','Ankle_L','Ankle_R'}
    for group in mesh.vertex_groups:
        bone = arm.data.bones.get(group.name)
        while bone and bone.name not in protected_bones:
            bone = bone.parent
        weights[group.index] = bool(bone)
    protected = np.array([min(1.,sum(g.weight for g in v.groups if weights[g.group]))
                          for v in mesh.data.vertices])
    world = np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices])
    points = (world-origin) @ frame
    fitted = deform(points,protected)
    # Re-evaluate with shoulder off to independently report body/shoulder reach.
    from types import SimpleNamespace
    body_settings = SimpleNamespace(**{n:float(getattr(settings,n))
                                       for n in ('shoulder_width','body_balance','torso_width','torso_depth')})
    body_settings.shoulder_width = 1.
    body_field,_,_,_ = _proportion_field(arm,target,reference,body_settings)
    torso = body_field(points,protected)
    report['torso_vertices'] = int((np.linalg.norm(torso-points,axis=1)>1e-7).sum())
    report['shoulder_vertices'] = int((np.linalg.norm(fitted-torso,axis=1)>1e-7).sum())
    report['maximum_move'] = float(np.linalg.norm(fitted-points,axis=1).max())
    jacobian = np.empty((len(points),3,3))
    step = .001
    for axis in range(3):
        offset = np.zeros(3)
        offset[axis] = step
        jacobian[:,:,axis] = (deform(points+offset,protected)-deform(points-offset,protected))/(2.*step)
    determinant = np.linalg.det(jacobian)
    report['minimum_jacobian'] = float(determinant.min())
    if not np.isfinite(fitted).all() or determinant.min() <= 0.:
        raise RuntimeError('HS2 body proportions produced a folded surface; reduce the fit controls')
    loops = np.array([loop.vertex_index for loop in mesh.data.loops])
    normals = np.array([n.vector[:] for n in mesh.data.corner_normals])
    matrix = np.array(mesh.matrix_world.to_3x3())
    normal_frame = normals @ np.linalg.inv(matrix) @ frame
    normal_frame = np.einsum('ni,nij->nj',normal_frame,np.linalg.inv(jacobian)[loops])
    normal_local = normal_frame @ frame.T @ matrix
    lengths = np.linalg.norm(normal_local,axis=1)
    normal_local /= np.maximum(lengths[:,None],1e-20)
    local = mesh.matrix_world.inverted_safe()
    for vertex,point in zip(mesh.data.vertices,fitted @ frame.T + origin):
        vertex.co = local @ Vector(point)
    mesh.data.update()
    mesh.data.normals_split_custom_set(normal_local.tolist())
    bpy.context.view_layer.update()
    mesh['gem2_hs2_proportions'] = json.dumps(report)
    print('[hs2-proportions]',json.dumps(report))
    return report


def _restore_native_appendages(arm, target, mirrored, reference):
    """HS2 collar roots are NOT hand1; retain the source shoe's world pitch.

    KK's single-shoulder shortcut seats Shoulder and Arm at the same lateral
    pivot. HS2 has a real weighted collar segment between them, including
    Shoulder02_s helpers. Solve that entire segment, then keep the already
    solved arm/hand subtree in world space. Likewise leg swing/length fitting
    must not rotate a modeled shoe sole or its foot/toe children.
    """
    from .standard_arm_skinning import segment_transform
    inverse = arm.matrix_world.inverted()
    report = {}
    for side in ('L', 'R'):
        ts = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        shoulder, upper, ankle = [name + '_' + side for name in ('Shoulder', 'Arm', 'Ankle')]
        upper_world = (arm.matrix_world @ arm.pose.bones[upper].matrix).copy()
        clavicle = 'clavicle_' + ('left' if ts == 'l' else 'right')
        bone = arm.data.bones[shoulder]
        old = reference[shoulder] @ bone.matrix_local.inverted()
        deform, collar_report = segment_transform(
            old, bone.head_local, arm.data.bones[upper].head_local,
            pmx._rest_wpos(target, clavicle), pmx._rest_wpos(target, 'hand1' + ts))
        arm.pose.bones[shoulder].matrix = inverse @ deform @ bone.matrix_local
        bpy.context.view_layer.update()
        actual_collar = (arm.matrix_world @ arm.pose.bones[shoulder].matrix
                         @ bone.matrix_local.inverted())
        collar_report['evaluated_endpoint_error'] = max(
            (actual_collar @ bone.head_local - pmx._rest_wpos(target, clavicle)).length,
            (actual_collar @ arm.data.bones[upper].head_local
             - pmx._rest_wpos(target, 'hand1' + ts)).length)
        if collar_report['evaluated_endpoint_error'] > 2e-4:
            raise RuntimeError('HS2 native collar frame could not be preserved: ' + side)
        arm.data.bones[upper].inherit_scale = 'NONE'
        bpy.context.view_layer.update()
        arm.pose.bones[upper].matrix = inverse @ upper_world
        bpy.context.view_layer.update()
        foot = reference[ankle].copy()
        foot.translation = pmx._rest_wpos(target, 'foot3' + ts)
        arm.data.bones[ankle].inherit_scale = 'NONE'
        bpy.context.view_layer.update()
        arm.pose.bones[ankle].matrix = inverse @ foot
        bpy.context.view_layer.update()
        actual = arm.matrix_world @ arm.pose.bones[ankle].matrix
        frame_error = max(abs(actual[i][j] - foot[i][j]) for i in range(3) for j in range(3))
        if frame_error > 2e-4:
            raise RuntimeError('HS2 native foot frame could not be preserved: ' + side)
        report[side] = dict(collar=collar_report, foot_frame_max_error=frame_error)
    return report


def _joint_errors(arm, target, mirrored):
    errors = {}
    for side in ('L', 'R'):
        ts = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        for source, dest in (('Arm', 'hand1'), ('Elbow', 'hand2'),
                              ('Wrist', 'hand_rot1'), ('Leg', 'foot1'),
                              ('Knee', 'foot2'), ('Ankle', 'foot3')):
            point = arm.matrix_world @ arm.pose.bones[source + '_' + side].head
            errors[source + '_' + side] = (point - pmx._rest_wpos(target, dest + ts)).length
    return errors


def _rest_signature(target):
    value = [(b.name, b.parent.name if b.parent else None,
              [float(c) for row in b.matrix_local for c in row]) for b in target.data.bones]
    value.append([float(c) for row in target.matrix_world for c in row])
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _signature(props):
    source = props.source
    values = [getattr(props, name) for name in ALIGN_FIELDS]
    values = [value if isinstance(value, str) else float(value) for value in values]
    if source and source.get('source_kind') == 'SCENE':
        return json.dumps([VERSION, 'SCENE', source.get(OWNER), _path(props.mdl_path),
                           _file_stamp(_path(props.mdl_path)),
                           *values])
    path = _path(props.fbx_path or (source.get('fbx_path', '') if source else ''))
    return json.dumps([VERSION, path, _path(props.mdl_path),
                       _file_stamp(path), _file_stamp(_path(props.mdl_path)),
                       *values])


def _retired_shoulder_result(mesh):
    """Identify this add-on's withdrawn v10 experiment, not an artist's mesh."""
    if mesh is None:
        return False
    try:
        report = json.loads(mesh.get('gem2_hs2_report', '{}'))
    except (TypeError, ValueError):
        return False
    if not isinstance(report, dict):
        return False
    narrow = report.get('narrow_shoulder_skin')
    return (report.get('version') == 10 and isinstance(narrow, dict)
            and narrow.get('policy') == 'continuous_narrow_girdle_pairs_v1')


def align_source(scene, *, settings=None, adapter=None):
    """Rebuild from the retained FBX every time; commit only a complete bind."""
    _object_mode()
    props = settings if settings is not None else scene.gem2_hs2
    mdl = _path(props.mdl_path)
    if not os.path.isfile(mdl):
        raise RuntimeError(_('hs2.err.mdl'))
    selected, active = list(bpy.context.selected_objects), bpy.context.object
    before = snapshot_datablocks()
    previous = (props.source, props.result, props.mesh, props.target, props.fbx_path, props.report)
    stored_shoulder = props.get('shoulder_width', float(props.shoulder_width))
    recover_shoulder = (_retired_shoulder_result(props.mesh)
                        and abs(float(stored_shoulder)-.55) < 1e-5)
    try:
        # Only migrate the explicitly identified withdrawn default. Retain
        # other saved/user controls, including the separate hand/arm factors.
        if recover_shoulder:
            props.shoulder_width = .82
        if adapter:
            adapter.ensure_source(scene, props, _defer_cleanup=True)
        else:
            _ensure_source(scene, _defer_cleanup=True)
        label = adapter.LABEL if adapter else 'HS2'
        collection = bpy.data.collections.new(label + ' | GOH aligned')
        collection[OWNER] = uuid.uuid4().hex
        with _solver_scene(collection, props) as solver_scene:
            arm, mesh, prefix, count, source_count = _working_copy(collection, props.source, adapter)
            # Imported source material copies protect the original FBX appearance.
            target = pmx.build_target_from_mdl(mdl, name=label + ' | GOH skeleton')
            for obj in list(bpy.context.scene.objects):
                obj[OWNER] = collection[OWNER]
                if obj.name not in collection.objects:
                    collection.objects.link(obj)
            rest = _rest_signature(target)
            tails = _reframe(arm, prefix, mesh, props.hand_profile)
            orientation = _orient(arm, target)
            mirrored = pmx.is_source_mirrored(arm, target)
            pmx.align_rigid(arm, target, mesh, arm, mirrored, props.ground_z)
            native_reference = _native_appendage_reference(arm)
            proportion_reference = _proportion_reference(arm)
            leg_reference = _leg_reference(arm)
            from .hs2_body_fit import capture_native, fit_native_lower_body
            lower_body_reference = capture_native(mesh, arm)
            pmx.goh_gfa_bone_align(arm, target, mesh, source_mode='kk')
            # HS2 v3 keeps the native palm shape and curls only AFTER limb
            # endpoints settle. KK's legacy proxy placement after grip moves
            # individual phalanges again and invalidates the reference field.
            balanced = props.hand_profile == 'BALANCED'
            if balanced:
                solver_scene.mowas2_props.goh_hand_profile = 'SOURCE'
            try:
                pmx.align_arms_auto(arm, target, mirrored, source_mode='kk',
                                   preserve_source_hand=balanced)
            finally:
                solver_scene.mowas2_props.goh_hand_profile = props.hand_profile
            leg_segments = _leg_anchors(arm, target, mirrored, leg_reference)
            appendages = _restore_native_appendages(arm, target, mirrored, native_reference)
            native_anatomy = adapter.align_native_hands(arm) if adapter else None
            if balanced:
                pmx.goh_align_fingers(arm, target, source_mode='kk')
            head_proportions = _fit_head_proportions(arm, lower_body_reference, props)
            # Check the pose actually used by freeze, including any inheritance
            # from the final head/neck fit, rather than the earlier limb solve.
            errors = _joint_errors(arm, target, mirrored)
            if max(errors.values()) > 0.02:
                raise RuntimeError(_('hs2.err.joints', error=max(errors.values())))
            native_freeze = (adapter.prepare_native_freeze(mesh, arm, native_anatomy)
                             if adapter else None)
            freeze = pmx.freeze_aligned_mesh(mesh, arm, target, mirrored, 'kk')
            if adapter:
                adapter.finish_native_freeze(mesh, native_freeze)
            lower_body = fit_native_lower_body(mesh, arm, lower_body_reference, props)
            # Only explicit HS2 controls; no PMX pupil, breast or collar edits.
            pmx.normalize_foot_geometry(mesh, arm, target, props.ground_z)
            from .hs2_body_fit import fit_ankle_proportions
            ankle_proportions = fit_ankle_proportions(mesh, arm, target, lower_body_reference, props)
            pmx.goh_adjust_body_curve_geometry(mesh, arm, target, mirrored=mirrored)
            pmx.goh_adjust_arm_thickness_geometry(mesh, arm, target, mirrored=mirrored,
                                                   continuous_hs2=True)
            proportions = _fit_body_proportions(mesh, arm, target, proportion_reference, props)
            from .hs2_torso_height import fit_native_torso_height
            torso_height = fit_native_torso_height(mesh, arm, lower_body_reference, props)
            merged = pmx.bone_casting(mesh, arm)
            unmapped = 0
            supported = {g.index for g in mesh.vertex_groups
                         if GFA_TO_GEM2_TARGET.get(resolve_pmx_bone(g.name))}
            for v in mesh.data.vertices:
                if not any(g.weight > 1e-8 and g.group in supported for g in v.groups):
                    unmapped += 1
            if unmapped:
                raise RuntimeError(_('hs2.err.weights', count=unmapped))
            mesh['mowas2_source_mode'] = 'hs2'
            mesh['gem2_hs2_aligned'] = True
            mesh['mowas2_mirrored'] = mirrored
            pmx.bind_and_transfer(mesh, target, mirrored)
            from .hs2_combat_skin import fit as fit_combat_skin
            combat_skin = fit_combat_skin(mesh, target)
            if adapter:
                adapter.finish_native_skin(mesh, target)
            if _rest_signature(target) != rest:
                raise RuntimeError(_('hs2.err.target_rest'))
            mesh['gem2_hs2_signature'] = _signature(props)
            mesh['gem2_hs2_target_rest'] = rest
            mesh['gem2_hs2_fbx'] = props.source.get('fbx_path', '')
            report = dict(version=VERSION, source_meshes=source_count,
                          vertices=len(mesh.data.vertices), faces=len(mesh.data.polygons),
                          anchors=count, reframed_bones=tails, orientation=orientation,
                          mirrored=mirrored, joints=errors, merged_helpers=merged,
                          native_appendages=appendages,
                          native_leg_segments=leg_segments,
                          lower_body=lower_body,
                          ankle_proportions=ankle_proportions,
                          torso_height=torso_height,
                          head_proportions=head_proportions,
                          hand_profile=props.hand_profile,
                          hand_pose=json.loads(arm.get('gem2_goh_hand_pose_report', '{}')),
                          finger_tips=json.loads(arm.get('gem2_hs2_finger_tip_report', '{}')),
                          hand_weights=json.loads(mesh.get('gem2_goh_hand_weight_report', '{}')),
                          native_skin=json.loads(mesh.get('gem2_hs2_skin_projection', '{}')),
                          combat_skin=combat_skin,
                          shoulder_control_recovered=recover_shoulder,
                          arm_thickness=float(props.arm_thickness), hand_thickness=float(props.hand_thickness),
                          proportions=proportions,
                          freeze=freeze, target_rest_unchanged=True)
            if adapter:
                adapter.finish_result(mesh, target, collection, report)
            mesh['gem2_hs2_report'] = json.dumps(report, ensure_ascii=False, default=str)
            arm.hide_render = True
            arm.hide_set(True)
            target.show_in_front = True
            bpy.ops.object.select_all(action='DESELECT')
            mesh.select_set(True)
            bpy.context.view_layer.objects.active = mesh
            scene.collection.children.link(collection)
        old = props.result
        props.result, props.mesh, props.target = collection, mesh, target
        _remove_owned(old)
        if previous[0] is not props.source:
            _remove_owned(previous[0])
        _hide_source(props.source)
        # The old result held its names during the transactional solve. Restore
        # stable material identities only after that result has been replaced.
        for mat in mesh.data.materials:
            if mat and mat.get('gem2_hs2_material_name'):
                mat.name = mat['gem2_hs2_material_name']
        restore_selection([], None, 'OBJECT')
        mesh.select_set(True)
        bpy.context.view_layer.objects.active = mesh
        props.report = _('hs2.aligned', meshes=source_count, vertices=len(mesh.data.vertices),
                         error=max(errors.values()))
        if recover_shoulder:
            props.report += '\n' + _('hs2.shoulder.recovered')
        if collection.get('coverage_unavailable'):
            props.report += '\n' + _('hs2.coverage_unavailable')
        if collection.get('material_warning'):
            props.report += '\n' + collection['material_warning']
        if torso_height.get('warning'):
            props.report += '\n' + _('hs2.torso_ratio.warning', reason=torso_height['warning'])
        if props.hand_profile == 'BALANCED':
            fallback = sum('fallback' in row for row in report['finger_tips'].values())
            for hand in report['hand_pose'].values():
                fallback += int('fallback' in hand)
                fallback += sum('fallback' in digit for digit in hand.get('digits', {}).values())
            if fallback:
                props.report += '\n' + _('hs2.hand_fallback', count=fallback)
        return mesh
    except Exception:
        if recover_shoulder:
            props['shoulder_width'] = stored_shoulder
        if props.source is not previous[0]:
            _remove_owned(props.source)
        props.source, props.result, props.mesh, props.target, props.fbx_path, props.report = previous
        remove_new_datablocks(before)
        restore_selection(selected, active, 'OBJECT')
        raise


def export_current(scene, *, settings=None, message_key='hs2.exported'):
    _object_mode()
    props = settings if settings is not None else scene.gem2_hs2
    mesh, target = props.mesh, props.target
    if not mesh or not target or not props.result:
        raise RuntimeError(_('hs2.err.align_first'))
    # The signature describes how to REBUILD, not whether the already-bound
    # visible mesh is exportable. Old release metadata or pending sliders must
    # never force a destructive rebuild of an otherwise usable result.
    pending = mesh.get('gem2_hs2_signature') != _signature(props)
    if _rest_signature(target) != mesh.get('gem2_hs2_target_rest'):
        raise RuntimeError(_('hs2.err.target_rest'))
    if not props.output_dir.strip():
        raise RuntimeError(_('hs2.err.output'))
    from .automation_runtime import export_route_scope
    summary = {}
    with _solver_scene(props.result, props), export_route_scope('GOH'):
        output = pmx.export_all(
            mesh, target, output_dir=bpy.path.abspath(props.output_dir),
            skin_name=props.skin_name, texture_format=props.texture_format,
            toon_shader=props.toon_shader, export_route='GOH',
            auto_split_over_limit=True, _summary=summary)
    props.report = _(message_key, path=output)
    if pending:
        props.report += '\n' + _('hs2.err.stale')
    if _retired_shoulder_result(mesh):
        props.report += '\n' + _('hs2.shoulder.legacy_result')
    if props.result.get('material_warning'):
        props.report += '\n' + props.result['material_warning']
    if props.result.get('coverage_unavailable'):
        props.report += '\n' + _('hs2.coverage_unavailable')
    if summary.get('retained_output_files'):
        props.report += ' | ' + _('export_assets.retained_output_files',
                                  files=', '.join(summary['retained_output_files']))
    return output


class GEM2_HS2Settings(bpy.types.PropertyGroup):
    fbx_path: bpy.props.StringProperty(name='HS2 FBX', subtype='FILE_PATH',
                                       description=_('hs2.source.desc'))
    mdl_path: bpy.props.StringProperty(name=_('mowas2.prop.mdl'), subtype='FILE_PATH',
                                       default=pmx.GOH_ROUTE_MDL)
    output_dir: bpy.props.StringProperty(name=_('mowas2.prop.output_dir'), subtype='DIR_PATH',
                                         default=os.path.join(pmx.OUT_DEFAULT, 'hs2'))
    skin_name: bpy.props.StringProperty(name=_('mowas2.prop.skin_name'), default='hs2_skin', maxlen=64)
    texture_format: bpy.props.EnumProperty(name=_('mowas2.prop.texture_format'),
                                           items=(('TGA', 'TGA', ''), ('DDS', 'DDS', '')), default='TGA')
    toon_shader: bpy.props.BoolProperty(name=_('mowas2.prop.toon_shader'), default=False)
    ground_z: bpy.props.FloatProperty(name=_('mowas2.prop.ground_z'), default=pmx.GROUND_Z)
    head_follow_body: bpy.props.BoolProperty(name=_('hs2.head_follow'), default=True,
                                            description=_('hs2.head_follow.desc'))
    head_scale: bpy.props.FloatProperty(name=_('hs2.head'), default=1.06, min=.9, max=1.5,
                                        description=_('hs2.head.desc'))
    head_neck_ratio: bpy.props.BoolProperty(name=_('hs2.head_neck'), default=True,
                                           description=_('hs2.head_neck.desc'))
    shoulder_width: bpy.props.FloatProperty(name=_('hs2.shoulder'), default=.82, min=.7, max=1.15,
                                            description=_('hs2.shoulder.desc'))
    body_balance: bpy.props.FloatProperty(name=_('hs2.body_balance'), default=1., min=0., max=1.5,
                                          description=_('hs2.body_balance.desc'))
    preserve_torso_ratio: bpy.props.BoolProperty(name=_('hs2.torso_ratio'), default=True,
                                                description=_('hs2.torso_ratio.desc'))
    torso_width: bpy.props.FloatProperty(name=_('hs2.torso_width'), default=1., min=.8, max=1.3,
                                         description=_('hs2.torso_width.desc'))
    torso_depth: bpy.props.FloatProperty(name=_('hs2.torso_depth'), default=1., min=.8, max=1.3,
                                         description=_('hs2.torso_depth.desc'))
    arm_thickness: bpy.props.FloatProperty(name=_('mowas2.prop.goh_arm_thickness'),
                                           default=1.2, min=.5, max=1.8,
                                           description=_('mowas2.prop.goh_arm_thickness.desc'))
    hand_thickness: bpy.props.FloatProperty(name=_('mowas2.prop.goh_hand_thickness'),
                                            default=1.05, min=.5, max=1.8,
                                            description=_('mowas2.prop.goh_hand_thickness.desc'))
    hand_profile: bpy.props.EnumProperty(name=_('goh.hand_profile.name'),
                                         description=_('hs2.hand_profile.desc'),
                                         items=(('BALANCED', _('goh.hand_profile.balanced'), _('hs2.hand_profile.grip.desc')),
                                                ('SOURCE', _('goh.hand_profile.source'), _('hs2.hand_profile.source.desc')),
                                                ('LEGACY', _('goh.hand_profile.legacy'), _('goh.hand_profile.legacy.desc'))),
                                         default='BALANCED')
    thigh_thickness: bpy.props.FloatProperty(name=_('mowas2.prop.goh_thigh_thickness'),
                                             default=1., min=.5, max=1.8, description=_('hs2.scale.desc'))
    calf_thickness: bpy.props.FloatProperty(name=_('mowas2.prop.goh_calf_thickness'),
                                            default=1., min=.5, max=1.8, description=_('hs2.scale.desc'))
    foot_scale: bpy.props.FloatProperty(name=_('mowas2.prop.goh_foot_scale'),
                                        default=1., min=.7, max=1.5, description=_('hs2.scale.desc'))
    source: bpy.props.PointerProperty(type=bpy.types.Collection)
    result: bpy.props.PointerProperty(type=bpy.types.Collection)
    mesh: bpy.props.PointerProperty(type=bpy.types.Object)
    target: bpy.props.PointerProperty(type=bpy.types.Object)
    report: bpy.props.StringProperty(default='')


class GEM2_OT_HS2Import(bpy.types.Operator, ImportHelper):
    bl_idname = 'gem2.hs2_import_fbx'
    bl_label = _('hs2.import')
    bl_description = _('hs2.source.desc')
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = '.fbx'
    filter_glob: bpy.props.StringProperty(default='*.fbx', options={'HIDDEN'})

    def invoke(self, context, event):
        if os.path.isfile(bpy.path.abspath(context.scene.gem2_hs2.fbx_path)):
            self.filepath = context.scene.gem2_hs2.fbx_path
            return self.execute(context)
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        try:
            import_source(context.scene, self.filepath or context.scene.gem2_hs2.fbx_path)
            level = 'WARNING' if context.scene.gem2_hs2.source.get('coverage_unavailable') else 'INFO'
            self.report({level}, context.scene.gem2_hs2.report)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GEM2_OT_HS2Align(bpy.types.Operator):
    bl_idname = 'gem2.hs2_align'
    bl_label = _('hs2.align')
    bl_description = _('hs2.align.desc')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            align_source(context.scene)
            self.report({'INFO'}, context.scene.gem2_hs2.report)
            return {'FINISHED'}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GEM2_OT_HS2UseScene(bpy.types.Operator):
    bl_idname = 'gem2.hs2_use_scene'
    bl_label = _('hs2.use_scene')
    bl_description = _('hs2.use_scene.desc')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            use_scene_source(context.scene)
            self.report({'INFO'}, context.scene.gem2_hs2.report)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GEM2_OT_HS2Export(bpy.types.Operator):
    bl_idname = 'gem2.hs2_export'
    bl_label = _('hs2.export')
    bl_description = _('hs2.export.desc')

    def execute(self, context):
        try:
            p = context.scene.gem2_hs2
            pending = bool(p.mesh and p.mesh.get('gem2_hs2_signature') != _signature(p))
            export_current(context.scene)
            self.report({'WARNING' if pending else 'INFO'}, p.report)
            return {'FINISHED'}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GEM2_OT_HS2Full(bpy.types.Operator):
    bl_idname = 'gem2.hs2_pipeline'
    bl_label = _('hs2.full')
    bl_description = _('hs2.full.desc')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            p = context.scene.gem2_hs2
            # Existing results may include intentional mesh edits. Rebuild only
            # on the explicit Align button, or for the first-ever export.
            if not (p.mesh and p.target and p.result):
                align_source(context.scene)
            pending = p.mesh.get('gem2_hs2_signature') != _signature(p)
            export_current(context.scene)
            self.report({'WARNING' if pending else 'INFO'}, p.report)
            return {'FINISHED'}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GEM2_PT_HS2Pipeline(bpy.types.Panel):
    bl_idname = 'GEM2_PT_hs2_pipeline'
    bl_label = _('hs2.panel')
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 1

    def draw(self, context):
        p, layout = context.scene.gem2_hs2, self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        box = layout.box()
        box.label(text=_('hs2.step1'), icon='IMPORT')
        box.operator('gem2.hs2_use_scene', icon='OUTLINER_OB_ARMATURE')
        box.label(text=_('hs2.scene_note'), icon='INFO')
        if p.source:
            box.label(text=p.source.name, icon='OUTLINER_COLLECTION')
        box.prop(p, 'fbx_path')
        box.operator('gem2.hs2_import_fbx', icon='IMPORT')
        box = layout.box()
        box.label(text=_('hs2.step2'), icon='ARMATURE_DATA')
        box.prop(p, 'mdl_path')
        box.label(text=_('hs2.rebuild_note'), icon='INFO')
        box.operator('gem2.hs2_align', icon='CON_ARMATURE')
        header, body = box.panel('hs2_alignment_options', default_closed=True)
        header.label(text=_('hs2.options'))
        if body:
            for field in ALIGN_FIELDS:
                body.prop(p, field)
            body.label(text=_('hs2.scale_note'))
        box = layout.box()
        box.label(text=_('hs2.step3'), icon='EXPORT')
        for field in ('skin_name', 'output_dir', 'texture_format', 'toon_shader'):
            box.prop(p, field)
        box.label(text=_('hs2.split_note'))
        box.operator('gem2.hs2_export', icon='EXPORT')
        layout.operator('gem2.hs2_pipeline', icon='PLAY')
        if p.report:
            for line in p.report.splitlines():
                layout.label(text=line)


CLASSES = (GEM2_HS2Settings, GEM2_OT_HS2Import, GEM2_OT_HS2UseScene, GEM2_OT_HS2Align,
           GEM2_OT_HS2Export, GEM2_OT_HS2Full, GEM2_PT_HS2Pipeline)

_PRESET_REGISTERED = globals().get('_PRESET_REGISTERED', False)


def _register_fbx_presets():
    global _PRESET_REGISTERED
    subdirs = ('operator/import_scene.fbx', 'operator/wm.fbx_import')
    missing = [subdir for subdir in subdirs
               if not bpy.utils.preset_find('goh_hs2', subdir)]
    # Both importers need their own preset. For a partial/user installation,
    # install only the missing copy, never overwrite an edited user preset or
    # expose the existing one twice by registering the whole bundled tree.
    if missing and len(missing) < len(subdirs):
        for subdir in missing:
            try:
                directory = bpy.utils.user_resource(
                    'SCRIPTS', path='presets/' + subdir, create=True)
                if not directory:
                    raise OSError('User preset directory is not writable')
                source = Path(__file__).parent / 'presets' / subdir / 'goh_hs2.py'
                payload = source.read_bytes()
                with (Path(directory) / 'goh_hs2.py').open('xb') as stream:
                    stream.write(payload)
            except FileExistsError:
                pass
            except OSError as exc:
                print('GEM2 HS2 preset WARNING:', subdir, str(exc))
        missing = [subdir for subdir in subdirs
                   if not bpy.utils.preset_find('goh_hs2', subdir)]
    if missing and not _PRESET_REGISTERED:
        _PRESET_REGISTERED = bpy.utils.register_preset_path(os.path.dirname(__file__))


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gem2_hs2 = bpy.props.PointerProperty(type=GEM2_HS2Settings)
    _register_fbx_presets()
    from .hs2_particle_surface import install_auto_restore
    install_auto_restore()


def unregister_runtime():
    """Also used by the add-on's stale/partial-RNA registration cleanup."""
    global _PRESET_REGISTERED
    from .hs2_particle_surface import uninstall_auto_restore
    uninstall_auto_restore()
    if _PRESET_REGISTERED:
        bpy.utils.unregister_preset_path(os.path.dirname(__file__))
        _PRESET_REGISTERED = False


def unregister():
    unregister_runtime()
    if hasattr(bpy.types.Scene, 'gem2_hs2'):
        del bpy.types.Scene.gem2_hs2
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
