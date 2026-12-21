"""Reversible native helper-bone direction markers, without changing rest bones."""
import json

import bpy
from mathutils import Euler, Vector

from .native_binding_contract import resolve_root_armature
from .native_rig_contract import export_frames


MARKER = 'gem2_native_parts_shape_state'
LIBRARY = '_GEM2_Native_Helper_Shapes'
OPTIONS = 'gem2_native_helper_options'


def marker_shape():
    for obj in bpy.data.objects:
        if obj.get('gem2_native_helper_shape'):
            return obj
    # Arrow follows +Y, plus an XZ reference square at its base.
    points = [(-.25, 0, -.25), (.25, 0, -.25), (.25, 0, .25), (-.25, 0, .25),
              (0, 0, 0), (0, 1, 0), (-.2, .7, 0), (.2, .7, 0), (0, .7, -.2), (0, .7, .2)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (5, 7), (5, 8), (5, 9)]
    mesh = bpy.data.meshes.new('GEM2_Helper_Direction')
    mesh.from_pydata(points, edges, [])
    obj = bpy.data.objects.new('GEM2_Helper_Direction', mesh)
    collection = bpy.data.collections.get(LIBRARY)
    if collection is None:
        collection = bpy.data.collections.new(LIBRARY)
        bpy.context.scene.collection.children.link(collection)
    collection.objects.link(obj)
    obj['gem2_native_helper_shape'] = True
    obj.hide_render = True
    obj.hide_set(True)
    return obj


def apply_helpers(root, *, scale=1., rotation=(0., 0., 0.), translation=(0., 0., 0.)):
    from .native_parts import rows_for_root
    armature = resolve_root_armature(root)
    names = {row['bone'] for row in rows_for_root(root) if row['kind'] == 'BONE'}
    worlds = export_frames(armature)[0]
    shape = marker_shape()
    applied = 0
    for bone in armature.pose.bones:
        name = bone.name
        if name not in names:
            if MARKER in bone:
                _clear_bone(bone)
            continue
        if bone.custom_shape is not None and not bone.custom_shape.get('gem2_native_helper_shape'):
            continue
        if MARKER not in bone:
            bone[MARKER] = json.dumps({'rotation': list(bone.custom_shape_rotation_euler),
                'translation': list(bone.custom_shape_translation),
                'scale': list(bone.custom_shape_scale_xyz), 'bone_size': bone.use_custom_shape_bone_size})
        # Native local +X is the marker direction, converted to the actual
        # Blender rest-bone frame; no model-specific 90-degree compensation.
        display = root.matrix_world.inverted() @ armature.matrix_world @ bone.bone.matrix_local
        direction = display.to_3x3().inverted() @ worlds[name].to_3x3().col[0]
        automatic = Vector((0., 1., 0.)).rotation_difference(direction.normalized())
        bone.custom_shape = shape
        bone.custom_shape_rotation_euler = (automatic @ Euler(rotation, 'XYZ').to_quaternion()).to_euler()
        bone.custom_shape_translation = translation
        bone.use_custom_shape_bone_size = False
        bone.custom_shape_scale_xyz = (scale,) * 3
        applied += 1
    root[OPTIONS] = json.dumps({'scale': scale, 'rotation': list(rotation), 'translation': list(translation)})
    return applied


def clear_helpers(root):
    armature = resolve_root_armature(root)
    if armature is None:
        return 0
    cleared = 0
    for bone in armature.pose.bones:
        if MARKER not in bone:
            continue
        _clear_bone(bone)
        cleared += 1
    return cleared


def _clear_bone(bone):
    if bone.custom_shape is None or bone.custom_shape.get('gem2_native_helper_shape'):
        state = json.loads(bone[MARKER])
        bone.custom_shape = None
        bone.custom_shape_rotation_euler = state['rotation']
        bone.custom_shape_translation = state['translation']
        bone.custom_shape_scale_xyz = state['scale']
        bone.use_custom_shape_bone_size = state['bone_size']
    del bone[MARKER]
