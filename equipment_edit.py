"""Mirror equipment and join it into a skin, including authored LOD meshes."""
from contextlib import contextmanager

import bpy
from mathutils import Matrix

from .i18n import _, _rna


def _mirror_mesh(obj, matrix):
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mesh = obj.data
    normals = None
    if mesh.has_custom_normals:
        normal_matrix = matrix.to_3x3().inverted().transposed()
        normals = {(polygon.index, mesh.loops[index].vertex_index):
                   (normal_matrix @ mesh.corner_normals[index].vector).normalized()
                   for polygon in mesh.polygons for index in polygon.loop_indices}
    mesh.transform(matrix, shape_keys=True)
    mesh.flip_normals()
    mesh.update()
    if normals is not None:
        mesh.normals_split_custom_set([normals[polygon.index, mesh.loops[index].vertex_index]
                                      for polygon in mesh.polygons for index in polygon.loop_indices])


def mirror_equipment(source, *, axis='X', space='LOCAL'):
    from .native_lod import lod_objects
    bpy.context.view_layer.update()
    reflection = Matrix.Identity(4)
    index = 'XYZ'.index(axis)
    reflection[index][index] = -1
    plane = (source.matrix_world @ reflection @ source.matrix_world.inverted()
             if space == 'LOCAL' else reflection)
    objects = [source, *lod_objects(source)]
    for obj in objects:
        _mirror_mesh(obj, obj.matrix_world.inverted() @ plane @ obj.matrix_world)
    return objects


@contextmanager
def _rest_frames(context, objects):
    from .equipment_weights import source_rig
    rigs = dict.fromkeys(rig for obj in objects if (rig := source_rig(obj)) is not None)
    modes = {rig: rig.data.pose_position for rig in rigs}
    try:
        for rig in rigs:
            rig.data.pose_position = 'REST'
        context.view_layer.update()
        yield
    finally:
        for rig, mode in modes.items():
            rig.data.pose_position = mode
        context.view_layer.update()


def _copy_mesh(obj, name):
    copy = obj.copy()
    copy.data = obj.data.copy()
    copy.name = name
    for collection in obj.users_collection or [bpy.context.scene.collection]:
        collection.objects.link(copy)
    copy.matrix_world = obj.matrix_world.copy()
    return copy


def _join_meshes(context, source, target):
    from .equipment_weights import _bind, source_rig
    from .native_binding_contract import model_root
    from .vehicle_io import RIGID_MOD_KEY, SKIN_MOD_KEY
    rig = source_rig(target) or source_rig(source)
    if target.data.users > 1:
        target.data = target.data.copy()
    hidden, selectable = target.hide_get(), target.hide_select
    target.hide_set(False)
    target.hide_select = False
    source.hide_set(False)
    source.hide_select = False
    children = [(child, child.matrix_world.copy()) for child in source.children]
    try:
        with context.temp_override(object=target, active_object=target,
                selected_objects=[target, source], selected_editable_objects=[target, source]):
            bpy.ops.object.join()
        for child, world in children:
            child.parent, child.parent_type, child.parent_bone = target, 'OBJECT', ''
            child.matrix_parent_inverse = target.matrix_world.inverted()
            child.matrix_world = world
        if rig is not None:
            modifier = _bind(target, rig, model_root(target))
            # A rigid target can now contain equipment on another bone. Write
            # the combined named weights instead of exporting it as one rigid part.
            target['gem2_has_skin'] = True
            target[SKIN_MOD_KEY] = modifier.name
            if RIGID_MOD_KEY in target:
                del target[RIGID_MOD_KEY]
    finally:
        target.hide_set(hidden)
        target.hide_select = selectable
    return target


def join_equipment(context, source, target):
    from .equipment_weights import source_rig, transfer_equipment_weights
    from .native_lod import assign_lod, lod_level, lod_objects
    if source is None or target is None or source is target or source.type != 'MESH' or target.type != 'MESH':
        raise ValueError(_('gear.choose_skin'))
    source_lods, target_lods = lod_objects(source), lod_objects(target)
    levels = sorted({lod_level(obj) for obj in source_lods + target_lods})
    source_by_level = {lod_level(obj): obj for obj in source_lods}
    target_by_level = {lod_level(obj): obj for obj in target_lods}

    def at_level(main, lows, level):
        previous = [value for value in lows if value <= level]
        return lows[max(previous)] if previous else main

    with _rest_frames(context, [source, target, *source_lods, *target_lods]):
        rig = source_rig(target)
        if rig is not None:
            bones = set(rig.data.bones.keys())

            def unweighted(obj):
                return not any(entry.weight > 1e-6 and obj.vertex_groups[entry.group].name in bones
                               for vertex in obj.data.vertices for entry in vertex.groups)

            if unweighted(source):
                transfer_equipment_weights(context, target, source)
            for low in source_lods:
                if unweighted(low):
                    transfer_equipment_weights(context, source, low)
        # Sample every fallback before changing any level. Otherwise a missing
        # level can accidentally copy equipment already joined into the main.
        jobs = []
        for level in levels:
            gear = _copy_mesh(at_level(source, source_by_level, level), source.name + '_join_lod' + str(level))
            skin = target_by_level.get(level)
            if skin is None:
                skin = _copy_mesh(at_level(target, target_by_level, level), target.name + '_lod' + str(level))
                assign_lod(target, skin, level)
                skin.hide_set(True)
            jobs.append((gear, skin))
        for gear, skin in jobs:
            _join_meshes(context, gear, skin)
        for obj in source_lods:
            for child in list(obj.children):
                world = child.matrix_world.copy()
                child.parent = target
                child.matrix_world = world
            bpy.data.objects.remove(obj, do_unlink=True)
        _join_meshes(context, source, target)
    bpy.ops.object.select_all(action='DESELECT')
    target.hide_set(False)
    target.select_set(True)
    context.view_layer.objects.active = target
    return target


class GEM2_OT_InvertGear(bpy.types.Operator):
    bl_idname = 'gem2.skins_invert_gear'
    bl_label = _rna('gear.mirror')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'MESH' and context.mode == 'OBJECT'

    def execute(self, context):
        settings = context.scene.gem2_gear
        mirror_equipment(context.object, axis=settings.invert_axis, space=settings.invert_space)
        return {'FINISHED'}


class GEM2_OT_AttachToSkin(bpy.types.Operator):
    bl_idname = 'gem2.skins_attach_to_skin'
    bl_label = _rna('gear.join')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'MESH' and context.mode == 'OBJECT'

    def execute(self, context):
        try:
            join_equipment(context, context.object, context.scene.gem2_gear.target_skin)
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES = (GEM2_OT_InvertGear, GEM2_OT_AttachToSkin)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
