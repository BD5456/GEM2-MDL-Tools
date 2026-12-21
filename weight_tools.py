"""Export-aligned weight diagnostics and explicit, reversible smoothing."""
import math

import bpy

from .i18n import _
from .multipart_export import resolve_shared_armature
from .weight_transfer import transfer_weights

EPSILON = 1e-6  # Same cutoff as multipart_export._normalize_vertex_groups.


def _mesh_armature(obj):
    if obj is None or obj.type != 'MESH':
        raise ValueError(_('weights.err.mesh'))
    arm = resolve_shared_armature([obj])
    if arm is None:
        raise ValueError(_('weights.err.armature'))
    return arm


def inspect_weights(obj):
    arm = _mesh_armature(obj)
    if obj.mode == 'EDIT':
        obj.update_from_editmode()
    bones = set(arm.data.bones.keys())
    names = {group.index: group.name for group in obj.vertex_groups}
    used = {index for poly in obj.data.polygons for index in poly.vertices}
    unweighted, over, invalid = [], [], []
    unknown = set()
    worst_loss = 0.0
    for vertex in obj.data.vertices:
        valid = []
        bad = False
        for item in vertex.groups:
            if item.weight <= EPSILON:
                continue
            name = names.get(item.group)
            if not math.isfinite(item.weight) or name not in bones:
                bad = True
                unknown.add(name or str(item.group))
            else:
                valid.append(float(item.weight))
        if bad:
            invalid.append(vertex.index)
        if not valid and vertex.index in used:
            unweighted.append(vertex.index)
        if len(valid) > 2:
            over.append(vertex.index)
            ordered = sorted(valid, reverse=True)
            worst_loss = max(worst_loss, sum(ordered[2:]) / sum(ordered))
    return {'unweighted': unweighted, 'over': over, 'invalid': invalid,
            'unknown_groups': sorted(unknown), 'max_loss': worst_loss,
            'problem': sorted(set(unweighted) | set(over) | set(invalid))}


def select_problem_vertices(obj, indices):
    import bmesh
    if obj.data.users > 1 or obj.library or obj.override_library or obj.data.library:
        raise ValueError(_('weights.err.shared'))
    if obj.mode == 'EDIT' and len(bpy.context.objects_in_mode) > 1:
        raise ValueError(_('weights.err.multi_edit'))
    bpy.context.view_layer.objects.active = obj
    if obj.mode != 'EDIT':
        if obj.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        # Entering Edit Mode affects every selected mesh. This operator only
        # owns the active object's diagnostic indices and vertex selection.
        for other in bpy.context.selected_objects:
            if other != obj:
                other.select_set(False)
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_mode(type='VERT')
    bm = bmesh.from_edit_mesh(obj.data)
    for face in bm.faces:
        face.select_set(False)
    for edge in bm.edges:
        edge.select_set(False)
    wanted = set(indices)
    bm.verts.ensure_lookup_table()
    for vertex in bm.verts:
        vertex.select_set(vertex.index in wanted)
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)


def smooth_weights(obj, factor=.5, repeat=2, all_groups=True, selected_only=True):
    """Average real weights along edges; never edit locked or non-bone groups.

    For all-groups smoothing, normalize only the changed groups to the available
    mass after locked bone groups. Active-group mode never alters other groups.
    The whole edit rolls back on failure and restores the caller's object mode.
    """
    arm = _mesh_armature(obj)
    if obj.data.users > 1 or obj.library or obj.override_library or obj.data.library:
        raise ValueError(_('weights.err.shared'))
    old_mode = obj.mode
    if old_mode not in {'OBJECT', 'EDIT', 'WEIGHT_PAINT'}:
        raise ValueError(_('weights.err.mode'))
    if old_mode == 'EDIT' and len(bpy.context.objects_in_mode) > 1:
        raise ValueError(_('weights.err.multi_edit'))
    bones = set(arm.data.bones.keys())
    groups = [g for g in obj.vertex_groups if g.name in bones and not g.lock_weight]
    if not all_groups:
        active = obj.vertex_groups.active
        groups = [active] if active is not None and active in groups else []
    if not groups:
        raise ValueError(_('weights.err.no_groups'))
    factor = max(0.0, min(1.0, float(factor)))
    repeat = max(1, min(20, int(repeat)))
    ids = {g.index for g in groups}
    locked = {g.index for g in obj.vertex_groups if g.name in bones and g.lock_weight}
    try:
        if old_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        selected = {v.index for v in obj.data.vertices if not v.hide and
                    (not selected_only or v.select)}
        if not selected:
            raise ValueError(_('weights.err.no_vertices'))
        if factor == 0.0:
            return 0, len(groups)
        neighbors = [set() for _ in obj.data.vertices]
        for edge in obj.data.edges:
            a, b = edge.vertices
            neighbors[a].add(b)
            neighbors[b].add(a)
        values = [{item.group: float(item.weight) for item in vertex.groups
                   if item.group in ids} for vertex in obj.data.vertices]
        original = {i: values[i].copy() for i in selected}
        locked_mass = {v.index: sum(item.weight for item in v.groups if item.group in locked)
                       for v in obj.data.vertices if v.index in selected}
        if any(value > 1.0 + EPSILON for value in locked_mass.values()):
            raise ValueError(_('weights.err.locked_sum'))
        for _pass in range(repeat):
            next_values = list(values)
            for i in selected:
                if not neighbors[i]:
                    continue
                keys = set(values[i])
                for j in neighbors[i]:
                    keys.update(values[j])
                updated = {group: (1.0 - factor) * values[i].get(group, 0.0) + factor *
                           sum(values[j].get(group, 0.0) for j in neighbors[i]) / len(neighbors[i])
                           for group in keys}
                total = sum(updated.values())
                if all_groups and total > EPSILON:
                    budget = max(0.0, 1.0 - locked_mass[i])
                    updated = {group: weight * budget / total for group, weight in updated.items()}
                next_values[i] = updated
            values = next_values
        by_index = {group.index: group for group in groups}
        try:
            for i in selected:
                for index in set(original[i]) | set(values[i]):
                    weight = values[i].get(index, 0.0)
                    if weight > 0.0:
                        by_index[index].add([i], weight, 'REPLACE')
                    elif index in original[i]:
                        by_index[index].remove([i])
        except Exception:
            for i in selected:
                for index in set(original[i]) | set(values[i]):
                    if index in original[i]:
                        by_index[index].add([i], original[i][index], 'REPLACE')
                    else:
                        by_index[index].remove([i])
            raise
        obj.data.update()
        return len(selected), len(groups)
    finally:
        if obj.mode != old_mode:
            bpy.ops.object.mode_set(mode=old_mode)


class GEM2_OT_CheckWeights(bpy.types.Operator):
    bl_idname = 'mesh.gem2_check_weights'
    bl_label = _('weights.check.label')
    bl_description = _('weights.check.desc')
    bl_options = {'REGISTER', 'UNDO'}
    select_problems: bpy.props.BoolProperty(name=_('weights.select'), default=True)

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'MESH'

    def execute(self, context):
        try:
            result = inspect_weights(context.object)
            if self.select_problems and result['problem']:
                select_problem_vertices(context.object, result['problem'])
            if not result['problem']:
                self.report({'INFO'}, _('weights.ok'))
            else:
                self.report({'WARNING'}, _('weights.summary',
                    unweighted=len(result['unweighted']), over=len(result['over']),
                    invalid=len(result['invalid']), loss=round(100 * result['max_loss'], 2)))
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_SmoothWeights(bpy.types.Operator):
    bl_idname = 'mesh.gem2_smooth_weights'
    bl_label = _('weights.smooth.label')
    bl_description = _('weights.smooth.desc')
    bl_options = {'REGISTER', 'UNDO'}
    repeat: bpy.props.IntProperty(name=_('weights.repeat'), default=2, min=1, max=20)
    factor: bpy.props.FloatProperty(name=_('weights.factor'), default=.5, min=0.0, max=1.0)
    all_groups: bpy.props.BoolProperty(name=_('weights.all_groups'), default=True)
    selected_only: bpy.props.BoolProperty(name=_('weights.selected_only'), default=True)

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'MESH'

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        try:
            vertices, groups = smooth_weights(context.object, self.factor, self.repeat,
                                              self.all_groups, self.selected_only)
            self.report({'INFO'}, _('weights.smooth.done', vertices=vertices, groups=groups))
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_OT_TransferWeights(bpy.types.Operator):
    bl_idname = 'mesh.gem2_transfer_weights'
    bl_label = _('weights.transfer.label')
    bl_description = _('weights.transfer.desc')
    bl_options = {'REGISTER', 'UNDO'}
    mapping: bpy.props.EnumProperty(
        name=_('weights.transfer.mapping'),
        items=(('POLYINTERP_NEAREST', _('weights.map.face'), ''),
               ('NEAREST', _('weights.map.vertex'), ''),
               ('TOPOLOGY', _('weights.map.topology'), '')),
        default='POLYINTERP_NEAREST')
    max_distance: bpy.props.FloatProperty(name=_('weights.transfer.distance'),
        description=_('weights.transfer.distance.desc'), default=0.05,
        min=0.000001, subtype='DISTANCE')
    limit_two: bpy.props.BoolProperty(name=_('weights.transfer.limit'), default=False)
    selected_only: bpy.props.BoolProperty(name=_('weights.selected_only'), default=False)

    @classmethod
    def poll(cls, context):
        source = getattr(context.scene, 'gem2_weight_source', None)
        target = context.object
        return (context.mode == 'OBJECT' and target is not None and target.type == 'MESH'
                and source is not None and source.type == 'MESH' and source != target)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        self.layout.prop(self, 'mapping')
        row = self.layout.row()
        row.enabled = self.mapping != 'TOPOLOGY'
        row.prop(self, 'max_distance')
        self.layout.prop(self, 'selected_only')
        self.layout.prop(self, 'limit_two')

    def execute(self, context):
        try:
            result = transfer_weights(context, context.scene.gem2_weight_source, context.object,
                                      self.mapping, self.limit_two, self.selected_only, self.max_distance)
            self.report({'INFO'}, _('weights.transfer.done', vertices=result['vertices'], groups=result['groups']))
            if result['reduced']:
                self.report({'WARNING'}, _('weights.transfer.reduced', vertices=result['reduced'],
                                            loss=round(100 * result['max_loss'], 2)))
            return {'FINISHED'}
        except Exception as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class GEM2_PT_WeightTools(bpy.types.Panel):
    bl_label = _('weights.panel')
    bl_idname = 'GEM2_PT_WeightTools'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_order = 11

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'MESH'

    def draw(self, context):
        self.layout.prop(context.scene, 'gem2_weight_source')
        self.layout.operator(GEM2_OT_TransferWeights.bl_idname, icon='MOD_DATA_TRANSFER')
        self.layout.separator()
        self.layout.operator(GEM2_OT_CheckWeights.bl_idname, icon='VIEWZOOM')
        self.layout.operator(GEM2_OT_SmoothWeights.bl_idname, icon='MOD_SMOOTH')
        self.layout.label(text=_('weights.hint'))


CLASSES = (GEM2_OT_CheckWeights, GEM2_OT_SmoothWeights, GEM2_OT_TransferWeights, GEM2_PT_WeightTools)


def _poll_source(_self, obj):
    return obj.type == 'MESH'


def register():
    registered = []
    try:
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            registered.append(cls)
        bpy.types.Scene.gem2_weight_source = bpy.props.PointerProperty(
            name=_('weights.transfer.source'), type=bpy.types.Object, poll=_poll_source)
    except Exception:
        if hasattr(bpy.types.Scene, 'gem2_weight_source'):
            del bpy.types.Scene.gem2_weight_source
        for cls in reversed(registered):
            bpy.utils.unregister_class(cls)
        raise


def unregister():
    if hasattr(bpy.types.Scene, 'gem2_weight_source'):
        del bpy.types.Scene.gem2_weight_source
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
