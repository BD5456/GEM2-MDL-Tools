"""Bind equipment and transfer chosen bone weights with relative factors."""
import bpy

from .i18n import _, _rna, _load_locale, _locale_text


def source_rig(source):
    from .native_binding_contract import model_root, resolve_root_armature
    if source is None:
        return None
    if source.type == 'ARMATURE':
        return source
    rig = source.find_armature()
    root = model_root(source)
    return rig or (resolve_root_armature(root) if root is not None else None)


def _bind(target, rig, root):
    from .native_binding_contract import model_root
    world = target.matrix_world.copy()
    parent_rig = target.parent
    while parent_rig is not None and parent_rig.type != 'ARMATURE':
        parent_rig = parent_rig.parent
    if (target.parent is None or target.parent_type == 'BONE'
            or model_root(target) is not root
            or (parent_rig is not None and parent_rig is not rig)
            or (root is None and parent_rig is None)):
        target.parent = root or rig
        target.parent_type = 'OBJECT'
        target.parent_bone = ''
        target.matrix_parent_inverse = target.parent.matrix_world.inverted()
        target.matrix_world = world
    modifier = None
    for current in list(target.modifiers):
        if current.type == 'ARMATURE':
            if current.object is rig and modifier is None:
                modifier = current
            else:
                target.modifiers.remove(current)
    modifier = modifier or target.modifiers.new('Armature', 'ARMATURE')
    modifier.object = rig
    modifier.use_vertex_groups = True
    modifier.use_bone_envelopes = False
    return modifier


def _write_weights(target, rows, bones):
    # Blender 5.2 shares named groups and weights with Mesh data. Give this
    # equipment its own data when another object uses the same mesh.
    if target.data.users > 1:
        target.data = target.data.copy()
    indices = list(range(len(target.data.vertices)))
    for group in target.vertex_groups:
        if group.name in bones:
            group.remove(indices)
    names = {name for row in rows for name in row}
    groups = {name: target.vertex_groups.get(name) or target.vertex_groups.new(name=name) for name in names}
    for index, row in enumerate(rows):
        for name, weight in row.items():
            groups[name].add([index], weight, 'REPLACE')
    target.data.update()


def bind_to_bone(context, target, rig, bone, *, root=None):
    from .native_rig_contract import live_bone_name
    from .vehicle_io import RIGID_MOD_KEY, SKIN_MOD_KEY
    bone = live_bone_name(rig, bone)
    if bone not in rig.data.bones:
        raise ValueError(_('parts.choose_bone'))
    modifier = _bind(target, rig, root)
    _write_weights(target, [{bone: 1.0} for _vertex in target.data.vertices], set(rig.data.bones.keys()))
    target['gem2_has_skin'] = False
    target['gem2_vehicle_bone'] = bone
    target[RIGID_MOD_KEY] = modifier.name
    if SKIN_MOD_KEY in target:
        del target[SKIN_MOD_KEY]
    context.view_layer.update()
    return target


def transfer_equipment_weights(context, source, target, factors=None, *,
                               mapping='POLYINTERP_NEAREST', max_distance=0., limit_two=True):
    from .native_binding_contract import model_root, mesh_bone
    from .native_rig_contract import live_bone_name
    from .vehicle_io import RIGID_MOD_KEY, SKIN_MOD_KEY
    from .weight_transfer import _bone_rows, _scratch_mesh
    if source is None or target is None or source is target or source.type != 'MESH' or target.type != 'MESH':
        raise ValueError(_('weights.transfer.err.meshes'))
    rig = source_rig(source)
    if rig is None:
        raise ValueError(_('weights.transfer.err.rig'))
    bones = set(rig.data.bones.keys())
    names = [group.name for group in source.vertex_groups if group.name in bones]
    factors = ({name: 1.0 for name in names} if factors is None else
               {live_bone_name(rig, name): float(value) for name, value in factors.items()})
    factors = {name: value for name, value in factors.items() if name in bones and value > 0}
    if not factors:
        raise ValueError(_('gear.choose_weights'))
    modifier = _bind(target, rig, model_root(source))
    pose = rig.data.pose_position
    rig.data.pose_position = 'REST'
    context.view_layer.update()
    scratch = []
    try:
        src = _scratch_mesh(context, source, names, _bone_rows(source, bones))
        scratch.append(src)
        dst = _scratch_mesh(context, target, names)
        scratch.append(dst)
        transfer = dst.modifiers.new('Equipment weights', 'DATA_TRANSFER')
        transfer.object = src
        transfer.use_vert_data = True
        transfer.data_types_verts = {'VGROUP_WEIGHTS'}
        transfer.vert_mapping = mapping
        transfer.layers_vgroup_select_src = 'ALL'
        transfer.layers_vgroup_select_dst = 'NAME'
        transfer.mix_mode = 'REPLACE'
        transfer.use_object_transform = False
        transfer.use_max_distance = max_distance > 0 and mapping != 'TOPOLOGY'
        if transfer.use_max_distance:
            transfer.max_distance = max_distance
        with context.temp_override(object=dst, active_object=dst,
                selected_objects=[dst], selected_editable_objects=[dst]):
            bpy.ops.object.modifier_apply(modifier=transfer.name)
        mapped = _bone_rows(dst, bones)
    finally:
        for obj in scratch:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(data)
        rig.data.pose_position = pose
        context.view_layer.update()
    fallback = next(iter(factors))
    rows, filled = [], 0
    for row in mapped:
        selected = sorted(((name, weight * factors[name]) for name, weight in row.items() if name in factors),
                          key=lambda pair: (-pair[1], pair[0]))
        if limit_two:
            selected = selected[:2]
        total = sum(weight for _name, weight in selected)
        if total > 1e-6:
            rows.append({name: weight / total for name, weight in selected})
        else:
            rows.append({fallback: 1.0})
            filled += 1
    _write_weights(target, rows, bones)
    if RIGID_MOD_KEY in target:
        del target[RIGID_MOD_KEY]
    target[SKIN_MOD_KEY] = modifier.name
    target['gem2_has_skin'] = True
    target['gem2_vehicle_bone'] = mesh_bone(source, rig)
    return {'vertices': len(rows), 'groups': len({name for row in rows for name in row}),
            'fallback_vertices': filled}


class GEM2_GearWeightBone(bpy.types.PropertyGroup):
    bone: bpy.props.StringProperty(name=_rna('gear.bone'))
    factor: bpy.props.FloatProperty(name=_rna('gear.factor'), default=1., min=0., soft_max=2.)


class GEM2_GearSettings(bpy.types.PropertyGroup):
    source: bpy.props.PointerProperty(name=_rna('weights.transfer.source'), type=bpy.types.Object,
                                     poll=lambda self, obj: obj.type == 'MESH')
    armature: bpy.props.PointerProperty(name=_rna('gear.armature'), type=bpy.types.Object,
                                       poll=lambda self, obj: obj.type == 'ARMATURE')
    bone: bpy.props.StringProperty(name=_rna('gear.bone'))
    weight_bones: bpy.props.CollectionProperty(type=GEM2_GearWeightBone)
    active_index: bpy.props.IntProperty(default=0)
    mapping: bpy.props.EnumProperty(name=_rna('weights.transfer.mapping'),
        items=[('POLYINTERP_NEAREST', _rna('weights.map.face'), ''),
               ('NEAREST', _rna('weights.map.vertex'), ''), ('TOPOLOGY', _rna('weights.map.topology'), '')])
    max_distance: bpy.props.FloatProperty(name=_rna('gear.distance'), default=0., min=0., subtype='DISTANCE')
    limit_two: bpy.props.BoolProperty(name=_rna('weights.transfer.limit'), default=True)
    invert_axis: bpy.props.EnumProperty(name=_rna('gear.axis'),
        items=[(axis, axis, '') for axis in ('X', 'Y', 'Z')], default='X')
    invert_space: bpy.props.EnumProperty(name=_rna('gear.space'),
        items=[('LOCAL', _rna('gear.local'), ''), ('GLOBAL', _rna('gear.world'), '')])
    target_skin: bpy.props.PointerProperty(name=_rna('gear.target_skin'), type=bpy.types.Object,
                                          poll=lambda self, obj: obj.type == 'MESH')


def settings_rig(settings):
    return source_rig(settings.source) or settings.armature


class GEM2_UL_GearWeights(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        rig = settings_rig(data)
        if rig is not None:
            layout.prop_search(item, 'bone', rig.data, 'bones', text='')
        else:
            layout.prop(item, 'bone', text='')
        layout.prop(item, 'factor', text='', slider=True)


class GEM2_OT_GearWeightAdd(bpy.types.Operator):
    bl_idname = 'gem2.skins_gear_weight_add'
    bl_label = _rna('gear.add')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = context.scene.gem2_gear
        rig = settings_rig(settings)
        used = {item.bone for item in settings.weight_bones}
        entry = settings.weight_bones.add()
        entry.bone = next((bone.name for bone in rig.data.bones if bone.name not in used), '') if rig else ''
        settings.active_index = len(settings.weight_bones) - 1
        return {'FINISHED'}


class GEM2_OT_GearWeightRemove(bpy.types.Operator):
    bl_idname = 'gem2.skins_gear_weight_remove'
    bl_label = _rna('gear.remove')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = context.scene.gem2_gear
        if settings.weight_bones:
            settings.weight_bones.remove(settings.active_index)
            settings.active_index = max(0, min(settings.active_index, len(settings.weight_bones) - 1))
        return {'FINISHED'}


class GEM2_OT_GearTransfer(bpy.types.Operator):
    bl_idname = 'gem2.skins_attach_gear_transfer'
    bl_label = _rna('gear.transfer')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'MESH' and context.mode == 'OBJECT'

    def execute(self, context):
        settings = context.scene.gem2_gear
        factors = {entry.bone: entry.factor for entry in settings.weight_bones} or None
        try:
            result = transfer_equipment_weights(context, settings.source, context.object, factors,
                mapping=settings.mapping, max_distance=settings.max_distance, limit_two=settings.limit_two)
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, _('gear.done', vertices=result['vertices'], fallback=result['fallback_vertices']))
        return {'FINISHED'}


class GEM2_OT_GearBind(bpy.types.Operator):
    bl_idname = 'gem2.skins_attach_gear'
    bl_label = _rna('gear.bind')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == 'MESH' and context.mode == 'OBJECT'

    def execute(self, context):
        from .native_binding_contract import model_root
        settings = context.scene.gem2_gear
        rig = settings_rig(settings)
        if rig is None:
            self.report({'ERROR'}, _('weights.transfer.err.rig'))
            return {'CANCELLED'}
        try:
            bind_to_bone(context, context.object, rig, settings.bone,
                         root=model_root(settings.source or rig))
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class GEM2_PT_EquipmentWeights(bpy.types.Panel):
    bl_label = _rna('gear.panel')
    bl_idname = 'GEM2_PT_equipment_weights'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_order = 12
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout, settings = self.layout, context.scene.gem2_gear
        layout.prop(settings, 'source')
        layout.prop(settings, 'armature')
        row = layout.row()
        rig = settings_rig(settings)
        if rig is not None:
            row.prop_search(settings, 'bone', rig.data, 'bones')
        else:
            row.prop(settings, 'bone')
        layout.operator('gem2.skins_attach_gear')
        layout.separator()
        row = layout.row()
        row.template_list('GEM2_UL_GearWeights', '', settings, 'weight_bones', settings, 'active_index', rows=4)
        buttons = row.column(align=True)
        buttons.operator('gem2.skins_gear_weight_add', text='', icon='ADD')
        buttons.operator('gem2.skins_gear_weight_remove', text='', icon='REMOVE')
        layout.label(text=_('gear.empty_all'))
        layout.prop(settings, 'mapping')
        layout.prop(settings, 'max_distance')
        layout.prop(settings, 'limit_two')
        layout.operator('gem2.skins_attach_gear_transfer')
        layout.separator()
        row = layout.row(align=True)
        row.prop(settings, 'invert_axis')
        row.prop(settings, 'invert_space')
        layout.operator('gem2.skins_invert_gear')
        layout.prop(settings, 'target_skin')
        layout.operator('gem2.skins_attach_to_skin')


CLASSES = (GEM2_GearWeightBone, GEM2_GearSettings, GEM2_UL_GearWeights,
           GEM2_OT_GearWeightAdd, GEM2_OT_GearWeightRemove, GEM2_OT_GearTransfer,
           GEM2_OT_GearBind, GEM2_PT_EquipmentWeights)


def unregister_runtime():
    try:
        bpy.app.translations.unregister(__name__)
    except (RuntimeError, ValueError):
        pass


def register():
    unregister_runtime()
    locales = {'en_US': 'en', 'en_GB': 'en', 'zh_HANS': 'zh', 'zh_CN': 'zh', 'ru_RU': 'ru', 'uk_UA': 'uk'}
    english = _load_locale('en')
    prefixes = ('gear.', 'lod.', 'preview.', 'mdl_only.', 'weights.transfer.', 'weights.map.')
    bpy.app.translations.register(__name__, {
        locale: {('*', text): _locale_text(key, language) for key, text in english.items()
                 if key.startswith(prefixes)} for locale, language in locales.items()})
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gem2_gear = bpy.props.PointerProperty(type=GEM2_GearSettings)


def unregister():
    unregister_runtime()
    del bpy.types.Scene.gem2_gear
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
