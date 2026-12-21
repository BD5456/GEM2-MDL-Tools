"""Author LOD meshes and attach their emitted PLYs to actual MDL view families."""
import os

import bpy

from .i18n import _, _rna


def lod_level(obj):
    link = getattr(obj, 'gem2_lod', None)
    return int(link.level if link is not None and link.level else obj.get('gem2_lod_index', 0))


def is_lod(obj):
    return obj.type == 'MESH' and lod_level(obj) > 0


def lod_source(obj):
    link = getattr(obj, 'gem2_lod', None)
    if link is not None and link.source is not None:
        return link.source
    return bpy.data.objects.get(str(obj.get('gem2_lod_source') or ''))


def lod_objects(source):
    return sorted((obj for obj in bpy.context.scene.objects if is_lod(obj) and lod_source(obj) is source),
                  key=lambda obj: (lod_level(obj), obj.name))


def assign_lod(source, obj, level):
    if source is obj or source is None or obj is None or source.type != 'MESH' or obj.type != 'MESH':
        raise ValueError(_('lod.choose_source'))
    world = obj.matrix_world.copy()
    obj.parent = source
    obj.parent_type = 'OBJECT'
    obj.matrix_parent_inverse = source.matrix_world.inverted()
    obj.matrix_world = world
    rig = source.find_armature()
    if rig is not None and obj.find_armature() is not rig:
        for modifier in list(obj.modifiers):
            if modifier.type == 'ARMATURE':
                obj.modifiers.remove(modifier)
        modifier = obj.modifiers.new('Armature', 'ARMATURE')
        modifier.object = rig
    if rig is not None and not obj.vertex_groups:
        from .equipment_weights import transfer_equipment_weights
        transfer_equipment_weights(bpy.context, source, obj)
    obj.gem2_lod.source, obj.gem2_lod.level = source, int(level)
    obj.hide_render = True
    return obj


def create_lods(source, levels=(1, 2, 3)):
    if source is None or source.type != 'MESH' or is_lod(source):
        raise ValueError(_('lod.choose_source'))
    existing = {lod_level(obj) for obj in lod_objects(source)}
    created = []
    for level in levels:
        if level in existing:
            continue
        obj = source.copy()
        obj.data = source.data.copy()
        obj.name = source.name + '_lod' + str(level)
        for collection in source.users_collection or [bpy.context.scene.collection]:
            collection.objects.link(obj)
        obj.matrix_world = source.matrix_world.copy()
        assign_lod(source, obj, level)
        obj.hide_set(True)
        created.append(obj)
    return created


def clear_lod(obj):
    source = lod_source(obj)
    world = obj.matrix_world.copy()
    if source is not None and obj.parent is source:
        obj.parent = source.parent
        obj.parent_type = source.parent_type
        obj.parent_bone = source.parent_bone
        obj.matrix_parent_inverse = source.matrix_parent_inverse.copy()
        obj.matrix_world = world
    obj.gem2_lod.source, obj.gem2_lod.level = None, 0
    for name in ('gem2_lod_source', 'gem2_lod_index', 'gem2_lod_simplified'):
        if name in obj:
            del obj[name]
    obj.hide_render = False
    obj.hide_set(False)


def simplify_lods(context, source, ratios=None):
    if source is None or source.type != 'MESH':
        raise ValueError(_('lod.choose_source'))
    ratios = ratios or {1: .5, 2: .25, 3: .125}
    objects = lod_objects(source)
    for obj in objects:
        hidden = obj.hide_get()
        obj.hide_set(False)
        try:
            with context.temp_override(object=obj, active_object=obj,
                    selected_objects=[obj], selected_editable_objects=[obj]):
                if obj.data.shape_keys is not None:
                    bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
                modifier = obj.modifiers.new('GEM2 LOD Decimate', 'DECIMATE')
                modifier.ratio = ratios[lod_level(obj)]
                # Simplify rest geometry before the Armature preview, retaining
                # named groups instead of baking the current animation pose.
                while obj.modifiers.find(modifier.name) > 0:
                    bpy.ops.object.modifier_move_up(modifier=modifier.name)
                bpy.ops.object.modifier_apply(modifier=modifier.name)
        finally:
            obj.hide_set(hidden)
    return len(objects)


def with_lods(meshes):
    return list(dict.fromkeys(obj for mesh in meshes for obj in (mesh, *lod_objects(mesh))))


def export_generic_lods(context, mdl_path, meshes, entity, armature, skin_world,
                        main_files, *, record_limit=65535, material_mode='AUTO',
                        copy_textures=True, recoveries=None):
    """Use the ordinary mesh writer for each assembled, authored LOD level."""
    from . import multipart_export as writer
    from .gem2_export import _infer_material_alpha_mode, _stage_material_textures
    from .mdl_resources import read_resource_document
    from .mdl_structure import render_view_instances
    from .mtl_io import export_mtl, material_blend_mode, material_wants_bump
    from .source_materials import prepare_source_normals, write_material_metadata
    from .texture_export import material_uv_triangles

    links = {source: {lod_level(obj): obj for obj in lod_objects(source)} for source in meshes}
    levels = sorted({level for entries in links.values() for level in entries})
    if not levels:
        return []
    directory = os.path.dirname(mdl_path)
    material_names = {name.casefold() for name in os.listdir(directory)
                      if name.casefold().endswith('.mtl')}
    output = {}
    for level in range(1, max(levels) + 1):
        chosen = [entries[max(available)] if (available := [value for value in entries if value <= level])
                  else source for source, entries in links.items()]
        stem = entity + '_lod' + str(level)
        with writer.temporary_merged_model(context, chosen, stem, armature=armature) as (merged, rig, materials, _names):
            # Generated lower-level MTLs need their own names even when an
            # imported/custom LOD material has the main part's manual filename.
            for index, material in enumerate(materials):
                base = writer._ascii_component(stem, 'model', max_length=40) + '_mat_%03d' % index
                filename, ordinal = base + '.mtl', 2
                while filename.casefold() in material_names:
                    filename = base + '_%d.mtl' % ordinal
                    ordinal += 1
                material_names.add(filename.casefold())
                material[writer._GENERATED_MTL_NAME_KEY] = filename
                material['gem2_export_mtl_name'] = filename
            requested = {material.name for material in materials if material_mode == 'BUMP'
                         or (material_mode == 'AUTO' and material_wants_bump(material))}
            if copy_textures:
                prepare_source_normals(merged, owners=chosen, eligible_materials=requested,
                                       temporary_token=merged[writer._TEMP_TOKEN_KEY])
            data = writer.build_export_data(merged, rig, skin_world=skin_world, bump_mats=requested)
            bump = set(data.get('bump_mats') or ())
            refs = _stage_material_textures(directory, materials, bump, mesh=merged.data,
                                           preserve_native=material_mode != 'SIMPLE') if copy_textures else {}
            unstaged_uvs = material_uv_triangles(merged.data) if not copy_textures else {}
            modes = {}
            for material in materials:
                key = writer._material_key(material)
                inferred = refs.get(key, {}).get('_gem2_blend_mode')
                if not copy_textures:
                    image = writer._material_diffuse_image(material)
                    if image is not None:
                        inferred, _profile, _known = _infer_material_alpha_mode(
                            material, image, {}, uv_triangles=unstaged_uvs.get(key))
                modes[key] = material_blend_mode(material, inferred)
                texture_refs = writer._stage_flat_diffuse(directory, material, refs.get(key) if copy_textures else None)
                export_mtl(os.path.join(directory, writer._material_filename(material)), material,
                           'BUMP' if material.name in bump else 'SIMPLE', texture_names=texture_refs,
                           alpha_mode=modes[key], preserve_native=material_mode != 'SIMPLE')
            data['alpha_modes'] = modes
            write_material_metadata(directory, materials, chosen, mtl_filename=writer._material_filename)
            output[level] = []
            payloads = writer.partition_export_data(data, record_limit)
            if recoveries is not None:
                recoveries.extend(row for row in data['export_recovery']
                                  if row.get('route_recovery') == 'skin_draw_split')
            for index, payload in enumerate(payloads):
                name = stem + ('_split%02d' % index if index else '') + '.ply'
                writer.write_ply_payload(os.path.join(directory, name), payload, data['has_skin'], data['skin_names'])
                output[level].append(name)
    text, encoding = read_resource_document(mdl_path)
    slots = [instances[0] for name in main_files if (instances := render_view_instances(text, name))]
    count = max(len(slots), *(len(names) for names in output.values()))
    edits = []
    for index in range(count):
        values = ['{VolumeView "' + main_files[index] + '"}' if index < len(main_files) else '{Off}']
        values.extend('{VolumeView "' + names[index] + '"}' if index < len(names) else '{Off}'
                      for names in output.values())
        block = '{LODView\n' + '\n'.join(values) + '\n}'
        if index < len(slots):
            owner, _view, family = slots[index]
            edits.append((family['start'], family['end'], block))
        else:
            owner = slots[0][0]
            edits.append((owner['end'] - 1, owner['end'] - 1, '\n' + block + '\n'))
    for start, end, block in sorted(edits, reverse=True):
        text = text[:start] + block + text[end:]
    with open(writer._filesystem_path(mdl_path), 'wb') as handle:
        handle.write(text.encode(encoding))
    return [name for names in output.values() for name in names]


def apply_authored_lods(text, root, armature, plan, meshes, references=None,
                        render_families=None, *, record_limit=65535, material_mode='AUTO',
                        copy_textures=True, highest_only=False):
    """Replace chosen LOD slots; keep other native slots and independent parts."""
    if highest_only or not any(lod_objects(obj) for obj in meshes):
        return text
    from .engine_text import command
    from .mdl_resources import normalized_read_reference
    from .mdl_structure import bone_blocks, bone_header, render_view_instances
    from .native_binding_contract import mesh_bone
    from .native_part_export import allocate_material_variants, rebuild_part
    from .native_rig_contract import export_frames

    references, render_families = references or {}, render_families or {}
    worlds = export_frames(armature)[0]
    allocate_material_variants(with_lods(meshes), plan.allocation)
    edits, consumed, owners = [], set(), set()
    newline = '\r\n' if '\r\n' in text else '\n'
    for source in meshes:
        if source.type != 'MESH':
            continue
        bone = mesh_bone(source, armature)
        original = normalized_read_reference(str(source.get('gem2_vehicle_ply_file') or '')).casefold()
        main = render_families.get(source) or [references.get(source, {}).get(original, original)]
        slots = []
        for reference in main:
            matches = [(owner, view, family) for owner, view, family in render_view_instances(text, reference)
                       if bone_header(text, owner)[0] == bone and family['start'] not in consumed]
            if matches:
                slots.append(matches[0])
                consumed.add(matches[0][2]['start'])
        authored = lod_objects(source)
        if not authored or not slots:
            continue
        levels = {}
        for obj in authored:
            levels.setdefault(lod_level(obj), []).extend(rebuild_part(obj, root, armature, worlds, plan,
                record_limit=record_limit, material_mode=material_mode, copy_textures=copy_textures,
                attachment_bone=bone))
        count = max(len(slots), *(len(values) for values in levels.values()))
        owners.add(bone)
        for index in range(count):
            replacements = {level: ('{VolumeView "' + values[index] + '"}'
                                   if index < len(values) else '{Off}')
                            for level, values in levels.items()}
            if index < len(slots):
                owner, view, family = slots[index]
                if command(family) == 'lodview':
                    items = [child for child in family['children']
                             if command(child) in {'volumeview', 'off', 'spriteview'}]
                    value = text[family['start']:family['end']]
                    additions, changes = [], []
                    for level in range(max(replacements) + 1):
                        if level < len(items):
                            if level in replacements:
                                item = items[level]
                                changes.append((item['start'] - family['start'],
                                                item['end'] - family['start'], replacements[level]))
                        else:
                            additions.append(replacements.get(level, '{Off}'))
                    if additions:
                        changes.append((len(value) - 1, len(value) - 1,
                                        newline + newline.join(additions) + newline))
                    for start, end, replacement in sorted(changes, reverse=True):
                        value = value[:start] + replacement + value[end:]
                else:
                    values = [text[view['start']:view['end']]]
                    values.extend(replacements.get(level, '{Off}') for level in range(1, max(replacements) + 1))
                    value = '{LODView' + newline + newline.join(values) + newline + '}'
                edits.append((family['start'], family['end'], value))
            else:
                owner = slots[0][0]
                values = ['{Off}'] + [replacements.get(level, '{Off}')
                                     for level in range(1, max(replacements) + 1)]
                value = '{LODView' + newline + newline.join(values) + newline + '}'
                edits.append((owner['end'] - 1, owner['end'] - 1, newline + value + newline))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    # Native discovery gives direct views priority over LODView families.
    # Match their form when only one of several parts received new low LODs.
    edits = []
    for owner in bone_blocks(text):
        if bone_header(text, owner)[0] in owners:
            edits.extend((child['start'], child['end'], '{LODView ' + text[child['start']:child['end']] + '}')
                         for child in owner['children'] if command(child) == 'volumeview')
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    return text


class GEM2_LodLink(bpy.types.PropertyGroup):
    source: bpy.props.PointerProperty(type=bpy.types.Object)
    level: bpy.props.IntProperty(default=0, min=0, max=3)


class GEM2_LodSettings(bpy.types.PropertyGroup):
    source: bpy.props.PointerProperty(name=_rna('lod.source'), type=bpy.types.Object,
        poll=lambda self, obj: obj.type == 'MESH' and not is_lod(obj))
    level: bpy.props.EnumProperty(name=_rna('lod.level'), items=[(str(i), str(i), '') for i in (1, 2, 3)])
    ratio1: bpy.props.FloatProperty(name='LOD 1', default=.5, min=.01, max=1., subtype='FACTOR')
    ratio2: bpy.props.FloatProperty(name='LOD 2', default=.25, min=.01, max=1., subtype='FACTOR')
    ratio3: bpy.props.FloatProperty(name='LOD 3', default=.125, min=.01, max=1., subtype='FACTOR')


class GEM2_OT_LodCreate(bpy.types.Operator):
    bl_idname = 'gem2.skins_lod_create'
    bl_label = _rna('lod.create')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = context.scene.gem2_lod.source or context.object
        try:
            create_lods(source)
            context.scene.gem2_lod.source = source
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class GEM2_OT_LodAssign(bpy.types.Operator):
    bl_idname = 'gem2.skins_lod_assign'
    bl_label = _rna('lod.assign')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = context.scene.gem2_lod
        try:
            assign_lod(settings.source, context.object, int(settings.level))
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class GEM2_OT_LodClear(bpy.types.Operator):
    bl_idname = 'gem2.skins_lod_clear'
    bl_label = _rna('lod.clear')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.object is not None and is_lod(context.object)

    def execute(self, context):
        clear_lod(context.object)
        return {'FINISHED'}


class GEM2_OT_LodSimplify(bpy.types.Operator):
    bl_idname = 'gem2.skins_lod_simplify'
    bl_label = _rna('lod.simplify')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = context.scene.gem2_lod
        try:
            simplify_lods(context, settings.source, {i: getattr(settings, 'ratio' + str(i)) for i in (1, 2, 3)})
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class GEM2_OT_LodSelect(bpy.types.Operator):
    bl_idname = 'gem2.skins_lod_select'
    bl_label = _rna('parts.select')
    object_name: bpy.props.StringProperty()

    def execute(self, context):
        obj = bpy.data.objects[self.object_name]
        bpy.ops.object.select_all(action='DESELECT')
        obj.hide_viewport = False
        obj.hide_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}


class GEM2_OT_LodVisibility(bpy.types.Operator):
    bl_idname = 'gem2.skins_lod_visibility'
    bl_label = _rna('lod.visibility')
    bl_options = {'REGISTER', 'UNDO'}
    object_name: bpy.props.StringProperty()

    def execute(self, context):
        obj = bpy.data.objects[self.object_name]
        hidden = obj.hide_get() or obj.hide_viewport
        obj.hide_viewport = False
        obj.hide_set(not hidden)
        return {'FINISHED'}


class GEM2_PT_Lod(bpy.types.Panel):
    bl_label = _rna('lod.panel')
    bl_idname = 'GEM2_PT_native_lod'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 34

    def draw(self, context):
        layout, settings = self.layout, context.scene.gem2_lod
        layout.prop(settings, 'source')
        layout.operator('gem2.skins_lod_create')
        for name in ('ratio1', 'ratio2', 'ratio3'):
            layout.prop(settings, name, slider=True)
        layout.operator('gem2.skins_lod_simplify')
        layout.separator()
        layout.prop(settings, 'level')
        row = layout.row(align=True)
        row.operator('gem2.skins_lod_assign')
        row.operator('gem2.skins_lod_clear')
        if settings.source is not None:
            for obj in lod_objects(settings.source):
                row = layout.row(align=True)
                row.label(text='LOD %d: %s' % (lod_level(obj), obj.name))
                row.operator('gem2.skins_lod_visibility', text='',
                    icon='HIDE_ON' if obj.hide_get() or obj.hide_viewport else 'HIDE_OFF').object_name = obj.name
                row.operator('gem2.skins_lod_select', text='', icon='RESTRICT_SELECT_OFF').object_name = obj.name


CLASSES = (GEM2_LodLink, GEM2_LodSettings, GEM2_OT_LodCreate, GEM2_OT_LodAssign,
           GEM2_OT_LodClear, GEM2_OT_LodSimplify, GEM2_OT_LodSelect, GEM2_OT_LodVisibility, GEM2_PT_Lod)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.gem2_lod = bpy.props.PointerProperty(type=GEM2_LodLink)
    bpy.types.Scene.gem2_lod = bpy.props.PointerProperty(type=GEM2_LodSettings)


def unregister():
    del bpy.types.Scene.gem2_lod
    del bpy.types.Object.gem2_lod
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
