import bpy

# HS2 -> GOH. Keep source axes, weights, normals and native bone identities.
# No filepath is stored: this is shared safely between different characters.
op = bpy.context.active_operator
op.use_manual_orientation = False
op.axis_forward = '-Z'
op.axis_up = 'Y'
op.global_scale = 1.0
op.bake_space_transform = False
op.use_custom_normals = True
op.colors_type = 'SRGB'
op.use_image_search = True
op.use_alpha_decals = False
op.decal_offset = 0.0
op.use_anim = False
op.anim_offset = 1.0
op.use_subsurf = False
op.use_custom_props = True
op.use_custom_props_enum_as_string = True
op.ignore_leaf_bones = False
op.force_connect_children = False
op.automatic_bone_orientation = False
op.primary_bone_axis = 'Y'
op.secondary_bone_axis = 'X'
op.use_prepost_rot = True
op.mtl_name_collision_mode = 'MAKE_UNIQUE'
