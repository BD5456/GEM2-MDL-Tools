import bpy

# Blender 5.2 native FBX importer (File > Import > FBX, not Legacy).
# Source axes and bone orientation are handled by the native importer.
# No character path is stored; do not import animation or subdivide the mesh.
op = bpy.context.active_operator
op.global_scale = 1.0
op.mtl_name_collision_mode = 'MAKE_UNIQUE'
op.import_colors = 'SRGB'
op.use_custom_normals = True
op.use_custom_props = True
op.use_custom_props_enum_as_string = True
op.import_subdivision = False
op.ignore_leaf_bones = False
op.validate_meshes = True
op.use_anim = False
op.anim_offset = 1.0
