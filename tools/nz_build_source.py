"""Build a portable NZ native PBR source; optionally exercise the GOH pipeline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

ADDON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADDON.parent))
sys.dont_write_bytecode = True
from gem2_goh_tools import nz_materials as surface


def frame_view(mesh, *, native):
    from mathutils import Vector
    corners = [mesh.matrix_world @ Vector(p) for p in mesh.bound_box]
    center = sum(corners, Vector())/8
    height = max(p.z for p in corners)-min(p.z for p in corners)
    rotation = Vector((0, -1, 0) if native else (1, 0, 0)).to_track_quat('Z', 'Y')
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                space = area.spaces.active
                space.region_3d.view_location = center
                space.region_3d.view_distance = height*1.5
                space.region_3d.view_rotation = rotation
                space.region_3d.view_perspective = 'ORTHO'
                space.overlay.show_overlays = False
                space.shading.type = 'MATERIAL'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recipe', type=Path)
    parser.add_argument('--library', type=Path)
    parser.add_argument('--portable-out', type=Path)
    parser.add_argument('--settings')
    parser.add_argument('--align', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.library:
        import gem2_goh_tools as addon
        from gem2_goh_tools import core
        core._get_settings_file = lambda: str(args.portable_out.parent/'isolated_settings.json')
        core._get_legacy_paths_file = lambda: str(args.portable_out.parent/'isolated_paths.json')
        addon.register()
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete(use_global=False)
        with bpy.data.libraries.load(str(args.library), link=False) as (source, target):
            target.collections = [n for n in source.collections if n.startswith('NZ | GOH aligned')]
        assert len(target.collections) == 1
        result = target.collections[0]
        scene = bpy.context.scene
        scene.collection.children.link(result)
        p = scene.gem2_nz
        p.result = result
        p.mesh = next(o for o in result.objects if o.type == 'MESH' and o.get('gem2_nz_aligned'))
        p.target = next(m.object for m in p.mesh.modifiers if m.type == 'ARMATURE')
        for key, value in json.loads(args.settings).items():
            setattr(p, key, value)
        scene['source_game'] = 'nz'
        scene.view_settings.view_transform = 'Standard'
        scene.view_settings.look = 'None'
        for o in result.objects:
            if o != p.mesh and o != p.target:
                o.hide_set(True)
                o.hide_render = True
        p.mesh.select_set(True)
        p.target.hide_set(False)
        bpy.context.view_layer.objects.active = p.mesh
        frame_view(p.mesh, native=False)
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(args.portable_out), compress=True)
        print('NZ_PORTABLE_OK', args.portable_out, flush=True)
        return
    if args.recipe is None:
        parser.error('--recipe or --library is required')
    recipe = json.loads(args.recipe.read_text('utf8'))
    output = args.recipe.parent/'source'
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=recipe['source_gltf'], disable_bone_shape=True)
    rigs = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE']
    assert len(rigs) == 1
    rig = rigs[0]
    rig.name = 'NZ '+recipe['character']+' | native rig'
    # Importer-generated bone widgets are meshes too, but never character data.
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH' and (
        any(m.type == 'ARMATURE' and m.object == rig for m in o.modifiers) or
        (o.parent == rig and o.parent_type == 'BONE'))]
    assert meshes, 'NZ glTF contains no skinned or bone-parented geometry'
    assert all(any(g.weight > 1e-8 for g in v.groups) for o in meshes
               for v in o.data.vertices), 'NZ source contains unweighted vertices'
    materials = {m for o in meshes for m in o.data.materials if m}
    cache = {}
    for mat in materials:
        entry = recipe['materials'][mat.name]
        images = {}
        for kind, row in entry['maps'].items():
            path = Path(row['file'])
            assert surface.sha(path) == row['sha256']
            if str(path) not in cache:
                image = bpy.data.images.load(str(path), check_existing=False)
                image.colorspace_settings.name = 'sRGB' if kind == 'diffuse' else 'Non-Color'
                if kind != 'diffuse':
                    image.alpha_mode = 'CHANNEL_PACKED'
                cache[str(path)] = image
            images[kind] = cache[str(path)]
        raw = images['normal_directx']
        pixels = surface._pixels(raw)
        pixels[:, :, 1] = 1.-pixels[:, :, 1]
        images['normal'] = surface._derived(raw.name+'_OpenGL', pixels)
        surface.configure(mat, entry, images)
    bpy.context.scene['nz_source_provenance'] = json.dumps(recipe, ensure_ascii=False)
    bpy.context.scene.view_settings.view_transform = 'Standard'
    bpy.context.scene.view_settings.look = 'None'
    for image in bpy.data.images:
        if image.source == 'FILE' and not image.packed_file:
            image.pack()
    label = '月白' if recipe['variant'] == 'white' else '月白_黑色'
    fbx = output/(label+'_native.fbx')
    blend = output/(label+'_native_PBR.blend')
    glb = output/(label+'_native_PBR.glb')
    bpy.ops.object.select_all(action='DESELECT')
    for obj in [rig, *meshes]:
        obj.select_set(True)
        obj['gem2_source_game'] = 'nz'
        obj['gem2_hs2_fbx'] = str(fbx)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=True,
        object_types={'MESH', 'ARMATURE'}, add_leaf_bones=False, bake_anim=False,
        use_mesh_modifiers=False, path_mode='COPY', embed_textures=True)
    assert surface.write_sidecar(fbx, materials) == len(materials)
    # GLB and FBX use the same explicit sidecar, so custom UE3 alpha semantics
    # and extra source/transmission maps do not rely on the format's defaults.
    surface.write_sidecar(glb, materials)
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format='GLB', use_selection=True,
        export_animations=False, export_skins=True, export_morph=False)
    frame_view(meshes[0], native=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    result = dict(variant=recipe['variant'], fbx=str(fbx), blend=str(blend), glb=str(glb),
        vertices=sum(len(o.data.vertices) for o in meshes),
        triangles=sum(sum(len(p.vertices)-2 for p in o.data.polygons) for o in meshes),
        bones=len(rig.data.bones), material_count=len(materials),
        native_bone_names=[b.name for b in rig.data.bones],
        unweighted_vertices=sum(not any(g.weight > 1e-8 for g in v.groups) for o in meshes for v in o.data.vertices))
    if args.align:
        import gem2_goh_tools as addon
        from gem2_goh_tools import core, nz_pipeline
        core._get_settings_file = lambda: str(output/'isolated_settings.json')
        core._get_legacy_paths_file = lambda: str(output/'isolated_paths.json')
        addon.register()
        p = bpy.context.scene.gem2_nz
        nz_pipeline.apply_yuebai_profile(p)
        p.variant = recipe['variant']
        base = args.recipe.resolve().parent
        if base.parent.name == 'integrated':
            p.runtime_dir = str(base.parent.parent)
        elif recipe.get('runtime_dir'):
            p.runtime_dir = recipe['runtime_dir']
        if recipe.get('client_dir'):
            p.client_dir = recipe['client_dir']
        p.fbx_path = str(fbx)
        p.output_dir = str(args.recipe.parent/'GOH')
        p.skin_name = 'nz_yuebai_'+recipe['variant']
        nz_pipeline.align_source(bpy.context.scene)
        nz_pipeline.export_current(bpy.context.scene)
        result['goh'] = str(Path(p.output_dir)/p.skin_name)
        result['alignment'] = json.loads(p.mesh['gem2_nz_report'])
    result['sha256'] = {p.name: surface.sha(p) for p in (fbx, blend, glb)}
    (output/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf8')
    print('NZ_SOURCE_BUILD_OK', json.dumps({k: v for k, v in result.items() if k not in {'alignment', 'native_bone_names'}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
