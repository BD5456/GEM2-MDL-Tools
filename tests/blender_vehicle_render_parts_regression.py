"""Run with Blender --background --factory-startup --python-exit-code 1."""
from pathlib import Path
import struct
import sys
import tempfile

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import gem2_goh_tools as addon
from gem2_goh_tools import multipart_export, vehicle_io
from gem2_goh_tools.mdl_resources import read_resource_text
from gem2_goh_tools.native_binding_contract import model_meshes
from gem2_goh_tools.native_ply_layout import validate_generated_payload


def check(mdl):
    views = vehicle_io._primary_volumeview_map(read_resource_text(str(mdl)))
    assert views == {'body': ['body.ply'], 'turret': ['turret.ply']}, views
    for name in ('body', 'turret'):
        raw = (mdl.parent / (name + '.ply')).read_bytes()
        layout = validate_generated_payload(raw)
        assert not layout['skin'] and len(layout['indices']) == 3
        points = [Vector(struct.unpack_from('<3f', raw, layout['offset'] + i * layout['stride']))
                  for i in range(layout['count'])]
        assert min(p.length for p in points) < .0001, (name, points)
    assert {p.name for p in mdl.parent.glob('*.ply')} == {'body.ply', 'turret.ply'}


def check_renames(folder, root, parts):
    turret = next(o for o in parts if o.get('gem2_vehicle_bone') == 'turret')
    original = turret.name
    target = 'gun_rot2__gun_rot2'
    turret.name = target
    bpy.ops.object.select_all(action='DESELECT')
    turret.select_set(True)
    bpy.context.view_layer.objects.active = turret
    result = multipart_export.export_selected_model(bpy.context, str(folder / 'named' / 'named.mdl'))
    mdl = Path(result['mdl_path'])
    views = vehicle_io._primary_volumeview_map(read_resource_text(str(mdl)))
    assert views['turret'] == [target + '.ply'], views
    assert (mdl.parent / (target + '.ply')).read_bytes() == Path(turret['gem2_ply_source']).read_bytes()

    # Pre-snapshot .blend: an unchanged object label must not mask a data rename.
    turret.name = original
    for key in ('gem2_vehicle_import_object', 'gem2_vehicle_import_mesh'):
        if key in turret:
            del turret[key]
    data_name = turret.data.name
    turret.data.name = 'body.ply'
    summary = {}
    vehicle_io.export_vehicle_folder(str(folder / 'renamed'), root, _summary=summary, _preserve_layout=True)
    mdl = Path(summary['mdl_path'])
    views = vehicle_io._primary_volumeview_map(read_resource_text(str(mdl)))
    assert views == {'body': ['body.ply'], 'turret': ['body_2.ply']}, views
    assert {p.name for p in mdl.parent.glob('*.ply')} == {'body.ply', 'body_2.ply'}
    turret.data.name = data_name


def run(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon.register()
    bpy.ops.object.armature_add(enter_editmode=True)
    rig = bpy.context.object
    body = rig.data.edit_bones[0]
    body.name = 'body'
    body.head, body.tail = (2, 0, 0), (2, 1, 0)
    turret = rig.data.edit_bones.new('turret')
    turret.head, turret.tail = (2, 0, 3), (2, 1, 3)
    turret.parent = body
    bpy.ops.object.mode_set(mode='OBJECT')
    rig['gem2_mesh_parent'] = 'body'
    mesh = bpy.data.meshes.new('joined')
    mesh.from_pydata([(2, 0, z) for z in (0, 3)] +
                     [(3, 0, z) for z in (0, 3)] +
                     [(2, 1, z) for z in (0, 3)], [], [(0, 2, 4), (1, 3, 5)])
    mesh.uv_layers.new()
    mesh.materials.append(bpy.data.materials.new('vehicle'))
    obj = bpy.data.objects.new('joined', mesh)
    bpy.context.collection.objects.link(obj)
    obj.modifiers.new('Rig', 'ARMATURE').object = rig
    for i, name in enumerate(('body', 'turret')):
        obj.vertex_groups.new(name=name).add([i, i+2, i+4], 1, 'REPLACE')
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    assert multipart_export.analyze_selected_model(bpy.context)['required_parts'] == 2
    result = multipart_export.export_selected_model(bpy.context, str(folder / 'vehicle.mdl'))
    mdl = Path(result['mdl_path'])
    check(mdl)
    root = vehicle_io.import_vehicle_folder(str(mdl.parent), str(mdl))
    parts = [o for o in model_meshes(root) if not vehicle_io.is_collision_volume(o)]
    check_renames(folder, root, parts)
    bpy.ops.object.select_all(action='DESELECT')
    for part in parts:
        part.select_set(True)
    bpy.context.view_layer.objects.active = next(o for o in parts if o.get('gem2_vehicle_bone') == 'body')
    bpy.ops.object.join()
    summary = {}
    vehicle_io.export_vehicle_folder(str(folder / 'again'), root, _summary=summary, _preserve_layout=True)
    check(Path(summary['mdl_path']))
    print('VEHICLE_PARTS_OK')


with tempfile.TemporaryDirectory() as directory:
    run(Path(directory))
