"""Live icon framing and transparent PNG rendering inside the current Blender."""
import math
from itertools import product

import bpy
from mathutils import Quaternion, Vector

from .i18n import _
from . import item_icon, native_preview


_VIEWS = {}
_UPDATING = False
_CAMERA_KEYS = ('profile', 'yaw', 'elevation', 'roll', 'fov', 'padding', 'width', 'height', 'lights')


def objects(settings):
    return [entry.object for entry in settings.preview_objects if entry.object is not None]


def image_size(settings):
    width, height = settings.item_icon_width, settings.item_icon_height
    scale = settings.preview_resolution / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _targets(context):
    from .native_binding_contract import model_meshes
    from .native_lod import is_lod
    from .vehicle_io import is_collision_volume
    active = context.active_object
    settings = context.scene.gem2_item_icon
    if (active is None or active.type in {'CAMERA', 'LIGHT'}) and settings.preview_model is not None:
        return settings.preview_model, objects(settings)
    owner = native_preview.owner_for(active)
    if owner is not None and owner.get('gem2_vehicle_root'):
        meshes = model_meshes(owner)
    elif owner is not None and owner.type == 'ARMATURE':
        meshes = [obj for obj in context.scene.objects
                  if obj.type == 'MESH' and (obj.find_armature() is owner or obj.parent is owner)]
    elif owner is not None and owner.type == 'EMPTY':
        meshes = list(owner.children_recursive)
    else:
        meshes = [obj for obj in context.selected_objects if obj.type == 'MESH']
        if not meshes and owner is not None and owner.type == 'MESH':
            meshes = [owner]
        if meshes and (owner is None or owner.type not in {'MESH', 'ARMATURE', 'EMPTY'}):
            owner = meshes[0]
    meshes = [obj for obj in meshes if obj.type == 'MESH' and not is_lod(obj) and not is_collision_volume(obj)]
    if not meshes:
        settings = context.scene.gem2_item_icon
        owner, meshes = settings.preview_model, objects(settings)
    elif (owner is not None and owner.type == 'MESH'
          and settings.preview_model is not None and settings.preview_model.type == 'MESH'
          and set(meshes) == set(objects(settings))):
        # Changing only the active part of the same selection is not a new
        # item. Keep its owner and manually edited camera rather than cloning.
        owner = settings.preview_model
        meshes = objects(settings)
    if owner is None or not meshes:
        raise ValueError(_('item_icon.preview.choose'))
    return owner, meshes


def _sync(settings, context, source=None):
    source = source or settings
    owner = settings.preview_model
    options = {key: getattr(source, 'item_icon_' + key) for key in item_icon.DEFAULTS}
    bounds = settings.preview_bounds
    corners = [owner.matrix_world @ Vector(point) for point in product(
        *[(bounds[axis], bounds[axis + 3]) for axis in range(3)])]
    world_bounds = tuple(min(point[axis] for point in corners) for axis in range(3)) + tuple(
        max(point[axis] for point in corners) for axis in range(3))
    frame = item_icon.camera_frame(world_bounds, options)
    center = Vector(frame['lookat'])
    frame['origin'] = tuple(center + (Vector(frame['origin']) - center) / settings.preview_zoom)
    profile = options['profile']
    camera = next((obj for obj in native_preview.widgets(owner, profile) if obj.type == 'CAMERA'), None)
    if camera is None:
        camera = native_preview._create_camera(owner, profile, frame=frame)
    # Cancel the current parent scale: a non-uniformly scaled model otherwise
    # shears its child camera, so the viewport and the rendered image disagree.
    camera.matrix_parent_inverse = owner.matrix_world.inverted()
    camera.scale = (1., 1., 1.)
    origin, lookat = Vector(frame['origin']), Vector(frame['lookat'])
    camera.location = origin
    camera.rotation_mode = 'XYZ'
    camera.rotation_euler = ((lookat - origin).to_track_quat('-Z', 'Y') @ Quaternion(
        (0, 0, 1), math.radians(frame['horizon']))).to_euler('XYZ')
    camera.gem2_preview.lookat_distance = (lookat - origin).length
    camera.data.angle = math.radians(frame['fov'])
    camera.data.sensor_fit = 'AUTO'
    camera.data.passepartout_alpha = 1.
    record = native_preview._record(owner, profile)
    record.deleted = False
    # Reuse the exporter's own camera/light recipe so the viewport and MDL agree.
    from .engine_text import blocks, command
    generated = blocks(item_icon._profile_text(profile, frame, options, '\n'))[0]
    light_nodes = next((node['children'] for node in generated['children'] if command(node) == 'lights'), [])
    native_preview._remove([obj for obj in native_preview.widgets(owner, profile) if obj.type == 'LIGHT'])
    for node in light_nodes:
        lamp = native_preview.create_light(owner, profile, node=node)
        lamp.matrix_parent_inverse = owner.matrix_world.inverted()
        lamp.data.energy = 2.5 if lamp.data.type == 'SUN' else 100.
        if lamp.data.type == 'SUN':
            lamp.data.angle = math.radians(12.)
    settings.preview_camera = camera
    context.scene.gem2_preview.model = owner
    context.scene.gem2_preview.profile = profile
    state = _VIEWS.get(context.scene.as_pointer())
    if state is not None:
        _set_view(context, settings, state)
    context.view_layer.update()
    return camera


def settings_changed(source, context):
    global _UPDATING
    if _UPDATING or context is None or context.scene is None:
        return
    settings = getattr(context.scene, 'gem2_item_icon', None)
    if settings is None or settings.preview_model is None or settings.preview_camera is None:
        return
    _UPDATING = True
    try:
        if source is not settings:
            for key in _CAMERA_KEYS:
                name = 'item_icon_' + key
                setattr(settings, name, getattr(source, name))
        _sync(settings, context)
    finally:
        _UPDATING = False


def resolution_changed(self, context):
    state = _VIEWS.get(context.scene.as_pointer()) if context and context.scene else None
    if state is not None:
        _set_view(context, self, state)


def sync_export_settings(operator):
    settings = getattr(bpy.context.scene, 'gem2_item_icon', None)
    selected = bpy.context.selected_objects
    active = (settings is not None and settings.preview_model is not None
              and settings.preview_camera is not None
              and settings.preview_model.gem2_preview_model.enabled
              and (settings.preview_model in selected or any(obj in selected for obj in objects(settings))))
    if active and any(
            getattr(operator, 'item_icon_' + key) != getattr(settings, 'item_icon_' + key)
            for key in _CAMERA_KEYS):
        settings_changed(operator, bpy.context)
    # The existing scene-preview writer runs after parameter generation. Use
    # it directly: it has the current camera and also supports skinned items.
    return bool(active)


def prepare(context, *, reframe=False):
    settings = context.scene.gem2_item_icon
    owner, meshes = _targets(context)
    changed = owner != settings.preview_model or set(meshes) != set(objects(settings))
    if changed or reframe or settings.preview_camera is None:
        settings.preview_model = owner
        settings.preview_objects.clear()
        for obj in meshes:
            settings.preview_objects.add().object = obj
        settings.preview_bounds = native_preview._model_bounds(owner, meshes)
        settings.export_item_icon = True
        _sync(settings, context)
    return settings


def previewing(scene):
    return scene.as_pointer() in _VIEWS


def _set_view(context, settings, state):
    scene = context.scene
    scene.render.resolution_x, scene.render.resolution_y = image_size(settings)
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
    area = state['area']
    if area is None:
        return
    space = area.spaces.active
    space.use_local_camera, space.camera = True, settings.preview_camera
    space.region_3d.view_perspective = 'CAMERA'
    space.region_3d.view_camera_zoom = 0
    space.region_3d.view_camera_offset = (0., 0.)
    if space.local_view is not None:
        visible = objects(settings) + native_preview.widgets(settings.preview_model, settings.item_icon_profile)
        if state['local_view']:
            for obj in context.scene.objects:
                obj.local_view_set(space, obj in visible)
        else:
            for obj in visible:
                obj.local_view_set(space, True)
    area.tag_redraw()


def begin(context, *, reframe=False):
    if context.object is not None and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    settings = prepare(context, reframe=reframe)
    key = context.scene.as_pointer()
    if key not in _VIEWS:
        area = context.area if context.area and context.area.type == 'VIEW_3D' else next(
            (area for area in context.screen.areas if area.type == 'VIEW_3D'), None) if context.screen else None
        render = context.scene.render
        state = {'scene': context.scene, 'area': area,
                 'size': (render.resolution_x, render.resolution_y, render.resolution_percentage,
                          render.pixel_aspect_x, render.pixel_aspect_y), 'local_view': False,
                 'poses': {rig: rig.data.pose_position for obj in objects(settings)
                           if (rig := obj.find_armature()) is not None}}
        _VIEWS[key] = state
        for rig in state['poses']:
            rig.data.pose_position = 'REST'
        if area is not None:
            space = area.spaces.active
            state['view'] = (space.use_local_camera, space.camera, space.region_3d.view_perspective,
                             space.region_3d.view_camera_zoom, tuple(space.region_3d.view_camera_offset),
                             space.overlay.show_overlays, space.shading.type,
                             space.shading.use_scene_lights, space.shading.use_scene_world)
            state['view_transform'] = (space.region_3d.view_location.copy(),
                                       space.region_3d.view_rotation.copy(), space.region_3d.view_distance)
            if space.local_view is None:
                selected, active = list(context.selected_objects), context.view_layer.objects.active
                bpy.ops.object.select_all(action='DESELECT')
                for obj in objects(settings) + native_preview.widgets(settings.preview_model, settings.item_icon_profile):
                    obj.select_set(True)
                region = next(region for region in area.regions if region.type == 'WINDOW')
                with context.temp_override(area=area, region=region):
                    bpy.ops.view3d.localview(frame_selected=False)
                state['local_view'] = True
                bpy.ops.object.select_all(action='DESELECT')
                for obj in selected:
                    obj.select_set(True)
                context.view_layer.objects.active = active
            space.overlay.show_overlays = False
            space.shading.type = 'MATERIAL'
            space.shading.use_scene_lights, space.shading.use_scene_world = True, False
    _set_view(context, settings, _VIEWS[key])
    return settings


def end(context):
    state = _VIEWS.pop(context.scene.as_pointer(), None)
    if state is None:
        return
    render = context.scene.render
    (render.resolution_x, render.resolution_y, render.resolution_percentage,
     render.pixel_aspect_x, render.pixel_aspect_y) = state['size']
    for rig, pose in state['poses'].items():
        rig.data.pose_position = pose
    area = state['area']
    if area is not None and area in context.screen.areas[:]:
        space = area.spaces.active
        if state['local_view'] and space.local_view is not None:
            region = next(region for region in area.regions if region.type == 'WINDOW')
            with context.temp_override(area=area, region=region):
                bpy.ops.view3d.localview(frame_selected=False)
        (space.use_local_camera, space.camera, space.region_3d.view_perspective,
         space.region_3d.view_camera_zoom, space.region_3d.view_camera_offset,
         space.overlay.show_overlays, space.shading.type,
         space.shading.use_scene_lights, space.shading.use_scene_world) = state['view']
        (space.region_3d.view_location, space.region_3d.view_rotation,
         space.region_3d.view_distance) = state['view_transform']
        area.tag_redraw()


def render_png(context, filepath):
    settings = prepare(context)
    source_objects = objects(settings)
    from .export_options import flush_edit_mode
    flush_edit_mode(source_objects)
    # Render a separate scene so other models, helpers and collisions stay out
    # of the PNG and the user's render setup remains available afterwards.
    scene = bpy.data.scenes.new('GEM2 Icon Render')
    world = bpy.data.worlds.new('GEM2 Icon Studio')
    scene.world = world
    world.use_nodes = True
    background = next(node for node in world.node_tree.nodes if node.type == 'BACKGROUND')
    background.inputs['Color'].default_value = (.18, .18, .18, 1.)
    background.inputs['Strength'].default_value = .5
    created, meshes, cameras, lights = [], [], [], []
    rigs = {obj.find_armature() for obj in source_objects} - {None}
    poses = {rig: rig.data.pose_position for rig in rigs}
    try:
        for rig in rigs:
            rig.data.pose_position = 'REST'
        context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        for original in source_objects:
            evaluated = original.evaluated_get(depsgraph)
            mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=depsgraph)
            mesh.transform(evaluated.matrix_world)
            meshes.append(mesh)
            obj = bpy.data.objects.new(original.name, mesh)
            created.append(obj)
            scene.collection.objects.link(obj)
        for original in native_preview.widgets(settings.preview_model, settings.item_icon_profile):
            data = original.data.copy()
            (cameras if original.type == 'CAMERA' else lights).append(data)
            obj = bpy.data.objects.new(original.name, data)
            created.append(obj)
            scene.collection.objects.link(obj)
            obj.matrix_world = original.matrix_world.copy()
            if original is settings.preview_camera:
                scene.camera = obj
        scene.render.engine = 'CYCLES'
        scene.cycles.device, scene.cycles.samples = 'CPU', 24
        scene.cycles.use_denoising = True
        scene.render.resolution_x, scene.render.resolution_y = image_size(settings)
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
        scene.render.image_settings.file_format, scene.render.image_settings.color_mode = 'PNG', 'RGBA'
        scene.render.filepath = filepath
        scene.view_settings.view_transform = context.scene.view_settings.view_transform
        bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        for rig, pose in poses.items():
            rig.data.pose_position = pose
        for obj in created:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.scenes.remove(scene)
        for collection, data in ((bpy.data.meshes, meshes), (bpy.data.cameras, cameras), (bpy.data.lights, lights)):
            for value in data:
                collection.remove(value)
        bpy.data.worlds.remove(world)
        context.view_layer.update()
    return filepath


def unregister_runtime():
    for state in list(_VIEWS.values()):
        scene = state['scene']
        if scene.name in bpy.data.scenes:
            with bpy.context.temp_override(scene=scene):
                end(bpy.context)
    _VIEWS.clear()
