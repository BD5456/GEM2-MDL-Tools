"""Independent NZ page and state, using the exact HS2 anatomical solver.

``mowas2_source_mode=hs2`` denotes the shared *solver/skin contract*, not source
identity. ``gem2_source_game=nz`` and its native mapping audit preserve identity.
No HS2 settings pointer, original mesh/rig, or animation target rest is edited.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import uuid

import bpy
from bpy_extras.io_utils import ImportHelper

from . import hs2_pipeline as shared, nz_rig
from .i18n import _
from .import_transaction import snapshot_datablocks, remove_new_datablocks, restore_selection

LABEL = nz_rig.LABEL
identify = nz_rig.identify
OWNER = shared.OWNER
VERSION = 2
_EXTRACT_PROCESS = None

# Accepted white/black Yuebai controls from the 1.3.186 delivery. Keep these
# independent of future HS2 default changes while still sharing its solver.
YUEBAI_PROFILE_ID = 'nz-yuebai-v1'
YUEBAI_PROFILE = dict(
    head_follow_body=True, head_scale=1.06, head_neck_ratio=True,
    shoulder_width=.82, body_balance=1., preserve_torso_ratio=True,
    torso_width=1., torso_depth=1., arm_thickness=1.2, hand_thickness=1.05,
    hand_profile='BALANCED', thigh_thickness=1., calf_thickness=1.,
    foot_scale=1., ground_z=-.07)


def apply_yuebai_profile(settings):
    """Reset controls only; never rebuild or replace an editable result."""
    for name, value in YUEBAI_PROFILE.items():
        setattr(settings, name, value)


def load_example(scene):
    """Import an existing extraction, without running or overwriting it."""
    p = scene.gem2_nz
    base = Path(bpy.path.abspath(p.runtime_dir))/'integrated'/p.variant
    manifest = base/'source/result.json'
    try:
        result = json.loads(manifest.read_text('utf8'))
    except (OSError, ValueError):
        result = {}
    if not isinstance(result, dict):
        result = {}
    label = '月白' if p.variant == 'white' else '月白_黑色'
    candidates = [base/'source'/(label+'_native.fbx'),
                  base/'source'/(label+'_native_PBR.glb')]
    for key in ('fbx', 'glb'):
        if isinstance(result.get(key), str) and result[key]:
            path = Path(result[key])
            candidates.append(path if path.is_absolute() else manifest.parent/path)
    # Prefer the local files after moving/copying an extraction workbench,
    # even when the manifest's old absolute paths still exist elsewhere.
    path = next((path for path in candidates if path.is_file()
                 and path.suffix.lower() in {'.fbx', '.glb', '.gltf'}), None)
    if path is None:
        raise RuntimeError(_('nz.err.example', path=str(base/'source')))
    # import_source is transactional: on failure the previous NZ source,
    # editable result, controls and output paths all remain available.
    source = import_source(scene, str(path))
    apply_yuebai_profile(p)
    p.mdl_path = shared.pmx.GOH_ROUTE_MDL
    p.skin_name = 'nz_yuebai_'+p.variant
    p.output_dir = str(base/'GOH')
    p.texture_format, p.toon_shader = 'TGA', False
    p.save_portable = True
    p.report = _('nz.example_loaded')+'\n'+p.report
    return source


def _rigs(scene):
    found = []
    for obj in scene.objects:
        if obj.type == 'ARMATURE' and not obj.get(OWNER):
            try:
                identify([obj])
                found.append(obj)
            except RuntimeError:
                pass
    return found


def use_scene_source(scene, *, _defer_cleanup=False):
    shared._object_mode()
    rigs = _rigs(scene)
    selected = shared._selected_rigs(rigs)
    chosen = selected or rigs
    if len(chosen) != 1:
        raise RuntimeError(_('nz.err.rig', count=len(chosen)))
    arm = chosen[0]
    objects = {obj for obj in scene.objects if not obj.get(OWNER) and (
        obj is arm or shared._ancestor(obj, arm) or any(
            m.type == 'ARMATURE' and m.object is arm for m in obj.modifiers))}
    if selected:
        objects.update(obj for obj in bpy.context.selected_objects if obj.type == 'MESH' and not obj.get(OWNER))
    meshes, _rigid = shared._source_meshes(objects, arm)
    members = [arm, *meshes]
    p = scene.gem2_nz
    old_source, old_result = p.source, p.result
    if old_source and old_source.get('source_kind') == 'SCENE' and set(old_source.objects) == set(members):
        return old_source
    collection = bpy.data.collections.new('NZ | scene original (references)')
    collection[OWNER] = uuid.uuid4().hex
    collection['source_game'] = 'nz'
    collection['source_kind'] = 'SCENE'
    collection['fbx_path'] = shared._scene_fbx_path(members)
    collection['scene_visibility'] = {str(i): dict(object=obj, hidden=obj.hide_get(),
        render=obj.hide_render, applied=False) for i, obj in enumerate(members)}
    for obj in members:
        collection.objects.link(obj)
    scene.collection.children.link(collection)
    p.source = collection
    p.report = _('nz.source_used', meshes=len(meshes), bones=len(arm.data.bones))
    if not _defer_cleanup:
        p.result, p.mesh, p.target = None, None, None
        shared._remove_owned(old_result)
        shared._remove_owned(old_source)
    return collection


def import_source(scene, filepath, *, _defer_cleanup=False):
    shared._object_mode()
    path = Path(shared._path(filepath))
    if not path.is_file() or path.suffix.lower() not in {'.fbx', '.glb', '.gltf'}:
        raise RuntimeError(_('nz.err.file'))
    before = snapshot_datablocks()
    selected, active = list(bpy.context.selected_objects), bpy.context.object
    p = scene.gem2_nz
    try:
        collection = bpy.data.collections.new('NZ | original')
        collection[OWNER] = uuid.uuid4().hex
        collection['source_game'] = 'nz'
        scene.collection.children.link(collection)
        with bpy.context.temp_override(collection=collection):
            if path.suffix.lower() == '.fbx':
                status = bpy.ops.import_scene.fbx(filepath=str(path), **shared.FBX_IMPORT_SETTINGS)
            else:
                status = bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
        if 'FINISHED' not in status:
            raise RuntimeError(_('nz.err.file'))
        objects = [o for o in bpy.data.objects if o.as_pointer() not in before['objects']]
        arm, mapping, _prefix = identify(objects)
        meshes, _rigid = shared._source_meshes(objects, arm)
        from .nz_materials import restore
        materials = {m for o in meshes for m in o.data.materials if m}
        restored = restore(path, materials)
        collection['nz_materials_restored'] = restored
        if path.suffix.lower() == '.fbx' and not restored:
            collection['material_warning'] = _('nz.pbr_missing')
        for obj in objects:
            obj[OWNER] = collection[OWNER]
            obj['gem2_source_game'] = 'nz'
            if obj.name not in collection.objects:
                collection.objects.link(obj)
            for other in list(obj.users_collection):
                if other is not collection:
                    other.objects.unlink(obj)
        for mat in materials:
            if mat.as_pointer() not in before['materials']:
                mat[OWNER] = collection[OWNER]
        collection['source_kind'] = 'FILE'
        collection['fbx_path'] = str(path)
        collection['fbx_stamp'] = shared._file_stamp(str(path))
        collection['anchor_count'] = len(mapping)
        collection['source_meshes'] = len(meshes)
        collection['source_vertices'] = sum(len(o.data.vertices) for o in meshes)
        old_source, old_result = p.source, p.result
        p.source, p.fbx_path = collection, str(path)
        p.report = _('nz.source_used', meshes=len(meshes), bones=len(arm.data.bones))
        if collection.get('material_warning'):
            p.report += '\n'+collection['material_warning']
        if not _defer_cleanup:
            p.result, p.mesh, p.target = None, None, None
            shared._remove_owned(old_result)
            shared._remove_owned(old_source)
        bpy.ops.object.select_all(action='DESELECT')
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        return collection
    except Exception:
        remove_new_datablocks(before)
        restore_selection(selected, active, 'OBJECT')
        raise


def ensure_source(scene, p, *, _defer_cleanup=False):
    rigs = _rigs(scene)
    if shared._selected_rigs(rigs) or (not p.source and rigs):
        return use_scene_source(scene, _defer_cleanup=_defer_cleanup)
    if p.source:
        if p.source.get('source_kind') == 'SCENE':
            return p.source
        path = shared._path(p.source.get('fbx_path', ''))
        if (not p.fbx_path or shared._path(p.fbx_path) == path) and (
                p.source.get('fbx_stamp') == shared._file_stamp(path)):
            return p.source
    return import_source(scene, p.fbx_path, _defer_cleanup=_defer_cleanup)


def prepare_working(source, materials, collection):
    from .nz_materials import restore
    pending = {m for m in materials.values() if m.get('gem2_nz_surface') != 'nz-ue3-pbr-1'}
    path = source.get('fbx_path', '')
    if pending and path and Path(path).is_file():
        restore(Path(path), pending)
    if source.get('material_warning'):
        collection['material_warning'] = source['material_warning']
    for original, mat in materials.items():
        mat['gem2_hs2_material_name'] = original.get('gem2_nz_material', original.name)+'_NZ'


def prepare_rig(arm, mesh, collection):
    from mathutils import Matrix
    hierarchy = nz_rig.prepare_solver_hierarchy(arm)
    # UEViewer glTF is in metres, whereas HS2/GFA's rigid solve expects its
    # source near the target's game-unit magnitude and clamps scale to .3..3.
    # Normalize ONLY the disposable whole rig+mesh, uniformly, before solving.
    # Letting the clamp stretch individual limbs instead folded the body cage.
    floor = min((mesh.matrix_world @ v.co).z for v in mesh.data.vertices)
    shoulder = sum((arm.matrix_world @ arm.data.bones['Arm_'+s].head_local).z for s in ('L', 'R'))*.5
    height = shoulder-floor
    if height <= 1e-6:
        raise RuntimeError('NZ source must be upright before anatomical alignment')
    factor = 20./height
    worlds = [(obj, obj.matrix_world.copy()) for obj in (arm, mesh)]
    scale = Matrix.Scale(factor, 4)
    for obj, world in worlds:
        obj.matrix_world = scale @ world
    bpy.context.view_layer.update()
    report = nz_rig.audit(mesh, arm)
    report['uniform_unit_normalization'] = factor
    report['solver_hierarchy'] = hierarchy
    collection['nz_weight_audit'] = json.dumps(report, ensure_ascii=False)
    arm['gem2_source_game'] = 'nz'
    mesh['gem2_source_game'] = 'nz'
    arm['gem2_alignment_profile'] = 'hs2-v'+str(shared.VERSION)
    from .nz_joint_skin import capture_native_overlaps
    capture_native_overlaps(mesh, arm)


def finish_result(mesh, target, collection, report):
    mesh['gem2_source_game'] = 'nz'
    mesh['gem2_nz_aligned'] = True
    mesh['gem2_nz_arm_version'] = nz_rig.VERSION
    mesh['gem2_alignment_profile'] = 'hs2-v'+str(shared.VERSION)
    target['gem2_source_game'] = 'nz'
    source_arm = next(o for o in collection.objects
                      if o.type == 'ARMATURE' and o is not target)
    report.update(source_game='nz', native_mapping_version=nz_rig.VERSION,
                  alignment_profile=mesh['gem2_alignment_profile'],
                  native_mapping=nz_rig.anchors(),
                  native_palm_alignment=json.loads(source_arm.get('gem2_nz_palm_alignment', '{}')),
                  hand_anatomy=json.loads(mesh.get('gem2_nz_hand_anatomy', '{}')),
                  ankle_anatomy=json.loads(mesh.get('gem2_nz_ankle_anatomy', '{}')),
                  shoulder_anatomy=json.loads(mesh.get('gem2_nz_shoulder_anatomy', '{}')),
                  forearm_helper_policy='native_forearm_roll_to_hand2',
                  source_weight_audit=json.loads(collection['nz_weight_audit']))
    mesh['gem2_nz_report'] = json.dumps(report, ensure_ascii=False, default=str)


def align_native_hands(arm):
    from .nz_anatomy import align_hands
    return align_hands(arm)


def prepare_native_freeze(mesh, arm, frames):
    from .nz_anatomy import prepare_freeze
    return prepare_freeze(mesh, arm, frames)


def finish_native_freeze(mesh, prepared):
    from .nz_anatomy import finish_freeze
    return finish_freeze(mesh, prepared)


def finish_native_skin(mesh, target):
    from .nz_joint_skin import fit
    return fit(mesh, target)


def align_source(scene):
    import sys
    p = scene.gem2_nz
    mesh = shared.align_source(scene, settings=p, adapter=sys.modules[__name__])
    controls = {name: getattr(p, name) for name in shared.ALIGN_FIELDS}
    is_yuebai = all(abs(controls[name]-value) < 1e-5 if isinstance(value, float)
                    else controls[name] == value for name, value in YUEBAI_PROFILE.items())
    profile = YUEBAI_PROFILE_ID if is_yuebai else 'custom'
    mesh['gem2_nz_profile'] = profile
    report = json.loads(mesh['gem2_nz_report'])
    report.update(pipeline_version=VERSION, profile=profile, alignment_settings=controls)
    mesh['gem2_nz_report'] = json.dumps(report, ensure_ascii=False, default=str)
    p.report = _('nz.aligned')+'\n'+p.report
    return mesh


def export_current(scene):
    p = scene.gem2_nz
    shared.export_current(scene, settings=p, message_key='nz.exported')
    p.report += '\n'+_('nz.pbr_note')
    if p.save_portable:
        save_portable(scene)


def save_portable(scene):
    """Write a separate self-contained result, never replace the open .blend."""
    p = scene.gem2_nz
    if not (p.mesh and p.target):
        raise RuntimeError(_('hs2.err.align_first'))
    folder = Path(bpy.path.abspath(p.output_dir)) / p.skin_name
    folder.mkdir(parents=True, exist_ok=True)
    selected, active = list(bpy.context.selected_objects), bpy.context.object
    original_path = bpy.data.filepath
    try:
        bpy.ops.object.select_all(action='DESELECT')
        for obj in (p.mesh, p.target):
            obj.hide_set(False)
            obj.select_set(True)
        bpy.context.view_layer.objects.active = p.mesh
        fbx = folder / (p.skin_name+'_aligned.fbx')
        bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=True,
            object_types={'MESH', 'ARMATURE'}, add_leaf_bones=False, bake_anim=False,
            use_mesh_modifiers=False, path_mode='COPY', embed_textures=True)
        from .nz_materials import write_sidecar
        write_sidecar(fbx, [m for m in p.mesh.data.materials if m])
        # Packing all used source images keeps the retained original inspectable.
        for image in {n.image for m in p.mesh.data.materials if m and m.use_nodes
                      for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image}:
            if image.source == 'FILE' and not image.packed_file:
                image.pack()
        # A library write does not switch the user's file, save an unrelated
        # scene, or overwrite an unsaved working session.
        # Blender 5.2.3 can crash copying a newly-created Scene via
        # libraries.write (BKE_view_layer_copy_data). Write the owned collection
        # only; assemble its real scene in an isolated background Blender.
        fields = shared.ALIGN_FIELDS+('mdl_path', 'fbx_path', 'skin_name', 'output_dir',
            'texture_format', 'toon_shader', 'variant', 'runtime_dir', 'client_dir', 'save_portable')
        settings = {field: getattr(p, field) for field in fields}
        with tempfile.TemporaryDirectory(prefix='gem2_nz_portable_') as scratch:
            library = Path(scratch)/'collection.blend'
            bpy.data.libraries.write(str(library), {p.result}, fake_user=True, compress=True)
            script = Path(__file__).parent/'tools/nz_build_source.py'
            command = [bpy.app.binary_path, '--background', '--factory-startup', '--python-exit-code', '1',
                '--python', str(script), '--', '--library', str(library), '--portable-out',
                str(folder/(p.skin_name+'_aligned_PBR.blend')), '--settings', json.dumps(settings)]
            with (folder/'portable-build.log').open('w', encoding='utf8') as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if process.returncode:
                raise RuntimeError('Native GOH output retained; portable Blend build failed: '+str(folder/'portable-build.log'))
        assert bpy.data.filepath == original_path
    finally:
        restore_selection(selected, active, 'OBJECT')


def _settings_fields():
    return {key: value.function(**dict(value.keywords,
                **({'default': YUEBAI_PROFILE[key]} if key in YUEBAI_PROFILE else {}))) for key, value
            in shared.GEM2_HS2Settings.__annotations__.items()}


class GEM2_NZSettings(bpy.types.PropertyGroup):
    __annotations__ = _settings_fields()
    fbx_path: bpy.props.StringProperty(name='NZ FBX / GLB', subtype='FILE_PATH')
    output_dir: bpy.props.StringProperty(name=_('mowas2.prop.output_dir'), subtype='DIR_PATH',
        default=os.path.join(shared.pmx.OUT_DEFAULT, 'nz'))
    skin_name: bpy.props.StringProperty(name=_('mowas2.prop.skin_name'), default='nz_yuebai', maxlen=64)
    save_portable: bpy.props.BoolProperty(name=_('nz.portable'), default=True, description=_('nz.pbr_note'))
    client_dir: bpy.props.StringProperty(name=_('nz.client'), subtype='DIR_PATH', default=r'G:\NZ2021-单机游玩版')
    runtime_dir: bpy.props.StringProperty(name=_('nz.runtime'), subtype='DIR_PATH', default=r'G:\NZ_export_workbench')
    variant: bpy.props.EnumProperty(name=_('nz.variant'), items=(('white', _('nz.white'), ''),
        ('black', _('nz.black'), '')), default='white')


class GEM2_OT_NZImport(bpy.types.Operator, ImportHelper):
    bl_idname = 'gem2.nz_import'
    bl_label = _('nz.import')
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = '.fbx'
    filter_glob: bpy.props.StringProperty(default='*.fbx;*.glb;*.gltf', options={'HIDDEN'})

    def execute(self, context):
        try:
            import_source(context.scene, self.filepath or context.scene.gem2_nz.fbx_path)
            self.report({'INFO'}, context.scene.gem2_nz.report)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GEM2_OT_NZLoadExample(bpy.types.Operator):
    bl_idname = 'gem2.nz_load_example'
    bl_label = _('nz.load_example')
    bl_description = _('nz.load_example.desc')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            load_example(context.scene)
            self.report({'INFO'}, context.scene.gem2_nz.report)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GEM2_OT_NZAction(bpy.types.Operator):
    bl_idname = 'gem2.nz_action'
    bl_label = _('nz.action')
    bl_options = {'REGISTER', 'UNDO'}
    action: bpy.props.EnumProperty(items=[(s, s, '') for s in ('SCENE', 'IMPORT', 'ALIGN', 'EXPORT', 'FULL', 'PORTABLE', 'PRESET')], default='FULL')

    def execute(self, context):
        try:
            scene, p = context.scene, context.scene.gem2_nz
            if self.action == 'SCENE':
                use_scene_source(scene)
            elif self.action == 'IMPORT':
                import_source(scene, p.fbx_path)
            elif self.action == 'ALIGN':
                align_source(scene)
            elif self.action == 'PRESET':
                apply_yuebai_profile(p)
                p.report = _('nz.preset_applied')
            elif self.action == 'PORTABLE':
                save_portable(scene)
            else:
                if self.action == 'FULL' and not (p.mesh and p.target and p.result):
                    align_source(scene)
                export_current(scene)
            self.report({'INFO'}, p.report)
            return {'FINISHED'}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class GEM2_OT_NZExtract(bpy.types.Operator):
    bl_idname = 'gem2.nz_extract'
    bl_label = _('nz.extract')
    _process = None
    _timer = None
    _stream = None

    @classmethod
    def poll(cls, context):
        return _EXTRACT_PROCESS is None or _EXTRACT_PROCESS.poll() is not None

    def execute(self, context):
        global _EXTRACT_PROCESS
        p = context.scene.gem2_nz
        runtime = Path(bpy.path.abspath(p.runtime_dir))
        binary = Path(bpy.app.binary_path)
        python = binary.parent / f'{bpy.app.version[0]}.{bpy.app.version[1]}' / 'python' / 'bin' / 'python.exe'
        script = Path(__file__).parent / 'tools' / 'nz_extract.py'
        if not python.is_file() or not (runtime/'tools/UEViewer-src/umodel_nz.exe').is_file():
            self.report({'ERROR'}, _('nz.err.runtime'))
            return {'CANCELLED'}
        log = runtime/'integration_last.log'
        try:
            self._stream = log.open('w', encoding='utf8')
            command = [str(python), str(script), '--runtime', str(runtime), '--client',
                bpy.path.abspath(p.client_dir), '--variant', p.variant, '--blender', str(binary)]
            self._process = subprocess.Popen(command, stdout=self._stream, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            _EXTRACT_PROCESS = self._process
            self._timer = context.window_manager.event_timer_add(.5, window=context.window)
            context.window_manager.modal_handler_add(self)
            self._settings = p
            self._variant = p.variant
            self._runtime = runtime
            p.report = _('nz.extract_running')
            return {'RUNNING_MODAL'}
        except Exception as exc:
            if self._stream:
                self._stream.close()
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

    def modal(self, context, event):
        if event.type == 'ESC':
            self.cancel(context)
            return {'CANCELLED'}
        if event.type != 'TIMER' or self._process.poll() is None:
            return {'PASS_THROUGH'}
        context.window_manager.event_timer_remove(self._timer)
        self._stream.close()
        if self._process.returncode:
            self._settings.report = _('nz.extract_failed', path=str(self._runtime/'integration_last.log'))
            self.report({'ERROR'}, self._settings.report)
            return {'CANCELLED'}
        try:
            result = json.loads((self._runtime/'last_extraction.json').read_text('utf8'))
            self._settings.fbx_path = result['variants'][self._variant]['fbx']
        except (OSError, ValueError, KeyError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self._settings.report = _('nz.extract_done')
        self.report({'INFO'}, self._settings.report)
        return {'FINISHED'}

    def cancel(self, context):
        # Stop only this operation's process tree, including its background
        # Blender. Never kill a user's separately opened Blender or game.
        if self._process and self._process.poll() is None:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(self._process.pid), '/T', '/F'],
                    capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            else:
                self._process.terminate()
            self._process.wait(timeout=10)
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._stream and not self._stream.closed:
            self._stream.close()
        self._settings.report = _('nz.extract_failed', path=str(self._runtime/'integration_last.log'))


class GEM2_PT_NZPipeline(bpy.types.Panel):
    bl_idname = 'GEM2_PT_nz_pipeline'
    bl_label = _('nz.panel')
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GOH'
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        p, layout = context.scene.gem2_nz, self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        box = layout.box()
        box.label(text=_('nz.quickstart'), icon='BOOKMARKS')
        box.prop(p, 'variant')
        box.operator('gem2.nz_load_example', icon='IMPORT')
        box.label(text=_('nz.example_note'), icon='INFO')
        header, body = layout.panel('nz_extract', default_closed=True)
        header.label(text=_('nz.extract_section'), icon='PACKAGE')
        if body:
            for key in ('client_dir', 'runtime_dir'):
                body.prop(p, key)
            body.operator('gem2.nz_extract', icon='IMPORT')
        box = layout.box()
        box.label(text=_('nz.source_section'), icon='IMPORT')
        box.operator('gem2.nz_action', text=_('hs2.use_scene'), icon='OUTLINER_OB_ARMATURE').action = 'SCENE'
        if p.source:
            box.label(text=p.source.name, icon='OUTLINER_COLLECTION')
        box.prop(p, 'fbx_path')
        row = box.row(align=True)
        row.operator('gem2.nz_action', text=_('nz.import_path')).action = 'IMPORT'
        row.operator('gem2.nz_import', text=_('nz.import')).filepath = p.fbx_path
        box = layout.box()
        box.label(text=_('nz.align_section'), icon='ARMATURE_DATA')
        box.prop(p, 'mdl_path')
        box.label(text=_('nz.shared_note'), icon='INFO')
        box.operator('gem2.nz_action', text=_('hs2.align'), icon='CON_ARMATURE').action = 'ALIGN'
        header, body = box.panel('nz_alignment_options', default_closed=True)
        header.label(text=_('hs2.options'))
        if body:
            body.operator('gem2.nz_action', text=_('nz.reset_preset'), icon='LOOP_BACK').action = 'PRESET'
            for key in shared.ALIGN_FIELDS:
                body.prop(p, key)
        box = layout.box()
        box.label(text=_('hs2.step3'), icon='EXPORT')
        for key in ('skin_name', 'output_dir', 'texture_format', 'toon_shader', 'save_portable'):
            box.prop(p, key)
        if p.mesh and p.target and p.result:
            box.label(text=_('nz.result_ready'), icon='CHECKMARK')
        box.operator('gem2.nz_action', text=_('hs2.export'), icon='EXPORT').action = 'EXPORT'
        layout.operator('gem2.nz_action', text=_('nz.full'), icon='PLAY').action = 'FULL'
        layout.label(text=_('nz.pbr_note'), icon='INFO')
        for line in p.report.splitlines():
            layout.label(text=line)


CLASSES = (GEM2_NZSettings, GEM2_OT_NZImport, GEM2_OT_NZLoadExample,
           GEM2_OT_NZAction, GEM2_OT_NZExtract, GEM2_PT_NZPipeline)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gem2_nz = bpy.props.PointerProperty(type=GEM2_NZSettings)


def unregister():
    if hasattr(bpy.types.Scene, 'gem2_nz'):
        del bpy.types.Scene.gem2_nz
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
