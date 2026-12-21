# -*- coding: utf-8 -*-
"""
GEM2 载具 (vehicle) 按文件夹导入 + 自动拆分导出
==================================================
载具 (如 m61a5) = 1 个 .mdl 骨架 (106 骨) + 41 个 .ply (每骨一个 VolumeView) +
10 个 .vol (EVLM 碰撞体) + .mtl/.def/动画。

导入:
  - 解析 .mdl 骨架 → 建 1 个 Blender 骨架 (gem2_world_mats 等属性)
  - 对每个 {bone "X" {VolumeView "Y.ply"}} → 导入 Y.ply, 顶点用 X 骨世界矩阵变换
    (body 等世界坐标部件挂 basis 骨矩阵≈identity, 轮子等局部部件按骨摆位)
  - 无骨引用的 .ply 直接导入 (保持文件坐标)
  - MDL 引用的 .vol → 可见碰撞线框；未引用 sidecar .vol → 保留但默认隐藏
  - MDL 内嵌 Box/Cylinder/Sphere → 可编辑碰撞辅助网格

导出 (自动拆分):
  - 场景中带 gem2_vehicle_bone 属性的对象 → 每个导出独立 .ply
    (顶点 = 骨世界矩阵⁻¹ · 世界坐标, 还原为骨局部空间, 与游戏格式一致)
  - 带 gem2_vehicle_vol 标记的对象 → 回写当前 EVLM 顶点及挂骨
  - Box/Cylinder/Sphere 保留原定义并写对象变换；顶点编辑转为 Polyhedron VOL
  - 重写 .mdl: 保留原生动画/参数，写当前骨名、层级、挂骨及资源引用
  - 复制并校验 .anm 动画，复制 .mtl + 贴图
"""
import bpy
import os
import re
import glob
import shutil
import json
import tempfile
from mathutils import Matrix, Vector

from .i18n import _
from .ply_io import import_ply, import_vol
from .ply_io import _parse_bones_flat, _precompute_bone_world_mats
from .mdl_io import build_armature, flatten_bones, parse_mdl
from .mdl_resources import read_resource_document, read_resource_text
from .engine_text import live_matches as _live_matches, live_search as _live_search
from .mdl_structure import (direct_commands, node_transform, numeric_values,
                            quoted_argument, render_reference_map, volume_blocks)
from .core import (
    find_matching_brace, row34_to_blender, ori_to_blender,
    resolve_link_collection,
)

# 载具对象标记 (导入时写入)
BONE_KEY = 'gem2_vehicle_bone'    # 该对象挂的骨名 (导出拆分依据)
VOL_KEY = 'gem2_vehicle_vol'      # 外部 EVLM .vol 多面体
PRIMITIVE_VOL_KEY = 'gem2_vehicle_primitive_volume'  # MDL 内嵌 Box/Cylinder/Sphere
FOLDER_KEY = 'gem2_vehicle_dir'   # 来源文件夹
RIGID_MOD_KEY = 'gem2_vehicle_rigid_binding'
RIGID_MOD_NAME = 'GEM2 Rigid Bone'
SKIN_MOD_KEY = 'gem2_vehicle_skin_binding'
DISPLAY_UNMIRROR_KEY = 'gem2_vehicle_display_unmirror'
DISPLAY_BASIS_KEY = 'gem2_vehicle_display_basis'
DISPLAY_MATRIX_KEY = 'gem2_vehicle_display_matrix'
MATRIX_EPS = 1e-4
BASIS_EPS = 1e-3
_DISPLAY_UNMIRROR = Matrix.Diagonal((1.0, -1.0, 1.0, 1.0))


from .export_files import file_map, filesystem_path as _filesystem_path


def _is_gem_basis_y_mirror(world_mats):
    """Return whether the root basis uses GEM's conventional Y reflection."""
    basis = None
    if world_mats:
        basis = next((matrix for name, matrix in world_mats.items()
                      if str(name).casefold() == 'basis'), None)
    if basis is None:
        return False
    for row in range(3):
        for column in range(3):
            expected = -1.0 if row == column == 1 else (1.0 if row == column else 0.0)
            if abs(float(basis[row][column]) - expected) > BASIS_EPS:
                return False
    # A basis is a direction transform; any translation belongs to the
    # vehicle hierarchy and must not affect display-basis detection.
    return True


def _apply_vehicle_display_basis(veh_root, world_mats):
    """Present GEM's mirrored basis in Blender without changing export space.

    GEM vehicle MDLs conventionally carry a basis Y reflection. Keep every
    child matrix and its stored home matrix in that native space, and put the
    inverse display conversion on the shared root instead. The root must stay
    unapplied: safe export removes it with ``root^-1 @ object_world``.
    """
    if not _is_gem_basis_y_mirror(world_mats):
        return False
    stored_raw = veh_root.get(DISPLAY_MATRIX_KEY)
    if stored_raw:
        try:
            stored = Matrix(json.loads(stored_raw))
        except (TypeError, ValueError, IndexError, RuntimeError):
            raise RuntimeError('vehicle display basis metadata is invalid')
        if (len(stored) != 4 or
                any(len(row) != 4 for row in stored)):
            raise RuntimeError('vehicle display basis metadata is invalid')
        if (not bool(veh_root.get(DISPLAY_UNMIRROR_KEY)) or
                str(veh_root.get(DISPLAY_BASIS_KEY) or '') != 'Y_MIRROR'):
            raise RuntimeError('vehicle display basis metadata is inconsistent')
        if _matrix_delta(stored, _DISPLAY_UNMIRROR) > MATRIX_EPS:
            raise RuntimeError('vehicle display basis metadata is inconsistent')
        # A user may move the whole vehicle root as a scene locator. Do not
        # overwrite that placement when this idempotent helper is called again.
        return True
    veh_root.matrix_world = _DISPLAY_UNMIRROR.copy()
    veh_root[DISPLAY_UNMIRROR_KEY] = True
    veh_root[DISPLAY_BASIS_KEY] = 'Y_MIRROR'
    veh_root[DISPLAY_MATRIX_KEY] = json.dumps(
        [[float(value) for value in row] for row in _DISPLAY_UNMIRROR])
    return True


def has_display_unmirror(obj):
    return bool(obj is not None and obj.get(DISPLAY_UNMIRROR_KEY))


def ancestor_has_display_unmirror(obj):
    current = obj
    while current is not None:
        if has_display_unmirror(current):
            return True
        current = current.parent
    return False


def display_unmirror_root(obj):
    """Outermost ancestor that carries the Blender-only GEM Y unmirror."""
    root = None
    current = obj
    while current is not None:
        if has_display_unmirror(current):
            root = current
        current = current.parent
    return root


def native_world_matrix(obj):
    """World matrix with the GEM display-root Y-unmirror peeled off.

    Vehicle/equipment import parks ``diag(1,-1,1)`` on an unapplied root so the
    viewport reads naturally. Safe export must use ``root^-1 @ object_world``
    or that display conversion is baked into the PLY and the game mirrors it
    again (inside-out mesh).
    """
    if obj is None:
        return Matrix.Identity(4)
    root = display_unmirror_root(obj)
    if root is None:
        return obj.matrix_world.copy()
    return root.matrix_world.inverted() @ obj.matrix_world


def is_collision_volume(obj):
    """True for EVLM .vol meshes and MDL-embedded primitive helpers."""
    if obj is None or getattr(obj, 'type', None) != 'MESH':
        return False
    return bool(obj.get(VOL_KEY)
                or obj.get(PRIMITIVE_VOL_KEY)
                or obj.get('gem2_vol_source'))


def is_vol_sidecar(obj):
    """True for an external EVLM .vol that should round-trip as a .vol file."""
    if not is_collision_volume(obj):
        return False
    return not bool(obj.get(PRIMITIVE_VOL_KEY))


def strip_display_unmirror_to_native(obj):
    """Undo this root's Blender-only Y unmirror, leaving native GEM world.

    Construction assemblies parent one vehicle root under another. Each
    imported vehicle already carries the display unmirror; keeping both
    flips child pieces on Y in the viewport. The ancestor keeps the
    display transform; this object returns to native GEM space.
    """
    if obj is None or not has_display_unmirror(obj):
        return False
    stored_raw = obj.get(DISPLAY_MATRIX_KEY)
    unmirror = _DISPLAY_UNMIRROR
    if stored_raw:
        try:
            unmirror = Matrix(json.loads(stored_raw))
        except (TypeError, ValueError, IndexError, RuntimeError):
            unmirror = _DISPLAY_UNMIRROR
    obj.matrix_world = unmirror.inverted() @ obj.matrix_world
    for key in (DISPLAY_UNMIRROR_KEY, DISPLAY_BASIS_KEY, DISPLAY_MATRIX_KEY):
        try:
            del obj[key]
        except KeyError:
            pass
    return True


def _new_vehicle_collection(host_collection, name, hidden=False):
    """Create a named child collection for vehicle helper geometry."""
    collection = bpy.data.collections.new(name)
    host_collection.children.link(collection)
    collection.hide_render = True
    collection.hide_viewport = bool(hidden)
    return collection


def _move_to_collection(obj, collection):
    if obj.name not in collection.objects:
        collection.objects.link(obj)
    for current in list(obj.users_collection):
        if current != collection:
            current.objects.unlink(obj)


def _style_vol_object(obj, referenced):
    """Make active collision visible; keep unreferenced sidecars out of view."""
    obj.display_type = 'WIRE'
    obj.show_in_front = bool(referenced)
    obj.hide_render = True
    obj.color = ((1.0, 0.18, 0.02, 1.0) if referenced
                 else (0.35, 0.35, 0.35, 1.0))
    obj['gem2_vehicle_volume_referenced'] = bool(referenced)


def _add_rigid_bone_binding(obj, arm_obj, bone_name):
    """Drive one rigid vehicle object from its named pose bone."""
    if not arm_obj or bone_name not in arm_obj.pose.bones:
        return False
    # Blender 5.2 shares vertex-group names AND weights with Mesh data, even
    # for bpy.data.objects.new(..., other.data). Clearing/rebinding one wheel
    # or collision instance otherwise rebinds every sibling to the last bone.
    # Isolate only conflicting bindings; identical SKIN data stays linked.
    if obj.data.users > 1 and any(group.name != bone_name for group in obj.vertex_groups):
        obj.data = obj.data.copy()
    for modifier in list(obj.modifiers):
        if modifier.type == 'ARMATURE' and modifier.name == RIGID_MOD_NAME:
            obj.modifiers.remove(modifier)
    for group in list(obj.vertex_groups):
        obj.vertex_groups.remove(group)
    group = obj.vertex_groups.new(name=bone_name)
    if obj.data.vertices:
        group.add(range(len(obj.data.vertices)), 1.0, 'REPLACE')
    modifier = obj.modifiers.new(name=RIGID_MOD_NAME, type='ARMATURE')
    modifier.object = arm_obj
    modifier.use_vertex_groups = True
    obj[RIGID_MOD_KEY] = modifier.name
    return True


def _mark_native_skin_binding(obj, arm_obj):
    """Keep imported palette weights and their shared skeleton preview."""
    names = json.loads(obj.get('gem2_ply_skin_names', '[]'))
    if not arm_obj or any(name not in arm_obj.data.bones for name in names):
        raise RuntimeError(_('export_assets.err.skin_binding', file=obj.name))
    modifier = next((mod for mod in obj.modifiers
                     if mod.type == 'ARMATURE' and mod.object == arm_obj), None)
    if modifier is None:
        raise RuntimeError(_('export_assets.err.skin_binding', file=obj.name))
    if RIGID_MOD_KEY in obj:
        del obj[RIGID_MOD_KEY]
    obj[SKIN_MOD_KEY] = modifier.name


def _find_mdl(dirpath, *, warnings=None):
    from .multipart_import import _choose_mdl_candidate
    from .import_recovery import read_mdl_candidates
    mdls = sorted(glob.glob(os.path.join(dirpath, '*.mdl')))
    candidates = read_mdl_candidates(mdls, warnings)
    with_views = [item for item in candidates if item[1]]
    if not candidates:
        return None
    return _choose_mdl_candidate(dirpath, with_views or candidates, warnings=warnings)[0]


def _find_volumeview_map(content):
    """Return every mesh view owned by each bone, including LODView entries.

    Only bone-local render commands and direct LOD items own meshes. Unknown
    nested properties must not lend their references to the enclosing bone.
    """
    return render_reference_map(content, primary_only=False)


def _primary_volumeview_map(content):
    """Choose the highest-detail view for Blender while retaining all MDL refs."""
    return render_reference_map(content, primary_only=True)


def _node_local_matrix(block):
    """Parse a flat MDL node transform into Blender matrix convention."""
    from .engine_text import blocks
    nodes = blocks(block)
    if len(nodes) != 1:
        raise ValueError('Expected exactly one MDL transform container')
    return _local_matrix_from_node(block, nodes[0])


def _local_matrix_from_node(text, node):
    info = node_transform(text, node, 'MDL volume')
    if info['matrix'] is not None:
        return row34_to_blender(info['matrix'])
    matrix = Matrix.Identity(4)
    if info['orientation'] is not None:
        matrix = ori_to_blender(info['orientation'])
    if info['position'] is not None:
        matrix.translation = Vector(info['position'])
    return matrix


def _volume_bone(text, node):
    bones = direct_commands(node, 'bone')
    if len(bones) > 1:
        raise ValueError('MDL Volume has multiple Bone attachments: ' + str(quoted_argument(text, node)))
    return quoted_argument(text, bones[0]) if bones else None


def _collision_attachment(ref, bones_by_name, root_bone, worlds, warnings):
    """Resolve GEM bone names before putting a volume in Blender's rest frame."""
    requested = ref['bone_name']
    if not requested:
        return '', ref['local_matrix'].copy()
    bone = bones_by_name.get(requested.casefold())
    if bone is None:
        from .import_recovery import warn
        bone = root_bone
        warn({'kind': 'volume_mount', 'volume': ref['volume_name'],
              'source': requested, 'bone': bone}, warnings)
    frame = worlds[bone] if bone else Matrix.Identity(4)
    return bone, frame @ ref['local_matrix']


def _find_volume_map(mdl_text):
    """Return collision Polyhedron references from top-level Volume blocks."""
    result = {}
    for node in volume_blocks(mdl_text):
        polyhedra = direct_commands(node, 'polyhedron')
        if len(polyhedra) > 1:
            raise ValueError('MDL Volume has multiple Polyhedron declarations: '
                             + str(quoted_argument(mdl_text, node)))
        filename = quoted_argument(mdl_text, polyhedra[0]) if polyhedra else None
        bone_name = _volume_bone(mdl_text, node)
        if not filename or not filename.casefold().endswith('.vol') or not bone_name:
            continue
        from .mdl_resources import normalized_read_reference
        filename = normalized_read_reference(filename)
        result.setdefault(filename.casefold(), []).append({
            'volume_name': quoted_argument(mdl_text, node),
            'filename': filename,
            'bone_name': bone_name,
            'local_matrix': _local_matrix_from_node(mdl_text, node),
        })
    return result


def _find_primitive_volumes(mdl_text):
    """Return top-level MDL Box/Cylinder/Sphere collision descriptions."""
    result = []
    for node in volume_blocks(mdl_text):
        bone_name = _volume_bone(mdl_text, node)
        if not bone_name:
            continue
        shape = None
        values = None
        for keyword, count in (('Box', 3), ('Cylinder', 2), ('Sphere', 1)):
            fields = direct_commands(node, keyword)
            if not fields:
                continue
            if len(fields) != 1:
                raise ValueError('MDL Volume has multiple %s declarations' % keyword)
            values = numeric_values(mdl_text, fields[0], count,
                                    'MDL Volume %r %s' % (quoted_argument(mdl_text, node), keyword))
            shape = keyword.lower()
            break
        if shape:
            result.append({
                'volume_name': quoted_argument(mdl_text, node),
                'shape': shape,
                'values': values,
                'bone_name': bone_name,
                'local_matrix': _local_matrix_from_node(mdl_text, node),
            })
    return result


def _create_primitive_volume_mesh(name, shape, values, cylinder_segments=24):
    """Create a centered GEM2 primitive helper mesh in local space."""
    if shape == 'box':
        hx, hy, hz = (float(value) * 0.5 for value in values)
        verts = [
            (-hx, -hy, -hz), (hx, -hy, -hz),
            (hx, hy, -hz), (-hx, hy, -hz),
            (-hx, -hy, hz), (hx, -hy, hz),
            (hx, hy, hz), (-hx, hy, hz),
        ]
        faces = [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (1, 2, 6, 5),
            (2, 3, 7, 6), (3, 0, 4, 7),
        ]
    elif shape == 'cylinder':
        import math
        radius, length = (float(value) for value in values)
        half = length * 0.5
        verts = []
        for z in (-half, half):
            for index in range(cylinder_segments):
                angle = 2.0 * math.pi * index / cylinder_segments
                verts.append((radius * math.cos(angle),
                              radius * math.sin(angle), z))
        faces = []
        for index in range(cylinder_segments):
            nxt = (index + 1) % cylinder_segments
            faces.append((index, nxt, cylinder_segments + nxt,
                          cylinder_segments + index))
        faces.append(tuple(reversed(range(cylinder_segments))))
        faces.append(tuple(range(cylinder_segments, cylinder_segments * 2)))
    elif shape == 'sphere':
        import math
        radius = float(values[0])
        segments = max(8, int(cylinder_segments))
        latitudes = max(4, segments // 2)
        verts = [(0., 0., radius)]
        for latitude in range(1, latitudes):
            angle = math.pi * latitude / latitudes
            ring_radius = radius * math.sin(angle)
            z = radius * math.cos(angle)
            for longitude in range(segments):
                azimuth = 2. * math.pi * longitude / segments
                verts.append((ring_radius * math.cos(azimuth), ring_radius * math.sin(azimuth), z))
        south = len(verts)
        verts.append((0., 0., -radius))
        faces = []
        for longitude in range(segments):
            following = (longitude + 1) % segments
            faces.append((0, 1 + longitude, 1 + following))
            for latitude in range(latitudes - 2):
                upper = 1 + latitude * segments
                lower = upper + segments
                faces.append((upper + longitude, lower + longitude,
                              lower + following, upper + following))
            lower = 1 + (latitudes - 2) * segments
            faces.append((lower + longitude, south, lower + following))
    else:
        raise ValueError('unsupported vehicle volume primitive: %s' % shape)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh


def import_vehicle_folder(dirpath, mdl_path=None, target_collection=None, def_path=None):
    """Import atomically; an unreadable required view is never a success."""
    if mdl_path is None:
        from .multipart_import import import_model_folder
        return import_model_folder(dirpath, target_collection=target_collection,
                                    def_path=def_path, native_root=True)['group']
    from .import_transaction import (
        snapshot_datablocks as _snapshot_datablocks,
        remove_new_datablocks as _remove_new_datablocks,
        restore_selection as _restore_selection,
    )
    snapshot = _snapshot_datablocks()
    collections = {item.as_pointer() for item in bpy.data.collections}
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    original_mode = active.mode if active is not None else 'OBJECT'
    try:
        return _import_vehicle_folder(
            dirpath, mdl_path, target_collection=target_collection, def_path=def_path)
    except Exception as import_error:
        _remove_new_datablocks(snapshot)
        for collection in list(bpy.data.collections):
            if collection.as_pointer() not in collections:
                bpy.data.collections.remove(collection)
        _restore_selection(selected, active)
        # PLY/MDL construction necessarily enters Object Mode while it builds
        # armatures.  If a later file fails, restore the caller's mode as well
        # as selection.  Leaving an unrelated mesh/armature in Object Mode is
        # especially easy to miss because the import itself already failed.
        restore_error = None
        try:
            if (active is not None and active.name in bpy.context.view_layer.objects
                    and original_mode != 'OBJECT'):
                bpy.context.view_layer.objects.active = active
                result = bpy.ops.object.mode_set(mode=original_mode)
                if 'FINISHED' not in result:
                    raise RuntimeError(
                        'Blender rejected mode restoration to ' + original_mode)
        except (AttributeError, ReferenceError, RuntimeError, TypeError) as exc:
            restore_error = exc
        if restore_error is not None:
            raise RuntimeError(
                'Vehicle import failed and original Blender mode %s could not '
                'be restored: %s' % (original_mode, restore_error)) from import_error
        raise


def _import_vehicle_folder(dirpath, mdl_path=None, target_collection=None, def_path=None):
    """按 MDL 骨局部契约导入完整载具文件夹。

    每个直属 VolumeView 都生成一个对象实例；同一 PLY 被多个骨引用时共享同一
    Mesh datablock。绑定部件的对象矩阵恒等于所属骨世界矩阵，不再猜测质心。
    """
    dirpath = os.path.abspath(dirpath)
    if not os.path.isdir(_filesystem_path(dirpath)):
        raise RuntimeError('目录不存在: %s' % dirpath)

    host_collection = resolve_link_collection(target_collection)
    if host_collection is None:
        raise RuntimeError('No scene collection is available for vehicle import')
    veh_root = bpy.data.objects.new(os.path.basename(dirpath), None)
    host_collection.objects.link(veh_root)
    veh_root[FOLDER_KEY] = dirpath
    veh_root['gem2_vehicle_root'] = True
    if def_path:
        veh_root['gem2_entity_def_path'] = os.path.abspath(def_path)
    vol_collection = _new_vehicle_collection(
        host_collection, veh_root.name + '__COLLISION_VOL')
    unused_vol_collection = _new_vehicle_collection(
        host_collection, veh_root.name + '__UNREFERENCED_VOL', hidden=True)
    veh_root['gem2_vehicle_vol_collection'] = vol_collection.name
    veh_root['gem2_vehicle_unused_vol_collection'] = unused_vol_collection.name

    warnings = []
    mdl_path = os.path.abspath(mdl_path) if mdl_path else _find_mdl(dirpath, warnings=warnings)
    from .import_recovery import record
    if mdl_path and (os.path.normcase(os.path.realpath(os.path.dirname(mdl_path))) !=
                     os.path.normcase(os.path.realpath(dirpath)) or not os.path.isfile(_filesystem_path(mdl_path))):
        raise RuntimeError('Invalid source MDL: %s' % mdl_path)
    arm_obj = None
    vv_map = {}
    vol_map = {}
    primitive_volumes = []
    world_mats = {}
    content = ''
    if mdl_path:
        content = read_resource_text(mdl_path)
        mdl_bones, mesh_parent = _parse_bones_flat(content)
        vv_map = _find_volumeview_map(content)
        vol_map = _find_volume_map(content)
        primitive_volumes = _find_primitive_volumes(content)
        if mdl_bones:
            arm_obj = build_armature(
                os.path.splitext(os.path.basename(mdl_path))[0],
                _root_list_from_flat(mdl_bones, mesh_parent), mesh_parent,
                mdl_path, preserve_rest_matrix=True,
                target_collection=host_collection)
            arm_obj.name = os.path.splitext(os.path.basename(mdl_path))[0] + '_Armature'
            arm_obj[FOLDER_KEY] = dirpath
            arm_obj.parent = veh_root
            if def_path:
                arm_obj['gem2_entity_def_path'] = os.path.abspath(def_path)
            stored = arm_obj.get('gem2_world_mats')
            if stored:
                world_mats = {
                    name: Matrix(rows)
                    for name, rows in json.loads(stored).items()
                }
        veh_root['gem2_vehicle_mdl_file'] = os.path.basename(mdl_path)
    from .sidecar_files import lod_info
    from .mdl_resources import normalized_read_reference, resource_read_path
    from .vehicle_render_parts import set_import_names
    primary_vv_map = _primary_volumeview_map(content)
    lod_references = lod_info(content)['files']
    veh_root['gem2_vehicle_armature'] = arm_obj.name if arm_obj else ''
    veh_root['gem2_vehicle_vv_map'] = json.dumps(vv_map)
    veh_root['gem2_vehicle_primary_vv_map'] = json.dumps(primary_vv_map)
    veh_root['gem2_vehicle_lod_files'] = json.dumps(lod_references)

    refs_by_file = {}
    for bone_name, refs in primary_vv_map.items():
        for ref in refs:
            ref = normalized_read_reference(ref)
            key = ref.casefold()
            refs_by_file.setdefault(key, []).append((bone_name, ref))

    imported = []
    skipped_ply = []
    if mdl_path:
        ply_files = [items[0][1] for items in refs_by_file.values()]
        skipped_ply = [os.path.basename(path) for path in glob.glob(os.path.join(dirpath, '*.ply'))
                       if os.path.basename(path).casefold() not in refs_by_file]
    else:
        ply_files = [os.path.basename(path) for path in glob.glob(os.path.join(dirpath, '*.ply'))]
    for filename in sorted(ply_files):
        ply = resource_read_path(dirpath, filename)
        refs = refs_by_file.get(filename.casefold(), [])
        try:
            obj, _arm, _helper = import_ply(
                ply, skip_mdl_transform=True, skip_armature=True,
                create_helpers=False, existing_armature=arm_obj,
                mdl_path_override=mdl_path,
                mesh_parent_override=refs[0][0] if refs else None,
                target_collection=host_collection)
        except Exception as exc:
            raise RuntimeError('PLY import failed %s: %s' % (filename, exc)) from exc

        obj[FOLDER_KEY] = dirpath
        obj['gem2_vehicle_ply_file'] = filename
        obj['gem2_vehicle_instance'] = 0
        bone_name = ''
        if refs:
            bone_name, _ref = refs[0]
            if bone_name not in world_mats:
                raise RuntimeError('VolumeView %s references unknown bone %s'
                                   % (filename, bone_name))
            obj[BONE_KEY] = bone_name
            obj.matrix_world = world_mats[bone_name]
        else:
            obj[BONE_KEY] = ''
            obj.matrix_world = Matrix.Identity(4)
        set_import_names(obj, filename, bone_name)
        obj['gem2_vehicle_home_matrix'] = json.dumps(
            [[float(value) for value in row] for row in obj.matrix_world])
        obj.parent = veh_root
        if obj.get('gem2_has_skin'):
            _mark_native_skin_binding(obj, arm_obj)
        elif bone_name and not _add_rigid_bone_binding(obj, arm_obj, bone_name):
            raise RuntimeError('VolumeView %s cannot bind bone %s'
                               % (filename, bone_name))
        imported.append(obj.name)

        # Each occurrence retains its original slot and independent rigid
        # binding. Export shares equivalent payloads and allocates different
        # files when their geometry or attachment compensation differs.
        for instance_index, (bone_name, _ref) in enumerate(refs[1:], 1):
            if bone_name not in world_mats:
                raise RuntimeError('VolumeView %s references unknown bone %s'
                                   % (filename, bone_name))
            # Object.copy retains native group definitions and modifiers. A
            # new linked mesh followed by rigid binding destroys SKIN weights.
            inst = (obj.copy() if obj.get(SKIN_MOD_KEY) else bpy.data.objects.new(
                '%s__%s' % (os.path.splitext(filename)[0], bone_name), obj.data))
            host_collection.objects.link(inst)
            for key in obj.keys():
                inst[key] = obj[key]
            set_import_names(inst, filename, bone_name)
            inst[BONE_KEY] = bone_name
            inst['gem2_vehicle_instance'] = instance_index
            inst.matrix_world = world_mats[bone_name]
            inst['gem2_vehicle_home_matrix'] = json.dumps(
                [[float(value) for value in row] for row in inst.matrix_world])
            inst.parent = veh_root
            if inst.get(SKIN_MOD_KEY):
                _mark_native_skin_binding(inst, arm_obj)
            elif not _add_rigid_bone_binding(inst, arm_obj, bone_name):
                raise RuntimeError('VolumeView %s cannot bind bone %s'
                                   % (filename, bone_name))
            imported.append(inst.name)
        print('[vehicle] imported %s -> %s' % (
            filename, ', '.join(b for b, _r in refs) if refs else '(unbound)'))

    vols = []
    bones_by_name = {name.casefold(): name for name in world_mats}
    roots = [b.name for b in arm_obj.data.bones if b.parent is None and b.name in world_mats] if arm_obj else []
    root_bone = next((name for name in roots if name.casefold() == 'basis'), next(iter(roots), ''))
    active_vols = 0
    unused_vols = 0
    vol_files = {items[0]['filename'] for items in vol_map.values()}
    vol_files.update(os.path.basename(path) for path in glob.glob(os.path.join(dirpath, '*.vol')))
    for filename in sorted(vol_files):
        vol = resource_read_path(dirpath, filename)
        refs = vol_map.get(filename.casefold(), [])
        try:
            obj = import_vol(vol, target_collection=host_collection)
            obj['gem2_vol_topology_hash'] = _mesh_topology_hash(obj.data)
            objects = [obj]
            for instance_index in range(1, len(refs)):
                inst = bpy.data.objects.new(
                    '%s__vol%d' % (os.path.splitext(filename)[0], instance_index),
                    obj.data)
                host_collection.objects.link(inst)
                for key in obj.keys():
                    inst[key] = obj[key]
                objects.append(inst)

            # No MDL reference means a sidecar/alternative collision shape. Keep
            # it in file-local space so it still round-trips byte-identically.
            referenced = bool(refs)
            assignments = refs or [{
                'volume_name': os.path.splitext(filename)[0],
                'filename': filename,
                'bone_name': '',
                'local_matrix': Matrix.Identity(4),
            }]
            for instance_index, (vol_obj, ref) in enumerate(
                    zip(objects, assignments)):
                bone_name, world_matrix = _collision_attachment(ref, bones_by_name, root_bone, world_mats, warnings)
                if referenced:
                    vol_obj.name = 'VOL__%s' % ref['volume_name']
                else:
                    vol_obj.name = 'VOL_UNUSED__%s' % os.path.splitext(filename)[0]
                vol_obj[VOL_KEY] = True
                vol_obj[FOLDER_KEY] = dirpath
                vol_obj['gem2_vol_file'] = filename
                vol_obj['gem2_vehicle_volume_name'] = ref['volume_name']
                vol_obj[BONE_KEY] = bone_name
                vol_obj['gem2_vehicle_instance'] = instance_index
                vol_obj['gem2_vehicle_volume_local_matrix'] = json.dumps(
                    [[float(value) for value in row]
                     for row in ref['local_matrix']])
                vol_obj.matrix_world = world_matrix
                vol_obj['gem2_vehicle_home_matrix'] = json.dumps(
                    [[float(value) for value in row] for row in world_matrix])
                vol_obj.parent = veh_root
                if bone_name and not _add_rigid_bone_binding(
                        vol_obj, arm_obj, bone_name):
                    raise RuntimeError('Volume %s cannot bind bone %s'
                                       % (ref['volume_name'], bone_name))
                _style_vol_object(vol_obj, referenced)
                _move_to_collection(
                    vol_obj, vol_collection if referenced else unused_vol_collection)
                if referenced:
                    active_vols += 1
                else:
                    unused_vols += 1
                vols.append(vol_obj.name)
        except Exception as exc:
            if refs:
                raise RuntimeError('VOL import failed %s: %s' % (filename, exc)) from exc
            print('[vehicle] vol fail %s: %s' % (filename, exc))

    primitive_names = []
    for ref in primitive_volumes:
        try:
            bone_name, world_matrix = _collision_attachment(ref, bones_by_name, root_bone, world_mats, warnings)
            shape = ref['shape']
            obj_name = 'VOL_%s__%s' % (shape.upper(), ref['volume_name'])
            mesh = _create_primitive_volume_mesh(
                obj_name, shape, ref['values'])
            obj = bpy.data.objects.new(obj_name, mesh)
            host_collection.objects.link(obj)
            obj[PRIMITIVE_VOL_KEY] = True
            obj[FOLDER_KEY] = dirpath
            obj['gem2_vehicle_volume_name'] = ref['volume_name']
            obj['gem2_vehicle_primitive_type'] = shape
            obj['gem2_vehicle_primitive_values'] = json.dumps(ref['values'])
            obj[BONE_KEY] = bone_name
            obj['gem2_vehicle_volume_local_matrix'] = json.dumps(
                [[float(value) for value in row]
                 for row in ref['local_matrix']])
            obj.matrix_world = world_matrix
            obj['gem2_vehicle_home_matrix'] = json.dumps(
                [[float(value) for value in row] for row in world_matrix])
            obj.parent = veh_root
            if bone_name and not _add_rigid_bone_binding(obj, arm_obj, bone_name):
                raise RuntimeError('Primitive Volume %s cannot bind bone %s'
                                   % (ref['volume_name'], bone_name))
            obj['gem2_vehicle_primitive_geometry_hash'] = \
                _mesh_geometry_hash(mesh)
            _style_vol_object(obj, True)
            _move_to_collection(obj, vol_collection)
            primitive_names.append(obj.name)
        except Exception as exc:
            raise RuntimeError('Primitive volume import failed %s: %s'
                               % (ref.get('volume_name', '?'), exc)) from exc
    veh_root['gem2_vehicle_primitive_volume_count'] = len(primitive_names)
    record({'group': veh_root, 'import_warnings': warnings})
    veh_root['gem2_vehicle_part_count'] = len(imported)
    veh_root['gem2_vehicle_imported_volume_names'] = json.dumps(
        [obj['gem2_vehicle_volume_name'] for obj in veh_root.children
         if obj.get(PRIMITIVE_VOL_KEY) or
         (obj.get(VOL_KEY) and obj.get('gem2_vehicle_volume_referenced'))])

    mtls = glob.glob(os.path.join(dirpath, '*.mtl'))
    bpy.ops.object.select_all(action='DESELECT')
    visible_parts = [bpy.data.objects.get(name) for name in imported]
    visible_parts = [obj for obj in visible_parts if obj is not None]
    for obj in visible_parts:
        obj.select_set(True)
    # GEM vehicle MDLs conventionally include basis mirrorY. Keep that
    # transform in native matrices for round-trip export, but present the
    # complete imported hierarchy in Blender's left/right convention.
    display_unmirrored = _apply_vehicle_display_basis(veh_root, world_mats)
    if display_unmirrored:
        print('[vehicle] GEM basis Y-mirror moved to the display root')
    bpy.context.view_layer.update()
    if arm_obj and visible_parts and all(obj.get(RIGID_MOD_KEY) for obj in visible_parts):
        arm_obj['gem2_ply_rigid_attachment'] = True
    from .native_ply import capture_import_state
    for obj in visible_parts:
        capture_import_state(obj, arm_obj)
    # Store Blender's decomposed native frame as well as the MDL home frame.
    # They can differ by float rounding even when the user has made no edit.
    for obj in veh_root.children:
        if obj.type == 'MESH':
            obj['gem2_vehicle_import_basis'] = json.dumps([list(row) for row in obj.matrix_basis])
    from .native_human_weights import configure_imported_deform
    configure_imported_deform(arm_obj, (obj for obj in veh_root.children if obj.type == 'MESH'))
    from .native_rig_contract import capture
    capture(arm_obj)
    from .native_binding_contract import capture_mesh, capture_root
    for obj in veh_root.children:
        if obj.type == 'MESH':
            capture_mesh(obj, arm_obj)
    capture_root(veh_root, arm_obj)
    bpy.context.view_layer.objects.active = (
        visible_parts[0] if visible_parts else veh_root)
    print('[vehicle] 导入完成: %d 主视图 PLY 实例, 跳过 %d 个旁路 PLY '
          '(%d LOD), %d vol (%d MDL引用可见, %d 未引用已隐藏), '
          '%d MDL原语, %d mtl, 骨架 %s '
          '(%d bones, %d primary / %d total VolumeView)'
          % (len(imported), len(skipped_ply), len(lod_references),
             len(vols), active_vols, unused_vols,
             len(primitive_names), len(mtls),
             arm_obj.name if arm_obj else '无',
             len(arm_obj.data.bones) if arm_obj else 0,
             sum(len(refs) for refs in primary_vv_map.values()),
             sum(len(refs) for refs in vv_map.values())))
    return veh_root


def _root_list_from_flat(mdl_bones, mesh_parent):
    """把平铺骨字典还原成 build_armature 需要的根骨列表。"""
    # build_armature 需要 {name, matrix/position/orientation, children, has_volumeview}
    # 从 flat 重建树
    children_of = {}
    for name, info in mdl_bones.items():
        p = info.get('parent')
        if p:
            children_of.setdefault(p, []).append(name)
    roots = [n for n in mdl_bones if not mdl_bones[n].get('parent')]

    def to_node(name):
        info = mdl_bones[name]
        node = {
            'name': name,
            'matrix': info.get('matrix'),
            'position': info.get('position'),
            'orientation': info.get('orientation'),
            'children': [to_node(c) for c in children_of.get(name, [])],
            'has_volumeview': info.get('has_volumeview', False),
            'volume_views': list(info.get('volume_views', [])),
            'bone_type': info.get('bone_type', ''),
            'is_revolute': info.get('is_revolute', False),
            'is_prizmatic': info.get('is_prizmatic', False),
            'params': info.get('params'),
            'limits': info.get('limits'),
            'speed': info.get('speed'),
            'duplicate_declarations': info.get('duplicate_declarations', 1),
        }
        return node

    return [to_node(r) for r in roots]


# ═══════════════════════════════════════════════════════════════
#  导出 (自动拆分)
# ═══════════════════════════════════════════════════════════════

_TEXTURE_FORMAT_EXTENSIONS = {
    'BMP': '.bmp',
    'DDS': '.dds',
    'JPEG': '.jpg',
    'JPEG2000': '.jp2',
    'PNG': '.png',
    'TARGA': '.tga',
    'TARGA_RAW': '.tga',
    'TIFF': '.tif',
}


def _material_texture_images(material):
    """Return ``(role_images, all_images)`` for one Blender material."""
    if not material or not material.use_nodes or not material.node_tree:
        return {}, []

    from .texture_export import resolve_material_image, material_image_candidates
    role_images = {role: image for role in ('diffuse', 'bump', 'specular')
                   if (image := resolve_material_image(material, role)) is not None}
    all_images = []
    seen = set()
    for role in ('diffuse', 'bump', 'specular'):
        for candidate in material_image_candidates(material, role):
            image = candidate['image']
            key = image.as_pointer()
            if key not in seen:
                seen.add(key)
                all_images.append(image)
    return role_images, all_images


def _resolved_image_path(image):
    raw = getattr(image, 'filepath_raw', '') or image.filepath
    if not raw:
        return ''
    try:
        resolved = bpy.path.abspath(raw, library=image.library)
    except TypeError:
        resolved = bpy.path.abspath(raw)
    return os.path.abspath(resolved) if resolved else ''


def _image_export_filename(image, source_path=''):
    """Choose a stable filename for external and packed Blender images."""
    raw = getattr(image, 'filepath_raw', '') or image.filepath
    filename = os.path.basename(source_path)
    if not filename and raw:
        filename = os.path.basename(raw.replace('\\', '/'))
    if not filename:
        filename = os.path.basename(image.name.replace('\\', '/'))

    # Blender may suffix duplicate datablocks after the real extension.
    match = re.match(r'^(.*\.(?:dds|tga|png|bmp|jpe?g|tiff?|ctm|ebm|tex))\.\d{3}$',
                     filename, re.IGNORECASE)
    if match:
        filename = match.group(1)
    if not os.path.splitext(filename)[1]:
        extension = _TEXTURE_FORMAT_EXTENSIONS.get(
            str(getattr(image, 'file_format', '') or '').upper(), '.png')
        filename += extension
    return filename


def _sha256_file(filepath):
    import hashlib
    digest = hashlib.sha256()
    with open(_filesystem_path(filepath), 'rb') as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _mdl_animation_references(mdl_path):
    """Return sequence names and their conventional or explicit ANM files."""
    if not mdl_path or not os.path.isfile(_filesystem_path(mdl_path)):
        return []
    content = read_resource_text(mdl_path)

    sequence_re = re.compile(r'\{\s*sequence\s+"([^"]+)"', re.IGNORECASE)
    file_re = re.compile(r'\{\s*file\s+"([^"]*\.anm)"\s*\}',
                         re.IGNORECASE)
    references = []
    for match in _live_matches(sequence_re, content):
        end = find_matching_brace(content, match.start())
        if end < 0:
            continue
        block = content[match.start():end + 1]
        explicit = _live_search(file_re, block)
        filename = explicit.group(1) if explicit else match.group(1) + '.anm'
        filename = filename.replace('/', os.sep).replace('\\', os.sep)
        references.append({
            'sequence': match.group(1),
            'file': filename,
        })
    return references


def _export_vehicle_animations(output_dir, src_dir, mdl_path, resource_plan=None, source_inventory=None):
    """Copy all ANM sidecars and audit every sequence declared by the MDL."""
    source_files = []
    if source_inventory is None:
        from .native_export_recovery import source_files as inventory_source
        source_inventory = inventory_source(src_dir, [])
    for relative in source_inventory.values():
        if relative.lower().endswith('.anm'):
            source_files.append((os.path.join(src_dir, relative), relative))
    source_files.sort(key=lambda item: item[1].casefold())

    copied = 0
    unchanged = 0
    available = set()
    for source, relative in source_files:
        available.add(relative.replace('\\', '/').casefold())
        destination = os.path.join(output_dir, relative)
        os.makedirs(_filesystem_path(os.path.dirname(destination)), exist_ok=True)
        if (os.path.isfile(_filesystem_path(destination)) and
                _sha256_file(destination) == _sha256_file(source)):
            unchanged += 1
        else:
            shutil.copy2(_filesystem_path(source), _filesystem_path(destination))
            copied += 1

    if resource_plan is not None:
        resource_plan.stage_animations()
    staged_mdl = (resource_plan.output_mdl if resource_plan else None) or (
        os.path.join(output_dir, os.path.basename(mdl_path)) if mdl_path else None)
    references = _mdl_animation_references(staged_mdl if staged_mdl and os.path.isfile(_filesystem_path(staged_mdl)) else mdl_path)
    missing = []
    missing_files = []
    for reference in references:
        from .mdl_resources import resource_read_path
        path = resource_read_path(output_dir, reference['file'])
        if not os.path.isfile(_filesystem_path(path)):
            missing.append('%s -> %s' % (
                reference['sequence'], reference['file']))
            missing_files.append(reference['file'].replace('\\', '/'))
    missing = list(dict.fromkeys(missing))
    fire_sequences = sorted({
        reference['sequence'] for reference in references
        if reference['sequence'].casefold().startswith('fire')
    }, key=str.casefold)

    print('[vehicle] animations: %d copied, %d unchanged, %d MDL refs, '
          '%d missing'
          % (copied, unchanged, len(references), len(missing)))
    if fire_sequences:
        print('[vehicle] fire sequences: %s' % ', '.join(fire_sequences))
    for entry in missing:
        print('[vehicle] animation missing: %s' % entry)
    return {
        'copied': copied,
        'unchanged': unchanged,
        'references': references,
        'fire_sequences': fire_sequences,
        'missing': missing,
        'missing_files': list(dict.fromkeys(missing_files)),
    }


def _export_vehicle_textures(output_dir, src_dir, parts, *, material_outputs=None,
                             include_local_materials=True, material_donors=None):
    """Stage vehicle textures beside the exported MTL files.

    Source MTL paths such as ``$/model/vehicle/body`` are localized to the
    copied texture basename. This makes a vehicle export self-contained and
    also respects images reassigned in Blender's material graph.
    """
    materials = []
    material_seen = set()
    material_by_source = {}
    material_by_filename = {}
    native_materials = {}
    explicit_materials = {material.as_pointer() for donors in (material_donors or {}).values()
                          for material in donors}
    for obj in parts:
        native_source = obj.get('gem2_ply_source')
        sections = []
        if native_source and os.path.isfile(_filesystem_path(native_source)):
            if native_source not in native_materials:
                from .native_ply_layout import read_layout
                with open(_filesystem_path(native_source), 'rb') as handle:
                    native_materials[native_source] = read_layout(handle.read())['meshes']
            sections = native_materials[native_source]
        for slot_index, slot in enumerate(obj.material_slots):
            material = slot.material
            if material is None:
                continue
            mtl_source = material.get('gem2_mtl_source') or material.get('gem2_ply_mtl_source', '')
            if (not include_local_materials
                    and os.path.normcase(os.path.realpath(mtl_source or '')) not in (material_outputs or {})
                    and material.as_pointer() not in explicit_materials):
                continue
            key = material.as_pointer()
            if key not in material_seen:
                material_seen.add(key)
                materials.append(material)
            if mtl_source:
                normalized = os.path.normcase(os.path.realpath(mtl_source))
                material_by_source.setdefault(normalized, []).append(material)
            else:
                material_by_filename.setdefault(
                    (material.name + '.mtl').casefold(), []).append(material)
            if slot_index < len(sections) and sections[slot_index]['material']:
                from .mdl_resources import resolve_ply_material_path
                from .mtl_source import material_stem
                current_source = resolve_ply_material_path(
                    native_source, material_stem(sections[slot_index]['material']) + '.mtl',
                    obj.get('gem2_ply_material_mdl'))
                # Separate-by-material compacts the slot list. A surviving
                # material keeps its own MTL, not the old section at this index.
                if (not mtl_source or os.path.basename(mtl_source).casefold()
                        != os.path.basename(current_source).casefold()):
                    continue
                normalized = os.path.normcase(os.path.realpath(current_source))
                donors = material_by_source.setdefault(normalized, [])
                if material not in donors:
                    donors.append(material)

    from .mtl_io import validated_native_material_dependencies
    native_documents = {material.as_pointer(): validated_native_material_dependencies(material)
                        for material in materials}
    recovery = [row for document in native_documents.values() if document
                for row in document.get('export_recovery', [])]
    legacy_imports = {pointer: bool(document and document.get('legacy_import'))
                      for pointer, document in native_documents.items()}
    native_dependencies = {
        pointer: {(row['role'], row['token']): row
                  for row in document['images'].get('_native_dependencies', [])}
        for pointer, document in native_documents.items() if document is not None}

    planned = {}
    copied = 0
    unchanged = 0
    variants = 0
    localized_refs = 0
    missing = []
    image_stems = {}
    unavailable_images = set()
    image_digests = {}
    stem_digests = {}
    from .texture_export import TextureStager
    native_stager = TextureStager(output_dir)
    local_stagers = {os.path.normcase(os.path.realpath(output_dir)): native_stager}

    def _remember_texture(ref, source_label, existed):
        nonlocal copied, unchanged, variants
        for row in [ref] + ref.get('_gem2_family', []):
            filename = os.path.relpath(row['path'], output_dir).replace('\\', '/')
            stem = os.path.splitext(filename)[0]
            digest = _sha256_file(row['path'])
            key = filename.casefold()
            if key not in planned:
                planned[key] = {'digest': digest, 'source': source_label}
                if os.path.normcase(os.path.realpath(row['path'])) in existed:
                    unchanged += 1
                else:
                    copied += 1
                if '#' in os.path.basename(stem):
                    variants += 1
            stem_digests[stem] = digest
        return os.path.splitext(os.path.relpath(ref['path'], output_dir))[0].replace('\\', '/')

    def _stage_file(source_path, *, folder=None):
        source_path = os.path.abspath(source_path)
        from .sidecar_files import _inside, relative_reference
        if folder is None:
            folder = ''
            source_root, resolved = os.path.realpath(src_dir), os.path.realpath(source_path)
            try:
                if os.path.normcase(os.path.commonpath((source_root, resolved))) == os.path.normcase(source_root):
                    owned = os.path.relpath(os.path.dirname(resolved), source_root)
                    folder = relative_reference(owned) if owned != '.' else ''
            except ValueError:
                pass  # External maps are allocated independently at the package root.
        # Already-packaged textures keep their owned directories. Flattening
        # a reimported independent child would mix it into a sibling's texture
        # namespace and rewrite otherwise unchanged MTLs on the next export.
        destination_dir = _inside(output_dir, folder) if folder else output_dir
        os.makedirs(_filesystem_path(destination_dir), exist_ok=True)
        identity = os.path.normcase(os.path.realpath(destination_dir))
        stager = local_stagers.get(identity)
        if stager is None:
            stager = local_stagers[identity] = TextureStager(destination_dir)
        existed = {os.path.normcase(os.path.realpath(os.path.join(destination_dir, name)))
                   for name in os.listdir(_filesystem_path(destination_dir))}
        # Allocate the whole family, not independent base/#variant names.
        ref = stager.stage_native_file(source_path)
        return _remember_texture(ref, source_path, existed)

    def _stage_variants(source_path):
        _stage_file(source_path)  # Idempotent; the family was reserved together.

    def _stage_image(image, context_label):
        image_key = image.as_pointer()
        if image_key in image_stems:
            return image_stems[image_key]

        policy = image_policies.get(image_key, {})
        packed = image.packed_file
        source_path = (policy.get('family_source') if not image.is_dirty and not packed else '')
        source_path = source_path or policy.get('recovered_source') or _resolved_image_path(image)
        if (not image.is_dirty and not packed and not image.has_data
                and not (source_path and os.path.isfile(_filesystem_path(source_path)))):
            # An unresolved imported Image is not an authored pixel edit.
            # Leave the native MTL token for the game's resource resolver;
            # the normal missing-texture summary makes this visible.
            missing.append('%s -> %s' % (
                context_label, source_path or image.filepath or image.name))
            unavailable_images.add(image_key)
            recovery.append({'object': context_label, 'material_recovery': 'texture_unavailable',
                             'token': source_path or image.filepath or image.name})
            stem = None
        elif (image.is_dirty or packed or policy.get('scene_source')
                or not (source_path and os.path.isfile(_filesystem_path(source_path)))):
            # Use the same verified family policy as ordinary export. Edited
            # pixels/packed bytes own the primary; its native #variants must
            # follow the newly allocated stem, even with a stale/missing file.
            from .texture_export import convert_staged_to_tga
            existed = {os.path.normcase(os.path.realpath(os.path.join(output_dir, name)))
                       for name in os.listdir(_filesystem_path(output_dir))}
            ref = pixel_stager.stage(image, source_label=context_label, strict=True,
                preserve_native=True, family_source=policy.get('family_source', ''))
            if image.is_dirty or not packed:
                convert_staged_to_tga([ref])
            stem = _remember_texture(ref, context_label, existed)
        elif source_path and os.path.isfile(_filesystem_path(source_path)):
            stem = _stage_file(source_path)
        else:
            missing.append('%s -> %s' % (
                context_label, source_path or image.filepath or image.name))
            stem = None
        image_stems[image_key] = stem
        image_digests[image_key] = stem_digests.get(stem) if stem else None
        return stem

    # A child can use an MTL owned by its parent. Its local MTL walk below
    # cannot discover that dependency, so resolve verified packed families
    # before staging Images. Otherwise the first child output misses #maps
    # that a later parent export extracts, making cold/warm exports differ.
    from .mtl_io import _collect_search_dirs, _search_texture_file
    from .pak_io import is_packed_cache_path, packed_texture_variants
    for material in materials:
        document = native_documents.get(material.as_pointer())
        material_source = str(material.get('gem2_mtl_source') or
                              material.get('gem2_ply_mtl_source') or '')
        if not material_source or document is None:
            continue
        dependencies = list(document['images'].get('_native_dependencies', []))
        role_images, _all_images = _material_texture_images(material)
        for role, image in role_images.items():
            row = document['images'].get(role)
            path = _resolved_image_path(image)
            # A reassigned Image is an explicit editable binding, not a
            # request to restore the old role's native packed family.
            if (row and path and row.get('path') and
                    os.path.normcase(os.path.realpath(path)) ==
                    os.path.normcase(os.path.realpath(row['path']))):
                dependencies.append(row)
        search_dirs = _collect_search_dirs(material_source, os.path.dirname(material_source))
        for row in dependencies:
            path = row.get('path')
            if not path or not is_packed_cache_path(path):
                continue
            packed_texture_variants(row['token'], search_dirs)
            # Populate the cache only. Staging each variant independently
            # would reserve the same family repeatedly under different names.

    role_stems = {}
    role_digests = {}
    from .texture_export import TextureStager
    pixel_stager = TextureStager(output_dir)
    image_policies = {}
    from .gem2_export import _native_texture_policy
    for material in materials:
        role_images, _all_images = _material_texture_images(material)
        for role, image in role_images.items():
            policy = _native_texture_policy(material, image, role)
            recovery.extend(policy.get('export_recovery', []))
            if policy['native']:
                image_policies[image.as_pointer()] = policy
    for material in materials:
        role_images, all_images = _material_texture_images(material)
        for image in all_images:
            _stage_image(image, material.name)
        mapped = {}
        for role, image in role_images.items():
            stem = _stage_image(image, '%s:%s' % (material.name, role))
            if stem:
                mapped[role] = stem
        role_stems[material.as_pointer()] = mapped
        role_digests[material.as_pointer()] = {
            role: image_digests.get(image.as_pointer()) for role, image in role_images.items()}

    from .mdl_resources import read_resource_document
    from .multipart_export import _material_filename
    material_targets = {}
    bound_materials = {material.as_pointer() for donors in (material_donors or {}).values()
                       for material in donors}

    def add_material_target(source, relative):
        # os.walk retains authored case/backslashes, while a resource plan
        # uses canonical source identities and forward slashes. These can be
        # two spellings of the same write, not two material dependencies.
        # Processing that MTL twice looks up already-localized height/lightmap
        # tokens against the original source and produces false missing maps.
        key = os.path.normcase(os.path.normpath(relative))
        previous = material_targets.get(key)
        if (previous is not None and os.path.normcase(os.path.realpath(previous[0]))
                != os.path.normcase(os.path.realpath(source))):
            raise RuntimeError(_('export_assets.err.material_conflict', file=relative))
        material_targets.setdefault(key, (source, relative))

    if include_local_materials:
        scan_root = _filesystem_path(src_dir, force=True)
        for walk_root, _dirs, files in os.walk(scan_root):
            for filename in files:
                if filename.lower().endswith('.mtl'):
                    relative = os.path.relpath(os.path.join(walk_root, filename), scan_root)
                    add_material_target(os.path.join(src_dir, relative), relative)
    for source, names in (material_outputs or {}).items():
        for relative in names:
            from .sidecar_files import relative_reference
            add_material_target(source, relative_reference(relative))
    for source_mtl, relative in sorted(material_targets.values(), key=lambda row: (row[1].casefold(), row[0].casefold())):
            filename = os.path.basename(source_mtl)
            output_mtl = os.path.join(output_dir, relative)
            if not os.path.isfile(_filesystem_path(output_mtl)):
                continue

            normalized = os.path.normcase(os.path.realpath(source_mtl))
            defaults = (material_by_source.get(normalized) or
                        material_by_filename.get(filename.casefold()) or [])
            # Rebuilt copies can share an import source while writing separate
            # MTLs. Their live bindings belong to the allocated output filename.
            key = os.path.normcase(os.path.normpath(relative))
            explicit = (material_donors or {}).get(key)
            donors = list(explicit or [])
            donors.extend(material for material in defaults
                          if material.as_pointer() not in bound_materials and material not in donors
                          and (explicit is None or _material_filename(material).casefold()
                               == os.path.basename(relative).casefold()))
            # Preserve sidecar authoring when it agrees with the scene. When
            # known bindings changed on disk, the imported scene contract and
            # its current Blender edits give one consistent material to export.
            source_contract, scene_document = None, None
            for material in donors:
                document = native_documents.get(material.as_pointer())
                if document is not None:
                    from .native_material import shader_contract_signature
                    if source_contract is None:
                        source_contract = shader_contract_signature(read_resource_document(source_mtl)[0])
                    if source_contract != shader_contract_signature(document['text']):
                        from .export_recovery import material_recovery
                        recovery.append(material_recovery(material, 'material_snapshot', filename))
                        scene_document = scene_document or document
            mappings = [role_stems.get(material.as_pointer(), {}) for material in donors] or [{}]
            search_dirs = _collect_search_dirs(
                source_mtl, os.path.dirname(source_mtl))
            content, encoding = read_resource_document(output_mtl)
            output_content, output_encoding = content, encoding
            if scene_document is not None:
                content, encoding = scene_document['text'], scene_document['encoding']
            from .native_material import TEXTURE_KEYS, directives, material_signature, patch_mtl
            from .native_material import matching_native_texture_token
            if donors and len({material_signature(material, content,
                    legacy_import=legacy_imports[material.as_pointer()])
                    for material in donors}) > 1:
                raise RuntimeError(_('export_assets.err.material_conflict', file=relative))

            def _material_texture_reference(stem):
                return os.path.relpath(os.path.join(output_dir, stem),
                    os.path.dirname(output_mtl)).replace('\\', '/')

            def _localize(role, texture_ref):
                nonlocal localized_refs
                stems = [mapped.get(role) for mapped in mappings]
                recorded = [native_dependencies.get(material.as_pointer(), {}).get((role, texture_ref))
                            for material in donors]
                recorded = [row for row in recorded if row is not None]
                if recorded:
                    revisions = {(os.path.normcase(os.path.realpath(row['path'])) if row['path'] else '',
                                  row['sha256']) for row in recorded}
                    if len(revisions) > 1:
                        raise RuntimeError(_('export_assets.err.material_conflict', file=relative))
                    # A duplicate native slot is not the first modeled Image
                    # of that role, nor is a missing snapshot a lookup permit.
                    stems = [None for _mapping in mappings]
                if role in {'height', 'lightmap'}:
                    from .mtl_source import texture_read_token
                    if not texture_read_token(texture_ref):
                        missing.append('%s -> %s' % (relative, texture_ref))
                        return texture_ref
                if not recorded and not texture_ref.startswith('$'):
                    # Generic export may already have localized this encoded
                    # slot. Re-reading that token against the original source
                    # falsely reports a missing map, or chooses another file.
                    from .texture_resources import TEXTURE_FORMATS
                    local = os.path.realpath(os.path.join(os.path.dirname(output_mtl),
                        texture_ref.replace('\\', os.sep).replace('/', os.sep)))
                    try:
                        inside = os.path.commonpath((os.path.realpath(output_dir), local)) == os.path.realpath(output_dir)
                    except ValueError:
                        inside = False
                    if inside and any(os.path.isfile(_filesystem_path(local + extension))
                                      for extension in ('', *TEXTURE_FORMATS)):
                        if not any(stems):
                            return texture_ref
                source_texture = ((recorded[0]['path'] or None) if recorded else
                                  _search_texture_file(texture_ref, search_dirs,
                                                       exact=role in {'height', 'lightmap'}))
                if source_texture and is_packed_cache_path(source_texture):
                    packed_texture_variants(texture_ref, search_dirs)
                if not donors and source_texture:
                    # An unchanged, unmodeled local LOD material keeps its
                    # authored directory relationship. Do not flatten its
                    # maps or rewrite a native sidecar simply to re-copy it.
                    from .sidecar_files import relative_reference
                    try:
                        owned = relative_reference(os.path.relpath(source_texture, src_dir))
                        owner = relative_reference(os.path.relpath(source_mtl, src_dir))
                        expected = os.path.relpath(source_texture, os.path.dirname(source_mtl)).replace('\\', '/')
                        from .texture_resources import TEXTURE_FORMATS
                        explicit_extension = os.path.splitext(texture_ref)[1].casefold() in TEXTURE_FORMATS
                        if not explicit_extension:
                            expected = os.path.splitext(expected)[0]
                        keep_local = (owner.casefold() == relative.replace('\\', '/').casefold()
                                      and expected.casefold() == texture_ref.replace('\\', '/').casefold())
                    except ValueError:
                        keep_local = False
                    if keep_local:
                        stem = _stage_file(source_texture, folder=os.path.dirname(owned))
                        reference = os.path.relpath(os.path.join(output_dir, stem),
                                                   os.path.dirname(output_mtl)).replace('\\', '/')
                        if explicit_extension:
                            reference += os.path.splitext(source_texture)[1]
                        return reference
                fallback = None
                if any(not stem for stem in stems):
                    if source_texture:
                        fallback = _stage_file(source_texture)
                        _stage_variants(source_texture)
                    else:
                        missing.append('%s -> %s' % (relative, texture_ref))
                stems = [stem or fallback for stem in stems]
                # One native MTL cannot encode two different instance textures.
                # Compare staged content so equivalent image/material copies
                # remain valid even when their Blender names differ.
                fallback_digest = _sha256_file(source_texture) if fallback else None
                signatures = ({role_digests.get(material.as_pointer(), {}).get(role) or fallback_digest
                               for material in donors} if donors and not recorded else {fallback_digest})
                if len(signatures) > 1:
                    raise RuntimeError(_('export_assets.err.material_conflict', file=relative))
                stem = stems[0]
                if not stem:
                    # A saved project can have local texture tokens while its
                    # supplied vanilla MTL uses game-native paths. Recover only
                    # an exact role/basename match when that scene Image has no
                    # readable data, not an authored replacement with pixels.
                    unreadable = any(
                        image is not None and image.as_pointer() in unavailable_images
                        for material in donors
                        for image in [_material_texture_images(material)[0].get(role)])
                    token = matching_native_texture_token(output_content, role, texture_ref) if unreadable else None
                    if token:
                        if token != texture_ref:
                            recovery.append({'object': relative,
                                'material_recovery': 'texture_native_reference',
                                'token': texture_ref + ' -> ' + token})
                        return token
                    return texture_ref
                localized_refs += 1
                # Copied shared MTLs need a path from their own directory to
                # the staged texture. A bare basename would still point at
                # the old shared resource (or a different sibling texture).
                return _material_texture_reference(stem)

            # Share the importer's live grammar, and replace only the direct
            # filename value. Nested options/comments are not extra arguments.
            rows, _end = directives(content)
            existing_roles, replacements = set(), []
            for row in rows:
                role = row['key']
                if role not in TEXTURE_KEYS or len(row['tokens']) != 1:
                    continue
                token = row['tokens'][0]
                spelling = token.group()
                texture_ref = spelling.strip('"')
                if any(native_dependencies.get(material.as_pointer(), {}).get(
                        (role, texture_ref), {}).get('export_skipped') for material in donors):
                    replacements.append((*row['span'], ''))
                    continue
                localized_ref = _localize(role, texture_ref)
                existing_roles.add(role)
                if localized_ref != texture_ref:
                    replacements.append((*token.span(), '"' + localized_ref + '"'))
            localized = content
            for start, end, replacement in reversed(replacements):
                localized = localized[:start] + replacement + localized[end:]
            if donors:
                added_roles = {}
                for role in ('diffuse', 'bump', 'specular'):
                    if role in existing_roles or not any(mapped.get(role) for mapped in mappings):
                        continue
                    digests = {role_digests.get(material.as_pointer(), {}).get(role)
                               for material in donors}
                    if len(digests) > 1:
                        raise RuntimeError(_('export_assets.err.material_conflict', file=relative))
                    # A newly authored slot has the same directory contract
                    # as an existing one. A bare package-root texture stem is
                    # unreadable from a localized shared MTL subdirectory.
                    added_roles[role] = _material_texture_reference(mappings[0][role])
                localized = patch_mtl(localized, donors[0], added_roles,
                    legacy_import=legacy_imports[donors[0].as_pointer()])
            if localized != output_content or encoding != output_encoding:
                with open(_filesystem_path(output_mtl), 'wb') as handle:
                    handle.write(localized.encode(encoding))

    unique_missing = list(dict.fromkeys(missing))
    print('[vehicle] textures: %d copied, %d unchanged, %d variants, '
          '%d MTL refs localized, %d missing'
          % (copied, unchanged, variants, localized_refs,
             len(unique_missing)))
    for entry in unique_missing[:20]:
        print('[vehicle] texture missing: %s' % entry)
    if len(unique_missing) > 20:
        print('[vehicle] texture missing: ... and %d more'
              % (len(unique_missing) - 20))
    return {
        'copied': copied,
        'unchanged': unchanged,
        'variants': variants,
        'localized_refs': localized_refs,
        'missing': unique_missing,
        'export_recovery': recovery,
    }


def _vehicle_entity_name(root_obj, src_dir, mdl_path=None):
    """Keep the DEF entity identity when its model filename differs."""
    if mdl_path:
        from .entity_resources import find_source_entity_def
        source_def = find_source_entity_def(src_dir, mdl_path,
            definition=root_obj.get('gem2_entity_def_path'), allow_ambiguous=True)
        if source_def:
            return os.path.splitext(os.path.basename(source_def))[0]
        # Models without a matching DEF retain the original filename fallback.
        name = os.path.splitext(os.path.basename(mdl_path))[0].strip()
        if name:
            return name
    name = os.path.basename(os.path.normpath(src_dir)).strip()
    if name and name not in {'.', os.sep, '/'}:
        return name
    return str(getattr(root_obj, 'name', '') or 'vehicle')


def _resolve_entity_output_dir(chosen_dir, entity_name, test_copy=False):
    """Write whole-package exports into <chosen>/<entity>/, without double-nesting."""
    chosen = os.path.abspath(chosen_dir)
    entity_name = str(entity_name or '').strip()
    if not entity_name:
        return chosen
    from .native_test_copy import test_name
    output_name = test_name(entity_name) if test_copy else entity_name
    if os.path.basename(chosen).casefold() == output_name.casefold():
        return chosen
    if test_copy and os.path.basename(chosen).casefold() == entity_name.casefold():
        return os.path.join(os.path.dirname(chosen), output_name)
    return os.path.join(chosen, output_name)


def _vehicle_export_roots(context):
    from .native_assembly import assembly_ancestor
    owner = assembly_ancestor(context.active_object)
    if owner is not None:
        return [owner]
    active = context.active_object
    while active and not active.get('gem2_vehicle_root'):
        active = active.parent
    if active:
        return [active]
    selected = []
    for obj in context.selected_objects:
        owner = assembly_ancestor(obj)
        while obj and not obj.get('gem2_vehicle_root'):
            obj = obj.parent
        owner = owner if owner is not None else obj
        if owner is not None and owner not in selected:
            selected.append(owner)
    if selected:
        return selected
    roots = [obj for obj in context.scene.objects if obj.get('gem2_vehicle_root')
             and assembly_ancestor(obj) in (None, obj)]
    return roots


def _resolve_vehicle_root(context, recoveries=None):
    roots = _vehicle_export_roots(context)
    if len(roots) != 1:
        raise RuntimeError(_('export_assets.err.multiple_roots' if roots else 'export_assets.err.missing_root'))
    if recoveries is not None:
        from .native_binding_contract import model_root
        if model_root(context.active_object) is not roots[0]:
            kind = 'root_selected' if any(model_root(obj) is roots[0] for obj in context.selected_objects) else 'root_unique'
            recoveries.append({'route_recovery': kind, 'object': roots[0].name})
    return roots[0]


from .support_diagnostics import trace_operation as _trace_operation


@_trace_operation('gem2.export_vehicle_folder')
def export_vehicle_folder(output_dir, root_obj=None, target_game=None,
                          item_icon_settings=None, export_highest_lod_only=False,
                          progress=None, _staging=False, _summary=None,
                          export_fix_headgear_root=True, rebuild_vehicle_def=False,
                          _preserve_layout=False, export_object_type='AUTO',
                          _package_source_dir=None, _package_stage_dir=None,
                          _resource_allocation=None, test_copy=False):
    from .export_options import object_mode
    with object_mode(bpy.context):
        if root_obj is None and not _staging:
            roots = _vehicle_export_roots(bpy.context)
            if len(roots) > 1:
                from .native_batch_export import export_models
                return export_models(output_dir, roots, summary=_summary,
                    target_game=target_game, item_icon_settings=item_icon_settings,
                    export_highest_lod_only=export_highest_lod_only, progress=progress,
                    export_fix_headgear_root=export_fix_headgear_root,
                    rebuild_vehicle_def=rebuild_vehicle_def, export_object_type=export_object_type,
                    test_copy=test_copy)
        return _export_vehicle_folder(output_dir, root_obj, target_game,
                                      item_icon_settings, export_highest_lod_only,
                                      progress, _staging, _summary,
                                      export_fix_headgear_root, rebuild_vehicle_def,
                                      _preserve_layout, export_object_type,
                                      _package_source_dir, _package_stage_dir,
                                      _resource_allocation, test_copy)


def _export_vehicle_folder(output_dir, root_obj=None, target_game=None,
                           item_icon_settings=None, export_highest_lod_only=False,
                           progress=None, _staging=False, _summary=None,
                           export_fix_headgear_root=True, rebuild_vehicle_def=False,
                           _preserve_layout=False, export_object_type='AUTO',
                           _package_source_dir=None, _package_stage_dir=None,
                           _resource_allocation=None, test_copy=False):
    """Export current native entity edits and optionally convert its MDL dialect.

    PLY/VOL records retain their native layout; different instance edits receive
    separate resources. ``target_game`` may be ``PRESERVE`` (default), ``GOH`` or ``MOWAS2``; conversion is
    limited to known incompatible MDL syntax. The opt-out headgear repair
    additionally normalizes a proven legacy rigid inventory root, never a
    vehicle/human skeleton or a GOH-target export.
    Whole-package output is nested into an entity-named subfolder unless the
    chosen directory already has that name. ``test_copy`` adds a test suffix
    to the package and its root DEF entry points, retaining native resources.
    """
    output_dir = os.path.abspath(output_dir)
    from .export_policy import normalize_target, normalize_object_type, classify_export_object
    target_name = normalize_target(target_game)
    export_object_type = normalize_object_type(export_object_type)
    if rebuild_vehicle_def and target_name != 'GOH':
        raise ValueError('Vanilla vehicle DEF rebuild requires the GOH target')
    if rebuild_vehicle_def and export_object_type not in {'AUTO', 'VEHICLE'}:
        raise RuntimeError(_('export_type.err.tank_rebuild'))
    from .export_options import flush_edit_mode, report_progress
    from . import sidecar_files
    route_recoveries = []
    if root_obj is None:
        root_obj = _resolve_vehicle_root(bpy.context, route_recoveries)
    from .native_assembly import (validated_children, directory_is_managed, export_children,
                                  rewrite_placements, shared_package_parts)
    assembly_children = validated_children(root_obj)
    flush_edit_mode(root_obj.children)
    bpy.context.view_layer.update()
    report_progress(progress, 0.02)

    from .native_export_recovery import relink_source_folder
    src_dir = relink_source_folder(root_obj, bpy.data.filepath, route_recoveries)
    if not src_dir or not os.path.isdir(_filesystem_path(src_dir)):
        raise RuntimeError('载具来源目录缺失: %s' % src_dir)
    mdl_filename = str(root_obj.get('gem2_vehicle_mdl_file') or '')
    if mdl_filename:
        if os.path.basename(mdl_filename) != mdl_filename:
            raise RuntimeError('载具原始 MDL 文件名无效: %s' % mdl_filename)
        mdl_path = os.path.join(src_dir, mdl_filename)
        if not os.path.isfile(_filesystem_path(mdl_path)):
            raise RuntimeError('载具原始 MDL 已丢失: %s' % mdl_path)
    else:
        mdl_path = _find_mdl(src_dir)
    from .entity_resources import source_entity_contract
    selected_def = root_obj.get('gem2_entity_def_path')
    classification = classify_export_object(source_entity_contract(
        mdl_path, definition=selected_def, allow_ambiguous=True), export_object_type)
    if target_name != 'PRESERVE' and not mdl_path and not assembly_children:
        raise RuntimeError('Explicit native export target requires a source MDL')
    from .native_binding_contract import model_meshes, validate_root
    arm_obj = validate_root(root_obj)
    if arm_obj is not None:
        from .native_rig_contract import validate
        validate(arm_obj)
    goh_def_plan = None
    if rebuild_vehicle_def:
        if not mdl_path:
            raise RuntimeError('载具文件夹没有可用于 GOH DEF 的 MDL')
        # GOH regenerates its DEF under the MDL name; use that new identity.
        from .def_compat import prepare_vanilla_goh_def
        goh_def_plan = prepare_vanilla_goh_def(src_dir, mdl_path, def_path=selected_def)
        entity_name = goh_def_plan['entity_name']
    else:
        entity_name = _vehicle_entity_name(root_obj, src_dir, mdl_path)
    if not _preserve_layout:
        output_dir = _resolve_entity_output_dir(output_dir, entity_name, test_copy)
    if not _staging:
        from .multipart_export import _commit_staged_files
        from .native_export_recovery import stage_parent, source_scope
        parent, overlap = stage_parent(src_dir, output_dir)
        if overlap:
            route_recoveries.append({'route_recovery': 'overlap_staged', 'object': output_dir})
        os.makedirs(_filesystem_path(parent), exist_ok=True)
        summary = {}
        # tempfile must retain an extended path for cleanup of deep resources.
        # Keep the logical stage path ordinary for Blender and resource names.
        with source_scope(src_dir, output_dir), tempfile.TemporaryDirectory(
                prefix='.vehicle_stage_', dir=_filesystem_path(parent, force=True)) as stage_path:
            stage = os.path.join(parent, os.path.basename(stage_path))
            from .authored_animation import output_scope
            staged_model = stage if _preserve_layout else _resolve_entity_output_dir(stage, entity_name, test_copy)
            with output_scope(staged_model, output_dir):
                staged = export_vehicle_folder(
                    stage, root_obj, target_name, item_icon_settings,
                    export_highest_lod_only, progress, _staging=True, _summary=summary,
                    export_fix_headgear_root=export_fix_headgear_root,
                    rebuild_vehicle_def=rebuild_vehicle_def,
                    _preserve_layout=_preserve_layout, export_object_type=export_object_type,
                    test_copy=test_copy)
            # Source files can be replaced while templates/textures/icons are
            # staging. Recheck before commit; a successful initial preflight
            # is not permission to mix two native resource revisions.
            current_armature = validate_root(root_obj)
            if current_armature is not None:
                from .native_rig_contract import validate
                validate(current_armature)
            cleanup = sidecar_files.prepare_asset_commit(output_dir, staged)
            stale = {name.casefold() for name in cleanup['stale']}
            summary['retained_output_files'] = cleanup['retained']
            _commit_staged_files(staged, output_dir,
                                 lambda relative: relative.replace('\\', '/').casefold() in stale)
            from .export_options import rebase_output_paths
            rebase_output_paths(summary, staged, output_dir)
        summary['output_dir'] = output_dir
        summary.setdefault('export_recovery', []).extend(route_recoveries)
        root_obj['gem2_vehicle_last_export_assets'] = json.dumps(summary)
        if summary.get('mdl_compatibility'):
            root_obj['gem2_vehicle_last_mdl_compat'] = json.dumps(summary['mdl_compatibility'])
        if summary.get('def_compatibility'):
            root_obj['gem2_vehicle_last_def_compat'] = json.dumps(summary['def_compatibility'])
        if _summary is not None:
            _summary.update(summary)
        report_progress(progress, 1.0)
        return output_dir

    os.makedirs(output_dir, exist_ok=True)
    from .native_export_recovery import source_files
    source_inventory = source_files(src_dir, route_recoveries)
    # Managed construction pieces share the outer package, not just their
    # child directory. A legitimate ../common MTL must keep that relationship.
    package_source_dir = os.path.abspath(_package_source_dir or src_dir)
    package_stage_dir = os.path.abspath(_package_stage_dir or output_dir)
    from .portable_resources import ResourceAllocation
    resource_allocation = _resource_allocation or ResourceAllocation(package_source_dir, package_stage_dir)
    resource_allocation.check_scope(package_source_dir, package_stage_dir)
    if _resource_allocation is None:
        from .native_part_export import allocate_material_variants
        allocate_material_variants([obj for obj in root_obj.children_recursive
                                    if obj.type == 'MESH' and not is_collision_volume(obj)],
                                   resource_allocation)
    mdl_text = ''
    source_mdl_text = ''
    resource_plan = None
    skeleton_recoveries = []
    mdl_encoding = None
    lod = {'had_lod': False, 'files': [], 'highest_only': bool(export_highest_lod_only)}
    excluded_lod = set()
    if mdl_path:
        mdl_text, mdl_encoding = read_resource_document(mdl_path)
        source_mdl_text = mdl_text
        from .native_rig_contract import rewrite_mdl
        mdl_text = rewrite_mdl(arm_obj, mdl_text, meshes=model_meshes(root_obj),
                               recoveries=skeleton_recoveries)
        lod.update(sidecar_files.lod_info(source_mdl_text))
        if export_highest_lod_only:
            detail_text = sidecar_files.highest_detail_mdl(mdl_text)
            remaining = {name.casefold() for name in sidecar_files.referenced_sidecar_names(detail_text, include_engine=True)}
            excluded_lod = {name.casefold() for name in lod['files']} - remaining
            # A different state/variant MDL can still require a file omitted
            # by the selected MDL. Do not break those retained contracts.
            for alternate in glob.glob(os.path.join(src_dir, '*.mdl')):
                if os.path.normcase(os.path.abspath(alternate)) == os.path.normcase(os.path.abspath(mdl_path)):
                    continue
                try:
                    alternate_text = sidecar_files.highest_detail_mdl(read_resource_text(alternate))
                except (ValueError, RuntimeError, OSError) as error:
                    route_recoveries.append({'route_recovery': 'source_model_opaque',
                                             'object': os.path.basename(alternate) + ': ' + str(error)})
                    continue
                excluded_lod.difference_update(
                    name.casefold() for name in sidecar_files.referenced_sidecar_names(alternate_text, include_engine=True))
        from .portable_resources import ModelResourcePlan
        from .native_rig_contract import renamed_bones
        resource_plan = ModelResourcePlan(output_dir, mdl_path,
            output_mdl=os.path.join(output_dir, os.path.basename(mdl_path)),
            package_source_dir=package_source_dir, package_stage_dir=package_stage_dir,
            allocation=resource_allocation, bone_names=renamed_bones(arm_obj),
            written_plys=[obj.get('gem2_ply_source') for obj in model_meshes(root_obj)
                          if obj.type == 'MESH' and obj.get('gem2_vehicle_ply_file')])
        resource_plan.export_recovery.extend(skeleton_recoveries)

    world_mats = {}
    if arm_obj and arm_obj.get('gem2_world_mats'):
        from .native_rig_contract import export_frames
        world_mats = export_frames(arm_obj)[0]

    from .native_part_export import render_parts
    parts = render_parts(root_obj)
    # Copying unrepresented source PLYs is intended for LODs/unused assets,
    # never for resurrecting render instances deleted by the user.
    from .mdl_resources import normalized_read_reference
    members = model_meshes(root_obj)
    vols = [o for o in members
            if o.type == 'MESH' and o.get(VOL_KEY)]
    primitives = [o for o in members
                  if o.type == 'MESH' and o.get(PRIMITIVE_VOL_KEY)]
    exported_names = set()
    if resource_plan is not None:
        from .native_attachment_export import export_scene_resources
        from .native_rig_contract import rewrite_mesh_attachments, rewrite_primitive_transforms
        render_families = {}
        references, exported_names = export_scene_resources(
            root_obj, arm_obj, resource_plan, meshes=parts + vols + primitives,
            excluded=excluded_lod, render_families=render_families)
        mdl_text = rewrite_mesh_attachments(arm_obj, mdl_text, parts + vols + primitives,
                                            references, source_text=source_mdl_text, root=root_obj,
                                            render_families=render_families)
        from .native_lod import apply_authored_lods
        mdl_text = apply_authored_lods(mdl_text, root_obj, arm_obj, resource_plan, parts,
            references, render_families, highest_only=export_highest_lod_only)
        if export_highest_lod_only:
            # Recovering a deleted owner's family can restore its source LOD
            # group. Apply the requested detail selection to that family too.
            mdl_text = sidecar_files.highest_detail_mdl(mdl_text)
        mdl_text = rewrite_primitive_transforms(arm_obj, mdl_text, primitives,
                                                output_dir=output_dir, source_text=source_mdl_text)
        mdl_text = resource_plan.rewrite_mdl(mdl_text)
    by_file = {}
    for obj in parts if resource_plan is None else []:
        filename = obj.get('gem2_vehicle_ply_file')
        if not filename:
            raise RuntimeError('载具部件缺少原始 PLY 文件名: %s' % obj.name)
        by_file.setdefault(filename.casefold(), []).append(obj)

    for instances in by_file.values():
        original = instances[0]['gem2_vehicle_ply_file']
        if normalized_read_reference(original).casefold() in excluded_lod:
            continue
        filename = (resource_plan.reference(original) if resource_plan
                    else sidecar_files.relative_reference(original))
        destination = sidecar_files._inside(output_dir, filename)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        if not os.path.isfile(destination):
            _export_part_ply(destination, instances, world_mats)
        exported_names.add(filename.casefold())
        print('[vehicle] PLY %s <- %d source-file instance(s)'
              % (filename, len(instances)))
        report_progress(progress, 0.08 + 0.32 * len(exported_names) / max(1, len(by_file)))

    # Unrelated loose resources are still part of the package. A former
    # render view removed by Join or replaced by split parts is not an orphan.
    if resource_plan is not None:
        from .vehicle_render_parts import vehicle_rig
        if vehicle_rig(arm_obj):
            retired = {name.casefold() for refs in _primary_volumeview_map(source_mdl_text).values()
                       for name in refs} - {name.casefold() for name in
                       sidecar_files.referenced_sidecar_names(mdl_text, include_engine=True)}
            for alternate in glob.glob(os.path.join(src_dir, '*.mdl')):
                if not retired or os.path.normcase(alternate) == os.path.normcase(mdl_path):
                    continue
                try:
                    retired.difference_update(name.casefold() for name in
                        sidecar_files.referenced_sidecar_names(read_resource_text(alternate), include_engine=True))
                except (OSError, ValueError, RuntimeError):
                    retired.clear()
            exported_names.update(retired)

    # 未能在场景中实例化的孤立 PLY 也保持原件，避免输出文件夹残缺。
    for source in glob.glob(os.path.join(src_dir, '*.ply')):
        if os.path.basename(source).casefold() not in exported_names | excluded_lod:
            shutil.copy2(_filesystem_path(source), _filesystem_path(
                os.path.join(output_dir, os.path.basename(source))))

    vol_by_file = {}
    for obj in vols:
        filename = obj.get('gem2_vol_file')
        if not filename:
            raise RuntimeError('碰撞体缺少原始 VOL 文件名: %s' % obj.name)
        vol_by_file.setdefault(filename.casefold(), []).append(obj)
    exported_vols = {name for name in exported_names if name.endswith('.vol')}
    for instances in vol_by_file.values():
        original = instances[0]['gem2_vol_file']
        filename = (resource_plan.reference(original) if resource_plan
                    else sidecar_files.relative_reference(original))
        destination = sidecar_files._inside(output_dir, filename)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        if not os.path.isfile(destination):
            _export_part_vol(destination, instances, world_mats)
        exported_vols.add(filename.casefold())
        print('[vehicle] VOL %s <- %d source-file instance(s)'
              % (filename, len(instances)))
    for source in glob.glob(os.path.join(src_dir, '*.vol')):
        if os.path.basename(source).casefold() not in exported_vols:
            shutil.copy2(_filesystem_path(source), _filesystem_path(
                os.path.join(output_dir, os.path.basename(source))))

    # Copy first, then apply the selected engine dialect only to the exported
    # MDL. The source template is never modified.
    mdl_output_path = None
    if mdl_path:
        mdl_output_path = os.path.join(output_dir, os.path.basename(mdl_path))
        if mdl_text != source_mdl_text:
            with open(_filesystem_path(mdl_output_path), 'wb') as handle:
                handle.write(mdl_text.encode(mdl_encoding))
        else:
            shutil.copy2(_filesystem_path(mdl_path), _filesystem_path(mdl_output_path))
    headgear_root_fix = {'changed': False, 'warning': False, 'reason': 'missing_equipment_def'}
    if mdl_output_path:
        from .entity_resources import find_source_entity_def
        from .equipment_mdl import repair_exported_headgear_mdl
        headgear_root_fix = repair_exported_headgear_mdl(
            mdl_output_path, find_source_entity_def(src_dir, mdl_path,
                definition=selected_def, allow_ambiguous=True),
            is_rigid=bool(parts) and all(obj.get('gem2_has_skin') is False for obj in parts),
            enabled=export_fix_headgear_root, target_game=target_name,
            export_object_type=export_object_type)
    compatibility = None
    if target_name != 'PRESERVE' and mdl_output_path:
        from .mdl_compat import convert_mdl_file
        compatibility = convert_mdl_file(mdl_output_path, target_name)
        print('[vehicle] MDL target=%s changed=%s hidden=%d restored=%d'
              % (compatibility['target'], compatibility['changed'],
                 compatibility['events_hidden'],
                 compatibility['events_restored']))

    animation_assets = _export_vehicle_animations(output_dir, src_dir, mdl_path, resource_plan, source_inventory)
    report_progress(progress, 0.65)

    # Per-file writers own the selected entity's PLY/VOL and all ANM files.
    # Preserve alternate MDLs and unmanaged subfolders (wrecks/state models),
    # while managed construction pieces are exported through their own roots.
    skipped_sidecars = {'.ply', '.vol'}
    if goh_def_plan is not None:
        skipped_sidecars.add('.def')
    extra_compatibility = []
    resource_plans = [resource_plan] if resource_plan else []
    # A bare os.walk silently skips deep Win32 paths; use the same bounded,
    # extended-path inventory as validation and transactional commit instead.
    for relative in sorted(source_inventory.values(), key=str.casefold):
        rel = os.path.dirname(relative)
        walk_root = os.path.join(src_dir, rel)
        if directory_is_managed(walk_root, assembly_children):
            continue
        filename = os.path.basename(relative)
        if filename.casefold() == sidecar_files.METADATA.casefold():
            continue
        extension = os.path.splitext(filename)[1].lower()
        source_sidecar = os.path.join(src_dir, relative)
        if (extension == '.anm' or (extension in skipped_sidecars
                and (not rel or extension == '.def'))
                or (extension == '.mdl' and mdl_path
                    and os.path.normcase(os.path.abspath(source_sidecar))
                    == os.path.normcase(os.path.abspath(mdl_path)))):
            continue
        destination_sidecar = os.path.join(output_dir, relative)
        if extension in {'.ply', '.vol'} and relative.replace('\\', '/').casefold() in exported_names:
            continue  # A nested source copy must not overwrite the scene writer.
        os.makedirs(_filesystem_path(os.path.dirname(destination_sidecar)), exist_ok=True)
        shutil.copy2(_filesystem_path(source_sidecar), _filesystem_path(destination_sidecar))
        if extension == '.mdl':
            from .portable_resources import ModelResourcePlan
            try:
                extra_plan = ModelResourcePlan(os.path.dirname(destination_sidecar), source_sidecar,
                    output_mdl=destination_sidecar, package_source_dir=package_source_dir,
                    package_stage_dir=package_stage_dir, allocation=resource_allocation)
                text, encoding = read_resource_document(destination_sidecar)
                original_text = text
                if export_highest_lod_only:
                    text = sidecar_files.highest_detail_mdl(text)
                text = extra_plan.rewrite_mdl(text)
                if text != original_text:
                    with open(_filesystem_path(destination_sidecar), 'wb') as handle:
                        handle.write(text.encode(encoding))
                if target_name != 'PRESERVE':
                    from .mdl_compat import convert_mdl_file
                    extra_compatibility.append(convert_mdl_file(destination_sidecar, target_name))
                resource_plans.append(extra_plan)
            except (ValueError, RuntimeError, OSError) as error:
                shutil.copy2(_filesystem_path(source_sidecar), _filesystem_path(destination_sidecar))
                route_recoveries.append({'route_recovery': 'source_model_opaque',
                                         'object': relative + ': ' + str(error)})

    child_reports = export_children(output_dir, assembly_children, target_name,
                                    export_highest_lod_only, export_fix_headgear_root,
                                    package_source_dir=package_source_dir,
                                    package_stage_dir=package_stage_dir,
                                    resource_allocation=resource_allocation)

    if (selected_def and mdl_path
            and os.path.normcase(os.path.realpath(os.path.dirname(selected_def)))
            != os.path.normcase(os.path.realpath(src_dir))):
        # The user can select a DEF outside the model folder. Keep that entry
        # point portable; its old sibling/global model path is not an output
        # filename. Every other locally owned DEF remains unchanged.
        from .entity_resources import retarget_entity_definition
        definition_bytes = retarget_entity_definition(selected_def, mdl_path, os.path.basename(mdl_path))
        output_definition = os.path.join(output_dir, os.path.basename(selected_def))
        if os.path.isfile(_filesystem_path(output_definition)):
            with open(_filesystem_path(output_definition), 'rb') as handle:
                if handle.read() != definition_bytes:
                    raise ValueError('Selected external DEF conflicts with a retained local DEF: ' + selected_def)
        else:
            with open(_filesystem_path(output_definition), 'wb') as handle:
                handle.write(definition_bytes)

    def_compatibility = None
    if goh_def_plan is not None:
        from .def_compat import write_vanilla_goh_def
        def_compatibility = write_vanilla_goh_def(
            goh_def_plan, output_dir)
        print('[vehicle] DEF target=GOH generator=%s volumes=%d changed=%s'
              % (def_compatibility['generator'],
                 len(def_compatibility['volumes']),
                 def_compatibility['changed']))

    localized_placements = rewrite_placements(output_dir, root_obj, assembly_children, child_reports)
    from .entity_resources import decode_def_bytes, entity_model_matches, mdl_reference_matches
    from .native_rig_contract import renamed_bones, rewrite_bone_references
    bone_names = renamed_bones(arm_obj)
    from .vehicle_track_scroller import track_settings, with_scrollers
    tracks = track_settings(parts, arm_obj)
    if bone_names or tracks:
        # Child definitions have already been written by their own rig. Only
        # the selected entity's local DEFs refer to this armature's bones.
        for definition in glob.glob(os.path.join(output_dir, '*.def')):
            try:
                with open(_filesystem_path(definition), 'rb') as handle:
                    text, encoding = decode_def_bytes(handle.read())
                if not any(mdl_reference_matches(match.group('filename'), definition, mdl_output_path)
                           or mdl_reference_matches(match.group('filename'),
                               os.path.join(src_dir, os.path.basename(definition)), mdl_path)
                           for match in entity_model_matches(text)):
                    continue
                updated = rewrite_bone_references(text, bone_names)
                updated = with_scrollers(updated, tracks, src_dir)
            except (OSError, ValueError, RuntimeError) as error:
                route_recoveries.append({'route_recovery': 'source_definition_opaque',
                                         'object': os.path.basename(definition) + ': ' + str(error)})
                continue
            if updated != text:
                with open(_filesystem_path(definition), 'wb') as handle:
                    handle.write(updated.encode(encoding))
        if tracks and mdl_output_path and not glob.glob(os.path.join(output_dir, '*.def')):
            definition = os.path.splitext(mdl_output_path)[0] + '.def'
            text = '{game_entity\n\t{extension "%s"}\n}\n' % os.path.basename(mdl_output_path)
            with open(_filesystem_path(definition), 'w', encoding='utf-8') as handle:
                handle.write(with_scrollers(text, tracks))
    texture_parts = parts + shared_package_parts(assembly_children, child_reports)
    material_outputs = {}
    for plan in resource_plans:
        plan.stage(process_preexisting=True, preserve_invalid_plys=plan is not resource_plan)
        for source, names in plan.material_map(package_stage_dir).items():
            material_outputs.setdefault(source, set()).update(names)
    if os.path.normcase(src_dir) == os.path.normcase(package_source_dir):
        # One MTL cannot have two different instance bindings. All donors must
        # participate together, including external MTLs discovered by children.
        # Child-local staging would rename equivalent copies or miss conflicts.
        for source, names in resource_allocation.material_outputs.items():
            material_outputs.setdefault(source, set()).update(names)
        texture_report = _export_vehicle_textures(package_stage_dir, package_source_dir, texture_parts,
                                                 material_outputs=material_outputs,
                                                 material_donors=resource_allocation.material_donors)
        if resource_plan:
            resource_plan.export_recovery.extend(texture_report['export_recovery'])
    report_progress(progress, 0.85)
    copied, missing = [], []
    if mdl_output_path:
        from .entity_resources import decode_def_bytes
        with open(_filesystem_path(mdl_output_path), 'rb') as handle:
            final_text = decode_def_bytes(handle.read())[0]
        copied, missing = sidecar_files.stage_referenced_sidecars(output_dir, final_text, src_dir)
    for plan in resource_plans:
        copied.extend(os.path.relpath(os.path.join(plan.stage_dir, name), output_dir).replace('\\', '/')
                      for name in plan.copied)
        missing.extend(plan.missing)
    copied, missing = list(dict.fromkeys(copied)), list(dict.fromkeys(missing))
    missing.extend(animation_assets['missing_files'])
    for child_report in child_reports:
        prefix = child_report['directory'] + '/'
        copied.extend(prefix + name for name in child_report.get('copied_sidecars', []))
        missing.extend(prefix + name for name in child_report.get('missing_sidecars', []))
    if item_icon_settings is not None:
        from .item_icon import normalize_settings, write_item_icon
        if not mdl_output_path:
            raise RuntimeError('Item icon export requires an imported MDL')
        write_item_icon(mdl_output_path, normalize_settings(item_icon_settings))
    if mdl_output_path:
        from .native_preview import write_preview
        write_preview(mdl_output_path, root_obj)
        from .authored_animation import export_clips
        animation_assets['authored'] = export_clips(mdl_output_path, root_obj, route_recoveries)
    test_report = {'definitions': [], 'references': [], 'renames': {}}
    if test_copy:
        from .native_test_copy import finalize_test_copy
        test_report = finalize_test_copy(output_dir, def_compatibility)
        copied = [test_report['renames'].get(name, name) for name in copied]
    if os.path.normcase(src_dir) == os.path.normcase(package_source_dir):
        from .native_assembly import finalize_child_metadata
        finalize_child_metadata(output_dir, child_reports, export_highest_lod_only)
    # All generated/copied files belong to this staged export, not just PLY
    # and VOL. This includes alternate state MDLs/DEFs/ANMs and child folders.
    sidecar_files.write_metadata(output_dir, None, export_highest_lod_only)
    if _summary is not None:
        _summary.update(mdl_path=mdl_output_path, copied_sidecars=copied, missing_sidecars=missing, lod=lod,
                        animation_assets=animation_assets,
                        headgear_root_fix=headgear_root_fix, target_game=target_name,
                        object_type_classification=classification,
                        mdl_compatibility=compatibility, def_compatibility=def_compatibility,
                        children=child_reports, additional_mdl_compatibility=extra_compatibility,
                        test_copy=bool(test_copy), test_definitions=test_report['definitions'],
                        test_reference_updates=test_report['references'])
        _summary['localized_resources'] = [row for plan in resource_plans for row in plan.localized]
        _summary['export_recovery'] = route_recoveries + [row for plan in resource_plans for row in plan.export_recovery]
        _summary['localized_placements'] = localized_placements
    report_progress(progress, 0.95)

    print('[vehicle] 导出完成 -> %s' % output_dir)
    return output_dir


def _matrix_delta(a, b):
    return max(abs(float(a[row][col]) - float(b[row][col]))
               for row in range(4) for col in range(4))


def _mesh_topology_hash(mesh):
    import hashlib
    import struct
    mesh.calc_loop_triangles()
    payload = bytearray()
    for tri in mesh.loop_triangles:
        payload.extend(struct.pack('<III', *tri.vertices))
    return hashlib.sha256(payload).hexdigest()


def _mesh_geometry_hash(mesh):
    """Hash helper geometry so unsupported primitive edits cannot be lost."""
    import hashlib
    import struct
    mesh.calc_loop_triangles()
    payload = bytearray()
    for vertex in mesh.vertices:
        payload.extend(struct.pack('<fff', *vertex.co))
    for tri in mesh.loop_triangles:
        payload.extend(struct.pack('<III', *tri.vertices))
    return hashlib.sha256(payload).hexdigest()


def _export_part_vol(filepath, instances, world_mats):
    """Write guarded native collision-position and object-transform edits."""
    from .vehicle_template import export_template
    export_template(filepath, instances, world_mats, volume=True)


def _export_part_ply(filepath, instances, world_mats):
    """Write guarded vertex, UV, normal and object-transform template edits."""
    from .vehicle_template import export_template
    export_template(filepath, instances, world_mats)




def _frame_selected_vehicle(context):
    """Frame imported visible parts when the operator runs from a 3D view."""
    screen = getattr(context, 'screen', None)
    if screen is None:
        return
    for area in screen.areas:
        if area.type != 'VIEW_3D':
            continue
        region = next((item for item in area.regions if item.type == 'WINDOW'), None)
        if region is None:
            continue
        try:
            with context.temp_override(area=area, region=region,
                                       space_data=area.spaces.active):
                bpy.ops.view3d.view_selected(use_all_regions=False)
        except (RuntimeError, TypeError):
            pass
        active = context.view_layer.objects.active
        for selected in list(context.selected_objects):
            if selected != active:
                selected.select_set(False)
        break


class MOWAS2_OT_ImportVehicleFolder(bpy.types.Operator):
    """Import one complete native entity, including construction assemblies."""
    bl_idname = "gem2.mowas2_import_vehicle_folder"
    bl_label = _("vehicle.import.label")
    bl_description = _("vehicle.import.desc")
    bl_options = {'REGISTER', 'UNDO'}

    directory: bpy.props.StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        from .core import get_paths
        import_dir = get_paths().get('import') or ''
        if import_dir and os.path.isdir(import_dir):
            self.directory = import_dir
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            if not self.directory or not os.path.isdir(self.directory):
                self.report({'ERROR'}, _("vehicle.err.select_import_dir"))
                return {'CANCELLED'}
            from .core import set_import_dir
            set_import_dir(self.directory)
            from .multipart_import import import_model_folder
            summary = import_model_folder(self.directory, native_root=True)
            root = summary['group']
            from .operators import _report_resource_import_warnings
            _report_resource_import_warnings(self, [summary])
            _frame_selected_vehicle(context)
            props = context.scene.mowas2_props
            props.report = _("vehicle.info.imported", dir=self.directory, name=root.name)
            self.report({'INFO'}, _("vehicle.info.imported", dir=self.directory, name=root.name))
            return {'FINISHED'}
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, _("vehicle.err.import_failed", error=e))
            return {'CANCELLED'}


def _invoke_vehicle_export(operator, context):
    props = context.scene.mowas2_props
    if not operator.directory:
        if props.output_dir and os.path.isdir(props.output_dir):
            operator.directory = props.output_dir
        else:
            try:
                root = _resolve_vehicle_root(context)
            except RuntimeError:
                root = None
            if root is not None and root.get(FOLDER_KEY):
                operator.directory = os.path.dirname(os.path.normpath(root[FOLDER_KEY]))
    from .item_icon import inherit_scene_options
    inherit_scene_options(operator, context)
    from .export_options import inherit_scene_options as inherit_assets
    inherit_assets(operator, context)
    context.window_manager.fileselect_add(operator)
    return {'RUNNING_MODAL'}


def _execute_vehicle_export(operator, context, target_game=None, rebuild_vehicle_def=False):
    try:
        if not operator.directory:
            operator.report({'ERROR'}, _("vehicle.err.select_export_dir"))
            return {'CANCELLED'}
        from .item_icon import operator_settings
        from .export_options import blender_progress, report_asset_summary
        from .export_policy import normalize_target, operator_target
        target_game = normalize_target(target_game) if target_game else operator_target(operator)
        summary = {}
        with blender_progress(context.window_manager) as progress:
            out = export_vehicle_folder(
                operator.directory, target_game=target_game,
                item_icon_settings=operator_settings(operator),
                export_highest_lod_only=operator.export_highest_lod_only,
                progress=progress, _summary=summary,
                export_fix_headgear_root=operator.export_fix_headgear_root,
                rebuild_vehicle_def=rebuild_vehicle_def,
                export_object_type=getattr(operator, 'export_object_type', 'AUTO'),
                test_copy=operator.test_copy)
        report_asset_summary(operator, summary)
        props = context.scene.mowas2_props
        if target_game != 'PRESERVE':
            message = _("vehicle.info.exported_target", dir=out,
                        target=target_game)
        else:
            message = _("vehicle.info.exported", dir=out)
        props.report = message
        operator.report({'INFO'}, message)
        return {'FINISHED'}
    except ValueError as exc:
        from .def_compat import UnsupportedVehicleResource
        if isinstance(exc, UnsupportedVehicleResource):
            operator.report({'ERROR'}, _('export_target.err.tank_category',
                                          category=exc.category, kind=exc.vehicle_kind))
        else:
            operator.report({'ERROR'}, _('vehicle.err.export_failed', error=exc))
        return {'CANCELLED'}
    except RuntimeError as exc:
        operator.report({'ERROR'}, _('vehicle.err.export_failed', error=exc))
        return {'CANCELLED'}
    except Exception as exc:
        import traceback
        traceback.print_exc()
        operator.report(
            {'ERROR'}, _("vehicle.err.export_failed", error=exc))
        return {'CANCELLED'}


class MOWAS2_OT_ExportVehicleFolder(bpy.types.Operator):
    """Export a native entity with its original folder and state hierarchy."""
    bl_idname = "gem2.mowas2_export_vehicle_folder"
    bl_label = _("vehicle.export.label")
    bl_description = _("vehicle.export.desc")
    bl_options = {'REGISTER', 'UNDO'}

    directory: bpy.props.StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        return _invoke_vehicle_export(self, context)

    def draw(self, context):
        from .item_icon import draw_export_options
        draw_export_options(self.layout, self)
        from .export_options import draw_export_options as draw_assets
        draw_assets(self.layout, self, context, folder=True)

    def execute(self, context):
        return _execute_vehicle_export(self, context)


class GEM2_OT_ExportVehicleToMOWAS2(bpy.types.Operator):
    """Export PLY/VOL and convert the copied MDL for MOWAS2."""
    bl_idname = "gem2.export_vehicle_to_mowas2"
    bl_label = _("vehicle.export_mowas2.label")
    bl_description = _("vehicle.export_mowas2.desc")
    bl_options = {'REGISTER', 'UNDO'}

    directory: bpy.props.StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        return _invoke_vehicle_export(self, context)

    def draw(self, context):
        from .item_icon import draw_export_options
        draw_export_options(self.layout, self)
        from .export_options import draw_export_options as draw_assets
        draw_assets(self.layout, self, context, folder=True)

    def execute(self, context):
        return _execute_vehicle_export(self, context, 'MOWAS2')


class GEM2_OT_ExportVehicleToGOH(bpy.types.Operator):
    """Explicit tracked-vehicle prototype rebuild, not a generic GOH exporter."""
    bl_idname = "gem2.export_vehicle_to_goh"
    bl_label = _("vehicle.export_goh.label")
    bl_description = _("vehicle.export_goh.desc")
    bl_options = {'REGISTER', 'UNDO'}

    directory: bpy.props.StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        return _invoke_vehicle_export(self, context)

    def draw(self, context):
        from .item_icon import draw_export_options
        draw_export_options(self.layout, self)
        from .export_options import draw_export_options as draw_assets
        draw_assets(self.layout, self, context, folder=True)

    def execute(self, context):
        return _execute_vehicle_export(self, context, 'GOH', rebuild_vehicle_def=True)


from .item_icon import export_properties as _item_icon_export_properties
from .export_options import export_properties as _asset_export_properties
from .i18n import _locale_text
for _export_class in (MOWAS2_OT_ExportVehicleFolder, GEM2_OT_ExportVehicleToMOWAS2,
                      GEM2_OT_ExportVehicleToGOH):
    _export_class.__annotations__.update(_item_icon_export_properties())
    from .export_policy import FIXED_OPERATOR_TARGETS
    _export_class.__annotations__.update(_asset_export_properties(
        target_default=FIXED_OPERATOR_TARGETS.get(_export_class.bl_idname, 'PRESERVE')))
    _export_class.__annotations__['test_copy'] = bpy.props.BoolProperty(
        name=_locale_text('export_assets.test_copy', 'en'),
        description=_locale_text('export_assets.test_copy.desc', 'en'), default=False)
del _export_class


VEHICLE_CLASSES = (
    MOWAS2_OT_ImportVehicleFolder,
    MOWAS2_OT_ExportVehicleFolder,
    GEM2_OT_ExportVehicleToMOWAS2,
    GEM2_OT_ExportVehicleToGOH,
)


def register():
    for cls in VEHICLE_CLASSES:
        try:
            bpy.utils.register_class(cls)
        except Exception as e:
            print('[vehicle] FAIL register %s: %s' % (cls.__name__, e))


def unregister():
    for cls in reversed(VEHICLE_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
