"""
PLY binary format I/O for GEM2 engine.
Handles EPLY/BNDS/SKIN/MESH/VERT/INDX blocks.
"""
import os
import struct
import json
from functools import wraps
import bpy
from mathutils import Matrix, Vector

from .i18n import _
from .export_files import filesystem_path
from .export_options import object_mode
from .import_transaction import (
    snapshot_datablocks, remove_new_datablocks, restore_selection,
)
from .mdl_resources import (
    matching_ply_bones, read_resource_text, resolve_ply_material_path, single_ply_mdl_owner,
)
from .core import (
    unpack_I, unpack_H, unpack_HHH, unpack_f, unpack_fff, unpack_ff, unpack_BBBB,
    pack_I, pack_H, pack_HHH, pack_f, pack_fff, pack_ff, pack_B, pack_BBBB,
    D3DFVF_XYZ, D3DFVF_XYZB2, D3DFVF_NORMAL, D3DFVF_TEX1, D3DFVF_LASTBETA_UBYTE4,
    D3DFVF_DIFFUSE,
    MESH_FLAG_LIGHT, MESH_FLAG_MATERIAL, MESH_FLAG_SKINNED, MESH_FLAG_SUBSKIN,
    MESH_FLAG_BUMP, MESH_FLAG_MIRRORED, MESH_FLAG_TWO_SIDED, MESH_FLAG_ALPHA,
    row34_to_blender, ori_to_blender, read_string_at_p,
    parse_fvf_layout, resolve_link_collection,
)

# ── PIL import for MTL/DDS (optional) ──────────────────────────
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def _find_mdl_path(filepath, *, warnings=None):
    """Resolve the actual owner using the same rules as resource imports."""
    return single_ply_mdl_owner(filepath, warnings=warnings)[0]


def _stored_mesh_flags(mesh_obj, material_index=0):
    """Read source MESH flags without reusing unrelated material flags."""
    if 0 <= material_index < len(mesh_obj.data.materials):
        material = mesh_obj.data.materials[material_index]
        if material and 'gem2_ply_mesh_flags' in material:
            return int(material['gem2_ply_mesh_flags'])
    values = mesh_obj.get('gem2_ply_mesh_flags_by_material')
    if isinstance(values, str):
        try:
            values = json.loads(values)
        except (TypeError, ValueError):
            values = None
    if isinstance(values, (list, tuple)):
        try:
            if 0 <= int(material_index) < len(values):
                return int(values[int(material_index)])
        except (TypeError, ValueError):
            pass
    try:
        return int(mesh_obj.get('gem2_ply_mesh_flags', 0) or 0)
    except (TypeError, ValueError):
        return 0


def _parse_bones_flat(content, ply_filename=None, mdl_path=None):
    """Reuse the canonical parser while preserving the legacy flat API."""
    from .mdl_io import flatten_bones, parse_mdl
    from .mdl_structure import render_reference_map
    roots, mesh_parent = parse_mdl(content)
    if not roots:
        return None, None
    if ply_filename:
        direct_map = render_reference_map(content, primary_only=False, validate_skeleton=False)
        matching = matching_ply_bones(direct_map, ply_filename, mdl_path)
        if len(matching) > 1:
            raise ValueError('PLY is attached to more than one MDL bone: ' + ply_filename)
        if matching:
            mesh_parent = matching[0]
        elif direct_map:
            raise ValueError('PLY has no matching MDL VolumeView: ' + ply_filename)
    return flatten_bones(roots), mesh_parent


def _precompute_bone_world_mats(mdl_bones):
    """预计算所有骨骼的世界矩阵（自顶向下）"""
    local_mats = {}
    for name, info in mdl_bones.items():
        local_mat = Matrix.Identity(4)
        if info.get('matrix'):
            local_mat = row34_to_blender(info['matrix'])
        elif info.get('position') and info.get('orientation'):
            local_mat = ori_to_blender(info['orientation'])
            local_mat.translation = Vector(info['position'])
        elif info.get('orientation'):
            local_mat = ori_to_blender(info['orientation'])
        elif info.get('position'):
            local_mat = Matrix.Translation(Vector(info['position']))
        local_mats[name] = local_mat

    world_mats = {}
    visiting = set()

    def compute_world(name):
        if name in world_mats:
            return world_mats[name]
        if name in visiting:
            raise ValueError('MDL bone parent cycle detected at %r' % name)
        visiting.add(name)
        try:
            info = mdl_bones[name]
            parent = info.get('parent')
            local = local_mats[name]
            if parent == name:
                raise ValueError('MDL bone %r cannot parent itself' % name)
            if parent and parent in mdl_bones:
                world = compute_world(parent) @ local
            else:
                world = local.copy()
            world_mats[name] = world
            return world
        finally:
            visiting.discard(name)

    for name in mdl_bones:
        compute_world(name)
    return world_mats


# ═══════════════════════════════════════════════════════════════
#  PLY IMPORT
# ═══════════════════════════════════════════════════════════════


def _read_name_auto(file_bytes, p):
    """自适应读取字符串：优先长度前缀 [len][name]，回退 \\x00 结尾。

    GEM2 插件导出的文件用长度前缀（见 export_ply），游戏原版/第三方工具
    （如 GOH 提取器）也多用长度前缀，但个别文件用 \\x00 结尾。
    """
    total = len(file_bytes)
    if p >= total:
        return '', p
    n = file_bytes[p]
    if 0 < n < 128 and p + 1 + n <= total:
        chunk = file_bytes[p+1:p+1+n]
        if all(32 <= b < 127 or b == 0 for b in chunk):
            return chunk.decode('ascii', errors='replace').strip('\x00'), p + 1 + n
    end = file_bytes.find(b'\x00', p)
    if end == -1:
        return '', total
    return file_bytes[p:end].decode('utf-8', errors='replace'), end + 1


def _try_mtl_at(file_bytes, p):
    """尝试在 p 处按长度前缀读取材质名；失败返回 None。"""
    total = len(file_bytes)
    if p >= total:
        return None
    n = file_bytes[p]
    if 0 < n < 128 and p + 1 + n <= total:
        chunk = file_bytes[p+1:p+1+n]
        if all(32 <= b < 127 for b in chunk):
            return chunk.decode('ascii', errors='replace'), p + 1 + n
    return None


_NATIVE_HUMAN_DISPLAY_BONES = frozenset({
    'basis', 'body', 'skin',
    'foot1l', 'foot2l', 'foot3l',
    'foot1r', 'foot2r', 'foot3r',
    'hand1l', 'hand2l', 'hand1r', 'hand2r',
})


def _normalize_native_human_display(arm_obj, mesh_parent_name, has_skin,
                                     skip_mdl_transform, strict=False):
    """Explicitly repair a clearly identified human armature for Pose Mode.

    The low-level importer calls this only when its explicit opt-in is set by
    the high-level human model importer, after baking the mesh root transform.
    ``strict=True`` re-raises a display-rest rebuild failure so a high-level
    import cannot report a poseable rig when it is still in raw display space.
    """
    if (skip_mdl_transform or not has_skin or arm_obj is None
            or not mesh_parent_name
            or arm_obj.get('gem2_human_rest_display_rest')
            or not arm_obj.get('gem2_world_mats')
            or not arm_obj.get('gem2_parents')):
        return None
    if not ((_NATIVE_HUMAN_DISPLAY_BONES - {'skin'}) | {mesh_parent_name}).issubset(
            {bone.name for bone in arm_obj.data.bones}):
        return None
    try:
        from . import human_rest_convert
        graph = human_rest_convert.graph_from_armature(arm_obj)
        report = human_rest_convert.apply_human_display_rest(
            arm_obj, graph, mark_raw=False)
        print('[human] normalized native display rest:', arm_obj.name,
              'max_delta=', report.get('max_delta', 0.0))
        return report
    except Exception as exc:
        # Low-level inspection can continue when a thin Blender context cannot
        # enter Edit mode; high-level human import requests strict behavior.
        print('[human] display-rest normalization skipped:', exc)
        if strict:
            raise
        return None


def _atomic_ply_import(import_function):
    """Keep direct imports as rollback-safe as the multipart and UI paths."""
    @wraps(import_function)
    def wrapped(*args, **kwargs):
        before = snapshot_datablocks()
        selected = list(bpy.context.selected_objects)
        active = bpy.context.view_layer.objects.active
        mode = active.mode if active is not None else 'OBJECT'
        with object_mode(bpy.context):
            try:
                result = import_function(*args, **kwargs)
                result[0].select_set(True)
                bpy.context.view_layer.objects.active = result[0]
            except BaseException:
                try:
                    current = bpy.context.view_layer.objects.active
                    if current is not None and current.mode != 'OBJECT':
                        bpy.ops.object.mode_set(mode='OBJECT')
                except (AttributeError, RuntimeError):
                    pass
                remove_new_datablocks(before)
                restore_selection(selected, active, 'OBJECT')
                raise
            else:
                success_selected = list(bpy.context.selected_objects)
                success_active = bpy.context.view_layer.objects.active
                if mode != 'OBJECT':
                    restore_selection(selected, active, 'OBJECT')
        # Success selects the imported result; only failure restores the old selection.
        restore_selection(success_selected, success_active)
        return result
    return wrapped


def _atomic_vol_import(import_function):
    """A direct VOL import must roll back even outside the resource operator.

    Unlike skinned PLYs, a VOL can be imported while the caller is editing a
    different object.  Preserve that live edit session on both preflight and
    post-creation failures.
    """
    @wraps(import_function)
    def wrapped(*args, **kwargs):
        before = snapshot_datablocks()
        selected = list(bpy.context.selected_objects)
        active = bpy.context.view_layer.objects.active
        mode = active.mode if active is not None else 'OBJECT'
        try:
            return import_function(*args, **kwargs)
        except Exception:
            remove_new_datablocks(before)
            restore_selection(selected, active, mode)
            raise
    return wrapped


@_atomic_ply_import
def import_ply(filepath, skip_mdl_transform=False, skip_armature=False,
               create_helpers=True, existing_armature=None,
               existing_group=None, reference_object=None,
               mdl_path_override=None, mesh_parent_override=None,
               normalize_human_display=False, target_collection=None,
               auto_find_mdl=True):
                
    """主 PLY 导入函数。返回 (mesh_obj, arm_obj, root_empty)

     ``normalize_human_display=True`` 仅在调用方已确认这是挂在原始
     ``skin`` 骨上的 human PLY 时使用；它只重建 Blender 的归一化显示 rest，
     不改写 ``gem2_world_mats`` 等原始 MDL 导出元数据。默认关闭以保留低层
     调试/载具兼容性。

    ``skip_armature``/``create_helpers=False`` 供载具文件夹导入：载具只创建一套
    MDL 主骨架，每个部件 PLY 不再额外扫描同目录 MDL、创建重复骨架和空节点。

    ``existing_armature``/``existing_group`` 供人物多 PLY 导入：后续分片复用
    第一片创建的骨架和模型组，同时仍按各自 SKIN/palette 建立权重。引用对象用于
    复制第一片的最终对象变换，保证同一骨下的直接 VolumeView 完全重合；显式
    mesh_parent_override 避免多挂接骨 MDL 的“最后一个 VolumeView”猜测。
    直接传已有骨架而省略 group 时，复用它已有的 Empty 父组；绝不把已有骨架
    重挂到新 PLY 的临时 Root/Model 节点。

    ``auto_find_mdl=False`` 供高层导入计划：如果 MDL 引用扫描已确认没有
    所属骨架，不再从同目录挑一个无关的 MDL 覆盖 PLY 自带的 SKIN 骨骼。

    自适应解析多种二进制变体：
      - 插件导出的原生格式：EPLY+BNDS / SKIN(长度前缀) / MESH / VERT(带头) / INDX(count+u16)
      - 游戏原版格式（如 qbz-95_viwer.ply）：MESH 头多 4 字节 unk
      - GOH 提取器格式（如 KKS model.ply）：EPLYBNDSA(31B) / BSKIN / MESH /
        VERT(无头直连 32B) / INDX(无 count 头,u32) / WEIGHTS(尾部)

    skip_mdl_transform=True 时跳过「用 mdl mesh_parent 骨世界矩阵变换顶点」——
    载具按文件夹导入用：部件坐标由调用方按各自骨矩阵摆位，不能叠加 import_ply 的
    LOCAL→WORLD 自动变换（body.ply 是纯世界坐标，叠加会爆成天文数字）。
    """
    plugin_dir = os.path.dirname(os.path.abspath(__file__))
    target_collection = resolve_link_collection(target_collection)
    if target_collection is None:
        raise RuntimeError('No scene collection is available for PLY import')
    if existing_armature is not None and existing_group is None and create_helpers:
        parent = existing_armature.parent
        if (parent is not None and parent.type == 'EMPTY'
                and parent.name in bpy.context.view_layer.objects):
            existing_group = parent

    with open(filesystem_path(filepath), 'rb') as f:
        file_bytes = f.read()
    total = len(file_bytes)
    pos = 0

    if file_bytes[:4] != b'EPLY':
        raise Exception(_("ply.invalid_ply"))
    pos = 4
    if file_bytes[pos:pos+4] == b'BNDS':
        pos += 4 + 24
    else:
        # GOH 变体: magic(9) + bbox_min(12) + bbox_max_xy(8) + pad(2) = 31
        pos = 31

    # ── SKIN 块（BSKIN 的 'SKIN' 子串也会被 find 命中，起点一致）──
    bone_names = []
    has_skin = False
    empty_native_skin = False
    bounded_chunks = file_bytes[pos:pos + 4] in (b'SKIN', b'MESH')
    skin_pos = (pos if file_bytes[pos:pos + 4] == b'SKIN' else -1) if bounded_chunks else file_bytes.find(b'SKIN', pos)
    if skin_pos != -1 and skin_pos + 8 <= total:
        p = skin_pos + 4
        bones_count = unpack_I(file_bytes[p:p+4])[0]
        p += 4
        if bounded_chunks and bones_count == 0:
            # Some rigid VolumeViews (e.g. Leopard 1A1 tracks) use a skin
            # vertex layout and a palette, but have no named influences.
            empty_native_skin = True
            pos = p
        elif 0 < bones_count < 4096:
            names = []
            ok = True
            for _i in range(bones_count):
                name, p = _read_name_auto(file_bytes, p)
                if not name:
                    ok = False
                    break
                names.append(name)
            if ok:
                bone_names = names
                has_skin = True
                if bounded_chunks:
                    pos = p

    # ── MESH 块 ──
    materials_info = []
    mesh_pos = pos
    last_mesh_end = pos
    while True:
        if bounded_chunks:
            if file_bytes[mesh_pos:mesh_pos + 4] != b'MESH':
                break
        else:
            mesh_pos = file_bytes.find(b'MESH', mesh_pos)
        if mesh_pos == -1 or mesh_pos + 20 > total:
            break
        p = mesh_pos + 4
        fvf_flags = unpack_I(file_bytes[p:p+4])[0]; p += 4
        tri_start = unpack_I(file_bytes[p:p+4])[0]; p += 4
        tri_count = unpack_I(file_bytes[p:p+4])[0]; p += 4
        mesh_flags = unpack_I(file_bytes[p:p+4])[0]; p += 4
        specular_color = None
        if bounded_chunks and mesh_flags & 0x200:
            specular_color = unpack_I(file_bytes[p:p+4])[0]
            if specular_color >= 0x80000000:
                specular_color -= 0x100000000
            p += 4

        # 材质名: 先试直接长度前缀，再试跳过 4 字节 unk（qbz95 风格），
        # 最后回退 \x00 结尾。
        mtl_r = _try_mtl_at(file_bytes, p)
        if mtl_r:
            mat_name, p = mtl_r
        else:
            mtl_r2 = _try_mtl_at(file_bytes, p + 4)
            if mtl_r2:
                mat_name, p = mtl_r2
            else:
                mat_name, p = _read_name_auto(file_bytes, p)

        palette = None
        if (has_skin or (empty_native_skin and mesh_flags &
                         (MESH_FLAG_SKINNED | MESH_FLAG_SUBSKIN))) and p < total:
            if bounded_chunks and not mesh_flags & MESH_FLAG_SUBSKIN:
                bm_count = unpack_H(file_bytes[p:p+2])[0]; p += 2
            else:
                bm_count = file_bytes[p]; p += 1
            palette = list(file_bytes[p:p+bm_count])
            p += bm_count
        materials_info.append({
            'mat_name': mat_name, 'tri_count': tri_count,
            'fvf': fvf_flags, 'mesh_flags': mesh_flags, 'palette': palette,
            'tri_start': tri_start, 'specular_color': specular_color,
        })
        last_mesh_end = p
        mesh_pos = p

    if not materials_info:
        raise Exception(_("ply.no_mesh_blocks"))
    # 用最后成功解析的 MESH 块末尾作为 VERT 探测起点 —— 否则 VERT 探测会命中
    # MESH 块材质名里的 "VERT" 子串 (如 material_#25.mtl), 顶点错位成天文数字
    pos = last_mesh_end

    # ── VERT / INDX 块: 探测带头(原生) vs 无头直连(GOH) ──
    vert_pos = pos if bounded_chunks and file_bytes[pos:pos+4] == b'VERT' else file_bytes.find(b'VERT', pos) if not bounded_chunks else -1
    if vert_pos == -1:
        raise Exception(_("ply.missing_vert"))
    indx_pos = file_bytes.find(b'INDX', vert_pos)

    native_vert = False
    vert_flags = 0
    if vert_pos + 12 <= total:
        loops_probe = unpack_I(file_bytes[vert_pos+4:vert_pos+8])[0]
        stride_probe = unpack_H(file_bytes[vert_pos+8:vert_pos+10])[0]
        need = loops_probe * stride_probe
        if (0 < loops_probe < 5000000 and 24 <= stride_probe <= 128
                and 0 < need <= total - (vert_pos + 10)):
            native_vert = True

    ply_trailer = b''
    if native_vert:
        loops_count = loops_probe
        stride = stride_probe
        vert_flags = (unpack_H(file_bytes[vert_pos+10:vert_pos+12])[0]
                      if vert_pos + 12 <= total else 0)
        vertex_data_offset = vert_pos + 12
        vertex_data = file_bytes[vertex_data_offset:vertex_data_offset+loops_count*stride]
        if bounded_chunks:
            indx_pos = vertex_data_offset + loops_count * stride
            if file_bytes[indx_pos:indx_pos+4] != b'INDX':
                raise ValueError('Native PLY VERT span does not end at INDX')
        if indx_pos != -1 and indx_pos + 8 <= total:
            index_count = unpack_I(file_bytes[indx_pos+4:indx_pos+8])[0]
            if index_count % 3 or indx_pos + 8 + index_count * 2 > total:
                raise ValueError('Invalid native PLY INDX length')
            index_data = file_bytes[indx_pos+8:indx_pos+8+index_count*2]
            candidate_trailer = file_bytes[indx_pos+8+index_count*2:]
            if candidate_trailer == b'MROR':
                ply_trailer = candidate_trailer
        else:
            raise Exception(_("ply.missing_indx"))
        from .native_ply_layout import resolve_vertex_layout
        fvf_global, layout, has_skin_actual, fvf_size = resolve_vertex_layout(
            [info['fvf'] for info in materials_info], stride)
        has_normal = 'NORMAL' in layout
        has_tex = 'TEX' in layout
        has_skin_actual = 'SKIN' in layout
        skin_offset, skin_size = layout.get('SKIN', (0, 0))
        pos_offset, pos_size = layout.get('POSITION', (0, 12))
        norm_offset, norm_size = layout.get('NORMAL', (0, 0))
        tex_offset, tex_size = layout.get('TEX', (0, 0))
        goh_weights = None
    else:
        # GOH 变体: VERT 无头直连 [pos12+norm12+uv8]*N; INDX 无 count 头, u32
        vp = vert_pos + 4
        vertex_data_offset = vp
        if indx_pos != -1 and indx_pos > vp:
            loops_count = (indx_pos - vp) // 32
        else:
            loops_count = 0
        stride = 32
        vertex_data = file_bytes[vp:vp + loops_count * 32]
        # GOH 的 MESH 字段是索引数(idx_count)，转换为三角形数
        for mi in materials_info:
            mi['tri_count'] = mi['tri_count'] // 3
        index_count = 0
        for mi in materials_info:
            index_count += mi['tri_count'] * 3
        index_data = file_bytes[indx_pos+4:indx_pos+4+index_count*4] if indx_pos != -1 else b''
        layout = {}
        has_normal = True
        has_tex = True
        has_skin_actual = False
        skin_offset = 0; skin_size = 0
        pos_offset = 0; pos_size = 12
        norm_offset = 0; norm_size = 12
        tex_offset = 0; tex_size = 8
        fvf_size = 32
        # 尾部 WEIGHTS 块: [count(4) + (bone_idx(4)+weight(4))*count] * N
        goh_weights = []
        wp = indx_pos + 4 + index_count * 4 if indx_pos != -1 else total
        for _v in range(loops_count):
            if wp + 4 > total:
                goh_weights.append([])
                break
            n = unpack_I(file_bytes[wp:wp+4])[0]
            wp += 4
            infs = []
            for _i in range(min(n, 8)):
                if wp + 8 > total:
                    break
                bi = unpack_I(file_bytes[wp:wp+4])[0]
                bw = unpack_f(file_bytes[wp+4:wp+8])[0]
                wp += 8
                if bw > 0.001:
                    infs.append((bw, bi))
            goh_weights.append(infs)

    # ── 解析顶点数据 ──
    verts_co = []
    verts_position_raw = []  # Native position bytes survive reflected transforms.
    verts_norm = []
    verts_uv = []
    verts_uv1 = []
    verts_uv_raw = []
    verts_uv1_raw = []
    verts_diffuse = []
    verts_weights = []
    verts_tail = []  # E6.19: FVF 之外的多余字节 (原版载具 = tangent float3 + w=1.0)
    verts_skin_raw = []  # Native SKIN bytes: preserve untouched weight precision.
    verts_normal_raw = []  # Preserve signed zero and other authored normal bits.

    if goh_weights is not None:
        verts_weights = goh_weights

    for i in range(loops_count):
        off = i * stride
        if native_vert:
            verts_position_raw.append(bytes(
                vertex_data[i * stride + pos_offset:
                            i * stride + pos_offset + 12]))
        x, y, z = unpack_fff(vertex_data[off:off+12])
        verts_co.append((x, y, z))
        off += 12
        # FVF 之外的尾载荷（通常 tangent float4）按实际 FVF 长度截取。
        # 不能硬编码 32：skinned stride56 的 FVF 本体是 40 字节。
        verts_tail.append(
            vertex_data[i * stride + fvf_size:i * stride + stride]
            if stride > fvf_size else b'')

        if has_skin_actual and goh_weights is None:
            raw_skin = vertex_data[
                i * stride + skin_offset:i * stride + skin_offset + 8]
            verts_skin_raw.append(bytes(raw_skin))
            w1 = unpack_f(vertex_data[off:off+4])[0]
            b1, b2, b3, b4 = unpack_BBBB(vertex_data[off+4:off+8])
            valid = [idx for idx in (b1, b2, b3, b4) if idx > 0]
            if not valid:
                verts_weights.append([])
            else:
                remaining = max(0.0, 1.0 - w1)
                if len(valid) == 1:
                    weights = [(1.0, valid[0])]
                elif len(valid) == 2:
                    weights = [(w1, valid[0]), (remaining, valid[1])]
                else:
                    per_bone = remaining / (len(valid) - 1)
                    weights = [(w1, valid[0])]
                    for idx in valid[1:]:
                        weights.append((per_bone, idx))
                verts_weights.append(weights)
            off += 8

        if has_normal:
            raw_normal = vertex_data[
                i * stride + norm_offset:i * stride + norm_offset + 12]
            verts_normal_raw.append(bytes(raw_normal))
            nx, ny, nz = unpack_fff(vertex_data[off:off+12])
            verts_norm.append((nx, ny, nz))
            off += 12

        if 'DIFFUSE' in layout:
            off = i * stride + layout['DIFFUSE'][0]
            diffuse, = struct.unpack('<I', vertex_data[off:off+4])
            verts_diffuse.append(diffuse)
            off += 4

        if has_tex:
            off = i * stride + tex_offset
            if native_vert:
                verts_uv_raw.append(bytes(vertex_data[off:off+8]))
            u, v = unpack_ff(vertex_data[off:off+8])
            # Keep one affine conversion across tile boundaries. A separate
            # negative-V branch shifts only some corners by a whole tile and
            # stretches facial overlays (and any tiled UV triangle).
            verts_uv.append((u, 1.0 - v))
            off += 8
            if native_vert and ((fvf_global >> 8) & 0xf) >= 2:
                verts_uv1_raw.append(bytes(vertex_data[off:off+8]))
                u1, v1 = unpack_ff(vertex_data[off:off+8])
                verts_uv1.append((u1, 1.0 - v1))

    # ── 解析索引（面） ──
    triangles = []
    source_raw_triangles = []
    if goh_weights is not None:
        for i in range(index_count // 3):
            i12 = i * 12
            idx1 = unpack_I(index_data[i12:i12+4])[0]
            idx2 = unpack_I(index_data[i12+4:i12+8])[0]
            idx3 = unpack_I(index_data[i12+8:i12+12])[0]
            source_raw_triangles.append((idx1, idx2, idx3))
            triangles.append((idx1, idx3, idx2))
    else:
        for i in range(index_count // 3):
            idx1, idx2, idx3 = unpack_HHH(index_data[i*6:(i+1)*6])
            source_raw_triangles.append((idx1, idx2, idx3))
            triangles.append((idx1, idx3, idx2))

    # ── 材质分配 ──
    triangle_materials = [-1] * len(triangles) if native_vert else []
    for mi, info in enumerate(materials_info):
        if native_vert:
            start, count = info['tri_start'], info['tri_count']
            if start + count > len(triangles) or any(index != -1 for index in triangle_materials[start:start + count]):
                raise ValueError('Invalid or overlapping native PLY MESH triangle ranges')
            triangle_materials[start:start + count] = [mi] * count
        else:
            triangle_materials.extend([mi] * info['tri_count'])
    if native_vert and (any(index < 0 for index in triangle_materials)
                        or any(index >= len(verts_co) for tri in triangles for index in tri)):
        raise ValueError('Native PLY has uncovered triangles or out-of-range vertex indices')
    while len(triangle_materials) < len(triangles):
        triangle_materials.append(0)

    source_vertex_count = len(verts_co)
    source_vertex_indices = list(range(source_vertex_count))

    # ── 修剪不被面引用的顶点 (E6.19) ──────────────────────────────
    # 一些导出文件 (如 m61a5 载具 body.ply) 在 VERT 里多写 1 个"填充/padding"
    # 顶点 (vertex_count = 28994, 但 INDX 只引用 0..28992)。该顶点字节是垃圾,
    # 按 float 读出来是天文数字 (x=1.06e21, z=1.05e21) —— 既撑爆整体顶点包围盒,
    # 又破坏载具"质心 vs 骨位置"摆位判据。策略: 丢掉任何不被三角形引用的顶点,
    # 并把 triangles 的索引重映射到连续新索引 (保 co/normal/UV/权重数组对齐)。
    if verts_co:
        referenced = set()
        for tri in triangles:
            referenced.update(tri)
        if len(referenced) < len(verts_co):
            old_idx = sorted(referenced)
            source_vertex_indices = old_idx
            remap = {old: new for new, old in enumerate(old_idx)}
            n_orig = len(verts_co)
            verts_co = [verts_co[old] for old in old_idx]
            if verts_position_raw:
                verts_position_raw = [verts_position_raw[old] for old in old_idx]
            if verts_norm:
                verts_norm = [verts_norm[old] for old in old_idx]
            if verts_uv:
                verts_uv = [verts_uv[old] for old in old_idx]
            if verts_uv1:
                verts_uv1 = [verts_uv1[old] for old in old_idx]
            if verts_uv_raw:
                verts_uv_raw = [verts_uv_raw[old] for old in old_idx]
            if verts_uv1_raw:
                verts_uv1_raw = [verts_uv1_raw[old] for old in old_idx]
            if verts_diffuse:
                verts_diffuse = [verts_diffuse[old] for old in old_idx]
            if len(verts_weights) == n_orig:
                verts_weights = [verts_weights[old] for old in old_idx]
            if len(verts_skin_raw) == n_orig:
                verts_skin_raw = [verts_skin_raw[old] for old in old_idx]
            if len(verts_normal_raw) == n_orig:
                verts_normal_raw = [verts_normal_raw[old] for old in old_idx]
            if len(verts_tail) == n_orig:
                verts_tail = [verts_tail[old] for old in old_idx]
            triangles = [tuple(remap[i] for i in tri) for tri in triangles]
            print('[ply] pruned %d unreferenced padding vertices (%d -> %d)'
                  % (n_orig - len(referenced), n_orig, len(referenced)))

    # Each native skin byte addresses a slot in *this face's MESH palette*;
    # a zero entry or one past the palette is not a fallback to SKIN[0].
    # Validate before creating Blender objects so corrupt resources cannot
    # appear to import successfully with missing or wrongly assigned weights.
    if native_vert and has_skin_actual:
        if not bone_names and not empty_native_skin:
            raise ValueError('Native skinned PLY has no valid SKIN bone table')
        for face_index, triangle in enumerate(triangles):
            material_index = triangle_materials[face_index]
            palette = materials_info[material_index].get('palette')
            for vertex_index in triangle:
                for weight, slot in verts_weights[vertex_index]:
                    if weight <= 1e-6:
                        continue
                    if palette is None or slot >= len(palette):
                        raise ValueError(
                            'PLY MESH %d face %d vertex %d uses palette slot %d '
                            'outside its palette (%d entries)' % (
                                material_index, face_index, vertex_index,
                                slot, len(palette) if palette is not None else 0))
                    bone_index = palette[slot]
                    if not 0 < bone_index <= len(bone_names):
                        raise ValueError(
                            'PLY MESH %d face %d vertex %d has palette slot %d '
                            'pointing to SKIN index %d (valid: 1..%d)' % (
                                material_index, face_index, vertex_index,
                                slot, bone_index, len(bone_names)))

    # Blender validation removes repeated index triples even across different
    # materials or winding. Separate their topology without changing positions,
    # attributes, or the original-record mapping used by native safe export.
    seen_faces = set()
    vertex_arrays = [values for values in (
        verts_position_raw, verts_norm, verts_uv, verts_uv1, verts_uv_raw, verts_uv1_raw, verts_diffuse,
        verts_weights,
        verts_tail, verts_skin_raw, verts_normal_raw)
        if values and len(values) == len(verts_co)]
    preserved_layers = 0
    # One raw record can mean different bones under two MESH palettes. Blender
    # has point weights, so separate only those incompatible per-face variants.
    if native_vert and has_skin_actual and has_skin:
        variants, first_variant = {}, {}
        for ordinal, triangle in enumerate(triangles):
            palette = materials_info[triangle_materials[ordinal]].get('palette')
            mapped = []
            for vertex in triangle:
                decoded = {}
                for weight, slot in verts_weights[vertex]:
                    bone = palette[slot] if palette is not None else 0
                    if bone > 0 and weight > 1e-6:
                        decoded[bone] = decoded.get(bone, 0) + weight
                key = (vertex, tuple(sorted(decoded.items())))
                if key not in variants:
                    if vertex not in first_variant:
                        first_variant[vertex] = key
                        variants[key] = vertex
                    else:
                        variants[key] = len(verts_co)
                        verts_co.append(verts_co[vertex])
                        source_vertex_indices.append(source_vertex_indices[vertex])
                        for values in vertex_arrays:
                            values.append(values[vertex])
                mapped.append(variants[key])
            triangles[ordinal] = tuple(mapped)
    for ordinal, triangle in enumerate(triangles):
        key = tuple(sorted(triangle))
        if len(set(key)) < 3:
            continue
        if key not in seen_faces:
            seen_faces.add(key)
            continue
        separate = []
        for vertex in triangle:
            separate.append(len(verts_co))
            verts_co.append(verts_co[vertex])
            source_vertex_indices.append(source_vertex_indices[vertex])
            for values in vertex_arrays:
                values.append(values[vertex])
        triangles[ordinal] = tuple(separate)
        preserved_layers += 1
    if preserved_layers:
        print('[ply] preserved %d coincident face(s) with separate Blender topology'
              % preserved_layers)

    # ── 构建网格 ──
    mesh_name = os.path.splitext(os.path.basename(filepath))[0]
    mesh = bpy.data.meshes.new(mesh_name)
    obj = bpy.data.objects.new(mesh_name, mesh)
    target_collection.objects.link(obj)

    root_empty = None
    if create_helpers and existing_group is None:
        root_empty = bpy.data.objects.new(mesh_name + "_Root", None)
        target_collection.objects.link(root_empty)
        root_empty.empty_display_type = 'PLAIN_AXES'
        root_empty.empty_display_size = 0.5
        root_empty.location = (0, 0, 0)
        obj.parent = root_empty

    mesh.vertices.add(len(verts_co))
    flat_co = [c for v in verts_co for c in v]
    mesh.vertices.foreach_set('co', flat_co)

    num_loops = len(triangles) * 3
    mesh.loops.add(num_loops)
    loop_verts = [tri[corner] for tri in triangles for corner in range(3)]
    mesh.loops.foreach_set('vertex_index', loop_verts)

    mesh.polygons.add(len(triangles))
    mesh.polygons.foreach_set('loop_start', list(range(0, num_loops, 3)))
    mesh.polygons.foreach_set('loop_total', [3] * len(triangles))

    mesh.update()

    # Keep the native raw face order alongside Blender's reversed import
    # winding.  This lets a no-op native round-trip restore the original INDX
    # bytes instead of guessing from Blender's canonical loop order.
    if (source_raw_triangles
            and len(source_raw_triangles) == len(mesh.polygons)):
        try:
            raw_face_attrs = [
                mesh.attributes.new(name, 'INT', 'FACE')
                for name in ('gem2_source_triangle_i0',
                             'gem2_source_triangle_i1',
                             'gem2_source_triangle_i2')]
            for face_index, triangle in enumerate(source_raw_triangles):
                for attr, value in zip(raw_face_attrs, triangle):
                    attr.data[face_index].value = int(value)
        except Exception:
            pass

    # ── E6.19: 保存格式元数据 (载具往返导出用) ──
    # fvf / mesh_flags / stride 是原文件的字节级事实; tangent 尾 (stride 超出
    # pos+normal+uv 的部分, 原版载具 = tangent float3 + w=1.0 共 16B) 存进
    # 顶点属性 gem2_tail, 导出时原样写回 → bump/tangent 数据不丢。
    try:
        obj['gem2_ply_fvf'] = materials_info[0]['fvf'] if materials_info else 0
        obj['gem2_ply_mesh_flags'] = (materials_info[0].get('mesh_flags', 0)
                                      if materials_info else 0)
        obj['gem2_ply_mesh_flags_by_material'] = json.dumps(
            [int(info.get('mesh_flags', 0)) for info in materials_info])
        obj['gem2_ply_mror'] = bool(ply_trailer == b'MROR')
        obj['gem2_vertex_stride'] = int(stride)
        obj['gem2_ply_mat_name'] = (materials_info[0].get('mat_name', '')
                                    if materials_info else '')
        obj['gem2_vert_flags'] = int(vert_flags)
        obj['gem2_has_skin'] = bool(has_skin)
        obj['gem2_ply_source'] = os.path.abspath(filepath)
        obj['gem2_ply_native_vert'] = bool(native_vert)
        obj['gem2_vertex_data_offset'] = int(vertex_data_offset)
        obj['gem2_source_vertex_count'] = int(source_vertex_count)
        obj['gem2_source_vertex_indices'] = json.dumps(source_vertex_indices)
        obj['gem2_source_triangle_count'] = int(len(triangles))
        obj['gem2_source_triangle_index_space'] = 'SOURCE'
        obj['gem2_ply_skin_names'] = json.dumps(bone_names)
        obj['gem2_skin_order'] = json.dumps(bone_names)
        obj['gem2_ply_native_skin_order'] = bool(has_skin and bone_names)
        obj['gem2_ply_palettes_by_material'] = json.dumps(
            [list(info.get('palette') or []) for info in materials_info])
    except Exception:
        pass
    if source_vertex_indices and len(source_vertex_indices) == len(mesh.vertices):
        try:
            source_attr = mesh.attributes.new(
                'gem2_source_vertex_index', 'INT', 'POINT')
            for index, source_index in enumerate(source_vertex_indices):
                source_attr.data[index].value = int(source_index)
        except Exception:
            pass
    from .native_ply import store_uv_records
    store_uv_records(mesh, verts_uv_raw, 0)
    store_uv_records(mesh, verts_uv1_raw, 1)
    if (verts_position_raw and len(verts_position_raw) == len(mesh.vertices)
            and all(len(raw) >= 12 for raw in verts_position_raw)):
        try:
            position_bits = [
                mesh.attributes.new(name, 'INT', 'POINT')
                for name in ('gem2_pos_bits_x', 'gem2_pos_bits_y',
                             'gem2_pos_bits_z')]
            for index, raw in enumerate(verts_position_raw):
                bits = struct.unpack('<III', raw[:12])
                for attr, value in zip(position_bits, bits):
                    attr.data[index].value = (
                        value if value < 0x80000000
                        else value - 0x100000000)
        except Exception:
            pass
    if (verts_skin_raw and len(verts_skin_raw) == len(mesh.vertices)
            and all(len(raw) >= 8 for raw in verts_skin_raw)):
        try:
            weight_attr = mesh.attributes.new(
                'gem2_skin_weight_bits', 'INT', 'POINT')
            slots_attr = mesh.attributes.new(
                'gem2_skin_slots_bits', 'INT', 'POINT')
            for index, raw in enumerate(verts_skin_raw):
                weight_bits, slots_bits = struct.unpack('<II', raw[:8])
                weight_attr.data[index].value = (
                    weight_bits if weight_bits < 0x80000000
                    else weight_bits - 0x100000000)
                slots_attr.data[index].value = (
                    slots_bits if slots_bits < 0x80000000
                    else slots_bits - 0x100000000)
        except Exception:
            pass
    if (verts_normal_raw and len(verts_normal_raw) == len(mesh.vertices)
            and all(len(raw) >= 12 for raw in verts_normal_raw)):
        try:
            normal_bits = [
                mesh.attributes.new(name, 'INT', 'POINT')
                for name in ('gem2_nrm_bits_x', 'gem2_nrm_bits_y',
                             'gem2_nrm_bits_z')]
            for index, raw in enumerate(verts_normal_raw):
                bits = struct.unpack('<III', raw[:12])
                for attr, value in zip(normal_bits, bits):
                    attr.data[index].value = (
                        value if value < 0x80000000
                        else value - 0x100000000)
        except Exception:
            pass
    # 原文件逐顶点 normal 字节 (Blender 平滑法线≠文件法线, 必须原样保存;
    # FLOAT_VECTOR 无色彩空间, 负分量不被 clamp)
    if verts_norm and len(verts_norm) == len(mesh.vertices):
        try:
            nrm_attr = mesh.attributes.new('gem2_nrm', 'FLOAT_VECTOR', 'POINT')
            for i, nv in enumerate(verts_norm):
                nrm_attr.data[i].vector = nv
        except Exception:
            pass
    # tangent 尾: xyz 存 FLOAT_VECTOR + w 存 FLOAT —— FLOAT_COLOR 会走色彩空间
    # 转换把负分量 clamp 成 0 (实测 x=-0.85 被吃), 必须用无色彩空间类型。
    if verts_tail and any(verts_tail) and len(verts_tail) == len(mesh.vertices):
        try:
            t_attr = mesh.attributes.new('gem2_tail', 'FLOAT_VECTOR', 'POINT')
            w_attr = mesh.attributes.new('gem2_tail_w', 'FLOAT', 'POINT')
            for i, t in enumerate(verts_tail):
                tb = t[:16].ljust(16, b'\x00')
                x, y, z, w = struct.unpack('<ffff', tb)
                t_attr.data[i].vector = (x, y, z)
                w_attr.data[i].value = w
        except Exception:
            pass
    if verts_diffuse and len(verts_diffuse) == len(mesh.vertices):
        try:
            diffuse_attr = mesh.attributes.new('gem2_diffuse', 'INT', 'POINT')
            valid_attr = mesh.attributes.new('gem2_diffuse_valid', 'INT', 'POINT')
            for i, value in enumerate(verts_diffuse):
                signed = value if value < 0x80000000 else value - 0x100000000
                diffuse_attr.data[i].value = signed
                valid_attr.data[i].value = 1
        except Exception:
            pass

    # ── 材质 ──
    base_dir = os.path.dirname(filepath)
    # One MTL can be referenced by MESH blocks with different culling flags.
    material_variants = {}
    from .mtl_io import prepare_mtl_import
    from .mtl_source import material_stem
    # Establish the same authoritative owner before material and skeleton
    # construction. Native heads/clothes may share MTLs in that MDL folder.
    if existing_armature is not None and existing_armature.type != 'ARMATURE':
        raise TypeError('existing_armature must be an ARMATURE object')
    import_warnings = []
    material_mdl_path = mdl_path_override
    if not material_mdl_path and existing_armature is not None:
        material_mdl_path = str(existing_armature.get('gem2_mdl_path') or '')
    elif not material_mdl_path and not skip_armature and auto_find_mdl:
        material_mdl_path = _find_mdl_path(filepath, warnings=import_warnings)
    if material_mdl_path:
        obj['gem2_ply_material_mdl'] = os.path.abspath(material_mdl_path)
    source_plans, texture_digests, material_paths = {}, {}, {}
    from .mtl_io import IMPORT_GRAPH_REVISION
    for existing in bpy.data.materials:
        source = existing.get('gem2_mtl_source')
        native_sidedness = existing.get('gem2_two_sided')
        if (source and existing.get('gem2_mtl_graph_revision') == IMPORT_GRAPH_REVISION
                and isinstance(native_sidedness, bool)
                and not existing.use_backface_culling):
            key = (source, existing.get('gem2_mtl_import_signature'),
                   native_sidedness, existing.get('gem2_ply_mesh_flags'),
                   existing.get('gem2_ply_fvf'), existing.get('gem2_ply_palette'),
                   existing.get('gem2_ply_skin_names'), existing.get('gem2_ply_mror'),
                    existing.get('gem2_ply_mesh_specular'), existing.get('gem2_ply_vert_flags'),
                    bool(existing.get('gem2_ply_uv1_layer')),
                    str(existing.get('gem2_ply_native_mtl_name', '')).replace('\\', '/').casefold())
            material_variants[key] = existing
    for info in materials_info:
        mat_name = material_stem(info['mat_name'])
        if not mat_name:
            mat_name = 'default'
        reference = mat_name + '.mtl'
        if reference not in material_paths:
            material_paths[reference] = resolve_ply_material_path(
                filepath, reference, material_mdl_path)
        mtl_path = material_paths[reference]
        mtl_source = os.path.normcase(os.path.abspath(mtl_path))
        if mtl_source not in source_plans:
            source_plans[mtl_source] = prepare_mtl_import(
                mtl_path, base_dir, texture_digests=texture_digests) if os.path.isfile(filesystem_path(mtl_path)) else None
        source_plan = source_plans[mtl_source]
        source_signature = source_plan['signature'] if source_plan is not None else None
        two_sided = bool(info['mesh_flags'] & MESH_FLAG_TWO_SIDED)
        palette_json = json.dumps(list(info.get('palette') or []))
        skin_json = json.dumps(bone_names)
        material_key = (mtl_source, source_signature, two_sided, int(info['mesh_flags']), int(info['fvf']),
                         palette_json, skin_json, ply_trailer == b'MROR', info.get('specular_color'),
                         vert_flags, bool(verts_uv1),
                         str(info.get('mat_name', '')).replace('\\', '/').casefold())
        mat = material_variants.get(material_key)
        if mat is None:
            mat = bpy.data.materials.new(name=mat_name)
        if source_plan is not None and mat.get('gem2_mtl_import_signature') != source_signature:
            if _parse_and_apply_mtl(mtl_path, mat, base_dir, source_plan=source_plan):
                mat['gem2_mtl_source'] = mtl_source
                mat['gem2_ply_blend_mode'] = str(mat.get('gem2_blend_mode', '') or '').lower()
        mat['gem2_two_sided'] = two_sided
        mat['gem2_ply_mtl_source'] = mtl_source
        try:
            mat['gem2_ply_mesh_flags'] = int(info.get('mesh_flags', 0) or 0)
            mat['gem2_ply_fvf'] = int(info.get('fvf', 0) or 0)
            mat['gem2_ply_palette'] = palette_json
            mat['gem2_ply_skin_names'] = skin_json
            mat['gem2_ply_mror'] = bool(ply_trailer == b'MROR')
            mat['gem2_ply_vert_flags'] = int(vert_flags)
            if 'gem2_ply_material_kind' not in mat:
                mat['gem2_ply_material_kind'] = str(mat.get('gem2_material_kind', ''))
            if info.get('specular_color') is not None:
                color = int(info['specular_color'])
                mat['gem2_ply_mesh_specular'] = color if color < 0x80000000 else color - 0x100000000
            if verts_uv1:
                mat['gem2_ply_uv1_layer'] = 'UV1'
            if info.get('mat_name') and not mat.get('gem2_export_mtl_name'):
                mat['gem2_export_mtl_name'] = info['mat_name']
            if info.get('mat_name'):
                # Keep the original native token separate from the editable
                # export override.  Multipart export uses this provenance to
                # distinguish legitimate same-MTL variants from a manual
                # filename collision after normalization.
                mat['gem2_ply_native_mtl_name'] = info['mat_name']
            if 'gem2_ply_import_bump_intent' not in mat:
                from .mtl_io import material_wants_bump
                mat['gem2_ply_import_bump_intent'] = material_wants_bump(mat)
        except (TypeError, ValueError):
            pass
        # Blender editing preview is double-sided by default. Native game
        # sidedness remains explicit metadata, independent of viewport culling.
        # A user-enabled cull state is excluded from material reuse above.
        mat.use_backface_culling = False
        material_variants[material_key] = mat
        mesh.materials.append(mat)

    # ── UV ──
    if verts_uv:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for poly_idx, tri in enumerate(triangles):
            for corner in range(3):
                loop_idx = poly_idx * 3 + corner
                vert_idx = tri[corner]
                if vert_idx < len(verts_uv):
                    uv_layer.data[loop_idx].uv = verts_uv[vert_idx]

    if verts_uv1:
        second = mesh.uv_layers.new(name="UV1")
        for poly_idx, tri in enumerate(triangles):
            for corner, vertex in enumerate(tri):
                second.data[poly_idx * 3 + corner].uv = verts_uv1[vertex]
        mesh.uv_layers.active_index = 0
        mesh["gem2_secondary_uv_layer"] = second.name

    # Custom normals need valid corner-to-edge topology. Blender 5.2 can
    # crash natively if this is deferred until after the normals call.
    for i, poly in enumerate(mesh.polygons):
        if i < len(triangle_materials):
            poly.material_index = triangle_materials[i]
    mesh.validate(clean_customdata=False)
    mesh.update(calc_edges=True)

    # ── 法线 ──
    if verts_norm:
        try:
            loop_normals = [verts_norm[loop.vertex_index]
                            if loop.vertex_index < len(verts_norm)
                            else (0.0, 0.0, 1.0)
                            for loop in mesh.loops]
            mesh.normals_split_custom_set(loop_normals)
        except (AttributeError, RuntimeError):
            pass

    # ── 顶点所属材质索引映射 ──
    vert_mesh_idx = [-1] * len(mesh.vertices)
    for poly in mesh.polygons:
        mi = poly.material_index
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            if vert_mesh_idx[vi] == -1:
                vert_mesh_idx[vi] = mi
    mesh.update()

    # ── MDL 骨骼 ──
    mdl_path = None
    mdl_bones = None
    mesh_parent_name = None
    arm_obj = existing_armature
    world_mats = None

    if existing_armature is not None:
        if existing_armature.type != 'ARMATURE':
            raise TypeError('existing_armature must be an ARMATURE object')
        mdl_path = material_mdl_path
        mesh_parent_name = (mesh_parent_override or str(
            existing_armature.get('gem2_mesh_parent') or '') or None)
        try:
            stored_world = json.loads(
                str(existing_armature.get('gem2_world_mats') or '{}'))
            world_mats = {
                name: Matrix(rows) for name, rows in stored_world.items()
            }
            stored_parents = json.loads(
                str(existing_armature.get('gem2_parents') or '{}'))
            mdl_bones = {
                name: {'parent': (parent or None)}
                for name, parent in stored_parents.items()
            }
        except (TypeError, ValueError):
            world_mats = None
            mdl_bones = None
    elif not skip_armature:
        mdl_path = material_mdl_path
        if mdl_path and os.path.isfile(mdl_path):
            print(_("ply.mdl_found", path=mdl_path))
            mdl_bones, mesh_parent_name = _parse_bones_flat(
                read_resource_text(mdl_path),
                None if mesh_parent_override else os.path.abspath(filepath),
                mdl_path=mdl_path)
            if mesh_parent_override:
                if not mdl_bones or mesh_parent_override not in mdl_bones:
                    raise RuntimeError(
                        'MDL attachment bone not found: ' + mesh_parent_override)
                mesh_parent_name = mesh_parent_override
        else:
            print(_("ply.mdl_not_found"))

        # ── 骨架创建 ──
        if mdl_bones:
            arm_obj = _build_armature_from_mdl(
                mesh_name, mdl_bones, mesh_parent_name, mdl_path,
                target_collection=target_collection)
            world_mats = _precompute_bone_world_mats(mdl_bones)
        elif has_skin and bone_names:
            previous_selected = list(bpy.context.selected_objects)
            previous_active = bpy.context.view_layer.objects.active
            previous_mode = previous_active.mode if previous_active is not None else 'OBJECT'
            with object_mode(bpy.context):
                try:
                    arm_data = bpy.data.armatures.new(mesh_name + "_Arm")
                    arm_obj = bpy.data.objects.new(mesh_name + "_Armature", arm_data)
                    target_collection.objects.link(arm_obj)
                    for selected in list(bpy.context.selected_objects):
                        selected.select_set(False)
                    arm_obj.select_set(True)
                    bpy.context.view_layer.objects.active = arm_obj
                    bpy.ops.object.mode_set(mode='EDIT')
                    for name in bone_names:
                        eb = arm_data.edit_bones.new(name)
                        eb.head = (0, 0, 0)
                        eb.tail = (0.5, 0, 0)
                    bpy.ops.object.mode_set(mode='OBJECT')
                    arm_obj.display_type = 'WIRE'
                    arm_obj.show_in_front = True
                    from .native_rig_contract import PLY_PLACEHOLDER_KEY
                    arm_obj[PLY_PLACEHOLDER_KEY] = True
                    world_mats = None
                except BaseException:
                    restore_selection(previous_selected, previous_active, 'OBJECT')
                    raise
                else:
                    success_selected = list(bpy.context.selected_objects)
                    success_active = bpy.context.view_layer.objects.active
                    if previous_mode != 'OBJECT':
                        restore_selection(previous_selected, previous_active, 'OBJECT')
            # Success keeps the newly created armature selected and active.
            restore_selection(success_selected, success_active)

    if arm_obj and root_empty and existing_armature is None:
        arm_obj.parent = root_empty
    if arm_obj and mdl_bones and not has_skin:
        obj['gem2_ply_armature'] = arm_obj
        if existing_armature is None:
            arm_obj['gem2_ply_rigid_attachment'] = True

    # ── 原点居中 (skip_mdl_transform 模式跳过: 载具按骨摆位不居中) ──
    if (not skip_mdl_transform and root_empty and arm_obj
            and existing_armature is None
            and 'body' in arm_obj.data.bones):
        body_bone = arm_obj.data.bones['body']
        body_world = arm_obj.matrix_world @ body_bone.head_local
        root_empty.location = -body_world

    # ── 顶点空间变换：PLY → Blender ──
    # Skinned PLY coordinates exclude only the VolumeView node's local matrix.
    # Its ancestor basis/body transforms act on skeleton and mesh together in
    # GEM2 and must not be applied a second time here (doing so mirrors L/R in
    # GFA characters). Static/rigid PLY keeps the ordinary parent-world rule;
    # vehicle folder import skips this block and applies its own bone world.
    import_normal_matrix = Matrix.Identity(3)
    if not skip_mdl_transform and mesh_parent_name and world_mats \
            and mesh_parent_name in world_mats:
        mesh_world = world_mats[mesh_parent_name]
        if has_skin and mdl_bones and mesh_parent_name in mdl_bones:
            ancestor_name = mdl_bones[mesh_parent_name].get('parent')
            if ancestor_name and ancestor_name in world_mats:
                mesh_world = (world_mats[ancestor_name].inverted()
                              @ world_mats[mesh_parent_name])
        linear = mesh_world.to_3x3()
        import_normal_matrix = linear.inverted().transposed()
        for v in mesh.vertices:
            v.co = mesh_world @ v.co
        if linear.determinant() < 0.0:
            mesh.flip_normals()
        mesh.update()

    mesh.validate(clean_customdata=True)
    try:
        obj['gem2_ply_import_normal_matrix'] = json.dumps(
            [[float(value) for value in row] for row in import_normal_matrix])
    except Exception:
        pass
    if verts_norm:
        # Positions, authored normals and winding must use the same attachment
        # transform. Keep gem2_nrm raw for the native source-record export path.
        loop_normals = [import_normal_matrix @ Vector(verts_norm[loop.vertex_index])
                        for loop in mesh.loops]
        mesh.normals_split_custom_set(loop_normals)

    # Validation may still remove invalid source triangles. Safe export checks
    # the topology actually retained; source-record aliases remain explicit.
    try:
        import hashlib
        mesh.calc_loop_triangles()
        topo = bytearray()
        for tri in mesh.loop_triangles:
            topo.extend(struct.pack('<III', *tri.vertices))
        obj['gem2_topology_hash'] = hashlib.sha256(topo).hexdigest()
        obj['gem2_imported_triangle_count'] = len(mesh.loop_triangles)
    except Exception:
        pass

    # ── 顶点权重 ──
    if has_skin and arm_obj and verts_weights:
        valid_bone_names = set(b.name for b in arm_obj.data.bones)

        vg_dict = {}
        for bone_idx, bone_name in enumerate(bone_names):
            if bone_name in valid_bone_names:
                vg_dict[bone_idx] = obj.vertex_groups.new(name=bone_name)

        mat_bone_map = {}
        for mi, info in enumerate(materials_info):
            pal = info.get('palette')
            if pal is not None:
                bm = {}
                for li, gi in enumerate(pal):
                    if gi > 0:
                        bm[li] = gi - 1 if goh_weights is None else gi
                mat_bone_map[mi] = bm

        vert_acc = [{} for _i in range(len(verts_weights))]
        missing_weighted_bones = set()
        for tri_idx, (i0, i1, i2) in enumerate(triangles):
            mi = triangle_materials[tri_idx] if tri_idx < len(triangle_materials) else 0
            bm = mat_bone_map.get(mi) if mat_bone_map else None
            for vi in (i0, i1, i2):
                if vi >= len(verts_weights):
                    continue
                for w, local_idx in verts_weights[vi]:
                    if w <= (1e-6 if native_vert else 0.001):
                        continue
                    # Native VERT skin bytes must use the local palette even
                    # when it is empty. Legacy GOH WEIGHTS may instead carry
                    # direct bone indices with an empty/zero-only palette.
                    if bm is not None and (native_vert or bm):
                        bone_idx = bm.get(local_idx)
                    elif goh_weights is not None:
                        bone_idx = local_idx
                    else:
                        bone_idx = local_idx - 1 if local_idx > 0 else None
                    if bone_idx is not None and bone_idx in vg_dict:
                        acc = vert_acc[vi].get(bone_idx, 0.0)
                        vert_acc[vi][bone_idx] = acc + w
                    elif bone_idx is not None and 0 <= bone_idx < len(bone_names):
                        missing_weighted_bones.add(bone_names[bone_idx])

        if missing_weighted_bones:
            raise RuntimeError(
                'PLY has weighted SKIN bones absent from its MDL/armature: '
                + ', '.join(sorted(missing_weighted_bones)))

        for v_idx, wdict in enumerate(vert_acc):
            if not wdict:
                continue
            total = sum(wdict.values())
            if total <= 0:
                continue
            for bone_idx, w in wdict.items():
                vg_dict[bone_idx].add([v_idx], w / total, 'REPLACE')

        obj["gem2_ply_source"] = filepath

        mod = obj.modifiers.new(name="Armature", type='ARMATURE')
        mod.object = arm_obj
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

    # ── 根节点归零 (skip_mdl_transform 模式: 载具按骨摆位, 保留坐标不归零) ──
    if not skip_mdl_transform and root_empty:
        _apply_root_transform(obj, arm_obj, root_empty)

    # The low-level importer keeps its historical raw rest by default.  The
    # high-level human importer opts in only after the root transform has been
    # baked on the mesh, so Blender's display bones and weighted vertices share
    # the same ancestor-normalized space while raw MDL metadata stays intact.
    if normalize_human_display:
        _normalize_native_human_display(
            arm_obj, mesh_parent_name, has_skin, skip_mdl_transform)

    # ── 群组节点 ──
    group_empty = None
    if existing_group is not None:
        target_world = (reference_object.matrix_world.copy()
                        if reference_object is not None else None)
        obj.parent = existing_group
        if target_world is not None:
            obj.matrix_world = target_world
        group_empty = existing_group
    elif create_helpers:
        group_empty = bpy.data.objects.new(mesh_name + "_Model", None)
        target_collection.objects.link(group_empty)
        group_empty.empty_display_type = 'PLAIN_AXES'
        group_empty.empty_display_size = 0.5
        group_empty.location = (0, 0, 0)
        obj.parent = group_empty
        if arm_obj and existing_armature is None:
            arm_obj.parent = group_empty
        _fix_viewport()

    from .native_ply import capture_import_state
    capture_import_state(obj, arm_obj)
    from .native_binding_contract import capture_mesh
    capture_mesh(obj, arm_obj)
    if arm_obj is not None and existing_armature is None:
        from .native_human_weights import configure_imported_deform
        configure_imported_deform(arm_obj, (obj,))
        from .native_rig_contract import capture
        capture(arm_obj)
    print(_("ply.import_success", name=mesh_name, verts=len(verts_co), tris=len(triangles)))
    from .import_recovery import record
    record({'group': group_empty, 'armature': arm_obj, 'import_warnings': import_warnings})
    return obj, arm_obj, group_empty


def _build_armature_from_mdl(mesh_name, mdl_bones, mesh_parent_name, mdl_path,
                             target_collection=None):
    """从 MDL 数据构建 Blender 骨架"""
    # Validate the complete parent graph before creating/linking an armature.
    # Otherwise a malformed MDL leaves a half-built object in Edit Mode.
    from .mdl_io import _world_matrices_from_flat
    world_mats = _world_matrices_from_flat(mdl_bones)
    previous_selected = list(bpy.context.selected_objects)
    previous_active = bpy.context.view_layer.objects.active
    previous_mode = previous_active.mode if previous_active is not None else 'OBJECT'
    with object_mode(bpy.context):
        try:

            arm_data = bpy.data.armatures.new(mesh_name + "_Arm")
            arm_obj = bpy.data.objects.new(mesh_name + "_Armature", arm_data)
            collection = resolve_link_collection(target_collection)
            if collection is None:
                raise RuntimeError('No scene collection is available for armature import')
            collection.objects.link(arm_obj)
            for obj in list(bpy.context.selected_objects):
                obj.select_set(False)
            arm_obj.select_set(True)
            bpy.context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode='EDIT')
            edit_bones = arm_obj.data.edit_bones

            created_bones = {}
            # PASS 1: 创建所有骨骼，设置世界矩阵
            for name in mdl_bones:
                eb = edit_bones.new(name)
                created_bones[name] = eb
                eb.matrix = world_mats[name]

            # PASS 2: 设置父子关系
            for name, info in mdl_bones.items():
                parent_name = info.get('parent')
                if parent_name and parent_name in created_bones:
                    eb = created_bones[name]
                    eb.parent = created_bones[parent_name]
                    eb.use_connect = False

            # 修正骨骼尾部（X 轴指向子骨骼）
            for eb in edit_bones:
                if eb.children:
                    first_child = list(eb.children)[0]
                    eb.tail = first_child.head.copy()
                else:
                    x_axis = eb.matrix.col[0].xyz
                    if x_axis.length < 0.001:
                        x_axis = Vector((1, 0, 0))
                    eb.tail = eb.head + x_axis.normalized() * 0.2

            bpy.ops.object.mode_set(mode='OBJECT')

            # 存储原始数据（供导出使用）
            mat_data = {name: [[float(v) for v in row] for row in mat]
                        for name, mat in world_mats.items()}
            parent_data = {name: (info.get('parent') or '')
                           for name, info in mdl_bones.items()}
            from .mdl_structure import skeleton_metadata
            meta_data, duplicates = skeleton_metadata(mdl_bones)
            arm_obj['gem2_world_mats'] = json.dumps(mat_data)
            arm_obj['gem2_parents'] = json.dumps(parent_data)
            arm_obj['gem2_meta'] = json.dumps(meta_data)
            from .mdl_transform_contract import LOCAL_KEY, local_snapshot
            arm_obj[LOCAL_KEY] = local_snapshot(mdl_bones, mat_data)
            if duplicates:
                arm_obj['gem2_mdl_leaf_duplicates'] = json.dumps(duplicates)
                print('[mdl] Identical duplicate helper declarations share a Blender bone; '
                      'native source retained:', duplicates)
            arm_obj['gem2_mesh_parent'] = mesh_parent_name or ''
            arm_obj['gem2_mdl_path'] = mdl_path
            arm_obj['gem2_mdl_skeleton_only'] = not mesh_parent_name and not any(
                info.get('has_volumeview') for info in mdl_bones.values())
            arm_obj.display_type = 'WIRE'
            arm_obj.show_in_front = True
            from .native_rig_contract import capture
            capture(arm_obj)
        except BaseException:
            restore_selection(previous_selected, previous_active, 'OBJECT')
            raise
        else:
            success_selected = list(bpy.context.selected_objects)
            success_active = bpy.context.view_layer.objects.active
            if previous_mode != 'OBJECT':
                restore_selection(previous_selected, previous_active, 'OBJECT')
    # Success commits the operation's selection after restoring the caller's mode.
    restore_selection(success_selected, success_active)
    return arm_obj


def _parse_and_apply_mtl(mtl_path, mat, base_dir, *, source_plan=None):
    """解析 .mtl 并设置 Principled BSDF"""
    from .mtl_io import import_mtl
    return import_mtl(mtl_path, mat, base_dir, source_plan=source_plan)


def _apply_root_transform(obj, arm_obj, root_empty):
    """归零根节点变换"""
    previous_active = bpy.context.view_layer.objects.active
    previous_selected = tuple(bpy.context.selected_objects)
    try:
        children = list(root_empty.children)
        for child in children:
            if child.type == 'MESH':
                # ``transform_apply`` operates on every selected object.  The
                # importer used to set only ``active`` and could therefore
                # bake an unrelated selected object as well.  Isolate each
                # child explicitly before invoking the context operator.
                for selected in list(bpy.context.selected_objects):
                    selected.select_set(False)
                child.select_set(True)
                bpy.context.view_layer.objects.active = child
                bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
            child.parent = None
        bpy.data.objects.remove(root_empty, do_unlink=True)
    except Exception as e:
        print(_("ply.auto_center_failed", error=e))
    finally:
        for selected in list(bpy.context.selected_objects):
            selected.select_set(False)
        for selected in previous_selected:
            try:
                if bpy.data.objects.get(selected.name) is selected:
                    selected.select_set(True)
            except (ReferenceError, RuntimeError):
                pass
        try:
            if (previous_active is not None
                    and bpy.data.objects.get(previous_active.name) is previous_active):
                bpy.context.view_layer.objects.active = previous_active
            else:
                bpy.context.view_layer.objects.active = obj
        except (ReferenceError, RuntimeError):
            bpy.context.view_layer.objects.active = None


def _fix_viewport():
    """修复大模型视口裁剪"""
    try:
        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.clip_end = max(space.clip_end, 100000)
                with bpy.context.temp_override(area=area):
                    bpy.ops.view3d.view_all(center=False)
                break
    except Exception as e:
        print(_("ply.viewport_fix_failed", error=e))


# ═══════════════════════════════════════════════════════════════
#  PLY EXPORT
# ═══════════════════════════════════════════════════════════════

def export_ply(filepath, mesh_obj, arm_obj, unit_scale=1.0, skin_world=None,
               bump_mats=None, two_sided=False, native_skin_layout=False,
               alpha_modes=None, material_filenames=None):
    from .export_recovery import recovered_ply_mesh
    with recovered_ply_mesh(mesh_obj, arm_obj) as export_mesh:
        from .multipart_export import (_allocate_material_filenames, _normalized_material_filename,
                                       _material_filename, _stage_flat_diffuse)
        originals = {slot.material.as_pointer() for slot in mesh_obj.material_slots if slot.material}
        materials = list(export_mesh.data.materials)
        defaults = [material for material in materials if material.as_pointer() not in originals]
        requested = {material.as_pointer(): ((material_filenames or {}).get(material.as_pointer()) or
                     (_material_filename(material) if material in defaults else material.name + '.mtl'))
                     for material in materials}
        preferred = {key: ((material_filenames or {}).get(key) or _normalized_material_filename(value))
                     for key, value in requested.items()}
        names, rows = _allocate_material_filenames(materials, preferred, requested)
        written = _export_ply(filepath, export_mesh, arm_obj, unit_scale, skin_world,
                             bump_mats, two_sided, native_skin_layout, alpha_modes, names)
        from .export_recovery import standalone_skin_recovery
        standalone = standalone_skin_recovery(mesh_obj, arm_obj)
        if standalone:
            written['export_recovery'].append(standalone)
        written['export_recovery'].extend(rows)
        written['material_filenames'] = names
        # The low-level writer normally leaves assigned MTLs to its caller.
        # Newly recovered slots also need their generated MTL and flat texture.
        from .mtl_io import export_mtl
        for material in defaults:
            directory = os.path.dirname(filepath) or '.'
            refs = _stage_flat_diffuse(directory, material, {})
            export_mtl(os.path.join(directory, names[material.as_pointer()]), material,
                       texture_names=refs, preserve_native=False)
        for row in rows:
            print('[export-recovery]', row)
        return written


def _export_ply(filepath, mesh_obj, arm_obj, unit_scale=1.0, skin_world=None,
                bump_mats=None, two_sided=False, native_skin_layout=False,
                alpha_modes=None, material_filenames=None):
    """导出二进制 PLY 文件，并按最终属性共享可复用的顶点。

    ``skin_world`` is the attachment-local VolumeView matrix.  Callers with
    stored MDL metadata should use ``mdl_io.mesh_parent_local_matrix`` rather
    than passing the raw world matrix. For skinned meshes, object transforms are
    converted from Blender world space into the armature/model frame here.
    """
    mesh = mesh_obj.data
    from .native_ply import (validate_export_layout, export_has_skin, NativeSkinState,
                             native_mesh_flags, native_vert_flags, validate_skin_groups)
    if not native_skin_layout:
        validate_export_layout(mesh_obj)
    from .sphere_uv import sphere_uv_layer, secondary_uv, secondary_uv_layers, record_export
    # Generated human VolumeViews keep the stock single-UV skin layout.
    # Explicit source BUMP materials may retain the native tangent tail;
    # diffuse colors and secondary UV fields must not be inferred here.
    extra_uv = None if native_skin_layout else sphere_uv_layer(mesh)
    extra_uv_layers = secondary_uv_layers(mesh, extra_uv) if extra_uv is not None else None
    if not mesh.uv_layers.active:
        raise Exception("Mesh has no UV layers")
    if not mesh.materials:
        raise Exception("Mesh has no materials")

    mesh.update()
    mesh.calc_loop_triangles()
    loop_tris = mesh.loop_triangles
    from .mtl_io import material_wants_bump, material_blend_mode
    if native_skin_layout and bump_mats is None:
        bump_mats = set()
    elif bump_mats is None:
        bump_mats = {
            material.name for material in mesh.materials
            if material and material_wants_bump(material)
        }
    else:
        bump_mats = set(bump_mats)
    write_tangents = bool(bump_mats)
    native_fvf = int(mesh_obj.get('gem2_ply_fvf', 0) or 0)
    native_diffuse = bool(native_fvf & D3DFVF_DIFFUSE or any(
        material and int(material.get('gem2_ply_fvf', 0)) & D3DFVF_DIFFUSE
        for material in mesh.materials))
    diffuse_attr = mesh.attributes.get('gem2_diffuse') if native_diffuse else None
    diffuse_valid = mesh.attributes.get('gem2_diffuse_valid') if native_diffuse else None
    tail_attr = mesh.attributes.get('gem2_tail') if write_tangents else None
    tail_w_attr = mesh.attributes.get('gem2_tail_w') if write_tangents else None
    native_tail = bool(
        tail_attr and tail_w_attr
        and len(tail_attr.data) == len(mesh.vertices)
        and len(tail_w_attr.data) == len(mesh.vertices)
        and int(mesh_obj.get('gem2_vertex_stride', 0) or 0) >= 48)
    has_skin = export_has_skin(mesh_obj, arm_obj)
    if has_skin:
        validate_skin_groups(mesh_obj, arm_obj)
    skin_state = NativeSkinState(mesh)
    skin_groups = [group for group in mesh_obj.vertex_groups
                   if group.name in arm_obj.data.bones] if has_skin else []
    skin_names = [group.name for group in skin_groups]
    bones_count = len(skin_names)
    group_indices = {group.index: index for index, group in enumerate(skin_groups)}
    from .native_ply import NativeRecordState, native_mror, native_palettes, triangle_record_order
    palettes = native_palettes(mesh_obj, skin_names, arm_obj) if has_skin else None
    skin_name_bytes = []
    if has_skin:
        if bones_count > 254:
            raise ValueError(
                "Skinned EPLY supports at most 254 bone groups plus palette slot 0")
        for name in skin_names:
            try:
                encoded = name.encode("ascii")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "Skinned EPLY bone group names must be ASCII: " + name
                ) from exc
            if not encoded or len(encoded) > 255:
                raise ValueError(
                    "Skinned EPLY bone group name must contain 1-255 ASCII bytes: "
                    + name)
            skin_name_bytes.append(encoded)

    material_name_bytes = []
    for material in mesh.materials:
        material_name = material.name if material else ''
        filename = ((material_filenames or {}).get(material.as_pointer())
                    if material else None)
        filename = filename or (material_name + '.mtl')
        try:
            encoded = filename.encode('ascii')
        except UnicodeEncodeError as exc:
            raise ValueError(
                'EPLY material names must be ASCII: ' + material_name) from exc
        if len(encoded) > 255:
            raise ValueError(
                'EPLY material name must contain at most 251 ASCII bytes: '
                + material_name)
        material_name_bytes.append(encoded)

    skin_world_inv = Matrix.Identity(4)
    model_space = mesh_obj.get('gem2_export_model_space') is True
    if skin_world is not None:
        skin_world_inv = skin_world.inverted()

    # Skinned coordinates are serialized in the armature/model frame below the
    # local VolumeView attachment.  The old generic path assumed both object
    # transforms were identity, which silently exported a rotated/scaled mesh
    # in the wrong frame after human-rest conversion.
    mesh_to_ply = skin_world_inv
    normal_matrix = Matrix.Identity(3)
    if not model_space:
        try:
            from .vehicle_io import native_world_matrix
            mesh_to_ply = skin_world_inv @ native_world_matrix(arm_obj).inverted() @ native_world_matrix(mesh_obj)
            normal_matrix = mesh_to_ply.to_3x3().inverted().transposed()
        except (ValueError, ZeroDivisionError, RuntimeError) as exc:
            raise ValueError(
                'Mesh/armature transform is singular during PLY export') from exc

    normal_matrix = mesh_to_ply.to_3x3().inverted().transposed()
    tangent_matrix = mesh_to_ply.to_3x3()
    native_state = NativeRecordState(mesh_obj, mesh_to_ply, unit_scale=unit_scale)
    native_tail = native_tail and native_state.tangents_transformable
    if write_tangents and not native_tail:
        try:
            mesh.calc_tangents(uvmap=mesh.uv_layers.active.name)
        except Exception as exc:
            if native_skin_layout:
                raise ValueError('Cannot retain source BUMP tangents on runtime skin') from exc
            print('[export] calc_tangents failed; keep simple geometry:', exc)
            write_tangents = False
            bump_mats = set()
    # Generated skins omit diffuse colors even when explicitly retaining
    # source BUMP tangents. Other imported layouts keep their native fields.
    native_layout = mesh_obj.get('gem2_ply_native_vert') is True
    write_diffuse = not native_skin_layout and (
        native_diffuse or (not native_layout and not write_tangents))
    source_vertex_index_attr = mesh.attributes.get('gem2_source_vertex_index')
    source_vertex_indices = None
    if (source_vertex_index_attr
            and len(source_vertex_index_attr.data) == len(mesh.vertices)):
        source_vertex_indices = [
            int(item.value) for item in source_vertex_index_attr.data]
    else:
        stored_source_indices = mesh_obj.get('gem2_source_vertex_indices')
        if isinstance(stored_source_indices, str):
            try:
                stored_source_indices = json.loads(stored_source_indices)
            except (TypeError, ValueError):
                stored_source_indices = None
        if (isinstance(stored_source_indices, (list, tuple))
                and len(stored_source_indices) == len(mesh.vertices)):
            try:
                source_vertex_indices = [int(value)
                                         for value in stored_source_indices]
            except (TypeError, ValueError):
                source_vertex_indices = None
    raw_triangle_attrs = tuple(
        mesh.attributes.get(name)
        for name in ('gem2_source_triangle_i0',
                     'gem2_source_triangle_i1',
                     'gem2_source_triangle_i2'))
    native_raw_triangles = bool(
        all(raw_triangle_attrs)
        and all(len(attribute.data) == len(mesh.polygons)
                for attribute in raw_triangle_attrs))
    try:
        source_count = int(mesh_obj.get('gem2_source_vertex_count', 0) or 0)
    except (TypeError, ValueError):
        source_count = 0
    native_record_identity = bool(
        source_vertex_indices is not None
        and source_count == len(mesh.vertices)
        and len(source_vertex_indices) == source_count
        and sorted(source_vertex_indices) == list(range(source_count)))
    native_source_ids = bool(
        source_vertex_indices is not None
        and source_count > 0
        and all(0 <= value < source_count for value in source_vertex_indices))

    # GEM uses the reversed Blender winding for proper (positive-determinant)
    # transforms. A reflected mesh-to-PLY transform already changes handedness,
    # so reversing it again would make the geometric face normal disagree with
    # the exported vertex normal and produce inverted lighting in-game.
    linear_determinant = float(mesh_to_ply.to_3x3().determinant())
    if abs(linear_determinant) <= 1.0e-8:
        raise ValueError('Mesh-to-PLY transform is singular during PLY export')
    reverse_winding = linear_determinant > 0.0

    uvs = [uv.uv for uv in mesh.uv_layers.active.data]
    hs2_wrist_sample = None
    if has_skin:
        vertex_weights_all = []
        vertex_weights = []
        for vertex in mesh.vertices:
            influences = sorted(
                ((float(group.weight), group_indices[group.group])
                 for group in vertex.groups
                 if group.weight > 1e-6 and group.group in group_indices),
                key=lambda item: (-item[0], item[1]))
            vertex_weights_all.append(influences)
            vertex_weights.append(influences[:2])
        from . import hs2_skin_weights
        if hs2_skin_weights.applies(mesh_obj):
            rows, _report = hs2_skin_weights.mesh_rows(mesh_obj, skin_names)
            from .hs2_combat_skin import wrist_surface_sampler
            hs2_wrist_sample = wrist_surface_sampler(mesh_obj,
                [mesh_to_ply @ vertex.co for vertex in mesh.vertices], rows, skin_names)
            vertex_weights_all = hs2_skin_weights.influences(rows)
            vertex_weights = vertex_weights_all

    def raw_skin_record(vertex_index, palette):
        if not has_skin:
            return None
        return skin_state.record(vertex_index, vertex_weights_all[vertex_index], palette,
                                 allow_edit=bool(palettes) and not native_skin_layout)

    if has_skin:
        unweighted = {index for tri in loop_tris for index in tri.vertices
                      if not vertex_weights[index] and skin_state.opaque_record(index) is None}
        if unweighted:
            raise ValueError('Skinned export contains triangle vertices without a valid armature weight: '
                             + ', '.join(map(str, sorted(unweighted)[:12])))

    # Group triangles by material, then deduplicate the exact bytes that will
    # be written for each output vertex. This preserves UV/normal/weight seams.
    tris_by_mat = [[] for _i in mesh.materials]
    for tri in loop_tris:
        if 0 <= tri.material_index < len(tris_by_mat):
            tris_by_mat[tri.material_index].append(tri)

    vertex_records = []
    record_source_indices = []
    vertex_lookup = {}
    truncated_vertices = set()

    loop_materials = {i: poly.material_index for poly in mesh.polygons for i in poly.loop_indices}

    def record_for_loop(loop):
        v_idx = loop.vertex_index
        v = mesh.vertices[v_idx]
        pos = mesh_to_ply @ v.co
        record = bytearray()
        raw_position = native_state.position_record(v_idx, pos * unit_scale)
        record.extend(
            raw_position if raw_position is not None else
            pack_fff(pos.x * unit_scale, pos.y * unit_scale,
                     pos.z * unit_scale))
        if has_skin:
            influences = vertex_weights[v_idx]
            wrist = (hs2_wrist_sample(loop_materials.get(loop.index,0),v_idx,pos)
                     if hs2_wrist_sample is not None else None)
            if wrist is not None:
                influences = sorted(((float(value),i) for i,value in enumerate(wrist) if value>0),
                                    key=lambda item: (-item[0],item[1]))
            palette = (palettes[loop_materials.get(loop.index, 0)]
                       if palettes else None)
            raw_skin = raw_skin_record(v_idx, palette) if wrist is None else None
            if raw_skin is not None:
                record.extend(raw_skin[0])
                record.extend(raw_skin[1])
            else:
                if len(vertex_weights_all[v_idx]) > 2:
                    truncated_vertices.add(v_idx)
                weight_sum = sum(weight for weight, _group in influences[:2])
                first_weight = (influences[0][0] / weight_sum
                                if influences and weight_sum > 0 else 0.0)
                global_to_local = ({global_index: local_index
                                    for local_index, global_index in enumerate(palette)}
                                   if palette else None)
                palette_slots = [global_to_local[group + 1]
                                 for _weight, group in influences[:2]] \
                    if global_to_local else [group + 1
                                             for _weight, group in influences[:2]]
                palette_slots.extend([0] * (4 - len(palette_slots)))
                record.extend(pack_f(first_weight))
                record.extend(pack_BBBB(*palette_slots))
        normal_record = native_state.normal_record(loop.index)
        record.extend(normal_record)
        if write_diffuse:
            value = 0xFFFFFFFF
            material = mesh.materials[loop_materials[loop.index]]
            valid = (diffuse_valid.data[v_idx].value == 1 if diffuse_valid else
                     bool(int(material.get('gem2_ply_fvf', native_fvf)) & D3DFVF_DIFFUSE))
            if diffuse_attr and v_idx < len(diffuse_attr.data) and valid:
                value = int(diffuse_attr.data[v_idx].value) & 0xFFFFFFFF
            record.extend(pack_I(value))
        record.extend(native_state.uv_record(loop.index, uvs[loop.index]))
        if extra_uv is not None:
            second = secondary_uv(mesh, extra_uv, loop.index, loop_materials[loop.index], extra_uv_layers)
            record.extend(native_state.uv_record(loop.index, second, 1))
        if write_tangents:
            if native_tail:
                record.extend(native_state.tangent_record(v_idx, normal_record))
            else:
                tangent = loop.tangent.copy()
                tangent = tangent_matrix @ tangent
                if tangent.length_squared > 1.0e-20:
                    tangent.normalize()
                else:
                    tangent = Vector((1.0, 0.0, 0.0))
                sign = float(loop.bitangent_sign)
                if abs(sign) < 1e-6:
                    sign = 1.0
                sign = native_state.tangent_sign(loop.index, sign, normal_record)
                record.extend(pack_fff(tangent.x, tangent.y, tangent.z))
                record.extend(pack_f(sign))
        source_index = (source_vertex_indices[v_idx]
                        if native_source_ids else None)
        key = ((source_index, bytes(record))
               if native_source_ids and source_index is not None
               else bytes(record))
        idx = vertex_lookup.get(key)
        if idx is None:
            idx = len(vertex_records)
            vertex_lookup[key] = idx
            vertex_records.append(bytes(record))
            record_source_indices.append(
                source_vertex_indices[v_idx]
                if source_vertex_indices is not None
                and v_idx < len(source_vertex_indices) else None)
        return idx

    tri_indices_by_mat = []
    baked_winding = mesh.attributes.get('gem2_export_flip_winding')
    for mat_tris in tris_by_mat:
        out_tris = []
        for tri in mat_tris:
            indices = tuple(record_for_loop(mesh.loops[loop_index])
                            for loop_index in tri.loops)
            raw_values = None
            current_sources = tuple(
                source_vertex_indices[mesh.loops[i].vertex_index] for i in tri.loops
            ) if source_vertex_indices is not None else None
            if native_raw_triangles and (native_record_identity or
                    mesh_obj.get('gem2_source_triangle_index_space') == 'SOURCE'):
                polygon = mesh.polygons[tri.polygon_index]
                raw_values = tuple(
                    int(attribute.data[polygon.index].value)
                    for attribute in raw_triangle_attrs)
            baked_reflection = bool(baked_winding and
                baked_winding.data[tri.polygon_index].value == 1)
            indices = triangle_record_order(
                indices, current_sources, raw_values, reverse_winding ^ baked_reflection)
            out_tris.append(indices)
        tri_indices_by_mat.append(out_tris)

    if (source_count == len(vertex_records)
            and len(record_source_indices) == source_count
            and all(isinstance(value, int) for value in record_source_indices)
            and sorted(record_source_indices) == list(range(source_count))):
        order = sorted(range(source_count),
                       key=lambda index: record_source_indices[index])
        if order != list(range(source_count)):
            remap = {old: new for new, old in enumerate(order)}
            vertex_records = [vertex_records[index] for index in order]
            for material_index, triangles in enumerate(tri_indices_by_mat):
                tri_indices_by_mat[material_index] = [
                    tuple(remap[index] for index in triangle)
                    for triangle in triangles]

    vertex_count = len(vertex_records)
    if vertex_count > 0xffff:
        raise Exception(_("ply.export.unique_vertex_limit", vertices=vertex_count))

    draws = [(i, None, triangles) for i, triangles in enumerate(tri_indices_by_mat)]
    skin_draw_recovery = []
    if has_skin:
        from .native_ply_layout import limit_skin_draws, skin_draws_need_repair, SkinDrawRecoveryError
        default = list(range(bones_count + 1))
        skin_draws = [((palettes[i] or default) if palettes and i < len(palettes) else default,
                       triangles) for i, triangles in enumerate(tri_indices_by_mat)]
        draws = [(i, palette, triangles) for i, (palette, triangles) in enumerate(skin_draws)]
        if skin_draws_need_repair(skin_draws):
            try:
                remapped, _source_ids, groups = limit_skin_draws(vertex_records, skin_draws)
                if len(remapped) > 0xffff:
                    raise SkinDrawRecoveryError('Draw-owned records exceed the PLY record budget')
            except SkinDrawRecoveryError as error:
                skin_draw_recovery.append({'route_recovery': 'skin_draw_preserved',
                                           'object': mesh_obj.name + ': ' + str(error)})
            else:
                vertex_records, draws = remapped, groups
                vertex_count = len(vertex_records)
                skin_draw_recovery.append({'route_recovery': 'skin_draw_split', 'object': mesh_obj.name})

    with open(filesystem_path(filepath), "wb") as f:
        f.write(b"EPLY")

        # BNDS must describe the records actually emitted. An evaluated
        # object's bound_box can include modifier geometry that this low-level
        # writer does not serialize, producing a misleading culling box.
        bbox_points = [Vector(unpack_fff(bytes(record[:12])))
                       for record in vertex_records]
        if bbox_points:
            bbox_min = Vector((min(point.x for point in bbox_points),
                               min(point.y for point in bbox_points),
                               min(point.z for point in bbox_points)))
            bbox_max = Vector((max(point.x for point in bbox_points),
                               max(point.y for point in bbox_points),
                               max(point.z for point in bbox_points)))
        else:
            bbox_min = bbox_max = Vector((0.0, 0.0, 0.0))
        f.write(b"BNDS")
        f.write(pack_fff(*bbox_min))
        f.write(pack_fff(*bbox_max))

        if has_skin:
            f.write(b"SKIN")
            f.write(pack_I(bones_count))
            for name_bytes in skin_name_bytes:
                f.write(pack_B(len(name_bytes)))
                f.write(name_bytes)

        tri_start = 0
        for i, palette, mat_tris in draws:
            f.write(b"MESH")
            fvf = D3DFVF_NORMAL | (0x0200 if extra_uv is not None else D3DFVF_TEX1)
            if write_diffuse:
                fvf |= D3DFVF_DIFFUSE
            if has_skin:
                fvf |= D3DFVF_XYZB2 | D3DFVF_LASTBETA_UBYTE4
            else:
                fvf |= D3DFVF_XYZ
            f.write(pack_I(fvf))
            f.write(pack_I(tri_start))
            tri_count = len(mat_tris)
            f.write(pack_I(tri_count))
            tri_start += tri_count

            flags = MESH_FLAG_LIGHT | MESH_FLAG_MATERIAL
            material = mesh.materials[i] if i < len(mesh.materials) else None
            if material:
                inferred = (alpha_modes or {}).get(material.as_pointer())
                if material_blend_mode(material, inferred) == 'blend':
                    flags |= MESH_FLAG_ALPHA
            if two_sided or (material and material.get('gem2_two_sided') is True):
                # Runtime skins can contain thin accessories (hair, shoes,
                # ribbons) whose source EPLY is explicitly double-sided.
                # Keep that culling contract when exporting a generated skin.
                flags |= MESH_FLAG_TWO_SIDED
            if has_skin:
                flags |= MESH_FLAG_SKINNED | MESH_FLAG_SUBSKIN
            if material and material.name in bump_mats:
                flags |= MESH_FLAG_BUMP
            if ((_stored_mesh_flags(mesh_obj, i) & MESH_FLAG_MIRRORED)
                    or (material and material.get('gem2_ply_mirrored') is True)):
                flags |= MESH_FLAG_MIRRORED
            if not native_skin_layout:
                flags = native_mesh_flags(material, flags)
            f.write(pack_I(flags))
            if flags & 0x200:
                f.write(pack_I(int(material['gem2_ply_mesh_specular']) & 0xffffffff))

            mtl_name_bytes = material_name_bytes[i]
            f.write(pack_B(len(mtl_name_bytes)))
            f.write(mtl_name_bytes)

            if has_skin:
                f.write(pack_B(len(palette)))
                f.write(bytes(int(index) for index in palette))

        if write_tangents:
            default_stride = 56 if has_skin else 48
        else:
            default_stride = 44 if has_skin else 36
        if extra_uv is not None:
            default_stride += 8
        stride = len(vertex_records[0]) if vertex_records else default_stride
        f.write(b"VERT")
        f.write(pack_I(vertex_count))
        f.write(pack_H(stride))
        f.write(pack_H(native_vert_flags(mesh_obj) if not native_skin_layout else 7))

        for record in vertex_records:
            f.write(record)

        f.write(b"INDX")
        index_count = sum(len(triangles) for _, _, triangles in draws) * 3
        f.write(pack_I(index_count))
        for _material, _palette, mat_tris in draws:
            for tri in mat_tris:
                f.write(pack_HHH(*tri))
        if native_mror(mesh_obj):
            f.write(b'MROR')

    if write_tangents:
        try:
            mesh.free_tangents()
        except Exception:
            pass
    record_export(filepath, mesh, extra_uv is not None)
    from .export_recovery import recovery_rows
    return {
        "path": filepath,
        "bump_mats": sorted(bump_mats),
        "stride": stride if vertex_records else default_stride,
        "linear_determinant": linear_determinant,
        "winding": "reversed" if reverse_winding else "reflected-native",
        "truncated_influence_vertices": len(truncated_vertices),
        "export_recovery": recovery_rows(mesh_obj) + native_state.recovery + skin_draw_recovery,
    }


def vol_payload(mesh_obj, unit_scale=1.0, transform=None):
    """Encode binary EVLM collision geometry for files or native resources."""
    mesh = mesh_obj.data
    mesh.calc_loop_triangles()
    loop_tris = mesh.loop_triangles
    edges_count = len(loop_tris) * 3
    vertices_count = len(mesh.vertices)

    if edges_count > 0xffff:
        raise Exception(f"VOL edges count ({edges_count}) exceeds 65535")
    if vertices_count > 0xffff:
        raise Exception(f"VOL vertices count ({vertices_count}) exceeds 65535")

    coords = [((transform @ v.co) if transform is not None else v.co) * unit_scale
              for v in mesh.vertices]
    reflected = (transform.to_3x3().determinant() if transform is not None else 1.) * unit_scale ** 3 < 0
    source_sides = mesh_obj.get('gem2_vol_source_side_ids')
    if source_sides is not None:
        from .vehicle_io import _mesh_topology_hash
        if (len(source_sides) != len(mesh.polygons) or
                _mesh_topology_hash(mesh) != mesh_obj.get('gem2_vol_topology_hash')):
            source_sides = None
    sides = []
    for tri in loop_tris:
        side = tri.material_index + 1
        # SIDE 0 has no distinct Blender material slot.  Retain it when its
        # imported face still uses the original default slot.
        if (source_sides is not None and
                source_sides[tri.polygon_index] == 0 and
                tri.material_index == 0):
            side = 0
        if not 0 <= side <= 255:
            raise ValueError(_('ply.vol_side_limit', file=mesh_obj.name))
        sides.append(side)

    from io import BytesIO
    with BytesIO() as f:
        f.write(b"EVLM")
        f.write(b"VERT")
        f.write(pack_I(vertices_count))
        for co in coords:
            f.write(pack_fff(*co))

        f.write(b"INDX")
        f.write(pack_I(edges_count))
        for tri in loop_tris:
            # Native winding is reversed relative to Blender; a reflected bake
            # already reverses the face and must keep Blender's corner order.
            a, b, c = tri.vertices
            f.write(pack_HHH(a, b, c) if reflected else pack_HHH(a, c, b))

        f.write(b"SIDE")
        f.write(pack_I(edges_count // 3))
        for side in sides:
            f.write(pack_B(side))
        return f.getvalue()


def export_vol(filepath, mesh_obj, unit_scale=1.0, transform=None):
    """Export binary VOL collision geometry file (EVLM format)"""
    payload = vol_payload(mesh_obj, unit_scale, transform)
    with open(filesystem_path(filepath), "wb") as handle:
        handle.write(payload)


@_atomic_vol_import
def import_vol(filepath, target_collection=None):
    """Import binary VOL collision geometry file (EVLM format)"""
    with open(filesystem_path(filepath), 'rb') as f:
        file_bytes = f.read()
    total = len(file_bytes)
    p = 0
    if file_bytes[:4] != b'EVLM':
        raise Exception(_("ply.vol_invalid"))

    vert_pos = file_bytes.find(b'VERT', 4)
    if vert_pos == -1:
        raise Exception(_("ply.vol_missing_vert"))
    p = vert_pos + 4
    if p + 4 > total:
        raise ValueError(_("ply.vol_truncated", block="VERT"))
    vertex_count = unpack_I(file_bytes[p:p+4])[0]; p += 4
    vertex_data_offset = p
    if p + vertex_count * 12 > total:
        raise ValueError(_("ply.vol_truncated", block="VERT"))
    verts = [unpack_fff(file_bytes[p+i*12:p+(i+1)*12]) for i in range(vertex_count)]
    p += vertex_count * 12

    indx_pos = file_bytes.find(b'INDX', p)
    if indx_pos == -1:
        raise Exception(_("ply.vol_missing_indx"))
    p = indx_pos + 4
    if p + 4 > total:
        raise ValueError(_("ply.vol_truncated", block="INDX"))
    index_count = unpack_I(file_bytes[p:p+4])[0]; p += 4
    if index_count % 3:
        raise ValueError(_("ply.vol_bad_triangles", count=index_count))
    if p + index_count * 2 > total:
        raise ValueError(_("ply.vol_truncated", block="INDX"))
    indices = [unpack_H(file_bytes[p+i*2:p+(i+1)*2])[0] for i in range(index_count)]
    p += index_count * 2
    for index in indices:
        if index >= vertex_count:
            raise ValueError(_("ply.vol_bad_index", index=index,
                               count=vertex_count))

    side_pos = file_bytes.find(b'SIDE', p)
    material_ids = []
    face_count = index_count // 3
    if side_pos != -1:
        p = side_pos + 4
        if p + 4 > total:
            raise ValueError(_("ply.vol_truncated", block="SIDE"))
        side_face_count = unpack_I(file_bytes[p:p+4])[0]; p += 4
        if side_face_count != face_count:
            raise ValueError(_("ply.vol_bad_sides", count=side_face_count,
                               faces=face_count))
        if p + side_face_count > total:
            raise ValueError(_("ply.vol_truncated", block="SIDE"))
        material_ids = list(file_bytes[p:p+side_face_count])

    triangles = [(indices[i*3], indices[i*3+2], indices[i*3+1]) for i in range(face_count)]

    collection = resolve_link_collection(target_collection)
    if collection is None:
        raise RuntimeError('No scene collection is available for VOL import')
    mesh_name = os.path.splitext(os.path.basename(filepath))[0]
    mesh = bpy.data.meshes.new(mesh_name)
    obj = bpy.data.objects.new(mesh_name, mesh)
    collection.objects.link(obj)

    mesh.from_pydata(verts, [], triangles)
    mesh.update()
    obj['gem2_vol_source'] = os.path.abspath(filepath)
    obj['gem2_vol_vertex_data_offset'] = int(vertex_data_offset)
    obj['gem2_vol_vertex_count'] = int(vertex_count)
    obj['gem2_vol_index_count'] = int(index_count)
    from .vehicle_io import _mesh_topology_hash
    obj['gem2_vol_topology_hash'] = _mesh_topology_hash(mesh)

    if material_ids:
        # SIDE is a one-based slot number, not an ordinal in the set of used
        # IDs.  Fill gaps so 3 and 5 really address slots 2 and 4.
        for mat_id in range(1, max(material_ids) + 1):
            mat_name = f"{mesh_name}_mat_{mat_id}"
            mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(name=mat_name)
            mesh.materials.append(mat)
        obj['gem2_vol_source_side_ids'] = material_ids
        for i, poly in enumerate(mesh.polygons):
            if i < len(material_ids):
                poly.material_index = material_ids[i] - 1 if material_ids[i] > 0 else 0

    print(_("ply.vol_import_success", name=mesh_name, verts=vertex_count, faces=face_count))
    return obj
