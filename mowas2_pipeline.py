# -*- coding: utf-8 -*-
"""
MOWAS2 PMX→GEM2 自动管线 v2（2026-08 修正版，手动跑通后固化）
================================================================
把 MMD/PMX 模型自动绑骨到 GEM2(MOWAS2) 58 骨士兵骨架并导出人物资源。

v1 的问题（用户实测反馈 + 修复）：
  1. 旧对齐(GFA 启发式缩放链)对 T-pose 源失效 → "宽体普京"。
     → 改为 Umeyama 刚性相似变换（只旋转+平移+均匀缩放，形状零失真）
       + T-pose 手臂姿态级旋转（绕肩 pivot + roll 迭代）。
  2. 新建 VolumeView 载体骨和直接挂 head 的静态 PLY 都会在人物动画路径中
     消失。GOH/GFA 可工作结构是：多个 stride-40 蒙皮 PLY 都作为同一个 skin
     骨的直接 VolumeView；GOH 自动拆分严格复用这一路径，不新增骨。
  3. Blender UV/自定义法线属于 loop，而 GEM2 使用交错式顶点记录；物理逐面
     拆点会制造大量无意义副本。同位置顶点只复用稳定游戏权重，法线必须保留
     每个 loop 的原值，再按最终 40-byte 位置/权重/法线/UV 记录精确去重。
  4. 权重转移丢躯干：该 PMX 躯干权重全在 cf_s_* 补充骨上（主骨只有 0 权重
     条目）→ 必须先跑骨骼铸造（未映射骨权重上卷到最近映射祖先）。
  5. mirror_swap 把 'ik_leftright' 误换名成 'ik_leftleft'（结尾 'right' 命中
     了裸后缀规则）→ 必须用 '_left'/'_right'（带下划线）后缀判断。
  6. modifier_apply 烘焙在 parent 链(1.9×Rz90)下双重变换 →
     改用 evaluated 顶点写回法冻结姿态。
"""
import bpy
import ast
import hashlib
import heapq
import os
import re
import struct
import math
import shutil
import subprocess
import tempfile
import json
from contextlib import contextmanager
from functools import wraps
from itertools import combinations
from datetime import datetime, timezone
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector

from .automation_runtime import (
    current_export_route, export_route_scope, normalize_export_route,
)
from .i18n import _, _load_locale, _locale_text, _rna
from .texture_export import (
    TextureStager,
    fill_black_alpha,
    image_file_to_tga,
    iter_material_images,
    normal_staging_variant,
    resolve_material_image,
    resolved_image_path,
)
from .texture_resolve import (
    broken_texture_signature,
    fix_scene_textures,
    install_texture_guard,
    scene_model_dir,
    uninstall_texture_guard,
)


def _scene_contains(scene, obj):
    """Return whether *obj* is linked to *scene* without trusting names.

    Blender objects can be linked to more than one scene and object names are
    only a convenient lookup key, not an ownership boundary.  Cross-scene
    helpers therefore compare the actual RNA object identity first.
    """
    if scene is None or obj is None:
        return False
    try:
        return any(candidate is obj for candidate in scene.objects)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return False


def _scene_for_objects(*objects, fallback=None):
    """Resolve the scene that owns the supplied Blender objects.

    UI callbacks naturally run in ``bpy.context.scene``.  Public pipeline
    functions also accept explicit source/target/mesh objects, though, and
    must not silently read settings or scan objects from another active scene.
    Prefer the active scene when it contains every reference, then find a
    scene containing every reference.  If two linked references belong to
    disjoint scenes, fail explicitly instead of silently selecting the first
    object's scene; continuing in that state can read one scene's settings
    while mutating another scene's view layer.  Completely unlinked data
    blocks retain the existing fallback behavior used by pure-data helpers.
    """
    refs = tuple(obj for obj in objects if obj is not None)
    active = getattr(getattr(bpy, 'context', None), 'scene', None)
    try:
        scenes = list(bpy.data.scenes)
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        scenes = []
    ordered = []
    if active is not None:
        ordered.append(active)
    ordered.extend(scene for scene in scenes if scene is not active)
    if refs:
        # The active scene and the ordered data scenes are deliberately used
        # for deterministic selection.  Objects can be linked to more than
        # one scene, so membership must be intersected rather than inferred
        # from the first reference.
        memberships = []
        for obj in refs:
            owned = tuple(scene for scene in ordered
                          if _scene_contains(scene, obj))
            if owned:
                memberships.append((obj, owned))

        for scene in ordered:
            if all(any(candidate is scene for candidate in owned)
                   for _obj, owned in memberships) and len(memberships) == len(refs):
                return scene

        if len(memberships) >= 2:
            labels = []
            for obj, owned in memberships:
                names = ', '.join(str(getattr(scene, 'name', '<scene>'))
                                   for scene in owned)
                labels.append('%s=[%s]' % (getattr(obj, 'name', '<object>'), names))
            raise ValueError(
                'Pipeline objects belong to different Blender scenes; '
                'link all references to one scene before running this operation '
                '(%s)' % '; '.join(labels))

        # A single linked reference plus unlinked data is still resolvable;
        # this preserves import/build helpers that operate before linking.
        if memberships:
            return memberships[0][1][0]
    if fallback is not None:
        return fallback
    return active


def _preserve_pose_context(function):
    """Keep Blender's active object, selection and mode around pose solves.

    The alignment helpers predate the shared pipeline boundary and each set
    ``view_layer.objects.active``/Pose mode independently.  A failure in one
    of the long GFA loops therefore used to leave the UI in Pose mode with a
    different armature selected; hidden sources were also made visible by the
    GFA preflight.  Keep the numerical solve unchanged while making its
    context ownership explicit and rejecting a cross-scene source before any
    operator runs.
    """
    @wraps(function)
    def wrapped(src, *args, **kwargs):
        view_layer = getattr(getattr(bpy.context, 'view_layer', None),
                             'objects', None)
        if view_layer is None or not any(candidate is src for candidate in view_layer):
            raise RuntimeError(
                'Pose alignment source is not available in the active view layer')
        previous_active = getattr(view_layer, 'active', None)
        previous_mode = getattr(previous_active, 'mode', 'OBJECT')
        if previous_mode != 'OBJECT' and previous_active is not src:
            raise RuntimeError(
                'Cannot run pose alignment while %s is in %s mode'
                % (getattr(previous_active, 'name', '<active object>'),
                   previous_mode))
        if previous_active is src and previous_mode == 'EDIT':
            raise RuntimeError(
                'Cannot run pose alignment while the source armature is in Edit mode')
        selected = tuple(getattr(bpy.context, 'selected_objects', ()))
        try:
            hidden = bool(src.hide_get())
        except (AttributeError, ReferenceError, RuntimeError):
            hidden = None
        try:
            return function(src, *args, **kwargs)
        finally:
            # Mode changes are active-object scoped, so leave any temporary
            # mode before restoring the caller's selection and active object.
            current_active = getattr(view_layer, 'active', None)
            if (current_active is not None
                    and getattr(current_active, 'mode', 'OBJECT') != 'OBJECT'):
                try:
                    bpy.ops.object.mode_set(mode='OBJECT')
                except (RuntimeError, ReferenceError):
                    pass
            for obj in list(getattr(bpy.context, 'selected_objects', ())):
                try:
                    obj.select_set(False)
                except (ReferenceError, RuntimeError):
                    pass
            for obj in selected:
                try:
                    if any(candidate is obj for candidate in view_layer):
                        obj.select_set(True)
                except (ReferenceError, RuntimeError):
                    pass
            try:
                if (previous_active is not None
                        and any(candidate is previous_active for candidate in view_layer)):
                    view_layer.active = previous_active
                else:
                    view_layer.active = None
            except (ReferenceError, RuntimeError):
                pass
            if previous_mode != 'OBJECT' and previous_active is not None:
                try:
                    if any(candidate is previous_active for candidate in view_layer):
                        view_layer.active = previous_active
                        bpy.ops.object.mode_set(mode=previous_mode)
                except (RuntimeError, ReferenceError):
                    pass
            if hidden is not None:
                try:
                    src.hide_set(hidden)
                except (ReferenceError, RuntimeError):
                    pass
    return wrapped


def _scene_for_props(props, *objects, fallback=None):
    """Resolve a PropertyGroup's owning scene before consulting UI context."""
    owner = getattr(props, 'id_data', None) if props is not None else None
    if owner is not None and hasattr(owner, 'objects'):
        return owner
    return _scene_for_objects(*objects, fallback=fallback)


def _pipeline_snapshot_path(output_dir, label):
    """Return the persistent scene snapshot used by a mutating pipeline run.

    The PMX alignment stages edit the live Blender datablocks long before the
    final exporter can fail.  Keep one small, explicit ``.blend`` recovery
    point beside the requested output instead of relying on Blender's undo
    stack (which is unavailable for background runs and does not reliably
    cover direct RNA writes).
    """
    root = os.path.abspath(output_dir or OUT_DEFAULT)
    if label == 'align_only':
        root = os.path.join(root, 'mowas2')
        filename = 'mowas2_align_backup.blend'
    else:
        filename = 'mowas2_auto_backup.blend'
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, filename)


def _restore_pipeline_snapshot(snapshot, original_filepath):
    """Restore a pre-operation snapshot and retain the user's file path.

    Opening a blend file is the only Blender API that restores deleted IDs,
    shared datablocks, armature rest/pose data, and arbitrary custom
    properties as one unit.  If the source scene was already saved, write the
    restored in-memory state back to that same path so the failure does not
    strand the user in the temporary backup file.  Untitled scenes have no
    path that can be restored; in that case the recovered snapshot remains the
    active file and is reported by the caller.
    """
    if not snapshot or not os.path.isfile(snapshot):
        raise RuntimeError('pipeline snapshot is unavailable: ' + str(snapshot))
    result = bpy.ops.wm.open_mainfile(
        filepath=os.path.abspath(snapshot), load_ui=False, use_scripts=False)
    if isinstance(result, set) and 'FINISHED' not in result:
        raise RuntimeError('Blender rejected pipeline snapshot restore')
    original_filepath = str(original_filepath or '')
    if original_filepath:
        target = os.path.abspath(original_filepath)
        save_result = bpy.ops.wm.save_as_mainfile(filepath=target, copy=False)
        if isinstance(save_result, set) and 'FINISHED' not in save_result:
            raise RuntimeError('Blender rejected restored scene save')
        current = os.path.normcase(os.path.abspath(bpy.data.filepath))
        if current != os.path.normcase(target):
            raise RuntimeError(
                'restored scene path changed unexpectedly: %s' % bpy.data.filepath)
    return os.path.abspath(bpy.data.filepath or snapshot)


@contextmanager
def _pipeline_scene_transaction(output_dir, label):
    """Rollback live scene mutations when an alignment/export run fails.

    The snapshot is deliberately kept after success as a user-visible
    pre-operation recovery point.  Generation/export files still use their
    own staging transaction; this guard covers Blender scene state only.
    """
    original_filepath = str(getattr(bpy.data, 'filepath', '') or '')
    snapshot = None
    try:
        snapshot = _pipeline_snapshot_path(output_dir, label)
        result = bpy.ops.wm.save_as_mainfile(filepath=snapshot, copy=True)
        if isinstance(result, set) and 'FINISHED' not in result:
            raise RuntimeError('Blender rejected pipeline scene snapshot')
        print('[transaction] snapshot:', snapshot)
    except Exception as error:
        # These entry points mutate the live scene before the exporter has a
        # chance to validate or commit its output.  Continuing without a
        # snapshot would turn a recoverable export error into permanent scene
        # contamination, so fail closed before yielding to the operation.
        raise RuntimeError(
            'Pipeline scene snapshot could not be created; operation aborted: '
            + str(error)) from error
    try:
        yield snapshot
    except BaseException as operation_error:
        if snapshot is None:
            raise
        try:
            restored = _restore_pipeline_snapshot(snapshot, original_filepath)
            print('[transaction] restored pre-operation scene:', restored)
        except BaseException as recovery_error:
            raise RuntimeError(
                'Pipeline failed and scene rollback was incomplete; '
                'recover manually from %s (%s)' % (snapshot, recovery_error)
            ) from operation_error
        raise


def _transactional_pipeline_entry(function):
    """Wrap a mutating public pipeline entry without changing its API."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        output_dir = kwargs.get('output_dir')
        if output_dir is None and args:
            output_dir = args[0]
        with _pipeline_scene_transaction(output_dir, function.__name__):
            return function(*args, **kwargs)
    return wrapped

OUT_DEFAULT = os.path.join(os.path.expanduser('~'), 'Desktop')  # 默认输出=用户桌面, 面板可改
GROUND_Z = -0.07  # 样本 skin 网格脚底高度（贴地基准）
# GOH cutout materials use alpharef 127 + blend test by default. Soft facial
# overlays (brows/lashes/eyelines/pupils) keep blend/DXT5 to preserve AA alpha.
GOH_ALPHA_TEST_TRANSPARENT = True
# ik_updown 对应源 UpperBody2 区域的额外缩放默认关闭，避免改变既有导出；
# 开启后以 GFA WidthExtraScaling_PerStep**0.5 为自动基准，再乘面板倍率。
GOH_IK_UPDOWN_SCALE = False
GOH_IK_UPDOWN_MULTIPLIER = 1.0
# 手掌/手指链重映射的最大长度比值。KK 源实测手链 ratio 1.22~1.33，
# 会把指根从腕部推开 ~1 单位 → 手掌腕部与手臂"接不上"。钳制后
# 手掌跟随腕部，残余长度差由蒙皮渐变吸收，优先保证连续。
GOH_HAND_RATIO_CLAMP = (0.85, 1.15)
# Standard MMD arm joints are solved against the immutable GOH rest anchors.
# Re-anchor the wrist after segment-length scaling so Arm/Elbow/Wrist all land
# on hand1/hand2/hand_rot1; the later spatial forearm pass keeps the mesh seam
# continuous.  Runtime probes show only floating-point residual movement.
GOH_DIRECT_MMD_WRIST_REANCHOR = True
# The GOH foot1/foot2 landmarks are intentionally wider than many standard
# MMD bodies.  Keep the precise X/Z solve, but only close 35% of the lateral
# Y gap for Leg/Knee roots; the remaining width is handled by the frozen mesh
# curve controls.  This prevents the source bones from becoming splayed while
# retaining a deterministic, side-correct alignment.
STANDARD_MMD_LEG_LATERAL_REANCHOR = 0.15

# GOH 版 (v10): 默认目标骨架 = GFA 长臂模板 (agf_feitusa.mdl 复制, 前臂
# 6.268/手 5.257, 与 GOH 动画 hand2l=6.268 一致); 旧 goh_skin.mdl (agit_yelan
# 复制, 短臂 5.38/4.51) 保留在 samples/ 供 GOH_GFA_LONGARM=False 时手动选用。
GOH_DEFAULT_MDL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'samples', 'goh_skin_gfa.mdl')
# GOH route rest. Measured 2026-09-18 against the real animation set in
# resource\properties\animation\human:
#   * long-arm template  == vanilla agf_feitusa.mdl  (upper 6.2681, fore 5.2574)
#   * short-arm template == samples\goh_skin.mdl     (upper 5.3828, fore 4.5149)
# Driving the long-arm rest with GOH .anm reproduces the forearm length exactly
# (fore_ratio 1.0000). Driving the short-arm rest stretches the forearm by
# 8-9% (1.0803 / 1.0914), which pushes the elbow off the modelled crease.
# Surface-continuity metric (extra dihedral kink vs rest, worst over 4 real
# animations, lower is smoother):
#       region      vanilla long-arm     t7 short-arm export
#       upper arm   2.05 / 0.01          15.50 / 18.04
#       elbow       7.68 / 14.21         54.88 / 70.44
#       shoulder    9.88 / 9.30           9.86 / 11.57
# The shoulder is effectively identical, so the visible "bent upper arm" and
# "crushed arm ends" came from the short rest, not from the shoulder work.
# The short template stays bundled for explicit selection of a short-arm skin.
GOH_SHORT_ARM_MDL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 'samples', 'goh_skin.mdl')
GOH_ROUTE_MDL = GOH_DEFAULT_MDL
MOWAS2_ROUTE_MDL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'samples', 'MOWAS2.mdl')

# E6.13: 有 alpha 通道但游戏内不需要透明的贴图 (用户确认: 脸部贴图不用 alpha)
EXCLUDE_TRANSPARENT = {'face@cf_m_face_00@alpha'}

# 121 测试: alpha 材质同步写入 PLY 的 MESH_FLAG_ALPHA。
#
# ═══ 透明材质分类总则 (2026-08-17 晚定案, 对照 GOH 实证) ═══
# 引擎规则 (MOWAS2 13533 ply + GOH humanskin 122 ply 扫描):
#   - mtl {blend blend} + PLY flags 0x0002  → 半透明混合 (皮肤透出)
#   - mtl {blend test}  + {alpharef 127}    → 阈值镂空 (无 0x0002)
#   - mtl {blend none}                      → 不透明
# KK 系贴图的透明像素 RGB 是纯黑, 用 none 会把黑底画出 (用户实测黑块)。
# 半透明混合对"高透丝袜 / 透明紧身衣"类正确 (贴图零改动, 精度无损);
# 硬镂空对"袜口/蕾丝/渔网"类正确 (alpha<127 直接丢弃, 黑底永不画出)。
# `toufa` 是当前 KK/KKS 样例实际使用的头发材质命名，不能只匹配 hair。
FORCE_OPAQUE_ALPHA_KW = (
    'hair', 'toufa', '髪', '头发',
    'shoe', 'shoes', 'boot', 'boots', 'heel', 'footwear',
    'armor', 'armour', 'greave', 'greaves', 'legguard', 'leg_armor',
    # 2026-08-18 v3 (GOH 实测): 紧身衣/连裤袜 (bodytights/tights) 改实体。
    # KK 系 bodytights 常延伸到脚底 (model_better2 的 bodytights*4 到
    # z=-0.07) → blend 半透明 = 游戏里"鞋子透明"。GOH 原版袜/鞋/紧身衣
    # 全 {blend none}; KK 黑底由 png_to_tga 的 fill_black 填充处理。
    'tight', 'bodytights',
)

# 2026-08-18: 硬实体前置判定 (鞋/靴/护甲) —— 任何模式 (含标准 MMD) 下
# 命中即强制不透明。修复: 鞋子贴图名常带 _gloss/_highlight/_lens 后缀
# (MMD_BLEND_KW 命中 → 误判 blend → 游戏里鞋子半透明), 必须先于 MMD 表。
# 头发/睫毛等"需要 test 镂空"的部件不在此表 (仍由 MMD_TEST_KW 先行)。
FORCE_OPAQUE_HARD_KW = (
    'shoe', 'shoes', 'boot', 'boots', 'heel', 'footwear',
    'sandal', 'slipper', 'clog', 'loafer', 'pump', 'leather',
    'armor', 'armour', 'greave', 'greaves', 'legguard', 'leg_armor',
    '鞋', '靴',
)

# 兼容模式的半透明混合类 (blend blend + PLY 0x0002)。默认场景
# 已切到 GOH/akq_youwu 的 alpha-test；关闭面板开关时才使用本表。
# panst 与眼部细节保留为旧版 blend 对照路径，tight/bodytights 在
# alpha-test 模式下由 _classify_mode 改走 test，避免黑底或深度排序问题。
FORCE_ALPHA_BLEND_KW = (
    'panst',
    'eyeline', 'eyelash', 'lash', 'hitomi', 'mayuge', 'pupil', 'brow',
    'noseline', 'head_nose@',
)

# alpha-test 镂空类 (blend test + alpharef 127 + alphatocoverage, 无 0x0002):
# 贴图挖洞 + 实体表面 —— 袜子(袜口/图案镂空)等硬边缘, 半透明像素会被阈值裁掉
# (GOH 304 例实证)。按用户要求只保留 sock。
FORCE_ALPHA_TEST_KW = (
    'sock', 'socks',
)

# ═══ 标准 MMD 源独立透明过滤表 (2026-08-17 晚新增) ═══
# 与 KK/KKS 的 pmx 工作流【并联】: 源骨架无 cf_* 骨 (标准 MMD/崩3/原神等
# 模之屋模型) 时启用本表, 材质名原样保留在 PMX 里 (mmd_tools 只翻骨名不翻
# 材质名), 因此要覆盖 拼音/中文/日文/罗马音/英文 全部变体。
# 头发/睫毛/眉/眼线/瞳孔等"镂空部件" → test (threshold discard, 黑底不画出);
# 眼影/高光/镜片等半透明 → blend。
# 命中顺序: MMD 表 → KK 表 (opaque/blend/test) → none。
# 注意: 标准 MMD 的"头发"必须走 test, 不能被 KK 表的 hair→opaque 拦掉,
# 所以 MMD 表判定在 KK 表之前。
MMD_TEST_KW = (
    # 中文 (含繁体/单字; 注意不加'眼'单字, 会误伤'眼白')
    '头发', '发', '髮', '发丝', '发尾', '刘海', '睫毛', '眉毛', '眉',
    '眼线', '瞳孔', '泪痕',
    # 日文
    '髪', '前髪', '後髪', 'まつげ', 'まゆ', 'まゆげ', '目', '瞳', '涙',
    # 英文
    'hair', 'bang', 'forelock', 'eyelash', 'lash', 'eyebrow', 'brow',
    'eyeliner', 'pupil', 'tearline', 'tear',
    # 罗马音
    'kami', 'maegami', 'matsuge', 'mayu', 'mayuge', 'hitomi',
    # 拼音
    'toufa', 'liuhai', 'jiemao', 'meimao', 'yanxian', 'tongkong',
)
MMD_BLEND_KW = (
    # 中文 / 日文 / 英文 / 罗马音 / 拼音
    '眼影', '高光', '镜片', 'アイシャドウ', 'ハイライト', 'レンズ',
    'eyeshadow', 'gloss', 'highlight', 'glass', 'lens', 'lensglow',
    'kage', 'higa', 'yanying', 'gaoguang',
)

# ─── E6.19: 减面保护区域 (完全不允许减面移动这些顶点) ────────────────
# 目的(用户实测反馈):
#   1. 脸/脸部细节参与减面 → 脸上出现难看细长三角 → 全部保护不移;
#   2. 紧身衣物被减面 → 塌陷顶点位移进皮下 → 破皮 → 紧身衣物壳保护不移。
#
# FACE_DETAIL_KW: 脸 + 五官 + 牙齿/口腔 + 眼球细节 (材质名命中即整体保护)。
# SKIN_TIGHT_KW:  紧身贴体衣物壳 (bodysuit/连裤袜/泳装/内衣等)。贴体衣物与皮肤
#                 间距极小, 减面位移会让它戳进皮肤; 保护后衣物几何零位移,
#                 外轮廓(可见表面)保持原封 → 不新增破皮。
FACE_DETAIL_KW = ('face', 'kao', 'mayuge', 'sirome', 'eyeline', 'eyelash',
                  'eye', 'tooth', 'tongue', 'nose', 'mouth', 'lip',
                  'hitomi', 'pupil', 'eyeball', 'glint', 'highlight', 'tang')
SKIN_TIGHT_KW = ('panst', 'stocking', 'sock', 'tights', 'leotard', 'bodysuit',
                 'swimsuit', 'bikini', 'underwear', 'panties', 'bra',
                 'tight', 'bodysock', 'bodystocking', 'spats', 'legging')

# ─── 紧身衣物贴图 alpha 软化 (2026-08-17, 默认关闭) ─────────────────
# 背景: KK 的裤袜/紧身衣贴图是"深黑 RGB + 高 alpha" (实测 panst: 55% 像素
# a=192/255 且 RGB≈0)。GEM2 `simple` 材质是标准 alpha 混合
# result = src.rgb*a + dst.rgb*(1-a), 黑 src × 0.75 只剩 25% 皮肤色。
#
# 2026-08-17 晚对照 GOH (Call to Arms - Gates of Hell, 同 GEM2 引擎,
# mods\3227269384\humanskin): GOH 的透明方案是【完全不改贴图】——
#   - 半透明 (眼影/镜片/装饰, 66 例): mtl {blend blend} + PLY flags 0x0002
#   - 镂空 (蕾丝/透明边缘, 304 例): mtl {blend test} + {alpharef 127} +
#     {alphatocoverage}, PLY flags 无 0x0002; 贴图 DXT5 带 alpha 原样使用。
# 因此本插件默认 TIGHT_ALPHA_SCALE = 1.0 (不软化, 贴图数据零改动,
# TGA 32bpp 未压缩, 色彩/alpha 精度 100% 保留)。
#
# 若某个丝袜贴图半透明区太黑 (皮肤透出 <25%) 而用户希望更透肉, 才需要
# 手动调低: TIGHT_ALPHA_SCALE=0.5 → a=192→96, 皮肤透出 25%→62%。
# 这是可选的"透肉增强", 默认不做 (精度优先)。
# TIGHT_ALPHA_LIFT>0 时还会把低 alpha 像素的 RGB 向白提亮 (默认 0 不改色)。
TIGHT_ALPHA_SCALE = 1.0
TIGHT_ALPHA_LIFT = 0


def _tex_has_alpha(img_path, thresh=250):
    """检测贴图是否有真透明 (alpha<250/255)。用 bpy 加载采样 (不依赖 PIL)。
    img.pixels 是 0.0-1.0 float, 阈值换算 250/255≈0.9804。
    返回后删除 image 数据块释放内存。失败返回 False。"""
    thr = thresh / 255.0
    try:
        img = bpy.data.images.load(img_path, check_existing=False)
    except Exception:
        return False
    try:
        if img.channels < 4:
            return False
        px = img.pixels  # RGBA 序列, 0-1 float
        n = len(px) // 4
        if n == 0:
            return False
        # 采样: 大步长遍历 + 四角, 找到任一 alpha < thr 即透明
        step = max(1, n // 400)
        for i in range(0, n, step):
            if px[i * 4 + 3] < thr:
                return True
        for i in (0, n - 1, n // 2):
            if px[i * 4 + 3] < thr:
                return True
        return False
    finally:
        try:
            bpy.data.images.remove(img)
        except Exception:
            pass


def png_to_tga(img_path, tga_path, soften=False, fill_black=False,
                return_profile=False, fill_fringe=False, dilate_alpha=0,
                flip_green=False, pack_normal_ag=False):
    """Write the shared GEM2 type-2 BGRA32 TGA representation.

    This compatibility entry point keeps the human pipeline API stable while
    the encoder itself lives in ``texture_export`` for every export route.
    """
    return image_file_to_tga(
        img_path, tga_path, soften=soften, fill_black=fill_black,
        return_profile=return_profile, alpha_scale=TIGHT_ALPHA_SCALE,
        alpha_lift=TIGHT_ALPHA_LIFT, fill_fringe=fill_fringe,
        dilate_alpha=dilate_alpha, flip_green=flip_green,
        pack_normal_ag=pack_normal_ag)


def _fill_black_alpha(px, thresh=0.5, max_iter=48):
    """Compatibility alias for callers that used the former local helper."""
    return fill_black_alpha(px, thresh=thresh, max_iter=max_iter)


def _is_force_opaque_alpha(name, preserve_hair_opacity=True):
    """返回贴图/材质名是否属于 120 测试版的强制不透明类别。"""
    base = os.path.splitext(os.path.basename(name or ''))[0].casefold()
    keywords = FORCE_OPAQUE_ALPHA_KW
    if not preserve_hair_opacity:
        keywords = tuple(kw for kw in keywords
                         if kw not in ('hair', 'toufa', '髪', '头发'))
    return any(kw.casefold() in base for kw in keywords)


def _is_force_alpha_blend(name):
    """返回贴图/材质名是否应使用真正的半透明 blend。"""
    if _is_force_opaque_alpha(name):
        return False
    base = os.path.splitext(os.path.basename(name or ''))[0].casefold()
    return any(kw.casefold() in base for kw in FORCE_ALPHA_BLEND_KW)


def _is_force_alpha_test(name):
    """返回贴图/材质名是否应使用 alpha-test（blend test）。"""
    if _is_force_opaque_alpha(name) or _is_force_alpha_blend(name):
        return False
    base = os.path.splitext(os.path.basename(name or ''))[0].casefold()
    return any(kw.casefold() in base for kw in FORCE_ALPHA_TEST_KW)


def _is_force_opaque_hard(name):
    """硬实体前置判定 (鞋/靴/护甲/紧身衣): 任何模式强制不透明。

    2026-08-18: 从 _classify_mode 抽出供 TGA 黑底填充预估用。
    """
    base = os.path.splitext(os.path.basename(name or ''))[0].casefold()
    return any(kw.casefold() in base for kw in FORCE_OPAQUE_HARD_KW)


def _material_needs_alpha_flag(mat_name):
    """判断 PLY 的该 MESH 段是否必须带 MESH_FLAG_ALPHA (0x0002)。

    注意: 导出流程现在统一走 build_texture_plan → alpha_mats 判定 (与 mtl
    重写同一套规则), 本函数仅作无 plan 时的兜底。0x0002 位经游戏内 13533 个
    MOWAS2 ply + GOH humanskin 122 个 ply 扫描验证:
    - mtl {blend blend} → 带 0x0002 (flags 0x0C16/0x0C17) —— KK 移植皮肤
      2b/meihong/alice 与 GOH 66 例全如此;
    - mtl {blend test} → 【不带】0x0002 (flags 0x0C15, GOH 304 例全如此,
      test 是阈值丢弃不需要 alpha 混合标志);
    - mtl {blend none} → 不带 (0x0C14/0x0C15)。
    """
    return _is_force_alpha_blend(mat_name)


def _kw_hit(base, kws):
    base = (base or '').casefold()
    return any(kw.casefold() in base for kw in kws)


_PUPIL_LAYER_KW = (
    'hitomi', 'pupil', 'iris', 'eyered', 'eye_red', 'tongkong',
    '瞳孔', '瞳',
)
_SCLERA_LAYER_KW = (
    'sirome', 'sclera', 'eyewhite', 'eye_white', 'eye white',
    '白目', '眼白',
)
_EYE_SHADOW_LAYER_KW = (
    'eyeshadow', 'eye_shadow', 'eye shadow', 'eyekage', '瞳影', '眼影',
)
_EYE_LID_LAYER_KW = (
    'eyeslid', 'eye_lid', 'eye lid', 'eyelid', '眼睑', '眼皮',
)
_PUPIL_LAYER_EXACT = {
    'eye', 'eye_', 'eye+', 'eye_+', 'eye__',
    'eyes', 'eyes+', 'eyes_', 'eyeleft', 'eyeright', '眼', '目',
}
_NECK_ACCESSORY_KW = (
    'neck', 'kubi', 'collar', 'choker', 'necklace', 'neckchain',
    'neck_chain', 'scarf', 'cravat', '领', '颈', '项圈',
)


def _is_sclera_layer(name):
    return _kw_hit(name, _SCLERA_LAYER_KW)


def _is_eye_shadow_layer(name):
    return _kw_hit(name, _EYE_SHADOW_LAYER_KW)


def _is_eye_lid_layer(name):
    return _kw_hit(name, _EYE_LID_LAYER_KW)


def _is_eye_render_layer(name):
    """Return True for facial layers that must be drawn after hair cards."""
    value = (name or '').casefold()
    return (_is_pupil_layer(value)
            or _is_sclera_layer(value)
            or _is_eye_shadow_layer(value)
            or _is_eye_lid_layer(value)
            or _kw_hit(value, ('eyeline', 'eyelash', 'lash', 'mayuge',
                               'brow', '眉', '睫')))


def _order_game_material_indices(mesh, indices):
    """Place base meshes first, eye layers after hair, and clothes last.

    GEM2 consumes PLY MESH blocks in file order. Keeping depth testing enabled
    means the eye must be a later block than hair, while clothing/accessories
    still need to remain later than the eye. Relative order inside each group
    is preserved so existing exports remain deterministic.
    """
    from .close_fit import LAYER_DRAW_RANK, eye_draw_rank, layer_kind

    base = []
    eyes = []
    outer = []
    for index in indices:
        material = mesh.materials[index] if 0 <= index < len(mesh.materials) else None
        semantic = str(material.get(
            'mowas2_material_semantic_name', material.name)
            if material else '')
        if _is_eye_render_layer(semantic):
            eyes.append(index)
        elif material is not None and layer_kind(material):
            outer.append(index)
        else:
            base.append(index)
    eyes.sort(key=lambda index: (
        eye_draw_rank(mesh.materials[index]), index))
    outer.sort(key=lambda index: (
        LAYER_DRAW_RANK.get(layer_kind(mesh.materials[index]), 9), index))
    return base + eyes + outer


def _is_gfa_pupil_overlay(material_name, diffuse_name):
    """Match the Eyes+/eyeblend soft-alpha iris overlay."""
    diffuse = os.path.splitext(os.path.basename(diffuse_name or ''))[0]
    return (_is_pupil_layer(material_name)
            and _kw_hit(diffuse, ('eyeblend', 'eye_blend')))


def _is_pupil_layer(name):
    value = (name or '').casefold()
    if _is_sclera_layer(value):
        return False
    if any(key in value for key in ('shadow', 'eyeline', 'eyelash',
                                    'lash', 'brow')):
        return False
    return value in _PUPIL_LAYER_EXACT or _kw_hit(value, _PUPIL_LAYER_KW)


def _is_highlight_overlay(name):
    """Separate transparent highlight layers from solid hair/base atlases."""
    value = os.path.splitext(os.path.basename(name or ''))[0].casefold()
    return (bool(re.search(r'(?:^|[_ .-])(?:hi|highlight|highlights)(?:$|[_ .-])', value))
            or value in ('eyehi',) or '高光' in value or 'ハイライト' in value)


def _material_alpha_mode(material_name, diffuse_name, texture_mode,
                         has_alpha=False, preserve_hair_opacity=True,
                         alpha_test=None, scene=None):
    """Refine a texture-level alpha plan with material semantics.

    Textures are converted once and can be shared by several materials. Sclera
    stays opaque, while a pupil layer uses the image's actual alpha fact rather
    than inheriting filename-based opaque/test classification.
    """
    if alpha_test is None:
        alpha_test = _goh_alpha_test_mode(scene)
    semantic = material_name or ''
    if has_alpha and (_is_highlight_overlay(semantic) or _is_highlight_overlay(diffuse_name)):
        return 'test' if alpha_test else 'blend'
    if _is_sclera_layer(semantic):
        return 'none'
    if _is_eye_shadow_layer(semantic):
        return 'blend'
    if _is_pupil_layer(semantic):
        return 'blend' if has_alpha else 'none'
    diffuse_base = os.path.splitext(os.path.basename(diffuse_name or ''))[0]
    if diffuse_base in EXCLUDE_TRANSPARENT:
        return 'none'
    if (_is_force_opaque_hard(semantic)
            or _is_force_opaque_hard(diffuse_name)):
        return 'none'
    if (_is_force_opaque_alpha(semantic, preserve_hair_opacity)
            or _is_force_opaque_alpha(diffuse_name, preserve_hair_opacity)):
        tight = (_kw_hit(semantic, ('tight', 'bodytights'))
                 or _kw_hit(diffuse_name, ('tight', 'bodytights')))
        if tight and alpha_test and has_alpha:
            return 'test'
        return 'none'
    return texture_mode


def _material_static_alpha(mat):
    """Return and persist the source material's constant alpha when available."""
    if not mat:
        return None
    if bool(mat.get('gem2_force_export', False)):
        return 1.0
    if bool(mat.get('gem2_skip_export', False)):
        return 0.0
    persisted = mat.get('mowas2_material_static_alpha')
    if persisted is not None:
        try:
            return float(persisted)
        except (TypeError, ValueError):
            pass
    mmd = getattr(mat, 'mmd_material', None)
    if mmd is not None and hasattr(mmd, 'alpha'):
        try:
            alpha = float(mmd.alpha)
            mat['mowas2_material_static_alpha'] = alpha
            return alpha
        except (TypeError, ValueError):
            pass
    try:
        return float(mat.diffuse_color[3])
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def detect_source_mode(tgt=None, src=None):
    """判定源骨架类型: ``kk`` (KK/KKS) 或 ``mmd`` (标准 MMD)。

    判定必须基于源骨架本身，不能基于目标骨架或当前活动对象。KK/KKS 的
    mmd_tools INTERNAL 导入保留大量 ``cf_*`` / ``cf_s_*`` 补充骨；标准
    MMD 源通常没有这套命名空间。调用方若已经解析出源骨架应显式传入
    ``src``，否则才回退到场景扫描。
    """
    if src is None:
        scene = _scene_for_objects(tgt)
        pool = list(scene.objects) if scene is not None else list(bpy.data.objects)
        arms = [o for o in pool
                if o.type == 'ARMATURE' and o is not tgt]
        src = max(arms, key=lambda a: len(a.data.bones)) if arms else None
    if src is None:
        print('[tex] source mode: kk (未找到源骨架，兼容旧场景默认)')
        return 'kk'
    if (src.get('gem2_source_game') == 'nz'
            and str(src.get('gem2_alignment_profile', '')).startswith('hs2-v')):
        return 'kk'  # Explicit shared solver profile, not an MMD name guess.
    names = [b.name.casefold() for b in src.data.bones]
    cf = sum(1 for n in names if n.startswith('cf_'))
    cfs = sum(1 for n in names if n.startswith('cf_s_'))
    # 一个偶然的同名骨不足以触发 KK 分支；补充骨链数量是稳定信号。
    mode = 'kk' if (cf >= 6 or cfs >= 3) else 'mmd'
    print('[tex] source mode: %s (cf_骨 %d, cf_s_骨 %d, 源 %s)'
          % (mode, cf, cfs, src.name))
    return mode


def _has_standard_mmd_shoulder_chain(src):
    """Detect a true four-stage MMD shoulder chain by hierarchy.

    In these rigs ShoulderP/Shoulder heads are chest-side cancel/clavicle-root
    points, while ShoulderC/Arm heads are the actual arm pivots.  KK/KKS rigs
    do not have this complete parent chain and therefore keep their established
    shoulder and head-processing path unchanged.
    """
    if src is None or src.type != 'ARMATURE':
        return False
    names = [bone.name.casefold() for bone in src.data.bones]
    cf_count = sum(1 for name in names if name.startswith('cf_'))
    cfs_count = sum(1 for name in names if name.startswith('cf_s_'))
    if cf_count >= 6 or cfs_count >= 3:
        return False
    for side in ('L', 'R'):
        expected = (
            ('Shoulder_' + side, 'ShoulderP_' + side),
            ('ShoulderC_' + side, 'Shoulder_' + side),
            ('Arm_' + side, 'ShoulderC_' + side),
        )
        if 'ShoulderP_' + side not in src.data.bones:
            return False
        for child_name, parent_name in expected:
            child = src.data.bones.get(child_name)
            if (child is None or child.parent is None
                    or child.parent.name != parent_name):
                return False
    return True


# Match the accepted v20 source-width baseline after Blender restarts.
STANDARD_MMD_SHOULDER_WIDTH_FACTOR = 1.0
# The supplied 1_anim_idle_gun.anm opens hand1 shoulders by about 15.2% at frame 0.
STANDARD_MMD_ANIMATION_SHOULDER_WIDTH_DEFAULT = 0.868
# 6 = after the four-stage geometry chain-map experiment was reverted.
# 12 = standard PMX torso-height scaling no longer carries the shoulder-width
#      compensation through the root/upper-body chain.
STANDARD_MMD_SHOULDER_TUNE_VERSION = 12
STANDARD_MMD_SHOULDER_SCALE_POLICY = 'torso_height_only_shoulder_target_v2'
STANDARD_MMD_WRIST_SCALE_VERSION = 2
# KK v34 keeps continuous arm geometry and the original arm/clavicle weights.
STANDARD_MMD_SHOULDER_ANIM_WEIGHT_VERSION = 34
KK_ARM_DEFORM_VERSION = 1
# Standard PMX: anatomical endpoints and shoulder measurement for shorter chains.
STANDARD_MMD_ARM_ALIGNMENT_VERSION = 2
# Standard PMX: preserve arm mass; pair shoulder clavicle with the same side.
STANDARD_MMD_SHOULDER_SUPPORT_VERSION = 29
ELBOW_WEIGHT_BLEND_VERSION = 1
CHEST_ARM_PEEL_VERSION = 1
# v7 skips chest/torso verts that arm remaps were dragging.
# v6 restores t7/workshop v1: scale elbow→wrist onto hand2→hand_rot1,
# but keep source hand length beyond the wrist. v5 hard-mapped the palm
# onto GOH palm3 and twisted 妮基塔 (t16 vs t7). Frozen <7 rebuild.
MMD_FOREARM_RETARGET_VERSION = 7
# v4: MMD must NOT world-place fingers onto GOH palm3. t7 (good) skipped
# the whole hand-chain scale on the short rest; t16 opened that gate on
# the long rest and the palm mesh was reshaped/twisted. Joints still
# snap (Elbow/hand2, Wrist/hand_rot1). Frozen <4 rebuild.
MMD_HAND_CHAIN_UNSCALED_VERSION = 4
# v2: Elbow↔hand2 both endpoints (animation rest). Wrist HEAD only —
# scaling Wrist onto hand_rot1.tail collapses finger children. Frozen
# snapshots below this rebuild once.
GOH_ARM_BONE_ENDS_VERSION = 6
# Elbow/Wrist stay on GOH. Arm stays on hand1 (plan-C narrow during freeze)
# so in-game width follows the old clavicle/hand1 mix, not a mid-arm pivot.
# Vertex crease stretch cut a triangle; keep the helper off.
ELBOW_SHARE_VERSION = 6
ELBOW_SHARE_BLEND = 0.20
ELBOW_SHARE_CAP = 0.10
ELBOW_SHARE_ENABLED = False
SHOULDER_NARROW_RATIO_DEFAULT = 0.70
# KK sits the shoulder pad a little above the arm pivot (0.32 of the
# clavicle-hand1 gap). Standard MMD used to lift ShoulderP by up to 0.75,
# which reads as a shrug versus t2. Match the KK pad line.
STANDARD_MMD_SHOULDER_PAD_BLEND = 0.32
STANDARD_MMD_SHOULDER_HEIGHT_VERSION = 3
STANDARD_MMD_TORSO_CHEST_LIFT_SCALE = 0.40
STANDARD_MMD_TORSO_CHEST_LIFT_MAX = 0.85
STANDARD_MMD_TORSO_WAIST_SHARE = 0.70
STANDARD_MMD_TORSO_NECK_FOLLOW = 0.95
STANDARD_MMD_TORSO_NECK_EXTRA = 0.22
STANDARD_MMD_TORSO_CENTER_EXTRA = 0.22
# KK 系改进移植：标准四级 MMD 的肩线目标同样取「上臂枢轴→锁骨线」的**比例**，
# 不再直接等于锁骨全高 —— 拉满锁骨高度就是 KK 分支注释里点名的
# "permanent shrug（永久耸肩）"。0.32 与 KK 分支同值，可独立调。
STANDARD_MMD_PAD_CLAVICLE_FRACTION = 0.32
# 标准四级 MMD 分支的「上臂/肩部几何通道」总开关。
# False = 全部停掉：goh_retarget_mmd_forearm_geometry([5.1])、
# goh_share_elbow_stretch_geometry([5.12])、
# goh_retarget_standard_mmd_upper_arm_geometry([5.15])、
# goh_adjust_shoulder_height_geometry —— 这四个是标准分支专属的几何重定位，
# 实测把上臂搞成麻花。停掉后按 KK 分支的做法重构（KK 没有这些通道，
# 只靠 goh_tune_kk_upper_chest 的肩线/胸链姿势 + 共用的权重通道）。
# 只影响非 KK 源；KK 分支不受影响。
STANDARD_MMD_ARM_SHOULDER_ENABLED = False
# 标准 MMD 源的「抬臂到 T-pose」是否按规范 T-pose 归一：
#   True  = 水平方向取骨架肩线的正侧向 + 绕臂轴滚转归一（肘落在肩-腕连线的
#           水平面内、左右同向）。这是 2026-09-20 修标准分支上臂麻花的改动。
#   False = 回到旧行为（只把 shoulder->wrist 压到水平，方向沿用源投影）。
# 只走 lift_arms_to_tpose，即只有非 T-pose 源会用到；KK 源永不进入。
STANDARD_MMD_TPOSE_CANONICAL = True
# Frozen standard-PMX geometry must carry this contract before full export.
STANDARD_MMD_DEFORM_SEGMENTS_VERSION = 18
# KK skipped GFA root width scale, then optionally thickened UpperBody2
# (ik_updown) in XY at freeze. Standard PMX needs the same idea for the
# whole upper column (torso + neck + head) so it matches hip bulk; Z stays
# put so the shoulder-height tune is not undone.
UPPER_BODY_XY_THICK_VERSION = 1
UPPER_BODY_XY_THICK_MIN = 1.0
UPPER_BODY_XY_THICK_MAX = 1.08
# Garment follow for the upper-body sliders (ik_updown width / upper XY).
# KK exports keep stable slot tokens, so a dictionary gives a strong prior;
# when the name is unknown the measured clearance between the garment and the
# body decides.  Tight garments must expand by exactly the same amount as the
# skin, loose ones keep their own flare and only follow part way.
CLOTH_TIGHT_KW = (
    'bra', 'brassiere', 'leotard', 'bodytights', 'bodysuit', 'bodystocking',
    'tights', 'panst', 'pantyhose', 'garter', 'garters', 'swim', 'mizugi',
    'tank', 'tight', 'shirt', 'blouse', 'sailor', 'sweater', 'jersey',
    'vest', 'inner', 'undershirt', 'camisole', 'corset', 'bustier',
    'uniform', 'suit', 'tops', 'clothestop', 'clothesTop',
    'レオタード', 'ボディタイツ', 'ボディスーツ', 'ブラ', 'パンスト',
    '水着', 'インナー', 'シャツ', 'セーラー', 'セーター', '制服',
    '紧身', '貼身', '内衣', '衬衣', '衬衫', '水手', '制服', '泳',
)
CLOTH_LOOSE_KW = (
    'coat', 'cape', 'cloak', 'poncho', 'cardigan', 'hoodie', 'dress',
    'gown', 'apron', 'kimono', 'yukata', 'mantle', 'robe', 'parka',
    'overcoat', 'trench', 'windbreaker', 'jacket', 'skirt', 'onepiece',
    'コート', 'ケープ', 'マント', 'ワンピース', 'ドレス', '着物',
    '浴衣', 'ローブ', 'スカート',
    '外套', '斗篷', '披风', '连衣裙', '礼服', '和服', '大衣', '裙',
)
# Median garment->body clearance, as a fraction of the mesh bounding-box
# diagonal.  Below CLOTH_FIT_TIGHT the garment is painted on the skin.
CLOTH_FIT_TIGHT = 0.012
CLOTH_FIT_LOOSE = 0.032
CLOTH_GAIN_TIGHT = 1.0
CLOTH_GAIN_SEMI = 0.72
CLOTH_GAIN_LOOSE = 0.38
CLOTH_FIT_SAMPLE_LIMIT = 3000
# Shoulder-blade guard: hand1/2 weight that sits on the torso inboard of the
# shoulder joint has to go back to the clavicle (or the chest).  Measured on a
# real KK run: vertices on the shoulder blade / upper back carried 41% hand1
# and 48% clavicle, so a 45-degree arm swing dragged the whole blade by 0.46.
SHOULDER_BLADE_GUARD_VERSION = 4
# s is the lateral offset normalised so the shoulder joint is 1.0.  The
# deltoid / arm shell lives at s >= 0.80; below SHOULDER_BLADE_GUARD_MEDIAL a
# vertex is on the torso (blade / back / chest) and hand1 there is a bug.
# Measured on a real KK run: a radial or geodesic capsule FAILS to protect the
# deltoid without also protecting the blade, because in the frozen A-pose the
# arm lies against the torso. The medial gate alone is the reliable test.
SHOULDER_BLADE_GUARD_MEDIAL = 0.80
SHOULDER_BLADE_GUARD_CLEAR = 0.70
SHOULDER_BLADE_GUARD_FADE = 0.12
# hand1 kept on guarded vertices, so the shoulder line still breathes.
SHOULDER_BLADE_GUARD_KEEP = 0.10
SHOULDER_BLADE_GUARD_DEEP_MEDIAL = 0.75
SHOULDER_BLADE_GUARD_ARM_RADIAL = 0.42
SHOULDER_BLADE_GUARD_GEODESIC = 0.18
SHOULDER_BLADE_GUARD_GEO_FADE = 0.15
# hand1 kept on guarded vertices, so the shoulder line still breathes.
SHOULDER_BLADE_GUARD_KEEP = 0.12
SHOULDER_BLADE_GUARD_DEEP_MEDIAL = 0.75
# Shoulder girdle: a hard clavicle/hand1 boundary reads as several short rigid
# segments instead of one deltoid.  Laplacian-smooth the pair across the seam
# only -- it must not spread hand1 onto the blade, so ik_updown is excluded
# and the band is narrow.
SHOULDER_GIRDLE_SMOOTH_VERSION = 4
SHOULDER_GIRDLE_SMOOTH_PASSES = 2
SHOULDER_GIRDLE_SMOOTH_BAND = 0.28
# Shoulder-tip tuck: the deltoid apex (the visible "shoulder tip") is dominated
# by clavicle, whose rest pose is the lateral/high acromion.  Shifting a tunable
# fraction of that clavicle onto hand1 (the upper arm, which sits inferior and
# slightly medial to the acromion) pulls the tip inward and a touch down while
# it still follows the arm -- unlike pushing it to ik_updown/body, which would
# freeze the tip to the chest.  Mass on {clavicle, hand1, hand2} is preserved
# per vertex, so no new bone is introduced and no vertex moves.
SHOULDER_TIP_TUCK_VERSION = 1
SHOULDER_TIP_TUCK_AMOUNT = 0.35
SHOULDER_TIP_TUCK_KEEP = 0.45
SHOULDER_TIP_TUCK_MEDIAL_LO = 0.85
SHOULDER_TIP_TUCK_MEDIAL_HI = 1.40
SHOULDER_TIP_TUCK_U_LO = -0.15
SHOULDER_TIP_TUCK_U_HI = 0.45
SHOULDER_TIP_TUCK_RADIAL = 2.6
SHOULDER_TIP_TUCK_H2_SHARE = 0.30
# Shoulder round: the girdle only relaxes the *seam* where no single bone owns
# the vertex, so a clavicle-dominant cap or a hand1-dominant shaft can still
# read flat/boxy.  This pass smooths the WHOLE {clavicle, hand1, hand2} cap
# field with a wide, cap-centred falloff (no seam mask) to round the outward
# deltoid silhouette -- the "old round shoulder".  ik_updown/body stay out
# (folding the chest in would spread hand1 onto the blade), no vertex moves,
# mass on the three bones is preserved per vertex.  strength 0 = off.
SHOULDER_ROUND_VERSION = 2
# 老版本没有这条通道；默认关闭(0.0)，使肩周基线 = 老版。想额外圆润再把强度拉起来。
SHOULDER_ROUND_STRENGTH = 0.0
SHOULDER_ROUND_PASSES = 3
# Share window forced at the elbow so the crease band keeps its width.
ELBOW_CREASE_BRACE_VERSION = 1
ELBOW_CREASE_BRACE_MIN = 0.22
ELBOW_CREASE_BRACE_CENTER = 0.94
ELBOW_CREASE_BRACE_HALF = 0.24
# Upper arm: a bowed medial axis reads as a bent arm / extra joint.
UPPER_ARM_STRAIGHTEN_VERSION = 3
UPPER_ARM_STRAIGHTEN_MIN_BOW = 0.12
UPPER_ARM_STRAIGHTEN_MAX_SHIFT = 0.45
UPPER_ARM_STRAIGHTEN_BINS = 24
# Legacy marker: an older session copied the Plan-C clone into the animation
# target. GOH ANM is keyed to the original rest, so that commit made playback
# wider than vanilla GOH. Kept only so those scenes can be restored.
NARROW_TARGET_COMMIT_VERSION = 1
STANDARD_MMD_ELBOW_WEIGHT_VERSION = 3
STANDARD_MMD_ARM_SEGMENT_VERSION = 2
# Axial upper-arm stretch was visually too long and split the elbow
# texture; keep the helper for diagnostics but do not auto-apply.
STANDARD_MMD_ARM_SEGMENT_ENABLED = False
STANDARD_MMD_ARM_WAIST_VERSION = 1
# Foot grounding v2 keeps meaningful ankle descendants on one rigid
# transform, preventing the weighted lift from shortening the sole or pinching
# the instep.
# v3 feathers that rigid lift into the calf.  A KK lower leg measures ~9%
# short of the GOH rest (measured: source Ankle 2.01 vs target foot3 1.24),
# so grounding used to translate the ankle descendants alone and tore the
# calf off the foot.  The lift is now shared with the calf through a C1 ramp
# that is 1 at the ankle and 0 at the knee, so the leg stays continuous while
# the calf surface and the foot keep every modelled detail.
FOOT_NORMALIZATION_VERSION = 3
# Ramp shape above the ankle. >1 keeps the correction near the joint instead
# of bowing the whole calf; the smoothstep keeps the slope zero at both ends.
FOOT_BRIDGE_EXP = 1.6
FOOT_BRIDGE_MIN_LEG_WEIGHT = 0.10
KK_SHOULDER_TUNE_VERSION = 9
# KK/KKS 肩颈骨线（骨架层）：源内侧肩根 cf_d_shoulder 抬向目标锁骨线的比例。
# 0.32 = 老版本（workshop 3799531858）原值：肩垫只略高于臂枢轴 → 圆润肩型。
# 前几轮被我误改成 0.45，把肩根抬太高 → "两边高、中间略低"(M-dip)、方肩。
KK_SHOULDER_PAD_CLAVICLE_FRACTION = 0.32
# 硬下限：肩线绝不低于"上臂骨 hand1 + 此值"。若锁骨线本就低于上臂骨，
# 纯比例会把肩线压到上臂骨以下 → 两侧显得更高、中间更低。
KK_SHOULDER_PAD_MIN_ABOVE_ARM = 0.06
# 胸骨补高比例。老版本是 0.40；这里**保持现状 0.60**，因为用户要求"不改变躯体
# 中段比例"——中段（腰→胸 0.30/0.65/1.00 分摊 + 颈/头 0.80 跟随）与当前一致，
# 只把肩（上面的 pad fraction）改回老版值。若也想要老版中段，把它改回 0.40。
KK_CHEST_LIFT_SCALE = 0.60
KK_COLLAR_SOFTEN_VERSION = 1
# Plan-C attach='blend' geometry contract. v2 pins the elbow/wrist/hand chain
# to the reference rest and lets only the upper arm absorb the narrowing.
# v4 = v2 algorithm after the v3 length-preserving hand1 experiment.
NARROW_BLEND_ATTACH_VERSION = 4
# Never pull a clavicle root closer to the midline than this fraction of its
# original lateral offset, so an aggressive narrow ratio cannot drag the
# shoulder cap into the neck.
NARROW_CLAVICLE_MIN_HALF_FRACTION = 0.55
# Plan-C narrow shoulder: least-squares clavicle/hand1 split so the blended
# skin pivot reproduces a rigid rotation about the FROZEN shoulder joint.
# Self-disabling when the mesh was not narrowed (delta 0 -> share 1.0).
MOWAS2_NARROW_PIVOT_FIT_VERSION = 1
# Rotation basis for that fit, as (axis_kind, degrees, weight). A lateral
# pivot offset is invisible to forward swing (offset parallel to the axis),
# so abduction and twist must dominate the fit.
NARROW_PIVOT_FIT_BASIS = (
    ('abduct', 60.0, 1.0),
    ('twist', 40.0, 0.7),
    ('forward', 45.0, 0.3),
)
# Bound-mesh deform repair: banana upper arm, shaved wrist, blocky
# outer shoulder. Independent of STANDARD_MMD_SHOULDER_ANIM_WEIGHT_VERSION
# so already-bound scenes can receive it without a PMX rebuild.
MOWAS2_ARM_SHOULDER_DEFORM_VERSION = 1


def _goh_animation_shoulder_width(scene=None):
    """Compensation for the selected animation frame-0 shoulder span."""
    scene = scene or bpy.context.scene
    props = getattr(scene, 'mowas2_props', None)
    try:
        value = float(getattr(props, 'goh_animation_shoulder_width',
                                STANDARD_MMD_ANIMATION_SHOULDER_WIDTH_DEFAULT))
    except Exception:
        value = STANDARD_MMD_ANIMATION_SHOULDER_WIDTH_DEFAULT
    return max(0.70, min(1.10, value))


def _standard_mmd_source_shoulder_width(scene=None):
    scene = scene or bpy.context.scene
    props = getattr(scene, 'mowas2_props', None)
    return float(getattr(props, 'goh_standard_source_shoulder_width', 1.0))


def _standard_mmd_torso_settings(scene=None):
    scene = scene or bpy.context.scene
    props = getattr(scene, 'mowas2_props', None)
    return {
        'mode': str(getattr(props, 'goh_standard_torso_mode', 'AUTO')),
        'bulk': float(getattr(props, 'goh_standard_torso_bulk', 1.0)),
        'lift': bool(getattr(props, 'goh_standard_torso_lift', True)),
        'lift_strength': float(getattr(props, 'goh_standard_torso_lift_strength', 1.0)),
    }


def _standard_mmd_torso_pose_signature(scene=None):
    settings = _standard_mmd_torso_settings(scene)
    return json.dumps({k: settings[k] for k in ('lift', 'lift_strength')}, sort_keys=True)


def _standard_mmd_neck_profile_settings():
    # v11-v13 surface reconstruction is withdrawn. Keep a stable manifest /
    # freshness signature so already frozen meshes must be rebuilt once.
    return {'policy': 'source_skinning_only', 'enabled': False}


def _standard_mmd_neck_profile_signature():
    return json.dumps(_standard_mmd_neck_profile_settings(), sort_keys=True)


def goh_shape_standard_mmd_neck_profile(mesh, src, tgt):
    """Stamp the standard pose without reconstructing the neck surface.

    Source meshes may contain overlapping, separately tessellated skin pieces.
    A per-piece height reconstruction/diffusion cannot preserve their overlap.
    Keep the result of the existing source-bone solve for every piece instead.
    """
    if detect_source_mode(src=src, tgt=tgt) != 'mmd':
        return {'changed': 0, 'reason': 'not standard MMD'}
    signature = _standard_mmd_neck_profile_signature()
    previous = mesh.get('mowas2_neck_profile_settings')
    if previous is not None and previous != signature:
        raise RuntimeError('旧颈肩几何修正已撤回，请从原 PMX 重新执行步骤3。')
    details = {'changed': 0, 'policy': 'source_skinning_only',
               'head_lift': 0.0, 'root_lift': 0.0}
    mesh['mowas2_neck_profile_settings'] = signature
    mesh['mowas2_neck_profile_details'] = json.dumps(details, sort_keys=True)
    mesh['mowas2_neck_profile_root_lift'] = 0.0
    mesh['mowas2_neck_profile_head_lift'] = 0.0
    return details


def _capture_standard_mmd_source_regions(mesh, src):
    """Keep anatomical weights before casting and animation weight rewrites."""
    roles = {}
    for group in mesh.vertex_groups:
        bone = src.data.bones.get(group.name)
        names = []
        while bone is not None:
            names.append(resolve_pmx_bone(bone.name) or bone.name)
            bone = bone.parent
        neck = 'Neck' in names and ('Head' not in names or names.index('Neck') < names.index('Head'))
        targets = dict(next((GFA_TO_GEM2_TARGET[n] for n in names if GFA_TO_GEM2_TARGET.get(n)), []))
        roles[group.index] = {
            'neck': 1.0 if neck else 0.0,
            'body': targets.get('body', 0.0),
            'head': targets.get('head', 0.0) if not neck else 0.0,
            'torso': targets.get('ik_updown', 0.0) + .7*targets.get('ik_leftright', 0.0),
            'clavicle': targets.get('clavicle_left', 0.0) + targets.get('clavicle_right', 0.0),
            'arm': sum(w for n,w in targets.items() if n.startswith(('hand','palm','finger'))),
            'lower_arm': sum(w for n,w in targets.items() if n.startswith(('hand2','hand_rot','palm','finger','hand3'))),
        }
    for role in ('neck', 'head', 'torso', 'clavicle', 'arm', 'body', 'lower_arm'):
        name = 'gem2_source_' + role + '_weight'
        attr = mesh.data.attributes.get(name)
        if attr is None:
            attr = mesh.data.attributes.new(name=name, type='FLOAT', domain='POINT')
        values = [sum(g.weight*roles.get(g.group, {}).get(role, 0.0) for g in v.groups)
                  for v in mesh.data.vertices]
        attr.data.foreach_set('value', values)


def _capture_standard_mmd_shoulder_shape(src):
    """Capture MMD/KK shoulder anatomy before GFA and weight conversion."""
    if detect_source_mode(src=src) not in {'mmd', 'kk'}:
        return
    if 'Neck' not in src.pose.bones:
        return
    names = [prefix + '_' + side for side in ('L', 'R')
             for prefix in ('ShoulderP', 'Shoulder', 'ShoulderC', 'Arm', 'Elbow')]
    matrices = {name: [list(row) for row in
                      (src.matrix_world @ src.pose.bones[name].matrix)]
                for name in names if name in src.pose.bones}
    src['mowas2_source_shoulder_shape'] = json.dumps({
        'neck': list(_pose_head_world(src, 'Neck')),
        'head': list(_pose_head_world(src, 'Head')) if 'Head' in src.pose.bones else list(_pose_head_world(src, 'Neck')),
        'chest': list(_pose_head_world(src, 'UpperBody2')) if 'UpperBody2' in src.pose.bones else list(_pose_head_world(src, 'Neck')),
        'matrices': matrices}, sort_keys=True)
    scene = _scene_for_objects(src)
    for mesh in (scene.objects if scene is not None else ()):
        if mesh.type == 'MESH' and any(m.type == 'ARMATURE' and m.object is src for m in mesh.modifiers):
            _capture_standard_mmd_source_regions(mesh, src)
            attr = mesh.data.attributes.get('gem2_source_body_world')
            if attr is None:
                attr = mesh.data.attributes.new(name='gem2_source_body_world', type='FLOAT_VECTOR', domain='POINT')
            evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if len(evaluated.data.vertices) != len(mesh.data.vertices):
                raise RuntimeError('源身体轮廓采样顶点数不一致，不能按索引恢复。')
            for vertex, item in zip(evaluated.data.vertices, attr.data):
                item.vector = evaluated.matrix_world @ vertex.co


def _standard_mmd_torso_center(tgt, world=True):
    """The spine defines the midline; asymmetric arm joints do not.

    GOH hand1 is offset on both sides relative to the central spine. Averaging
    those hand1 positions merely hides that offset instead of correcting it.
    """
    for name in ('ik_updown', 'ik_leftright', 'head', 'body'):
        bone = tgt.data.bones.get(name)
        if bone is not None:
            return tgt.matrix_world @ bone.head_local if world else bone.head_local.copy()
    raise RuntimeError('标准 PMX 参考骨架缺少躯干中线骨，无法确定肩宽对称平面。')


def _restore_standard_mmd_shoulder_shape(src, tgt):
    """Restore the source clavicle slope and volume; width is translation only.

    Keep wrist/fingers and elbow on the existing animation solve. Do not scale
    the shoulder, straighten its slope, or force its outer end to hand1 Z.
    """
    raw = src.get('mowas2_source_shoulder_shape')
    if not raw:
        return None
    reference = json.loads(raw)
    original_neck = Vector(reference['neck'])
    neck = _pose_head_world(src, 'Neck')
    follow = neck - original_neck
    # Source contour and aligned shoulder width are different contracts.
    # Restore X/Z slope/volume, but keep the clone's effective lateral span.
    source_l = Matrix(reference['matrices']['Arm_L']).translation
    source_r = Matrix(reference['matrices']['Arm_R']).translation
    operation_scene = _scene_for_objects(src, tgt)
    if _goh_shoulder_mode(operation_scene) == 'SKELETON':
        if not tgt.get('gem2_narrow_shoulder'):
            raise RuntimeError('标准 PMX 窄肩目标缺失，不能恢复为源肩宽后继续冻结。')
        left = _rest_wpos(tgt, 'hand1l')
        right = _rest_wpos(tgt, 'hand1r')
        center = _standard_mmd_torso_center(tgt)
        lateral = left - right
    else:
        center = (source_l + source_r) * 0.5 + follow
        lateral = source_l - source_r
    lateral.z = 0.0
    span = lateral.length
    if span < 1e-6:
        raise RuntimeError('标准 PMX 肩部横向轴长度为零。')
    lateral.normalize()
    width = _standard_mmd_source_shoulder_width(operation_scene)
    inv = src.matrix_world.inverted()
    details = {}
    for side in ('L', 'R'):
        arm_name = 'Arm_' + side
        elbow_name = 'Elbow_' + side
        if arm_name not in reference['matrices'] or arm_name not in src.pose.bones:
            continue
        original_arm = Matrix(reference['matrices'][arm_name])
        shifted_arm = original_arm.translation + follow
        signed_half = span * 0.5 * width * (1.0 if side == 'L' else -1.0)
        shift = follow + lateral * (
            signed_half - (shifted_arm - center).dot(lateral))
        arm_world = src.matrix_world @ src.pose.bones[arm_name].matrix
        previous_head = arm_world.translation.copy()
        saved = []
        if elbow_name in src.pose.bones:
            elbow = src.pose.bones[elbow_name]
            chain = [elbow] + list(elbow.children_recursive)
            chain.sort(key=lambda bone: len(bone.parent_recursive))
            saved = [(bone.name, (src.matrix_world @ bone.matrix).copy())
                     for bone in chain]
        aligned_frames = {name: (src.matrix_world @ src.pose.bones[name].matrix).copy()
                          for name in ('ShoulderP_' + side, 'Shoulder_' + side, 'ShoulderC_' + side)
                          if name in src.pose.bones}
        aligned_roots = {name: (src.matrix_world @ src.pose.bones[name].matrix).translation.copy()
                         for name in ('ShoulderP_' + side, 'Shoulder_' + side)
                         if name in src.pose.bones}
        for prefix in ('ShoulderP', 'Shoulder', 'ShoulderC'):
            name = prefix + '_' + side
            if name not in reference['matrices'] or name not in src.pose.bones:
                continue
            world = aligned_frames[name].copy()
            world.translation = Matrix(reference['matrices'][name]).translation + shift
            if name in aligned_roots:
                # The snapshot narrows inner/outer joints separately. Moving
                # the entire source clavicle by the outer joint delta crosses
                # the sternum on narrow characters. Preserve its solved XY.
                world.translation.x = aligned_roots[name].x
                world.translation.y = aligned_roots[name].y
            src.pose.bones[name].matrix = inv @ world
            bpy.context.view_layer.update()
        # Only the upper-arm origin follows the source shoulder. Its world
        # linear transform stays unchanged; restoring Elbow and EVERY child
        # below it preserves forearm, wrist, fingers and weapon attachments.
        # Do not re-aim, scale or translate that lower chain to fit this cap.
        arm_world.translation = original_arm.translation + shift
        src.pose.bones[arm_name].matrix = inv @ arm_world
        bpy.context.view_layer.update()
        for name, world in saved:
            src.pose.bones[name].matrix = inv @ world
            bpy.context.view_layer.update()
        details[side] = {'height_delta': float(arm_world.translation.z - previous_head.z),
                         'source_width_factor': width,
                         'effective_span': span * width,
                         'lateral_center': list(center),
                         'lateral_offset': signed_half}
    print('[shoulder-mmd] source slope/volume restored:', details)
    return details


def goh_tune_standard_mmd_upper_chest(src, tgt):
    """Retain source shoulder slope/width relative to the solved neck.

    Torso/head tuning runs first. Restore each shoulder chain from its rigid
    source baseline afterwards; do not lower it to the GOH hand1 joint.
    """
    if detect_source_mode(src=src, tgt=tgt) != 'mmd':
        return {'changed': 0, 'reason': 'not standard MMD'}
    required_src = ('Arm_L', 'Arm_R', 'Neck')
    required_tgt = ('clavicle_left', 'clavicle_right', 'hand1l', 'hand1r')
    if (not all(name in src.pose.bones for name in required_src)
            or not all(name in tgt.pose.bones for name in required_tgt)):
        return {'changed': 0, 'reason': 'missing source/target shoulder bones'}

    def world_matrix(armature, name):
        if armature is tgt:
            return armature.matrix_world @ armature.data.bones[name].matrix_local
        return armature.matrix_world @ armature.pose.bones[name].matrix

    def preserve(names):
        return [(name, world_matrix(src, name).copy())
                for name in names if name in src.pose.bones]

    def restore(stored):
        for bone_name, matrix in stored:
            src.pose.bones[bone_name].matrix = (
                src.matrix_world.inverted() @ matrix)
            bpy.context.view_layer.update()

    def lift_bone(name, amount):
        if abs(amount) <= 1e-5 or name not in src.pose.bones:
            return
        bone = src.pose.bones[name]
        bone.matrix = src.matrix_world.inverted() @ (
            Matrix.Translation(Vector((0.0, 0.0, amount)))
            @ world_matrix(src, name))
        bpy.context.view_layer.update()

    clavicle_z = sum(world_matrix(tgt, name).translation.z
                     for name in ('clavicle_left', 'clavicle_right')) / 2.0
    chest_name = next((name for name in ('UpperBody2', 'UpperBody')
                       if name in src.pose.bones), None)
    chest_z = (world_matrix(src, chest_name).translation.z
               if chest_name else clavicle_z)
    operation_scene = _scene_for_objects(src, tgt)
    settings = _standard_mmd_torso_settings(operation_scene)
    chest_lift = 0.0
    if (settings['lift'] and 'UpperBody' in src.pose.bones
            and all(name in tgt.data.bones for name in ('ik_leftright', 'head'))):
        source_height = (world_matrix(src, 'Neck').translation.z
                         - world_matrix(src, 'UpperBody').translation.z)
        target_height = (world_matrix(tgt, 'head').translation.z
                         - world_matrix(tgt, 'ik_leftright').translation.z)
        shortage = max(0.0, target_height - source_height)
        chest_lift = min(STANDARD_MMD_TORSO_CHEST_LIFT_MAX,
                         shortage * STANDARD_MMD_TORSO_CHEST_LIFT_SCALE)
        chest_lift *= settings['lift_strength']
    neck_follow = 1.0
    arm_pinned = ['Arm_L', 'Arm_R', 'Elbow_L', 'Elbow_R',
                  'Wrist_L', 'Wrist_R']
    neck_pinned = ['Neck', 'Head']
    scene = _scene_for_objects(src, tgt)
    driven_meshes = [obj for obj in (scene.objects if scene is not None else ())
                     if obj.type == 'MESH' and any(
                         mod.type == 'ARMATURE' and mod.object is src
                         for mod in obj.modifiers)]

    stored_arms = preserve(arm_pinned)
    stored_neck = preserve(neck_pinned)
    if chest_lift > 1e-5:
        previous = 0.0
        for name, fraction in (('UpperBody', STANDARD_MMD_TORSO_WAIST_SHARE),
                               ('UpperBody2', 1.0)):
            if name not in src.pose.bones:
                continue
            lift_bone(name, (fraction - previous) * chest_lift)
            previous = fraction
        restore(stored_arms)
    # Follow the torso lift once. An unconditional neck spacer plus the
    # cosmetic profile lift previously lengthened an already normal neck.
    neck_dz = chest_lift
    for bone_name, matrix in stored_neck:
        src.pose.bones[bone_name].matrix = src.matrix_world.inverted() @ (
            Matrix.Translation(Vector((0.0, 0.0, neck_dz))) @ matrix)
        bpy.context.view_layer.update()

    shape = _restore_standard_mmd_shoulder_shape(src, tgt)
    if shape is None:
        raise RuntimeError('标准 PMX 缺少源肩形基准，请从原 PMX 重新运行步骤3。')
    lift = sum(row['height_delta'] for row in shape.values()) / max(1, len(shape))

    marked = 0
    for obj in driven_meshes:
        obj['mowas2_standard_mmd_shoulder_tune_version'] = \
            STANDARD_MMD_SHOULDER_TUNE_VERSION
        obj['mowas2_standard_mmd_shoulder_lift'] = float(lift)
        obj['mowas2_standard_mmd_chest_lift'] = float(chest_lift)
        obj['mowas2_standard_mmd_neck_follow'] = float(neck_follow)
        obj['mowas2_standard_mmd_torso_baked'] = True
        obj['mowas2_standard_torso_pose_settings'] = _standard_mmd_torso_pose_signature(
            operation_scene)
        obj['mowas2_standard_source_shoulder_width'] = _standard_mmd_source_shoulder_width(
            operation_scene)
        obj['mowas2_animation_shoulder_width'] = _goh_animation_shoulder_width(
            operation_scene)
        obj['mowas2_standard_mmd_shoulder_width_factor'] = \
            STANDARD_MMD_SHOULDER_WIDTH_FACTOR
        obj['mowas2_standard_mmd_scale_policy'] = \
            STANDARD_MMD_SHOULDER_SCALE_POLICY
        obj['mowas2_wrist_scale_version'] = STANDARD_MMD_WRIST_SCALE_VERSION
        obj['mowas2_twist_neutralized_version'] = TWIST_NEUTRALIZE_VERSION
        marked += 1
    print('[shoulder-mmd] clavicle-line +%.4f, waist-chest +%.4f, '
          'neck/head +%.4f; Arm fixed; meshes=%d'
          % (lift, chest_lift,
             neck_dz, marked))
    return {'changed': 1, 'lift': lift, 'chest_lift': chest_lift,
            'neck_follow': neck_follow, 'meshes': marked}


def goh_tune_kk_upper_chest(src, tgt):
    """Lift KK/KKS inner-shoulder roots to GOH clavicle height.

    Width handling is unchanged.  Arm_L/R stay on GOH hand1 so the animation
    pivot and arm chain do not rise.  The sternum fill is spread from waist to
    chest so one bone does not stretch the texture.  Neck and Head follow a
    fraction of that lift to keep neck length.
    """
    if src is None or src.type != 'ARMATURE' or tgt is None:
        return {'changed': 0, 'reason': 'missing source/target'}
    names = [bone.name.casefold() for bone in src.data.bones]
    cf = sum(1 for name in names if name.startswith('cf_'))
    cfs = sum(1 for name in names if name.startswith('cf_s_'))
    if cf < 6 and cfs < 3:
        return {'changed': 0, 'reason': 'not KK/KKS'}
    if not all(name in src.pose.bones for name in ('Arm_L', 'Arm_R')):
        return {'changed': 0, 'reason': 'missing KK Arm bones'}
    if not all(name in tgt.pose.bones
               for name in ('clavicle_left', 'clavicle_right',
                            'hand1l', 'hand1r')):
        return {'changed': 0, 'reason': 'missing target clavicle/hand1'}
    operation_scene = _scene_for_objects(src, tgt)
    kk_signature = _shoulder_pass_signature('kk_line', operation_scene)

    def world_matrix(armature, name):
        if armature is tgt:
            return armature.matrix_world @ armature.data.bones[name].matrix_local
        return armature.matrix_world @ armature.pose.bones[name].matrix

    root_names = []
    for side in ('L', 'R'):
        dummy = 'cf_d_shoulder_' + side
        shoulder = 'Shoulder_' + side
        if dummy in src.pose.bones:
            root_names.append(dummy)
        elif shoulder in src.pose.bones:
            root_names.append(shoulder)
        else:
            return {'changed': 0, 'reason': 'missing KK shoulder root'}

    source_root_z = sum(world_matrix(src, name).translation.z
                        for name in root_names) / float(len(root_names))
    clavicle_z = sum(world_matrix(tgt, name).translation.z
                     for name in ('clavicle_left', 'clavicle_right')) / 2.0
    arm_z = sum(world_matrix(src, name).translation.z
                for name in ('Arm_L', 'Arm_R')) / 2.0
    # Full clavicle height with Arm pinned at hand1 reads as a permanent
    # shrug, so the shoulder pad used to sit only a little above the arm
    # pivot -- but too low leaves a visible height step against the clavicle
    # line, which reads in game as "sides high, middle slightly low".
    _pad_fraction = _goh_kk_shoulder_pad_fraction(operation_scene)
    _min_above_arm = _goh_kk_shoulder_min_above_arm(operation_scene)
    target_root_z = arm_z + (clavicle_z - arm_z) * _pad_fraction
    # Floor: never sit the shoulder line below the upper-arm bone.  When the
    # clavicle line is lower than hand1 the pure fraction would drag the
    # shoulder pad under the arm pivot, and the two shoulders then read
    # higher than the chest between them.
    target_root_z = max(target_root_z, arm_z + _min_above_arm)
    # MUST be able to go NEGATIVE: the pad fraction has to be able to LOWER the
    # shoulder root, not only raise it.  The old max(0.0, ...) made "lower the
    # shoulder tip" mathematically impossible -- the knob moved, the shoulder
    # did not (the reported "选项不起效").  It is bounded below by the
    # arm-pivot floor applied to target_root_z just above.
    lift = max(-1.0, min(1.0, target_root_z - source_root_z))
    chest_name = next((name for name in ('cf_j_spine03', 'UpperBody2')
                       if name in src.pose.bones), None)
    chest_z = (world_matrix(src, chest_name).translation.z
               if chest_name else source_root_z)
    # Fill the M-dip: raise the sternum part-way toward the clavicle line.
    # The waist->chest chain (0.30/0.65/1.00) and the neck follow (0.80)
    # spread this delta, so the head/neck/shoulder/torso composition keeps
    # its proportions -- only the absolute shoulder-line height moves.
    chest_lift = max(0.0, min(0.70, (clavicle_z - chest_z)
                              * _goh_kk_chest_lift_scale(operation_scene)))

    scene = operation_scene
    driven_meshes = [obj for obj in (scene.objects if scene is not None else ())
                     if obj.type == 'MESH' and any(
                         mod.type == 'ARMATURE' and mod.object is src
                         for mod in obj.modifiers)]
    if abs(lift) <= 1e-5 and chest_lift <= 1e-5:
        for obj in driven_meshes:
            obj['mowas2_kk_shoulder_tune_version'] = KK_SHOULDER_TUNE_VERSION
            obj['mowas2_kk_shoulder_tune_signature'] = kk_signature
            obj['mowas2_kk_shoulder_lift'] = 0.0
            obj['mowas2_kk_chest_lift'] = 0.0
        print('[shoulder-kk] no-op | arm_z=%.4f clavicle_z=%.4f '
              'src_root_z=%.4f target_root_z=%.4f pad=%.3f chest_z=%.4f '
              'lift=%.4f chest_lift=%.4f'
              % (arm_z, clavicle_z, source_root_z, target_root_z,
                 _pad_fraction, chest_z, lift, chest_lift))
        return {'changed': 0, 'reason': 'KK shoulder/chest already at GOH height',
                'meshes': len(driven_meshes)}

    def preserve(names):
        return [(name, world_matrix(src, name).copy())
                for name in names if name in src.pose.bones]

    def restore(stored):
        for bone_name, matrix in stored:
            src.pose.bones[bone_name].matrix = (
                src.matrix_world.inverted() @ matrix)
            bpy.context.view_layer.update()

    def lift_bone(name, amount):
        if abs(amount) <= 1e-5 or name not in src.pose.bones:
            return
        bone = src.pose.bones[name]
        bone.matrix = src.matrix_world.inverted() @ (
            Matrix.Translation(Vector((0.0, 0.0, amount)))
            @ world_matrix(src, name))
        bpy.context.view_layer.update()

    arm_pinned = ['Arm_L', 'Arm_R', 'Elbow_L', 'Elbow_R',
                  'Wrist_L', 'Wrist_R']
    neck_pinned = ['Neck', 'Head']
    stored_arms = preserve(arm_pinned)
    stored_neck = preserve(neck_pinned)
    neck_follow = 0.80
    if chest_lift > 1e-5:
        # Nested lifts so waist→chest shares the delta instead of stretching
        # one chest bone.  Fractions are final world Z, converted to extras.
        chain = []
        fractions = {
            'UpperBody': 0.30,
            'UpperBody2': 0.65,
            'cf_j_spine03': 1.00,
        }
        for name in ('UpperBody', 'UpperBody2', 'cf_j_spine03'):
            if name in src.pose.bones:
                chain.append(name)
        previous = 0.0
        for name in chain:
            extra = (fractions[name] - previous) * chest_lift
            lift_bone(name, extra)
            previous = fractions[name]
        if 'BreastParent' in src.pose.bones and previous < 1.0:
            lift_bone('BreastParent', (1.0 - previous) * chest_lift)
        restore(stored_arms)
        for bone_name, matrix in stored_neck:
            src.pose.bones[bone_name].matrix = src.matrix_world.inverted() @ (
                Matrix.Translation(Vector((0.0, 0.0, chest_lift * neck_follow)))
                @ matrix)
            bpy.context.view_layer.update()
        source_root_z = sum(world_matrix(src, name).translation.z
                            for name in root_names) / float(len(root_names))
        lift = max(-1.0, min(1.0, target_root_z - source_root_z))
    stored_arms = preserve(arm_pinned)
    for root_name in root_names:
        lift_bone(root_name, lift)
    restore(stored_arms)

    marked = 0
    for obj in driven_meshes:
        obj['mowas2_kk_shoulder_tune_version'] = KK_SHOULDER_TUNE_VERSION
        obj['mowas2_kk_shoulder_tune_signature'] = kk_signature
        obj['mowas2_kk_shoulder_lift'] = float(lift)
        obj['mowas2_kk_chest_lift'] = float(chest_lift)
        obj['mowas2_kk_neck_follow'] = float(neck_follow)
        marked += 1
    print('[shoulder-kk] clavicle-line +%.4f, waist-chest +%.4f, '
          'neck/head +%.4f; Arm fixed; meshes=%d'
          % (lift, chest_lift, chest_lift * neck_follow, marked))
    print('[shoulder-kk] inputs | arm_z=%.4f clavicle_z=%.4f src_root_z=%.4f '
          'target_root_z=%.4f pad=%.3f min_above=%.3f chest_z=%.4f'
          % (arm_z, clavicle_z, source_root_z, target_root_z,
             _pad_fraction, _min_above_arm, chest_z))
    return {'changed': 1, 'lift': lift, 'chest_lift': chest_lift,
            'neck_follow': neck_follow, 'meshes': marked}


def goh_attach_kk_bust_accessories(src):
    """Parent chest clothing/helpers to the KK bust root so they follow breasts.

    Koikatsu bras/bustiers (ct_bra, o_bra, 胸托, etc.) are often parented to
    spine/clothing roots. After the chest lift they stay behind. Reparent any
    such bone whose rest head sits in the bust volume onto cf_d_bust00,
    keeping world matrices.
    """
    if src is None or src.type != 'ARMATURE':
        return {'changed': 0, 'reason': 'missing source'}
    bust_root = next((name for name in (
        'cf_d_bust00', 'BreastParent', 'cf_s_bust00_L')
                      if name in src.data.bones), None)
    if bust_root is None:
        return {'changed': 0, 'reason': 'no KK bust root'}
    bust_names = [bone.name for bone in src.data.bones
                  if 'bust' in bone.name.lower()
                  or bone.name.startswith('Breast')]
    if not bust_names:
        return {'changed': 0, 'reason': 'no KK bust bones'}

    def world_head(name):
        return src.matrix_world @ src.pose.bones[name].head

    xs, ys, zs = [], [], []
    for name in bust_names:
        if name not in src.pose.bones:
            continue
        pos = world_head(name)
        xs.append(pos.x); ys.append(pos.y); zs.append(pos.z)
    if not xs:
        return {'changed': 0, 'reason': 'bust heads missing'}
    pad = 1.35
    bbox = (min(xs) - pad, max(xs) + pad,
            min(ys) - pad, max(ys) + pad,
            min(zs) - 0.8, max(zs) + 1.2)
    hints = ('ct_bra', 'o_bra', 'n_bra', 'k_bra', 'bustier', 'corset',
             '胸托', '胸衣', 'bra')
    skip = ('arm', 'hand', 'elbow', 'wrist', 'neck', 'head', 'eye',
            'leg', 'foot', 'knee', 'skirt', 'sk_', 'shoulder',
            'clavicle', 'spine', 'upperbody')
    bust_set = set(bust_names)

    def in_bust_chain(bone):
        seen = set()
        while bone is not None and bone.name not in seen:
            if bone.name in bust_set or bone.name == bust_root:
                return True
            seen.add(bone.name)
            bone = bone.parent
        return False

    moved = []
    bpy.context.view_layer.objects.active = src
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        for bone in list(src.data.edit_bones):
            lname = bone.name.lower()
            if any(token in lname for token in skip):
                continue
            hinted = any(token in lname for token in hints) or (
                'bra' in lname and 'breast' not in lname
                and not lname.startswith('cf_')
                and 'bracelet' not in lname)
            if bone.parent is not None and in_bust_chain(
                    src.data.bones.get(bone.parent.name)):
                continue
            head = src.matrix_world @ bone.head
            spatial = (bbox[0] <= head.x <= bbox[1]
                       and bbox[2] <= head.y <= bbox[3]
                       and bbox[4] <= head.z <= bbox[5]
                       and head.x > -0.2)
            if not hinted and not spatial:
                continue
            if hinted or (spatial and bone.parent is not None and
                          any(p in (bone.parent.name or '')
                              for p in ('spine', 'UpperBody', 'ParentNode',
                                        'Center', 'ct_', 'n_top', 'Body'))):
                target = src.data.edit_bones.get(bust_root)
                if target is None or bone.name == bust_root:
                    continue
                bone.use_connect = False
                bone.parent = target
                moved.append(bone.name)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    if moved:
        print('[kk-bust] reparented accessories -> %s: %s'
              % (bust_root, moved))
    return {'changed': len(moved), 'bones': moved, 'root': bust_root}


def goh_soften_kk_collar_weights(mesh, src, tgt=None, force=False):
    """Move part of neck/head weight on the collar band onto the chest.

    Heavy Neck→head mapping makes the collar rotate with the neck. Blend a
    fraction into UpperBody2 / ik_updown so the neckline turns less.
    """
    version = KK_COLLAR_SOFTEN_VERSION
    marker = 'mowas2_kk_collar_soften_version'
    if mesh is None or mesh.type != 'MESH':
        return {'changed': 0, 'reason': 'missing mesh'}
    if not force and int(mesh.get(marker, 0)) >= version:
        return {'changed': 0, 'reason': 'already applied'}
    groups = {group.name: group for group in mesh.vertex_groups}
    source_neck = [name for name in ('Neck', 'cf_s_neck', 'head neck upper')
                   if name in groups]
    bound = 'head' in groups and 'ik_updown' in groups
    if not source_neck and not bound:
        return {'changed': 0, 'reason': 'no neck/head groups'}
    if bound:
        from_names = ['head']
        to_name = 'ik_updown'
        ref_arm = tgt if tgt is not None and tgt.type == 'ARMATURE' else src
        neck_z = None
        chest_z = None
        if ref_arm is not None:
            if 'head' in ref_arm.data.bones:
                neck_z = (ref_arm.matrix_world
                          @ ref_arm.data.bones['head'].head_local).z
            if 'ik_updown' in ref_arm.data.bones:
                chest_z = (ref_arm.matrix_world
                           @ ref_arm.data.bones['ik_updown'].head_local).z
            if 'clavicle_left' in ref_arm.data.bones:
                clav_z = (ref_arm.matrix_world
                          @ ref_arm.data.bones['clavicle_left'].head_local).z
                chest_z = clav_z - 1.8
                neck_z = clav_z + 1.4
        neck_z = float(neck_z if neck_z is not None else 30.2)
        chest_z = float(chest_z if chest_z is not None else 27.6)
    else:
        from_names = source_neck
        to_name = next((name for name in (
            'cf_s_spine03', 'UpperBody2', 'cf_j_spine03')
                        if name in groups), None)
        if to_name is None:
            return {'changed': 0, 'reason': 'no chest group for collar'}
        neck_z = (src.matrix_world @ src.pose.bones['Neck'].head).z \
            if src is not None and 'Neck' in src.pose.bones else 30.0
        chest_name = next((name for name in ('cf_j_spine03', 'UpperBody2')
                           if src is not None and name in src.pose.bones), None)
        chest_z = (src.matrix_world @ src.pose.bones[chest_name].head).z \
            if chest_name else neck_z - 3.0

    to_group = groups[to_name]
    from_groups = [groups[name] for name in from_names]
    from_ids = {group.index for group in from_groups}
    span = max(1e-3, neck_z - chest_z)
    changed = 0
    for vertex in mesh.data.vertices:
        world = mesh.matrix_world @ vertex.co
        t = (world.z - chest_z) / span
        if t < 0.18 or t > 0.92:
            continue
        neck_w = 0.0
        for assignment in vertex.groups:
            if assignment.group in from_ids:
                neck_w += float(assignment.weight)
        if neck_w < 0.12:
            continue
        # Peak transfer in the collar band, fade toward true neck and chest.
        band = _smoothstep01((t - 0.18) / 0.22) * (
            1.0 - _smoothstep01((t - 0.62) / 0.30))
        move = neck_w * 0.45 * band
        if move <= 1e-5:
            continue
        remain = neck_w - move
        # Split remaining neck weight across original neck groups.
        for group in from_groups:
            old = 0.0
            for assignment in vertex.groups:
                if assignment.group == group.index:
                    old = float(assignment.weight)
                    break
            if old <= 1e-8:
                continue
            group.add([vertex.index], remain * (old / neck_w), 'REPLACE')
        to_old = 0.0
        for assignment in vertex.groups:
            if assignment.group == to_group.index:
                to_old = float(assignment.weight)
                break
        to_group.add([vertex.index], to_old + move, 'REPLACE')
        changed += 1
    mesh[marker] = version
    mesh['mowas2_kk_collar_soften_count'] = int(changed)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[kk-collar] softened neckline weights:', changed,
          '| to', to_name)
    return {'changed': changed, 'to': to_name}


def _classify_mode(diffuse, has_alpha, exclude=EXCLUDE_TRANSPARENT,
                   mode='kk', alpha_profile=None, alpha_test=None,
                   material_names=None, preserve_hair_opacity=True,
                   scene=None):
    """统一判定一个 diffuse 贴图的最终 mtl blend 模式。

    默认采用 GOH 原生的 alpha-test 写法处理 cutout：
    ``alpharef 127 + blend test + alphatocoverage``，不设置 PLY 0x0002。
    抗锯齿的眉毛、睫毛、眼线和瞳孔始终保留 blend/DXT5；none 仍优先保护
    身体、鞋和盔甲实体材质。

    材质语义优先于 diffuse 文件名。软 alpha 瞳孔必须保留 blend；尤其
    Eyes+/eyeblend 的透明背景不能丢弃，否则共面的眼睛底图会被黑色 RGB
    覆盖。默认不可见的 MMD 材质会在 export_all 中按常量 alpha 单独剔除。
    """
    if alpha_test is None:
        alpha_test = _goh_alpha_test_mode(scene)
    alpha_test = bool(alpha_test)
    base = os.path.splitext(os.path.basename(diffuse or ''))[0]
    if isinstance(material_names, str):
        material_names = (material_names,)
    else:
        material_names = tuple(material_names or ())
    # A soft shadow shell needs gradient alpha in the IMAGE as well as blend
    # in its MTL. BC1a irreversibly turns it into the same black hard crescent.
    if has_alpha and (_is_eye_shadow_layer(base)
                      or any(_is_eye_shadow_layer(name) for name in material_names)):
        return 'blend'
    has_pupil_semantic = (_is_pupil_layer(base)
                          or any(_is_pupil_layer(name)
                                 for name in material_names))
    has_sclera_semantic = (_is_sclera_layer(base)
                           or any(_is_sclera_layer(name)
                                  for name in material_names))
    # Preserve pupil overlay alpha even when a shared-atlas filename otherwise
    # looks opaque. The black RGB outside the visible highlights is not a valid
    # replacement for transparency.
    if has_alpha and (has_pupil_semantic or _is_highlight_overlay(base)
                      or any(_is_highlight_overlay(name) for name in material_names)):
        return 'blend'
    if base in exclude:
        return 'none'
    if has_sclera_semantic and not has_pupil_semantic:
        # Fill the eye socket and write depth (otherwise you see skull/hair).
        return 'test'
    # 2026-08-18: 硬实体 (鞋/靴/护甲) 前置 —— MMD 表的 gloss/highlight/lens 等
    # 词会命中鞋子贴图名 (如 shoes_gloss), 导致鞋子误判 blend 半透明。
    # 实体在任何模式都强制 none, 必须先于 MMD 表。
    if _kw_hit(base, FORCE_OPAQUE_HARD_KW):
        return 'none'
    # Keep the dedicated PMX pipeline's proven gradient-hair policy. Generic
    # exports opt out only for hair with substantive zero-alpha cutout texels.
    hair_keywords = ('hair', 'toufa', '髪', '头发', '发', '髮',
                     'bang', 'forelock', 'maegami', 'kami', 'liuhai')
    hair_named = (_kw_hit(base, hair_keywords)
                  or (not preserve_hair_opacity
                      and any(_kw_hit(name, hair_keywords) for name in material_names)))
    if hair_named:
        profile = alpha_profile or {}
        if (preserve_hair_opacity or not has_alpha
                or float(profile.get('transparent_ratio', 0.0)) <= 0.01):
            return 'none'
        # Generic hair with real holes stays a cutout even when its edges carry
        # antialiased alpha. Gradient-only hair took the opaque branch above.
        return 'test'
    # Brows, lashes, eyelines, and pupils are soft facial overlays. Their
    # antialiased source alpha must remain blend/DXT5 even when the global GOH
    # alpha-test preference is enabled: BC1a turns the edge into a 1-bit cutout
    # and exposes the KK texture's transparent-black RGB as broken dark seams.
    # Material semantics cover shared/generic texture filenames as well.
    if (_is_force_alpha_blend(base)
            or any(_is_force_alpha_blend(name) for name in material_names)):
        return 'blend'
    if mode == 'mmd':
        if _kw_hit(base, MMD_TEST_KW):
            return 'test'
        if _kw_hit(base, MMD_BLEND_KW):
            return 'test' if alpha_test else 'blend'
    # bodytights/tights 的透明底在 none 下会变成黑层；在 GOH
    # alpha-test 模式中改为阈值镂空，保留实体区域且丢弃黑色透明底。
    if alpha_test and _kw_hit(base, ('tight', 'bodytights')):
        return 'test'
    if _is_force_opaque_alpha(base, preserve_hair_opacity):
        return 'none'
    if _is_force_alpha_test(base):
        return 'test'
    # 未命名但确实带 alpha 的贴图：只有存在实质透明面积时才
    # 进入 test/blend。很多身体贴图只有少量抗锯齿边缘 alpha，不能
    # 因为通道存在就被挖空；该阈值也避免透明修复误伤实体材质。
    if has_alpha:
        profile = alpha_profile or {}
        transparent_ratio = float(profile.get('transparent_ratio', 0.0))
        partial_ratio = float(profile.get('partial_ratio', 0.0))
        min_alpha = float(profile.get('min_alpha', 1.0))
        max_alpha = float(profile.get('max_alpha', 1.0))
        substantive = (transparent_ratio > 0.01 or partial_ratio > 0.02)
        if not substantive:
            return 'none'
        # Atlas padding-only transparency (skirt hem after v-flip) is not a
        # cutout. Keep the cloth opaque and inpaint RGB so edge UVs stay solid.
        if (bool(profile.get('transparent_is_border'))
                and partial_ratio < 0.005
                and not (_is_force_alpha_test(base)
                         or any(_is_force_alpha_test(name)
                                for name in material_names))):
            return 'none'
        if alpha_test:
            return 'test'
        if partial_ratio > 0.002 or (min_alpha > 0.0 and max_alpha < 1.0):
            return 'blend'
        return 'test'
    return 'none'


def _needs_soften(base, scene=None):
    """贴图是否需要 alpha 软化。

    Alpha Test 模式严格沿用 GOH 原生贴图，不改 alpha；只有面板切回
    blend 且材质确实是紧身衣物时才保留旧的可选软化路径。
    """
    return (not _goh_alpha_test_mode(scene)
            and _is_force_alpha_blend(base)
            and any(kw.casefold() in base.casefold() for kw in SKIN_TIGHT_KW))


_TEXTURE_SOURCE_EXTENSIONS = (
    '.png', '.tga', '.bmp', '.jpg', '.jpeg', '.dds',
    '.tif', '.tiff', '.webp', '.gif',
)
# NVTT is deliberately discovered as an external tool rather than bundled: its
# SDK license permits distribution only with NVIDIA notices and protective terms.
_NVTT_EXPORT_CANDIDATES = (
    r'C:\Program Files\NVIDIA Corporation\NVIDIA Texture Tools\nvtt_export.exe',
    r'C:\Program Files\NVIDIA Corporation\NVIDIA Texture Tools\nvcompress.exe',
)


def _find_nvtt_tool(explicit_path=None):
    """返回可用的外部 NVIDIA DDS CLI 及其类型。"""
    candidates = []
    if explicit_path:
        requested = os.path.abspath(bpy.path.abspath(explicit_path))
        if not os.path.isfile(requested):
            raise RuntimeError(_("mowas2.err.nvtt_path_missing",
                                 path=requested))
        basename = os.path.basename(requested).lower()
        if not (basename.startswith('nvtt_export') or
                basename.startswith('nvcompress')):
            raise RuntimeError(_("mowas2.err.nvtt_path_invalid",
                                 path=requested))
        kind = 'nvcompress' if basename.startswith('nvcompress') else 'nvtt_export'
        return kind, requested
    env_path = os.environ.get('NVTT_EXPORT')
    if env_path:
        candidates.append(env_path)
    candidates.extend(_NVTT_EXPORT_CANDIDATES)
    for command in ('nvtt_export.exe', 'nvtt_export',
                    'nvcompress.exe', 'nvcompress'):
        resolved = shutil.which(command)
        if resolved:
            candidates.append(resolved)
    seen = set()
    for candidate in candidates:
        path = os.path.abspath(candidate)
        key = os.path.normcase(path)
        if key in seen:
            continue
        seen.add(key)
        if os.path.isfile(path):
            kind = ('nvcompress' if os.path.basename(path).lower().startswith('nvcompress')
                    else 'nvtt_export')
            return kind, path
    raise RuntimeError(_("mowas2.err.nvtt_not_found"))


def _validate_legacy_dds(path, blend):
    """校验 GOH 兼容的 DXT9 DDS 头、FourCC 与 mip 链。"""
    with open(path, 'rb') as fh:
        header = fh.read(128)
    if len(header) < 128 or header[:4] != b'DDS ':
        raise RuntimeError(_("mowas2.err.dds_invalid", path=path))
    fourcc = header[84:88]
    expected = b'DXT5' if blend == 'blend' else b'DXT1'
    if fourcc != expected:
        raise RuntimeError(_(
            "mowas2.err.dds_fourcc", path=path,
            expected=expected.decode('ascii'),
            actual=fourcc.decode('ascii', errors='replace')))
    mip_count = struct.unpack_from('<I', header, 28)[0]
    if mip_count < 1:
        raise RuntimeError(_("mowas2.err.dds_no_mips", path=path))


def _compress_tga_to_dds(input_path, output_path, blend, nvtt_path=None):
    """用外部 NVTT 输出 GOH/legacy GEM2 可读的 DXT1/DXT5 DDS。"""
    tool_kind, tool_path = _find_nvtt_tool(nvtt_path)
    if os.path.isfile(output_path):
        os.remove(output_path)
    if tool_kind == 'nvtt_export':
        format_code = {'none': '15', 'test': '16', 'blend': '18'}[blend]
        args = [tool_path, '-f', format_code, '-q', 'normal', '--mips',
                '--mip-filter', 'kaiser']
        if blend == 'test':
            args.extend(('--alpha-threshold', '127', '--cutout-alpha',
                         '--scale-alpha'))
        args.extend(('-o', output_path, input_path))
    else:
        format_flag = {'none': '-bc1', 'test': '-bc1a', 'blend': '-bc3'}[blend]
        alpha_flag = '-noalpha' if blend == 'none' else '-alpha'
        args = [tool_path, '-silent', '-color', alpha_flag, '-mipfilter',
                'kaiser', format_flag, input_path, output_path]
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    completed = subprocess.run(
        args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace', timeout=600,
        creationflags=creationflags)
    if completed.returncode != 0:
        if os.path.isfile(output_path):
            os.remove(output_path)
        detail = (completed.stdout or '').strip()
        raise RuntimeError(_(
            "mowas2.err.nvtt_convert_failed",
            code=completed.returncode, file=os.path.basename(input_path),
            detail=('\n' + detail) if detail else ''))
    _validate_legacy_dds(output_path, blend)
    return 'BC3/DXT5' if blend == 'blend' else ('BC1a/DXT1' if blend == 'test'
                                                else 'BC1/DXT1')


def _convert_textures(out_sub, texture_format='TGA',
                      exclude=EXCLUDE_TRANSPARENT, mode='kk', nvtt_path=None,
                      toon_shader=False, material_names_by_diffuse=None,
                      alpha_by_diffuse=None, normal_encodings_by_stem=None,
                      scene=None, hs2_cutout_stems=None, source_opacity_by_stem=None):
    """按用户选择输出 TGA 或 DDS，并让 MTL/PLY 共用同一透明分类。"""
    texture_format = str(texture_format or 'TGA').upper()
    if texture_format not in {'TGA', 'DDS'}:
        raise ValueError(_("mowas2.err.texture_format_unsupported",
                           format=texture_format))

    sources = []
    seen_bases = {}
    for filename in sorted(os.listdir(out_sub)):
        base, ext = os.path.splitext(filename)
        ext_lower = ext.lower()
        if ext_lower not in _TEXTURE_SOURCE_EXTENSIONS:
            continue
        key = base.casefold()
        previous = seen_bases.get(key)
        if previous is not None:
            raise RuntimeError(_(
                "mowas2.err.texture_duplicate", format=texture_format,
                first=previous, second=filename))
        seen_bases[key] = filename
        sources.append((filename, base, ext_lower))

    converted = 0
    retained = 0
    plan = {}
    hs2_cutout_stems = ({str(stem).casefold() for stem in (hs2_cutout_stems or ())}
                        if mode == 'hs2' else set())
    source_opacity_by_stem = ({str(stem).casefold():value for stem,value in
                               (source_opacity_by_stem or {}).items()} if mode=='hs2' else {})
    target_ext = '.' + texture_format.lower()
    for i, (filename, base, ext_lower) in enumerate(sources, 1):
        source_path = os.path.join(out_sub, filename)
        target_path = os.path.join(out_sub, base + target_ext)
        temp_tga = os.path.join(out_sub, base + '.__gem2_texture_input.tga')
        normal_encoding = None
        if normal_encodings_by_stem:
            normal_encoding = normal_encodings_by_stem.get(base)
            if normal_encoding is None:
                normal_encoding = normal_encodings_by_stem.get(base.casefold())
        pack_normal_ag = str(normal_encoding or '').casefold() == 'rgb-opengl'
        shader_coverage = base.casefold() in hs2_cutout_stems and not pack_normal_ag
        source_opacity = source_opacity_by_stem.get(base.casefold()) if not pack_normal_ag else None
        soften = _needs_soften(base, scene)
        semantic_names = ()
        if material_names_by_diffuse:
            semantic_names = material_names_by_diffuse.get(base)
            if semantic_names is None:
                semantic_names = material_names_by_diffuse.get(
                    base.casefold(), ())
        pupil_consumer = (_is_pupil_layer(base)
                          or any(_is_pupil_layer(name)
                                 for name in semantic_names))
        hair_mat = _kw_hit(base, ('hair', 'toufa', '髪', '头发',
                                  '发', '髮', 'bang', 'forelock',
                                  'maegami', 'kami', 'liuhai'))
        highlight_overlay = (_is_highlight_overlay(base)
                             or any(_is_highlight_overlay(name) for name in semantic_names))
        test_named = _kw_hit(base, ('tight', 'bodytights'))
        # Toon Shader's hair contract requires alpha-test. Shared pupil atlases
        # must retain their alpha/RGB even when the filename looks like hair,
        # clothing, or another normally opaque category.
        fill = (not pupil_consumer and not highlight_overlay and (
                (hair_mat and not toon_shader)
                or (_is_force_opaque_alpha(base)
                    and not ((toon_shader and hair_mat)
                             or (_goh_alpha_test_mode(scene) and test_named)))
                or _is_force_opaque_hard(base)))
        # KK eyeline/brow/lash: keep {blend blend} + alpha, but inpaint RGB of
        # a<0.5 texels (black or polluted fringe) from the solid stroke colour.
        # Do not do this to panst/pupil — those low-alpha texels are real colour.
        fill_fringe = (not fill and not pupil_consumer and (
            _kw_hit(base, ('eyeline', 'eyelash', 'lash', 'mayuge', 'brow'))
            or any(_kw_hit(name, ('eyeline', 'eyelash', 'lash', 'mayuge', 'brow'))
                   for name in semantic_names)))
        if pack_normal_ag:
            soften = False
            fill = False
            fill_fringe = False
        elif shader_coverage or source_opacity:
            # Proven HS2 shader masks already encode the real clothing state.
            # Do not erase alpha by skin-name rules or expand its boundary.
            soften = fill = fill_fringe = False
        try:
            retained_source = ext_lower == target_ext
            profile_path = temp_tga if retained_source or texture_format == 'DDS' else target_path
            profile = png_to_tga(
                source_path, profile_path, soften=soften,
                fill_black=fill, fill_fringe=fill_fringe, return_profile=True,
                flip_green=pack_normal_ag,
                pack_normal_ag=pack_normal_ag)
            has_alpha = bool(profile.get('has_alpha'))
            if alpha_by_diffuse is not None:
                alpha_by_diffuse[base] = has_alpha
                alpha_by_diffuse[base.casefold()] = has_alpha
            blend = _classify_mode(
                base, has_alpha, exclude=exclude, mode=mode,
                alpha_profile=profile, material_names=semantic_names,
                scene=scene)
            if toon_shader and hair_mat and not pupil_consumer and not highlight_overlay:
                blend = 'test'
            if pack_normal_ag:
                # The A channel carries tangent-space X and must survive DDS.
                blend = 'blend'
            elif shader_coverage:
                blend = 'test'
            elif source_opacity:
                from .source_opacity import alpha_mode
                blend = alpha_mode(profile,source_opacity) or blend
            # Border-only atlas padding must be inpainted (blend none ignores
            # alpha, otherwise hem UVs still sample black RGB). Real cutouts
            # get a 2px opaque dilate so 1-v edge UVs survive alphatest.
            refill = (not pack_normal_ag and not source_opacity
                      and not shader_coverage and blend == 'none' and has_alpha
                      and bool(profile.get('transparent_is_border'))
                      and not fill)
            dilate = 2 if (blend == 'test' and not pack_normal_ag
                           and not shader_coverage and not source_opacity) else 0
            if refill or dilate:
                profile = png_to_tga(
                    source_path, profile_path, soften=soften,
                    fill_black=fill or refill, fill_fringe=fill_fringe,
                    dilate_alpha=dilate, return_profile=True,
                    flip_green=pack_normal_ag,
                    pack_normal_ag=pack_normal_ag)
                has_alpha = bool(profile.get('has_alpha'))
                if alpha_by_diffuse is not None:
                    alpha_by_diffuse[base] = has_alpha
                    alpha_by_diffuse[base.casefold()] = has_alpha
            plan[base] = blend
            if retained_source:
                # Re-encode retained TGA sources as the canonical BGRA32
                # contract; DDS sources stay intact for the requested DDS path.
                if texture_format == 'TGA':
                    os.replace(temp_tga, source_path)
                retained += 1
                output_label = 'existing ' + texture_format
            elif texture_format == 'DDS':
                output_label = _compress_tga_to_dds(
                    temp_tga, target_path, blend, nvtt_path=nvtt_path)
                os.remove(source_path)
                converted += 1
            else:
                output_label = 'TGA/BGRA32'
                os.remove(source_path)
                converted += 1
            print('[tex] %d/%d %s -> %s (alpha=%s, transparent=%.3f, '
                  'partial=%.3f, blend=%s, soften=%s, fill=%s, fringe=%s)'
                  % (i, len(sources), base, output_label, has_alpha,
                     profile.get('transparent_ratio', 0.0),
                     profile.get('partial_ratio', 0.0), blend, soften, fill,
                     fill_fringe))
        except Exception as exc:
            raise RuntimeError(_(
                "mowas2.err.texture_process_failed", format=texture_format,
                path=source_path, error=exc)) from exc
        finally:
            if os.path.isfile(temp_tga):
                os.remove(temp_tga)

    n_mtl = 0
    for filename in sorted(os.listdir(out_sub)):
        if not filename.lower().endswith('.mtl'):
            continue
        path = os.path.join(out_sub, filename)
        with open(path, 'r', encoding='utf-8') as fh:
            content = fh.read()
        match = re.search(r'\{diffuse\s+"([^"]+)"\}', content)
        if not match:
            continue
        diffuse = match.group(1)
        if diffuse in plan:
            blend = plan[diffuse]
        elif _kw_hit(diffuse, ('hair', 'toufa', '髪', '头发',
                               '发', '髮', 'bang', 'forelock',
                               'maegami', 'kami', 'liuhai')):
            blend = 'none'
        elif (_goh_alpha_test_mode(scene)
              and _kw_hit(diffuse, ('tight', 'bodytights'))):
            blend = 'test'
        elif _is_force_opaque_alpha(diffuse):
            blend = 'none'
        elif _is_force_alpha_blend(diffuse):
            blend = 'blend'
        elif _is_force_alpha_test(diffuse):
            blend = 'test'
        else:
            blend = 'none'
        mtl_names = ()
        if material_names_by_diffuse:
            mtl_names = material_names_by_diffuse.get(diffuse) or material_names_by_diffuse.get(
                diffuse.casefold(), ())
        if (_goh_face_decal_cutout(scene)
                and blend == 'blend'
                and (_is_force_alpha_blend(diffuse)
                     or any(_is_force_alpha_blend(name) for name in mtl_names)
                     or _is_force_alpha_blend(os.path.splitext(filename)[0]))):
            # Keep DXT5 (plan stays blend) but do not queue as translucency.
            blend = 'test'
        bump_tok = re.search(r'\{bump\s+"([^"]+)"\}', content, re.IGNORECASE)
        spec_tok = re.search(r'\{specular\s+"([^"]+)"\}', content,
                             re.IGNORECASE)
        is_bump = bool(re.search(r'\{material\s+bump\b', content,
                                 re.IGNORECASE))
        new = _format_pipeline_mtl(
            diffuse, blend,
            bump=(bump_tok.group(1) if is_bump and bump_tok else None),
            specular=(spec_tok.group(1) if is_bump and spec_tok else None))
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(new)
        n_mtl += 1
    print('[tex] output:', texture_format, '| converted:', converted,
          '| retained:', retained, '| plan:', sorted(plan.items()),
          '| mtl 重写:', n_mtl)
    return plan


def convert_textures_to_tga(out_sub, exclude=EXCLUDE_TRANSPARENT, mode='kk',
                            toon_shader=False,
                            material_names_by_diffuse=None,
                            alpha_by_diffuse=None,
                            normal_encodings_by_stem=None, scene=None,
                            hs2_cutout_stems=None, source_opacity_by_stem=None):
    """内置无依赖 TGA 工作流（默认，兼容既有导出）。"""
    return _convert_textures(
        out_sub, texture_format='TGA', exclude=exclude, mode=mode,
        toon_shader=toon_shader,
        material_names_by_diffuse=material_names_by_diffuse,
        alpha_by_diffuse=alpha_by_diffuse,
        normal_encodings_by_stem=normal_encodings_by_stem,
        scene=scene, hs2_cutout_stems=hs2_cutout_stems,
        source_opacity_by_stem=source_opacity_by_stem)


def convert_textures_to_dds(out_sub, exclude=EXCLUDE_TRANSPARENT, mode='kk',
                            nvtt_path=None, toon_shader=False,
                            material_names_by_diffuse=None,
                            alpha_by_diffuse=None,
                            normal_encodings_by_stem=None, scene=None,
                            hs2_cutout_stems=None, source_opacity_by_stem=None):
    """可选 DDS 工作流；使用用户安装的外部 NVTT，不随插件分发。"""
    return _convert_textures(
        out_sub, texture_format='DDS', exclude=exclude, mode=mode,
        nvtt_path=nvtt_path, toon_shader=toon_shader,
        material_names_by_diffuse=material_names_by_diffuse,
        alpha_by_diffuse=alpha_by_diffuse,
        normal_encodings_by_stem=normal_encodings_by_stem,
        scene=scene, hs2_cutout_stems=hs2_cutout_stems,
        source_opacity_by_stem=source_opacity_by_stem)


# Material contract adapted from GFA_Model_Weight_Transfer/MaterialTools/
# ToonShaderConvert.py; Workshop shader assets remain external and are not copied.
# Tag tables live in material_semantic.py (体/torso/肌, not just BODY/SKIN).
from .material_semantic import apply_cjk_aliases, toon_material_type  # noqa: E402
_TOON_DIFFUSE_TAGS = (
    ('hair', ()),
    ('face', ()),
    ('body', ()),
    ('cloth', ()),
)
_TOON_NORMAL_REF = '$/dummyTex/normal'
_TOON_SPECULAR_REF = '$/dummyTex/black'
_TOON_HEIGHT_REF = '$/envmap/env'
_TOON_SHADER_WORKSHOP_ID = '3565678181'
_TOON_SHADER_ROOT_CANDIDATES = (
    r'D:\SteamLibrary\steamapps\workshop\content\400750\3565678181',
    r'C:\Program Files (x86)\Steam\steamapps\workshop\content\400750\3565678181',
)
_TOON_SHADER_REQUIRED_FILES = (
    r'LICENSE.txt',
    r'resource\shader\dx10\ps.hlsl',
    r'resource\shader\dx10\material.inc',
    r'resource\shader\dx10\npr\toonShading.hlsl',
    r'resource\shader\dx10\postprocess\lenseffects\outlinesNPR.hlsl',
    r'resource\texture\common\dummyTex\normal.dds',
    r'resource\texture\common\dummyTex\black.dds',
    r'resource\texture\common\envmap\env.dds',
)


def _toon_diffuse_type(diffuse, semantic_name=None, material_name=None):
    """Classify a material for Toon bump conversion.

    GFA ToonShaderConvert originally looked at the diffuse filename only
    (BODY/SKIN). Standard PMX body slots are named 体 / torso / 肌 and their
    textures are often numbered, so the original filter missed most of them.
    Semantic + material + diffuse are all consulted; CJK is matched directly.
    """
    return toon_material_type(diffuse, semantic_name, material_name)


def _find_toon_shader_root():
    """检测 Toon Shader Workshop 素材；仅用于状态提示，不复制受限资产。"""
    candidates = []
    env_root = os.environ.get('GOH_TOON_SHADER_ROOT')
    if env_root:
        candidates.append(env_root)
    candidates.extend(_TOON_SHADER_ROOT_CANDIDATES)
    try:
        from .core import get_paths
        configured_paths = get_paths()
        configured = [configured_paths.get(key) or ''
                      for key in ('import', 'export')]
    except Exception:
        configured = []
    for start in configured:
        current = os.path.abspath(start) if start else ''
        for _ in range(15):
            if os.path.basename(current).casefold() == 'steamapps':
                candidates.append(os.path.join(
                    current, 'workshop', 'content', '400750',
                    _TOON_SHADER_WORKSHOP_ID))
                break
            parent = os.path.dirname(current)
            if not current or parent == current:
                break
            current = parent
    seen = set()
    for candidate in candidates:
        root = os.path.abspath(candidate)
        key = os.path.normcase(root)
        if key in seen:
            continue
        seen.add(key)
        if all(os.path.isfile(os.path.join(root, rel_path))
               for rel_path in _TOON_SHADER_REQUIRED_FILES):
            return root
    return None


def apply_toon_shader_conversion(out_sub, material_semantics=None, allowed_bump_materials=None,
                                 preserved_alpha_materials=None):
    """按 GFA ToonShaderConvert 规则将已生成的 MTL 接入 Workshop Toon Shader。

    该转换只写 MTL 引用，不复制 ONCL-C 许可覆盖的 shader/贴图资产。当前
    blend/alpharef/alphatocoverage 会被保留；只有 hair 分类按原规则强制 test，
    并补齐 GOH 所需的 alpharef 127 与 alphatocoverage。已验证的 HS2 源透明度
    计划不被名称规则改写；皮肤/头发附件里的明确 cutout 仍优先。眼睛保护必须同时使用
    清洗后的文件名和原始语义名，否则中文/日文材质名会被清洗成下划线，并因
    diffuse 文件名含 Eye 而被错误转换成 bump。
    """
    material_semantics = material_semantics or {}
    counts = {name: 0 for name, _tags in _TOON_DIFFUSE_TAGS}
    converted = 0
    for filename in sorted(os.listdir(out_sub)):
        if not filename.lower().endswith('.mtl'):
            continue
        path = os.path.join(out_sub, filename)
        with open(path, 'r', encoding='utf-8') as fh:
            content = fh.read()
        diffuse_match = re.search(
            r'\{diffuse\s+"([^"]+)"\}', content, re.IGNORECASE)
        if not diffuse_match:
            continue
        material_name = os.path.splitext(filename)[0]
        if allowed_bump_materials is not None and material_name not in allowed_bump_materials:
            continue
        semantic_name = material_semantics.get(material_name, material_name)
        # GFA keeps the actual eye surfaces on material simple. Converting them
        # to bump/full_specular changes their render path and, together with
        # alpha flags, produces depth/sorting artifacts around the sclera.
        diffuse_stem = diffuse_match.group(1)
        if not _toon_shader_would_convert(material_name, semantic_name,
                                          diffuse_stem):
            continue
        _probe = '%s %s %s' % (material_name, semantic_name, diffuse_stem)
        if re.search(r'(weapon|grenade|sword|gun|cannon|rifle|pistol|武器|枪|銃)',
                     _probe, re.I):
            continue
        bump_tok = re.search(r'\{bump\s+"([^"]+)"\}', content, re.IGNORECASE)
        if (re.search(r'\{material\s+bump\b', content, re.IGNORECASE)
                and bump_tok and not bump_tok.group(1).startswith('$/')):
            continue
        material_type = _toon_diffuse_type(
            diffuse_stem, semantic_name, material_name)
        if material_type is None:
            continue
        content, header_count = re.subn(
            r'\{material\s+[^\s{}]+', '{material bump', content,
            count=1, flags=re.IGNORECASE)
        if header_count != 1:
            raise RuntimeError(_("mowas2.err.mtl_header_missing",
                                 path=path))
        additions = []
        if not re.search(r'\{bump\s+', content, re.IGNORECASE):
            additions.append('\t{bump "%s"}\n' % _TOON_NORMAL_REF)
        if not re.search(r'\{specular\s+', content, re.IGNORECASE):
            additions.append('\t{specular "%s"}\n' % _TOON_SPECULAR_REF)
        if (material_type in {'body', 'cloth'} and
                not re.search(r'\{height\s+', content, re.IGNORECASE)):
            additions.append('\t{height "%s"}\n' % _TOON_HEIGHT_REF)
        if not re.search(r'\{full_specular(?:\s|})', content, re.IGNORECASE):
            additions.append('\t{full_specular}\n')
        if (material_type == 'hair'
                and material_name not in (preserved_alpha_materials or ())):
            if re.search(r'\{blend\s+', content, re.IGNORECASE):
                content = re.sub(
                    r'(\{blend\s+)[^\s{}]+', r'\1test', content,
                    count=1, flags=re.IGNORECASE)
            else:
                additions.append('\t{blend test}\n')
            if not re.search(r'\{alpharef\s+', content, re.IGNORECASE):
                additions.append('\t{alpharef 127}\n')
            if not re.search(r'\{alphatocoverage(?:\s|})', content,
                             re.IGNORECASE):
                additions.append('\t{alphatocoverage}\n')
        if additions:
            close_at = content.rfind('}')
            if close_at < 0:
                raise RuntimeError(_("mowas2.err.mtl_unclosed", path=path))
            content = content[:close_at] + ''.join(additions) + content[close_at:]
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(content)
        counts[material_type] += 1
        converted += 1
    dependency_root = _find_toon_shader_root()
    print('[toon] bump materials:', converted, '| groups:', counts,
          '| dependency:', dependency_root or ('Workshop ' + _TOON_SHADER_WORKSHOP_ID))
    return {'converted': converted, 'groups': counts,
            'dependency_root': dependency_root}


def _material_export_two_sided(material, semantic_name=None):
    """Preserve explicit/PMX double-sided intent except protected eye shells."""
    if material is None:
        return False
    probes = (semantic_name or material.name, material.name)
    protected_eye = any(
        _is_pupil_layer(name) or _is_sclera_layer(name)
        or _is_eye_shadow_layer(name) or _is_eye_lid_layer(name)
        for name in probes)
    if protected_eye:
        return False
    if 'gem2_two_sided' in material:
        return bool(material.get('gem2_two_sided'))
    mmd_material = getattr(material, 'mmd_material', None)
    return bool(mmd_material and getattr(
        mmd_material, 'is_double_sided', False))


def _validate_eye_material_contract(out_sub, material_semantics,
                                    mat_diffuse, material_plan,
                                    two_sided_mats, hidden_mats):
    """Fail export when static-hidden or soft-alpha eye semantics regress."""
    checked = []
    for material_name in hidden_mats:
        semantic = material_semantics.get(material_name, material_name)
        if material_name in mat_diffuse:
            raise RuntimeError(
                'Static alpha=0 material entered the material plan: '
                + material_name)
        path = os.path.join(out_sub, material_name + '.mtl')
        if os.path.exists(path):
            raise RuntimeError(
                'Static alpha=0 material produced an MTL: ' + path)
        checked.append((material_name, 'skipped', 'alpha=0',
                        'shadow' if _is_eye_shadow_layer(semantic)
                        else 'hidden'))

    for material_name, diffuse in mat_diffuse.items():
        semantic = material_semantics.get(material_name, material_name)
        probes = (semantic, material_name)
        pupil = any(_is_pupil_layer(name) for name in probes)
        sclera = any(_is_sclera_layer(name) for name in probes)
        shadow = any(_is_eye_shadow_layer(name) for name in probes)
        lid = any(_is_eye_lid_layer(name) for name in probes)
        if not (pupil or sclera or shadow or lid):
            continue
        path = os.path.join(out_sub, material_name + '.mtl')
        with open(path, 'r', encoding='utf-8') as handle:
            content = handle.read()
        header = re.search(r'\{material\s+([^\s{}]+)', content,
                           re.IGNORECASE)
        blend_match = re.search(r'\{blend\s+([^\s{}]+)', content,
                                re.IGNORECASE)
        shader = header.group(1).casefold() if header else ''
        blend = blend_match.group(1).casefold() if blend_match else ''
        expected = material_plan.get(material_name, 'none')
        if shader != 'simple' or blend != expected:
            raise RuntimeError(
                'Eye material contract failed for %s: '
                'shader=%s blend=%s expected=simple/%s'
                % (material_name, shader or '<missing>',
                   blend or '<missing>', expected))
        if material_name in two_sided_mats:
            raise RuntimeError(
                'Eye material must remain single-sided: ' + material_name)
        overlay = any(_is_gfa_pupil_overlay(name, diffuse)
                      for name in probes)
        if overlay and expected != 'blend':
            raise RuntimeError(
                'Eyes+/eyeblend must preserve soft-alpha blend: '
                + material_name)
        if pupil and expected == 'blend':
            dds_path = os.path.join(out_sub, diffuse + '.dds')
            if os.path.isfile(dds_path):
                with open(dds_path, 'rb') as handle:
                    header_bytes = handle.read(128)
                if len(header_bytes) < 88 or header_bytes[84:88] != b'DXT5':
                    raise RuntimeError(
                        'Blended pupil texture must use DXT5: ' + dds_path)
        if shadow and expected != 'blend':
            raise RuntimeError(
                'Visible EyeShadow must use blend blend: ' + material_name)
        checked.append((material_name, shader, blend,
                        'overlay' if overlay else
                        ('shadow' if shadow else
                         ('sclera' if sclera else
                          ('lid' if lid else 'pupil')))))
    print('[eye-contract] visible/hidden plan:', checked)
    return checked

# ═══════════════════════════════════════════════════════════════
#  PLY 游戏原生 per-vertex 格式（经 medicgirl/skin.ply 字节级校准）
# ═══════════════════════════════════════════════════════════════
D3DFVF_XYZ = 0x0002
D3DFVF_XYZB2 = 0x0008
D3DFVF_NORMAL = 0x0010
D3DFVF_TEX1 = 0x0100
D3DFVF_LASTBETA_UBYTE4 = 0x1000
GAME_VERTEX_LIMIT = 65535
MESH_FLAG_TWO_SIDED = 0x0001
MESH_FLAG_ALPHA = 0x0002
MESH_FLAG_LIGHT = 0x0004
MESH_FLAG_SKINNED = 0x0010
MESH_FLAG_BUMP = 0x0100
MESH_FLAG_MATERIAL = 0x0400
MESH_FLAG_SUBSKIN = 0x0800
GAME_SKIN_STRIDE = 40
GAME_SKIN_BUMP_STRIDE = 56

pack_I = struct.Struct("I").pack
pack_H = struct.Struct("H").pack
pack_HHH = struct.Struct("HHH").pack
pack_f = struct.Struct("f").pack
pack_ff = struct.Struct("ff").pack
pack_fff = struct.Struct("fff").pack
pack_B = struct.Struct("B").pack
pack_BBBB = struct.Struct("BBBB").pack

# GOH 版 2026-08-18: TGT_VG_ORDER = GOH 原版皮肤 skin.ply 的 SKIN 骨顺序
# (agit_yelan 实测, 与 GFA TargetSkeleton 一致): head 在 hand_rot1l 之后,
# palm 骨 R 系在前 L 系在后。与 MOWAS2 版 (head 在最后、palm L 在前) 不同。
TGT_VG_ORDER = ['body', 'foot1l', 'foot2l', 'foot3l', 'foot1r', 'foot2r',
                'foot3r', 'ik_leftright', 'ik_updown', 'clavicle_left',
                'hand1l', 'hand2l', 'hand_rot1l', 'head', 'clavicle_right',
                'hand1r', 'hand2r', 'hand_rot1r', 'palm1r', 'palm2r',
                'palm3r', 'palm1l', 'palm2l', 'palm3l']


def _weighted_skin_group_names(mesh_obj):
    weighted = set()
    for vertex in mesh_obj.data.vertices:
        for assignment in vertex.groups:
            if float(assignment.weight) > 1.0e-8:
                if 0 <= assignment.group < len(mesh_obj.vertex_groups):
                    weighted.add(mesh_obj.vertex_groups[assignment.group].name)
    return weighted


def _export_skin_names(mesh_obj):
    """Return the effective SKIN order, honoring rest-converter metadata."""
    current = [group.name for group in mesh_obj.vertex_groups]
    configured = mesh_obj.get('gem2_skin_order')
    if isinstance(configured, str):
        try:
            configured = json.loads(configured)
        except (TypeError, ValueError):
            configured = None
    if not isinstance(configured, (list, tuple)):
        return current
    result = []
    current_set = set(current)
    # The hint may intentionally contain the complete destination skeleton;
    # only groups with positive assignments belong in this mesh's SKIN palette.
    weighted = _weighted_skin_group_names(mesh_obj)
    for value in configured:
        name = str(value)
        if (name in current_set and name in weighted
                and name not in result):
            result.append(name)
    # Keep newly-added weighted groups, but never put empty helper groups into
    # a destination SKIN palette merely because Blender retains the group.
    result.extend(name for name in current
                  if name not in result and name in weighted)
    return result


def _export_skin_slot_map(mesh_obj):
    names = _export_skin_names(mesh_obj)
    return names, {name: index + 1 for index, name in enumerate(names)}


def _sanitize_name(name):
    aliased = apply_cjk_aliases(name)
    return re.sub(r'[^A-Za-z0-9_\-\.]', '_', aliased)


_ENTITY_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')
_WINDOWS_RESERVED_NAMES = {
    'CON', 'PRN', 'AUX', 'NUL',
    *(('COM%d' % i) for i in range(1, 10)),
    *(('LPT%d' % i) for i in range(1, 10)),
}


def _validate_entity_name(name):
    """Return a filesystem/GEM resource-safe entity basename."""
    value = str(name or '').strip()
    if (not _ENTITY_NAME_RE.fullmatch(value) or
            value.upper() in _WINDOWS_RESERVED_NAMES):
        raise ValueError(_("mowas2.err.entity_name_invalid", name=value))
    return value


def _entity_output_dir(output_root, entity_name):
    """Always isolate cleanup inside <output root>/<entity name>."""
    root = os.path.abspath(bpy.path.abspath(output_root))
    return os.path.join(root, entity_name)


def _assert_output_does_not_delete_source_textures(out_sub, mesh):
    output_key = os.path.normcase(os.path.abspath(out_sub))
    for material in mesh.data.materials:
        if not material or not material.use_nodes or not material.node_tree:
            continue
        for image in iter_material_images(material):
            source = resolved_image_path(image)
            if not source or not os.path.isfile(source):
                continue
            source_key = os.path.normcase(os.path.abspath(source))
            try:
                inside_output = os.path.commonpath((output_key, source_key)) == output_key
            except ValueError:
                inside_output = False
            if inside_output:
                raise RuntimeError(_(
                    "mowas2.err.output_overwrites_source_texture", path=source))


def sanitize_materials(materials=None):
    """Make only the supplied material names filesystem-safe.

    The old implementation walked ``bpy.data.materials``.  A character export
    in one scene could therefore rename unrelated materials in every other
    scene, and a failed export left those global names changed.  Keep the
    no-argument form for older callers, but the pipeline passes its mesh's
    material slots explicitly and preserves their names for the duration of a
    single export.
    """
    renamed = {}
    from .export_files import generated_device_stem
    if materials is None:
        materials = bpy.data.materials
    seen = set()
    for mat in list(materials):
        if mat is None:
            continue
        try:
            key = mat.as_pointer()
        except (AttributeError, ReferenceError, RuntimeError):
            key = id(mat)
        if key in seen:
            continue
        seen.add(key)
        new = generated_device_stem(_sanitize_name(mat.name), '_mat')
        if new != mat.name:
            i = 1
            base = new
            while new in bpy.data.materials and bpy.data.materials[new] != mat:
                i += 1
                new = base + '_%d' % i
            renamed[mat.name] = new
            mat.name = new
    return renamed


@contextmanager
def _preserve_export_material_state(mesh):
    """Scope exporter-only names and metadata without touching user datablocks."""
    materials = [mat for mat in getattr(getattr(mesh, 'data', None),
                                        'materials', ()) if mat is not None]
    names = []
    semantics = []
    semantic_key = 'mowas2_material_semantic_name'
    for material in materials:
        names.append((material, str(material.name)))
        try:
            present = semantic_key in material
            value = material.get(semantic_key) if present else None
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            present, value = False, None
        semantics.append((material, present, value))
    try:
        yield
    finally:
        # Datablock names are shared with every scene.  Always restore them;
        # exported filenames already contain the temporary safe names.
        for material, name in names:
            try:
                material.name = name
            except (AttributeError, ReferenceError, RuntimeError):
                pass
        # The semantic property is an exporter cache needed only while the
        # temporary safe names are active.  Restore it on success as well as
        # failure so a later operation cannot inherit a half-exported naming
        # decision if commit fails after staging.
        for material, present, value in semantics:
            try:
                if present:
                    material[semantic_key] = value
                else:
                    material.pop(semantic_key, None)
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                pass


def _material_diffuse_image(mat):
    """Return the resolved diffuse image, including packed/generated images."""
    return resolve_material_image(mat, 'diffuse')


def _image_has_staging_payload(image):
    """Return whether an image has a readable file, packed bytes, or pixels."""
    if image is None:
        return False
    packed = getattr(image, 'packed_file', None)
    if packed is not None:
        try:
            if bytes(packed.data):
                return True
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass
    source = resolved_image_path(image)
    if source and os.path.isfile(source):
        return True
    try:
        width, height = image.size
        return bool(getattr(image, 'has_data', False)
                    and int(width) > 0 and int(height) > 0)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False


def _stage_constant_diffuse(texture_stager, material):
    """Encode known constant surface colours, without baking procedural graphs."""
    color = material.diffuse_color
    tree = material.node_tree if material.use_nodes else None
    if tree is not None:
        shader = tree.nodes.get('mmd_shader')
        color_input = shader.inputs.get('Diffuse Color') if shader else None
        alpha_input = shader.inputs.get('Alpha') if shader else None
        if shader is None:
            outputs = [node for node in tree.nodes
                       if node.type == 'OUTPUT_MATERIAL' and node.is_active_output]
            links = outputs[0].inputs['Surface'].links if len(outputs) == 1 else ()
            shader = links[0].from_node if len(links) == 1 else None
            if shader is None or shader.type != 'BSDF_PRINCIPLED':
                return None
            color_input = shader.inputs.get('Base Color')
            alpha_input = shader.inputs.get('Alpha')
        if (color_input is None or alpha_input is None
                or color_input.is_linked or alpha_input.is_linked):
            return None
        color = tuple(color_input.default_value[:3]) + (alpha_input.default_value,)
    # Shader constants are scene-linear; byte image pixels are encoded sRGB.
    # MMD viewport diffuse_color includes ambient shading, so use its shader
    # Diffuse Color above and never multiply that display colour a second time.
    rgb = [max(0.0, min(1.0, float(value))) for value in color[:3]]
    encoded = [12.92 * value if value <= 0.0031308
               else 1.055 * value ** (1.0 / 2.4) - 0.055 for value in rgb]
    encoded.append(max(0.0, min(1.0, float(color[3]))))
    rgba = tuple(int(value * 255.0 + 0.5) for value in encoded)
    token = ''.join('%02x' % value for value in rgba)
    image = bpy.data.images.new('gem2_solid_' + token, 4, 4, alpha=True)
    try:
        image.pixels = [value / 255.0 for value in rgba] * 16
        image.file_format = 'PNG'
        # A temporary image pointer can be recycled. Keep its colour in the
        # staging identity so another constant cannot reuse a stale image ref.
        return texture_stager.stage(
            image, source_label=material.name, role='diffuse',
            variant='constant-diffuse-' + token)
    finally:
        bpy.data.images.remove(image)


def _stage_pipeline_diffuse(texture_stager, material, source_alpha=False):
    """Stage a diffuse image, retaining the legacy no-payload fallback.

    The original one-click PMX exporter ignored stale image paths and emitted the
    material-name diffuse token. Keep that behavior only when an image has no
    file, packed payload, or Blender pixel buffer. Real staging failures for
    exportable images remain fatal.
    """
    if material.get('gem2_nz_surface') == 'nz-ue3-pbr-1':
        from .nz_materials import stage_diffuse
        ref = stage_diffuse(texture_stager, material)
        if ref is not None:
            return ref, None
    image = _material_diffuse_image(material)
    if image is None:
        ref = _stage_constant_diffuse(texture_stager, material)
        if source_alpha and ref is not None:
            from .source_opacity import source_recipe
            recipe = source_recipe(material, None)
            if recipe is not None:
                ref['_gem2_source_opacity'] = recipe
        return ref, None
    if not _image_has_staging_payload(image):
        return None, {
            'material': material.name,
            'image': image.name,
            'source': resolved_image_path(image) or '<no filepath>',
        }
    if source_alpha:
        from .source_opacity import stage_source_alpha
        ref=stage_source_alpha(texture_stager,material,image)
        if ref is not None:return ref,None
    return texture_stager.stage(
        image, source_label=material.name, role='diffuse'), None


def _material_is_protected_eye(material, semantic_name=None):
    if material is None:
        return False
    probes = (semantic_name or material.name, material.name)
    return any(_is_pupil_layer(name)
               or _is_sclera_layer(name)
               or _is_eye_shadow_layer(name)
               or _is_eye_lid_layer(name)
               for name in probes)


def _material_has_bump_or_specular(material):
    if material is None:
        return False
    for role in ('bump', 'specular'):
        image = resolve_material_image(material, role)
        if image is not None and _image_has_staging_payload(image):
            return True
    return False


def _mesh_can_write_tangents(mesh):
    uv_layer = getattr(mesh, 'uv_layers', None)
    active = uv_layer.active if uv_layer is not None else None
    if active is None:
        return False
    try:
        mesh.calc_loop_triangles()
        mesh.calc_tangents(uvmap=active.name)
        mesh.free_tangents()
        return True
    except Exception as exc:
        print('[export] calc_tangents unavailable; keep simple materials:', exc)
        return False


def _toon_shader_would_convert(material_name, semantic_name=None, diffuse=None):
    """True when apply_toon_shader_conversion would rewrite this MTL to bump.

    GFA ToonShaderConvert classifies by the *diffuse token*, not the material
    name. Eyes stay simple by material/semantic name even if the texture is
    called head_eye_*.
    """
    probes = (semantic_name or material_name, material_name)
    if any(_is_pupil_layer(name)
           or _is_sclera_layer(name)
           or _is_eye_shadow_layer(name)
           or _is_eye_lid_layer(name)
           for name in probes if name):
        return False
    return _toon_diffuse_type(diffuse, semantic_name, material_name) is not None


def _collect_pipeline_bump_materials(mesh, skip_mats=None,
                                     material_semantics=None,
                                     toon_shader=False):
    """Materials that should take the hidden one-click bump branch.

    Real Blender/imported bump maps are collected here. Toon-forced bump is
    added later from staged diffuse stems so PLY flags match the MTL rewrite.
    """
    from .mtl_io import material_wants_bump

    skip = set(skip_mats or ())
    semantics = material_semantics or {}
    names = set()
    for material in getattr(mesh, 'materials', []) or ():
        if not material or material.name in skip:
            continue
        semantic = semantics.get(material.name, material.name)
        if _material_is_protected_eye(material, semantic):
            continue
        if material_wants_bump(material):
            names.add(material.name)
    return names


_PLACEHOLDER_ROLE_IMAGES = {}


def _placeholder_role_image(role):
    cached = _PLACEHOLDER_ROLE_IMAGES.get(role)
    if cached is not None:
        try:
            cached.size
            return cached
        except (ReferenceError, AttributeError):
            pass
    color = ((0.5, 0.5, 1.0, 1.0) if role == 'bump'
             else (0.25, 0.25, 0.25, 1.0))
    image = bpy.data.images.new('gem2_placeholder_%s' % role, 4, 4, alpha=True)
    image.pixels = list(color) * 16
    image.file_format = 'PNG'
    _PLACEHOLDER_ROLE_IMAGES[role] = image
    return image


def _stage_pipeline_role(texture_stager, material, role, required=False):
    image = resolve_material_image(material, role)
    if image is not None and _image_has_staging_payload(image):
        source_info = None
        if role == 'bump':
            from .source_materials import normal_source_info
            source_info = normal_source_info(material, image)
        variant = normal_staging_variant(image, source_info) if source_info else ''
        ref = texture_stager.stage(
            image, source_label='%s:%s' % (material.name, role),
            role=role, variant=variant)
        if source_info:
            ref['source_normal_encoding'] = source_info['encoding']
            ref['normal_confidence'] = source_info['confidence']
        return ref
    if not required:
        return None
    placeholder = _placeholder_role_image(role)
    variant = (normal_staging_variant(placeholder, {'encoding': 'rgb-opengl'})
               if role == 'bump' else '')
    ref = texture_stager.stage(
        placeholder,
        source_label='%s:%s-placeholder' % (material.name, role),
        role=role, variant=variant)
    if role == 'bump':
        ref['source_normal_encoding'] = 'rgb-opengl'
        ref['normal_confidence'] = 'generated-placeholder'
    return ref


def _format_pipeline_mtl(diffuse, blend, bump=None, specular=None):
    """Write simple or bump MTL, keeping the existing blend/alpharef contract."""
    if bump or specular:
        lines = [
            '{material bump',
            '\t{diffuse "%s"}' % diffuse,
        ]
        if bump:
            lines.append('\t{bump "%s"}' % bump)
        if specular:
            lines.append('\t{specular "%s"}' % specular)
        lines.append('\t{color "255 255 255 255"}')
    else:
        lines = [
            '{material simple',
            '\t{diffuse "%s"}' % diffuse,
        ]
    if blend == 'test':
        lines.extend((
            '\t{alpharef 127}',
            '\t{blend test}',
            '\t{alphatocoverage}',
        ))
    else:
        lines.append('\t{blend %s}' % (blend or 'none'))
    lines.append('}')
    return '\n'.join(lines) + '\n'


def _material_diffuse_path(mat):
    """Return a readable external diffuse path when one exists.

    Export code uses :func:`_material_diffuse_image` so an empty filepath does
    not discard a packed or generated Blender image. This path-only helper is
    retained for diagnostics and compatibility with older callers.
    """
    image = _material_diffuse_image(mat)
    path = resolved_image_path(image)
    return path if path and os.path.isfile(path) else None


# ═══════════════════════════════════════════════════════════════
#  骨骼映射（bone_mapping_v2 三层链 + 修正）
# ═══════════════════════════════════════════════════════════════
from .bone_mapping_v2 import resolve_pmx_bone, GFA_TO_GEM2_TARGET


# ═══════════════════════════════════════════════════════════════
#  GOH 版手部权重模式 (2026-08-18)
#  ───────────────────────────────────────────────────────────────
#  MOWAS2 版手部强制单骨 (HAND_SINGLE): medicgirl 原版皮肤手部 = palm1l
#  单骨 1.0, 双骨混合在持枪/背枪姿态被拉散 —— 那是对 MOWAS2 骨架/皮肤的
#  正确适配。
#  GOH 版还原 GFA 流程: GOH 原版皮肤 (agit_yelan/agf_feitusa) 手部实测是
#  palm1/palm2 分指混合 (0.53/0.47, 93% 顶点多骨), GFA 权重表
#  Step3_TransferWeightFinal 的手指条目也是分指 (Finger1: palm1 0.50/
#  palm2 0.425/palm3 0.075)。GOH 骨架手部 IK/FK (palm_ik_holder/ik_chain/
#  hand3) 驱动 palm1/2/3 分指, 单骨会让手指不跟随 → 手部 IK/FK 对不上。
#  因此在 GOH 版:
#    * bone_mapping_v2 手部 = GFA 分指表 (已改);
#    * bind_and_transfer 跳过 HAND_SINGLE 强制单骨 (保持分指);
#    * Wrist 不再特判 hand_rot1, 按 GFA 表去 palm1 (GOH 原版 hand_rot1
#      只有 64/12 个过渡顶点, palm1 才是主骨)。
GOH_HAND_SPLIT = True   # True=GFA 分指 (GOH 默认); False=MOWAS2 单骨兼容

# 2026-08-18 (v10 实验): 禁用 pose_hands 的肘弯 (elbow_cap=50°)。
# 根因假设: GOH/GFA 目标骨架手臂骨骼本身是直的 (实测 goh_skin 与 agf
# 骨架 hand1→hand2→hand_rot1 肘角≈0.4°), 而 GFA 原版皮肤网格肘角只有
# 4.5~8.8° (近直); 但 pose_hands 为补偿"源手比目标长"强行弯肘 ≤50°,
# freeze 后网格手臂就弯 20°+ → 比 GFA 原版弯 4~5 倍。
# True = 跳过 pose_hands 肘弯 (只保留腕屈), 手/臂长度差交给
# retarget_arm_segments 按骨轴比例重映射。
GOH_SKIP_POSE_ELBOW = True

# 2026-08-18 (v10): 【长臂模板 + 源骨骼分段缩放】。用户对比 GFA 原版模型发现
# "手臂差距相当大、整条手臂像黏在一起的一条弧线、没有上臂-前臂-手掌层次、
# 肩部没被拉伸" —— 批量扫描 GFA mod 122 个角色骨架发现两套模板:
#   * 长臂模板 (agf_*/acb_*/akq_*/agi_lei, 占 78%): 前臂(hand1→hand2)=6.268,
#     手(hand2→hand_rot1)=5.257/5.192 —— 与 GOH 动画 hand2l=6.268 一致
#   * 短臂模板 (agit_*/aba_*/agi_*, 占 22%): 前臂 5.0~5.5、手 4.0~4.6
# 我们 samples/goh_skin.mdl = agit_yelan 复制品 = 短臂模板 → 手臂短 15%+。
# GFA 程序 (Step2_BoneAlignment.py) 的真相: 它对【源骨骼】做逐段长度缩放
# (AlignBoneLength: 上臂 Arm→Elbow 缩放到 GOH Hand1→Hand2、前臂 Elbow→Wrist
# 缩放到 Hand2→Hand_rot1) + 整体肩高缩放 + 肩宽 WidthExtraScaling, 源网格
# 跟随源骨骼形变 → 自然的"上臂-前臂-手掌"层次。我们只旋转不对齐长度。
# True = 用长臂模板骨架 (samples/goh_skin_gfa.mdl) + 对齐后对源骨骼做
# GFA 式分段长度缩放 (goh_align_bone_lengths); False = 旧 goh_skin.mdl。
GOH_GFA_LONGARM = True

# GFA Step0.5 头归一化 (还原 GFA 流程): 用 GFA 固定期望比例
# (EyeLR 0.041682486 / EyeNeck 0.1070825) 缩放源 Neck。False = 执行
# goh_normalize_head 完整版 (与 GFA Step0.5 一致)。
GOH_GFA_SKIP_HEAD_NORM = False

# ═══════════════════════════════════════════════════════════════

def _goh_hand_split(scene=None):
    """运行时读取手部分指开关（场景属性优先，其次模块常量）。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(sc.mowas2_props.goh_hand_split)
    except Exception:
        pass
    return GOH_HAND_SPLIT


#: GOH animation-matching upper-arm length (measured: vanilla agf_feitusa and
#: samples/goh_skin_gfa.mdl both 6.2681; the short rest is 5.3828/5.4485).
GOH_LONG_ARM_UPPER_LEN = 6.2681


def _target_is_long_arm_rest(tgt, tolerance=0.15):
    """True when the target rest actually carries GOH's animated arm length.

    Measured from the bones rather than the MDL filename, so an explicitly
    selected custom long-arm skin is recognised too. GOH .anm reproduces the
    forearm exactly on this rest (fore_ratio 1.0000) and stretches it 8-9% on
    the short one, so any pass that assumes GOH segment lengths must key off
    the real rest instead of the panel toggle.
    """
    if tgt is None or getattr(tgt, 'type', '') != 'ARMATURE':
        return False
    try:
        bones = tgt.data.bones
        for side in ('l', 'r'):
            first = bones.get('hand1' + side)
            second = bones.get('hand2' + side)
            if first is None or second is None:
                continue
            length = (tgt.matrix_world @ second.head_local
                      - tgt.matrix_world @ first.head_local).length
            if abs(length - GOH_LONG_ARM_UPPER_LEN) <= tolerance:
                return True
    except (AttributeError, KeyError, ReferenceError, RuntimeError):
        return False
    return False


def _goh_gfa_longarm(scene=None):
    """运行时读取长臂模板+分段缩放开关（场景属性优先，其次模块常量）。

    Route-aware and read-only. MOWAS2 owns an explicit skeleton contract and
    must ignore the GOH short/long selector, but it used to enforce that by
    writing ``props.goh_gfa_longarm = False``. That write was never undone when
    the user switched back to GOH, so one MOWAS2 export left every later GOH
    export silently on the short-arm rest (upper 5.3828 vs the animation's
    6.2681). Deciding here instead of mutating keeps the user's setting intact.
    """
    if current_export_route() == 'MOWAS2':
        return False
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            props = sc.mowas2_props
            if (current_export_route()
                    or str(getattr(props, 'export_route', ''))) == 'MOWAS2':
                return False
            if hasattr(props, 'goh_gfa_longarm'):
                return bool(props.goh_gfa_longarm)
    except Exception:
        pass
    return GOH_GFA_LONGARM


def _goh_enlarge_head(scene=None):
    """读取 N 面板的可选头部放大开关。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props, 'goh_enlarge_head', False))
    except Exception:
        pass
    return False


def _goh_head_scale(scene=None):
    """读取头部放大倍率，限制在 0.9~1.5 的可调范围（无硬性上限，
    1.25 上限只是原 UI 的保守取值，Blender 的 pose scale 无限制）。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props, 'goh_head_scale', 1.06))
            return max(0.9, min(1.5, value))
    except Exception:
        pass
    return 1.06


def _goh_head_neck_follow(scene=None):
    """头部倍率对颈部和同网格颈饰的径向跟随比例。0=不跟随，1=完全跟随。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props,
                                  'goh_head_neck_follow', 0.0))
            return max(0.0, min(1.0, value))
    except Exception:
        pass
    return 0.0


def _goh_alpha_test_mode(scene=None):
    """读取透明材质模式；True=GOH alpharef/blend test。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props,
                                'goh_alpha_test',
                                GOH_ALPHA_TEST_TRANSPARENT))
    except Exception:
        pass
    return GOH_ALPHA_TEST_TRANSPARENT


def _goh_face_decal_cutout(scene=None):
    """FlatFace: face overlays keep DXT5 alpha but MTL uses blend test."""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props, 'goh_face_decal_cutout', False))
    except Exception:
        pass
    return False


def _goh_fix_pupil_depth(scene=None):
    """是否自动把陷入眼白或与眼白近共面的瞳孔层推出。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props,
                                'goh_fix_pupil_depth', True))
    except Exception:
        pass
    return True


def _goh_pupil_clearance(scene=None):
    """瞳孔表面相对眼白的最小间距（GOH 模型空间单位）。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props,
                                  'goh_pupil_clearance', 0.006))
            return max(0.0, min(0.1, value))
    except Exception:
        pass
    return 0.006


def _goh_ik_updown_enabled(scene=None):
    """读取 ik_updown 对应 UpperBody2 区域的额外缩放开关。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props,
                                'goh_ik_updown_scale',
                                GOH_IK_UPDOWN_SCALE))
    except Exception:
        pass
    return GOH_IK_UPDOWN_SCALE


def _goh_ik_updown_multiplier(scene=None):
    """读取 GFA 自动基准之上的 ik_updown 区域倍率。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props,
                                  'goh_ik_updown_multiplier',
                                  GOH_IK_UPDOWN_MULTIPLIER))
            return max(0.5, min(1.8, value))
    except Exception:
        pass
    return GOH_IK_UPDOWN_MULTIPLIER


def _goh_foot_scale(scene=None):
    """读取脚部尺寸倍率。1.0 = 保持当前贴地压缩行为。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props, 'goh_foot_scale', 1.0))
            return max(0.7, min(2.0, value))
    except Exception:
        pass
    return 1.0


def _goh_shoulder_scale(scene=None):
    """读取旧版视觉肩宽；v4 仅用于识别/迁移旧快照。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props,
                                  'goh_shoulder_scale', 1.0))
            return max(0.5, min(1.3, value))
    except Exception:
        pass
    return 1.0


def _goh_kk_collar_soften_enabled(scene=None):
    """The v34 Plan-C shoulder keeps the source collar boundary intact.

    The old 44-vertex neck→chest transfer was useful before continuous source
    arm weights, but in the narrow skeleton path it can make a visible chest /
    shoulder ring. Keep the legacy behavior for other modes.
    """
    return _goh_shoulder_mode(scene) != 'SKELETON'


def _goh_lower_body_policy(scene=None):
    """Resolve GOH-only shape policy from the actual animation target.

    During Plan C both the original target and its temporary narrow clone
    exist. Ignore the clone so a two-armature scene cannot bypass the policy.
    The panel route is only a fallback before a target has been constructed.
    """
    from .goh_pipeline import lower_body_shape_policy
    scene = scene or bpy.context.scene
    route = _goh_route_from_scene(scene=scene)
    if not route:
        props = getattr(scene, 'mowas2_props', None)
        route = getattr(props, 'export_route', '')
    return lower_body_shape_policy(route, _goh_shoulder_mode(scene))


def _goh_preserve_narrow_lower_body(scene=None):
    from .goh_pipeline import GOH_NARROW_LOWER_BODY_POLICY
    return _goh_lower_body_policy(scene) == GOH_NARROW_LOWER_BODY_POLICY


def _goh_lower_body_needs_rebuild(mesh, scene=None):
    from .goh_pipeline import (
        GOH_LEGACY_LOWER_BODY_POLICY, GOH_LOWER_BODY_POLICY_PROPERTY,
    )
    return (bool(mesh.get('mowas2_frozen'))
             and mesh.get(GOH_LOWER_BODY_POLICY_PROPERTY,
                          GOH_LEGACY_LOWER_BODY_POLICY) != _goh_lower_body_policy(scene))


def _goh_stamp_lower_body_policy(mesh, scene=None):
    from .goh_pipeline import GOH_LOWER_BODY_POLICY_PROPERTY
    if _goh_preserve_narrow_lower_body(scene):
        mesh[GOH_LOWER_BODY_POLICY_PROPERTY] = _goh_lower_body_policy(scene)
    elif GOH_LOWER_BODY_POLICY_PROPERTY in mesh:
        del mesh[GOH_LOWER_BODY_POLICY_PROPERTY]


def _assert_goh_lower_body_current(mesh, scene=None):
    if _goh_lower_body_needs_rebuild(mesh, scene):
        raise RuntimeError(
            '窄肩下半身策略已更新，当前模型仍有旧版烘焙变形。'
            '请从该模型自己的原 PMX 执行步骤3重新对齐；不要使用残留的其他 PMX 路径。')


def _goh_foot1_spacing(scene=None):
    """读取有效髋宽倍率；GOH 窄肩不附带下半身塑形。"""
    if _goh_preserve_narrow_lower_body(scene):
        return 1.0
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props,
                                  'goh_foot1_spacing', 1.06))
            return max(0.70, min(2.00, value))
    except Exception:
        pass
    return 1.06


def _goh_thigh_width(scene=None):
    if _goh_preserve_narrow_lower_body(scene):
        return 1.0
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props, 'goh_thigh_width', 1.04))
            return max(0.70, min(2.00, value))
    except Exception:
        pass
    return 1.04


def _goh_calf_width(scene=None):
    if _goh_preserve_narrow_lower_body(scene):
        return 1.0
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props, 'goh_calf_width', 1.03))
            return max(0.20, min(5.00, value))
    except Exception:
        pass
    return 1.03


def _goh_leg_thickness(prop_name, default=1.0, scene=None):
    # Narrow mode locks the pelvis, not the independent safe thigh/calf field.
    if prop_name == 'goh_hip_thickness' and _goh_preserve_narrow_lower_body(scene):
        return 1.0
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props, prop_name, default))
            return max(0.20, min(5.00, value))
    except Exception:
        pass
    return default


def _goh_hip_thickness(scene=None):
    return _goh_leg_thickness('goh_hip_thickness', 1.0, scene)


def _goh_thigh_thickness(scene=None):
    return _goh_leg_thickness('goh_thigh_thickness', 1.0, scene)


def _goh_calf_thickness(scene=None):
    return _goh_leg_thickness('goh_calf_thickness', 1.0, scene)


def _goh_arm_span_scale(scene=None):
    """读取整臂横向间距倍率；小于 1 时左右整臂刚性向中心平移。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props,
                                  'goh_arm_span_scale', 1.0))
            return max(0.75, min(1.1, value))
    except Exception:
        pass
    return 1.0


def _goh_torso_ik_merge(scene=None):
    """读取腰腹 IK 降低影响开关：把 ik_leftright 权重按保留比例并入
    ik_updown，缓解 90° 弯腰时双骨交界拉伸（GOH 原版躯干几乎全挂
    ik_updown，ik_leftright 仅 0-3.5%）。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props,
                                'goh_torso_ik_merge', False))
    except Exception:
        pass
    return False


def _goh_iklr_keep(scene=None):
    """ik_leftright 保留比例：1.0=完全不改，0.05=几乎全并入 ik_updown。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props, 'goh_iklr_keep', 0.5))
            return max(0.05, min(1.0, value))
    except Exception:
        pass
    return 0.5


def _goh_hand_clamp(scene=None):
    """读取手掌链比值钳制开关：部分模型手链过度拉伸会把指根
    从腕部推开导致腕掌断开；开启后按 GOH_HAND_RATIO_CLAMP 钳制。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props,
                                'goh_hand_clamp', False))
    except Exception:
        pass
    return False


def _goh_wrist_stitch(scene=None):
    """GF2/MMD 腕锚复位与 hand_rot1 权重过渡总开关。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props,
                                'goh_wrist_stitch', True))
    except Exception:
        pass
    return True


def _goh_finger_curl(scene=None):
    """标准 MMD 源的手指内握卷曲开关。MMD 手指只有 2 节，统一应用
    GFA 40° 卷曲在一些模型上会外翻（Shinku 实测），默认关闭；
    需要内握的模型可手动开启。KK/KKS 分支不受此开关影响。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return bool(getattr(sc.mowas2_props,
                                'goh_finger_curl', False))
    except Exception:
        pass
    return False


def _mirror_swap(name):
    """镜像源 L/R 换名。必须带下划线判断后缀，否则 ik_leftright 被误伤。"""
    if name.endswith('_left'):
        return name[:-5] + '_right'
    if name.endswith('_right'):
        return name[:-6] + '_left'
    if len(name) > 1 and name[-1] in 'lr' and name[-2].isdigit():
        return name[:-1] + ('r' if name[-1] == 'l' else 'l')
    return name


def _goh_hand_profile(scene=None):
    from .goh_hand_profile import effective_profile
    scene = scene or bpy.context.scene
    props = getattr(scene, 'mowas2_props', None)
    return effective_profile(
        current_export_route() or getattr(props, 'export_route', ''),
        _goh_hand_split(scene),
        getattr(props, 'goh_hand_profile', 'LEGACY'))


def pmx_vg_to_gem2(pmx_name, mirrored, scene=None):
    # KK ca_slotNN identifies a configurable accessory slot, not a body part.
    # bone_casting resolves its source ancestry before this name-only mapping.
    gfa = resolve_pmx_bone(pmx_name)
    if not gfa:
        return None
    _split = _goh_hand_split(scene)
    from .goh_hand_profile import finger_mapping
    hand_mapping = finger_mapping(gfa, _goh_hand_profile(scene), mirrored)
    if hand_mapping is not None:
        return hand_mapping
    # 腕骨：MOWAS2 版腕关节是 hand_rot1（样板 SKIN 中实际收权重的骨）。
    # GOH 版 (GOH_HAND_SPLIT): 原版 GOH 皮肤手部 palm1 才是主权重骨
    # (hand_rot1 仅 64/12 过渡顶点), GFA 表 Wrist→Palm1 → 走映射表 palm1
    # (不特判), 与 GOH 原版皮肤一致。
    if gfa == 'Wrist_L' and not _split:
        return [('hand_rot1r' if mirrored else 'hand_rot1l', 1.0)]
    if gfa == 'Wrist_R' and not _split:
        return [('hand_rot1l' if mirrored else 'hand_rot1r', 1.0)]
    targets = GFA_TO_GEM2_TARGET.get(gfa)
    if not targets:
        return None
    out = []
    for gem2_name, w in targets:
        if mirrored:
            gem2_name = _mirror_swap(gem2_name)
        out.append((gem2_name, w))
    return out


def is_source_mirrored(src, tgt):
    """源 Eye_L 与目标左脚(foot1l)异侧 ⇒ 源镜像（L/R 需换名）。"""
    def wpos(arm, name):
        return _rest_wpos(arm, name) if arm is tgt else _wpos(arm, name)
    try:
        eye_l = wpos(src, 'Eye_L')
        foot_l = wpos(tgt, 'foot1l')
        return (eye_l.y > 0) != (foot_l.y > 0)
    except KeyError:
        return False


# ═══════════════════════════════════════════════════════════════
#  PLY 导出（游戏原生 per-vertex 格式，单文件多 MESH 块）
# ═══════════════════════════════════════════════════════════════
FACE_NORMAL_KW = ('face', 'kao', 'skinface', 'skin_face')


def _build_game_normals(mesh, loop_tris, log=True):
    """Build per-material face-smoothing overrides without changing topology.

    Non-face loops keep their imported custom normals. Face/kao materials receive
    an area-weighted normal shared only by coincident vertices in that material,
    preventing both facial triangle artifacts and cross-material light leakage.
    """
    tol = 1e-6

    def pos_key(co):
        return (int(round(float(co.x) / tol)),
                int(round(float(co.y) / tol)),
                int(round(float(co.z) / tol)))

    accum = {}
    face_materials = set()
    for tri in loop_tris:
        mi = tri.material_index
        if mi >= len(mesh.materials) or not mesh.materials[mi]:
            continue
        material = mesh.materials[mi]
        semantic = str(material.get(
            'mowas2_material_semantic_name', material.name)).lower()
        if not any(keyword in semantic for keyword in FACE_NORMAL_KW):
            continue
        face_materials.add(mi)
        a, b, c = (mesh.vertices[tri.vertices[0]].co,
                   mesh.vertices[tri.vertices[1]].co,
                   mesh.vertices[tri.vertices[2]].co)
        weighted = (b - a).cross(c - a)
        if weighted.length_squared <= 1e-16:
            continue
        for vertex_index in tri.vertices:
            key = (mi, pos_key(mesh.vertices[vertex_index].co))
            if key in accum:
                accum[key] += weighted
            else:
                accum[key] = weighted.copy()

    overrides = {}
    for tri in loop_tris:
        if tri.material_index not in face_materials:
            continue
        for vertex_index in tri.vertices:
            key = (tri.material_index,
                   pos_key(mesh.vertices[vertex_index].co))
            normal = accum.get(key)
            if normal is not None and normal.length_squared > 1e-16:
                overrides[(tri.material_index, int(vertex_index))] = \
                    normal.normalized()
    if log:
        print('[normals] face weighted overrides:', len(overrides))
    return overrides


def _mesh_parent_local_inverse(arm_obj):
    """Return the MDL VolumeView-parent LOCAL→PLY inverse transform.

    Skinned GEM2 vertices are serialized in skeleton/model space with only the
    VolumeView node's *local* attachment removed. Ancestor transforms such as
    the GFA ``basis`` mirror apply to the skeleton and mesh together at runtime;
    baking that mirror into the PLY swaps every left/right vertex while its bone
    slot remains unchanged. Native ``agf_nijita`` confirms the contract: left
    weighted vertices are +Y, right weighted vertices are -Y, while ``skin`` is
    a direct child of the mirrored basis and locally only translates +0.065429Y.
    """
    parent_name = arm_obj.get('gem2_mesh_parent') if arm_obj else None
    raw_mats = arm_obj.get('gem2_world_mats') if arm_obj else None
    raw_parents = arm_obj.get('gem2_parents') if arm_obj else None
    try:
        world_mats = json.loads(raw_mats) if isinstance(raw_mats, str) else raw_mats
        parents = (json.loads(raw_parents)
                   if isinstance(raw_parents, str) else raw_parents)
        rows = world_mats.get(parent_name) if world_mats and parent_name else None
        if rows and parents is not None:
            mesh_world = Matrix(rows)
            ancestor_name = parents.get(parent_name)
            if ancestor_name and ancestor_name in world_mats:
                local = Matrix(world_mats[ancestor_name]).inverted() @ mesh_world
            else:
                local = mesh_world
            if abs(local.to_3x3().determinant()) > 1e-8:
                return local.inverted(), parent_name
    except Exception as exc:
        print('[export] invalid gem2 mesh-parent metadata:', exc)

    mdl_path = arm_obj.get('gem2_mdl_path') if arm_obj else None
    if mdl_path and os.path.isfile(mdl_path):
        try:
            from .ply_io import _parse_bones_flat, _precompute_bone_world_mats
            from .mdl_resources import read_resource_text
            bones, parsed_parent = _parse_bones_flat(read_resource_text(mdl_path))
            parsed_mats = _precompute_bone_world_mats(bones)
            if parsed_parent in parsed_mats:
                mesh_world = parsed_mats[parsed_parent]
                ancestor_name = bones[parsed_parent].get('parent')
                if ancestor_name and ancestor_name in parsed_mats:
                    local = parsed_mats[ancestor_name].inverted() @ mesh_world
                else:
                    local = mesh_world
                return local.inverted(), parsed_parent
        except Exception as exc:
            print('[export] target MDL mesh-parent parse failed:', exc)

    raise RuntimeError(_("mowas2.err.mesh_parent_matrix_missing"))


from .export_options import readable_mesh_export as _readable_mesh_export


@_readable_mesh_export
def _build_game_export_data(mesh_obj, arm_obj, skip_mats=None, log=False,
                            preserve_source_splits=False, bump_mats=None,
                            toon_shader=False):
    """Build the indexed 40-byte records consumed by ``export_ply_game``.

    Coincident source vertices may share one stable skin-weight prefix, but each
    triangle corner keeps its imported custom loop normal and UV. Reusing the
    representative vertex normal corrupts layered hair/card shading even when the
    positions and UVs are identical. This keeps Blender topology untouched while
    deduplicating only genuinely identical final GEM2 records. Set
    ``preserve_source_splits`` only for diagnostic exports that must also retain
    every imported split weight.
    """
    mesh = mesh_obj.data
    from .sphere_uv import sphere_uv_layer, secondary_uv
    extra_uv = sphere_uv_layer(mesh)
    mesh.update()
    mesh.calc_loop_triangles()
    loop_tris = mesh.loop_triangles
    invalid_slots = sorted({
        int(tri.material_index) for tri in loop_tris
        if (tri.material_index >= len(mesh.materials)
            or mesh.materials[tri.material_index] is None)
    })
    if invalid_slots:
        raise RuntimeError(
            'PLY export has triangles assigned to null material slots: '
            + ', '.join(map(str, invalid_slots)))
    skin_names, slot_by_name = _export_skin_slot_map(mesh_obj)
    if len(skin_names) > 254:
        raise RuntimeError(
            'PLY export supports at most 254 skin groups plus palette slot 0')

    skip_mats = set(skip_mats or ())
    skip_indices = {
        index for index, material in enumerate(mesh.materials)
        if material and material.name in skip_mats
    }
    visible_loop_tris = [
        tri for tri in loop_tris if tri.material_index not in skip_indices
    ]
    if not visible_loop_tris:
        raise RuntimeError('No visible material triangles remain for PLY export')
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        raise RuntimeError(_("mowas2.err.no_uv_layer"))
    if bump_mats is None:
        bump_mats = _collect_pipeline_bump_materials(
            mesh, skip_mats, toon_shader=toon_shader)
    else:
        bump_mats = set(bump_mats)
    write_tangents = bool(bump_mats)
    if write_tangents:
        try:
            mesh.calc_tangents(uvmap=uv_layer.name)
        except Exception as exc:
            print('[export] calc_tangents failed; keep simple geometry:', exc)
            write_tangents = False
            bump_mats = set()

    game_normals = _build_game_normals(mesh, visible_loop_tris, log=log)
    parent_inv, parent_name = _mesh_parent_local_inverse(arm_obj)
    mesh_to_ply = parent_inv @ mesh_obj.matrix_world
    linear_determinant = float(mesh_to_ply.to_3x3().determinant())
    if abs(linear_determinant) <= 1.0e-8:
        raise RuntimeError('Mesh-to-PLY transform is singular during skinned export')
    # A reflected mesh-to-PLY transform already flips the geometric face normal.
    # Reverse indices only for a proper (positive-determinant) transform; doing
    # it unconditionally makes normals disagree on the positive path.
    reverse_winding = linear_determinant > 0.0
    normal_to_ply = mesh_to_ply.to_3x3().inverted().transposed()

    vertex_positions = [mesh_to_ply @ vertex.co for vertex in mesh.vertices]
    position_bytes = [pack_fff(pos.x, pos.y, pos.z)
                      for pos in vertex_positions]
    from . import hs2_skin_weights
    hs2_rows = None
    hs2_wrist_sample = None
    if hs2_skin_weights.applies(mesh_obj):
        hs2_rows, hs2_report = hs2_skin_weights.mesh_rows(
            mesh_obj, [g.name for g in mesh_obj.vertex_groups])
        from .hs2_combat_skin import wrist_surface_sampler
        hs2_wrist_sample = wrist_surface_sampler(
            mesh_obj, vertex_positions, hs2_rows, [g.name for g in mesh_obj.vertex_groups])
        hs2_rows = hs2_skin_weights.influences(hs2_rows)
        if log and hs2_report['vertices']:
            print('[hs2-skin] continuous native two-bone projection:', hs2_report)
    if preserve_source_splits or hs2_rows is not None:
        representative_indices = list(range(len(mesh.vertices)))
    else:
        representative_by_position = {}
        representative_indices = []
        for vertex_index, key in enumerate(position_bytes):
            representative_indices.append(
                representative_by_position.setdefault(key, vertex_index))

    vertex_prefixes = []
    for vertex_index, _vertex in enumerate(mesh.vertices):
        representative = representative_indices[vertex_index]
        weight_vertex = mesh.vertices[representative]
        groups = (hs2_rows[representative] if hs2_rows is not None else
                  sorted(((float(g.weight), g.group) for g in weight_vertex.groups
                          if g.weight > 1e-6), key=lambda item: -item[0])[:2])
        prefix = bytearray(position_bytes[vertex_index])
        if not groups:
            prefix.extend(pack_f(1.0))
            prefix.extend(pack_BBBB(0, 0, 0, 0))
        elif len(groups) == 1:
            group_name = mesh_obj.vertex_groups[groups[0][1]].name
            slot = slot_by_name.get(group_name)
            if slot is None or slot > 255:
                raise RuntimeError('PLY skin group index exceeds uint8')
            prefix.extend(pack_f(1.0))
            prefix.extend(pack_BBBB(slot, 0, 0, 0))
        else:
            group_names = [mesh_obj.vertex_groups[group[1]].name
                           for group in groups[:2]]
            slots = tuple(slot_by_name.get(name, 0) for name in group_names)
            if not slots[0] or not slots[1] or max(slots) > 255:
                raise RuntimeError('PLY skin group index exceeds uint8')
            total = groups[0][0] + groups[1][0]
            prefix.extend(pack_f(groups[0][0] / total))
            prefix.extend(pack_BBBB(slots[0], slots[1], 0, 0))
        vertex_prefixes.append(bytes(prefix))

    # ── 重合层分类（max-compat 保高光方案）──────────────────────────
    # 二游/KK 源常把头发/眼睛高光做成"与 base 逐点重合、但用不同贴图(_Dhi/高光hi)
    # 的第二层贴片"。GEM2 单遍深度渲染下两层同深度 → z-fighting 斑点；导出去重把它
    # 们塌成同一批记录 → Blender validate 又把高光面当重复删掉（高光丢失）。
    # 方案：把重合层分两类处理——
    #   · 同 diffuse 贴图（toufa/toufa_Copy 这类纯复制）→ 删除（无损，纯 z-fight 垃圾）
    #   · 不同 diffuse 贴图（Hair_D / Hair_Dhi 高光）→ 保留，并沿法线外移极小 shell，
    #     使其脱离同深度：不再 z-fight、也不被 validate 当重复删 → 高光在游戏内和
    #     重导入都保住。shell 深度按重合簇内出现次序递增（base=0），避免多层互相打架。
    from .texture_export import resolve_material_image as _resolve_diffuse

    def _diffuse_stem(material_index):
        material = mesh.materials[material_index]
        if not material:
            return ''
        try:
            image = _resolve_diffuse(material, 'diffuse')
        except Exception:
            image = None
        name = image.name if image else ''
        return os.path.splitext(name)[0].casefold()

    _HL_TOKENS = ('dhi', '高光', 'hi li', 'highlight', 'hilight', '_hi',
                  'hi2', 'eyehi', 'rim', 'outline', '描边', 'copy')

    def _is_highlight(material_index):
        material = mesh.materials[material_index]
        name = (material.name if material else '').casefold()
        stem = _diffuse_stem(material_index)
        if name.endswith('+') or name.endswith('+2') or '+' in name:
            return True
        return any(token in name or token in stem for token in _HL_TOKENS)

    mat_diffuse = {}
    mat_is_hl = {}
    for mi in range(len(mesh.materials)):
        mat_diffuse[mi] = _diffuse_stem(mi)
        mat_is_hl[mi] = _is_highlight(mi)

    shell_by_ordinal = {}   # tri ordinal -> shell depth (0 = base, no offset)
    drop_ordinals = set()   # tri ordinals dropped as pure duplicates
    if not preserve_source_splits:
        from collections import defaultdict as _dd
        clusters = _dd(list)
        for ordinal, tri in enumerate(visible_loop_tris):
            gkey = tuple(sorted(
                (round(vertex_positions[int(v)].x, 4),
                 round(vertex_positions[int(v)].y, 4),
                 round(vertex_positions[int(v)].z, 4))
                for v in tri.vertices))
            clusters[gkey].append(ordinal)
        def _discriminator(material_index):
            # Prefer the diffuse texture stem (真实内容判据). When the texture
            # cannot be resolved (moved/packed), fall back to the material name
            # with Blender's ``.001`` dedup suffix stripped, so a highlight is
            # NEVER wrongly dropped as a pure duplicate — under max-compat, over-
            # keeping (shelling) is safe, dropping a distinct layer is not.
            stem = mat_diffuse.get(material_index, '')
            if stem:
                return stem
            material = (mesh.materials[material_index]
                        if 0 <= material_index < len(mesh.materials) else None)
            name = (material.name if material else '').casefold()
            return re.sub(r'\.\d{3}$', '', name)

        def _oriented_face(tri):
            # Match the complete encoded corner content, in cyclic order.
            # Sorting positions alone collapses reversed cards and UV seams.
            corners = []
            for loop_index, vertex_index in zip(tri.loops, tri.vertices):
                vertex_index = int(vertex_index)
                normal = normal_to_ply @ game_normals.get(
                    (tri.material_index, vertex_index), mesh.loops[loop_index].normal)
                if normal.length_squared > 1e-20:
                    normal.normalize()
                uv = uv_layer.data[loop_index].uv
                record = (vertex_prefixes[vertex_index]
                          + pack_fff(*normal) + pack_ff(float(uv.x), 1.0 - float(uv.y)))
                if extra_uv is not None:
                    second = secondary_uv(mesh, extra_uv, loop_index, tri.material_index)
                    record += pack_ff(float(second.x), 1.0 - float(second.y))
                if write_tangents:
                    tangent = normal_to_ply @ mesh.loops[loop_index].tangent
                    if tangent.length_squared > 1e-20:
                        tangent.normalize()
                    else:
                        tangent = Vector((1.0, 0.0, 0.0))
                    sign = float(mesh.loops[loop_index].bitangent_sign)
                    record += pack_fff(*tangent) + pack_f(sign if abs(sign) >= 1e-6 else 1.0)
                corners.append(record)
            return min(tuple(corners[i:] + corners[:i]) for i in range(3))

        for gkey, ordinals in clusters.items():
            if len(ordinals) < 2:
                continue
            ordered = sorted(
                ordinals,
                key=lambda o: (1 if mat_is_hl[visible_loop_tris[o].material_index]
                               else 0,
                               visible_loop_tris[o].material_index, o))
            seen_disc = {}
            seen_faces = set()
            next_depth = 0
            for o in ordered:
                mi = visible_loop_tris[o].material_index
                disc = _discriminator(mi)
                signature = (mi, _oriented_face(visible_loop_tris[o]))
                if signature in seen_faces:
                    drop_ordinals.add(o)
                    continue
                seen_faces.add(signature)
                if disc in seen_disc:
                    continue
                seen_disc[disc] = next_depth
                if next_depth:
                    shell_by_ordinal[o] = next_depth
                next_depth += 1

    # Shell offset scaled to model size so it stays sub-pixel visually yet
    # exceeds the game's depth-buffer resolution to defeat z-fighting.
    if vertex_positions:
        xs = [p.x for p in vertex_positions]
        ys = [p.y for p in vertex_positions]
        zs = [p.z for p in vertex_positions]
        diag = max(1e-6, ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
                          + (max(zs) - min(zs)) ** 2) ** 0.5)
    else:
        diag = 1.0
    shell_epsilon = diag * 2.0e-4
    # Layered close-fit shells, inside → outside. No face hiding:
    # panst/sheer < leotard/bodytights < outer clothes < socks < shoes.
    close_fit_epsilon = diag * 1.0e-3
    layer_of = {}
    inner_sheer_mats = set()
    inner_mats = set()
    cloth_mats = set()
    overlay_mats = set()
    shoe_mats = set()
    accessory_mats = set()
    if not preserve_source_splits:
        from .close_fit import boot_cage_slots, layer_kind
        for material_index, material in enumerate(mesh.materials):
            kind = layer_kind(material)
            if not kind:
                continue
            layer_of[material_index] = kind
            if kind == 'inner_sheer':
                inner_sheer_mats.add(material_index)
            elif kind == 'inner':
                inner_mats.add(material_index)
            elif kind == 'clothing':
                cloth_mats.add(material_index)
            elif kind == 'overlay':
                overlay_mats.add(material_index)
            elif kind == 'shoe':
                shoe_mats.add(material_index)
            elif kind == 'accessory':
                accessory_mats.add(material_index)
        for slot in boot_cage_slots(
                mesh, list(shoe_mats), list(accessory_mats)):
            shoe_mats.add(slot)

    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    inner_points = []
    inner_normals = []
    inner_shell_mats = inner_sheer_mats | inner_mats
    if inner_shell_mats:
        for tri in visible_loop_tris:
            if tri.material_index not in inner_shell_mats:
                continue
            for loop_index, vertex_index in zip(tri.loops, tri.vertices):
                vertex_index = int(vertex_index)
                source_normal = game_normals.get(
                    (tri.material_index, vertex_index),
                    mesh.loops[loop_index].normal)
                normal = normal_to_ply @ source_normal
                if normal.length_squared > 1e-20:
                    normal.normalize()
                else:
                    continue
                inner_points.append(vertex_positions[vertex_index].copy())
                inner_normals.append(normal)
    inner_tree = None
    if inner_points:
        inner_tree = KDTree(len(inner_points))
        for index, point in enumerate(inner_points):
            inner_tree.insert(point, index)
        inner_tree.balance()
    conduct_search = max(diag * 0.02, close_fit_epsilon * 10.0)

    shoe_bvh = None
    shoe_search = 0.0
    if shoe_mats and (inner_sheer_mats or inner_mats or cloth_mats or overlay_mats):
        shoe_faces = [
            tuple(int(index) for index in tri.vertices)
            for tri in visible_loop_tris
            if tri.material_index in shoe_mats
        ]
        if shoe_faces:
            shoe_bvh = BVHTree.FromPolygons(
                [position.copy() for position in vertex_positions], shoe_faces)
            from .close_fit import _scaled_search
            shoe_search = _scaled_search(mesh, list(shoe_mats), 0.12)

    # Geometry offsets belong to a material/position, not to a triangle corner.
    # Per-face boot tests used to give the SAME sock vertex two positions at
    # the boot rim. UV/custom-normal splits must not split geometry either.
    offset_normals = {}
    shell_depths = {}
    for ordinal, tri in enumerate(visible_loop_tris):
        if ordinal in drop_ordinals:
            continue
        mi = tri.material_index
        for li, vi in zip(tri.loops, tri.vertices):
            vi = int(vi)
            key = (mi, position_bytes[vi])
            source_normal = game_normals.get((mi, vi), mesh.loops[li].normal)
            normal = normal_to_ply @ source_normal
            if normal.length_squared > 1e-20:
                normal.normalize()
            offset_normals.setdefault(key, Vector())
            offset_normals[key] += normal
            shell_depths[key] = max(shell_depths.get(key, 0),
                                    shell_by_ordinal.get(ordinal, 0))
    for normal in offset_normals.values():
        if normal.length_squared > 1e-20:
            normal.normalize()
    offset_cache = {}
    shoe_fades = {}

    def layer_offset(material_index, vertex_index):
        nonlocal conducted_faces
        position_key = position_bytes[vertex_index]
        key = (material_index, position_key)
        if key in offset_cache:
            return offset_cache[key]
        normal = offset_normals[key]
        kind = layer_of.get(material_index)
        position = vertex_positions[vertex_index]
        offset = None
        if kind == 'inner_sheer':
            offset = normal * (close_fit_epsilon * 0.25)
        elif kind in {'inner', 'clothing'}:
            amount = 1.0 if kind == 'inner' else 1.35
            offset = normal * (close_fit_epsilon * amount)
            if inner_tree is not None:
                _co, nearest, distance = inner_tree.find(position)
                if nearest is not None and distance is not None and distance < conduct_search:
                    follow = 1.0 - _smoothstep01(distance / conduct_search)
                    conducted = (inner_normals[nearest] * close_fit_epsilon
                                 + normal * (close_fit_epsilon * 0.55))
                    offset = offset.lerp(conducted, follow)
                    conducted_faces += 1
        elif kind == 'overlay':
            offset = normal * close_fit_epsilon
        elif kind == 'shoe' or material_index in shoe_mats:
            offset = normal * (close_fit_epsilon * 1.5)
        if (offset is not None
                and kind in {'inner_sheer', 'inner', 'clothing', 'overlay'}
                and shoe_bvh is not None and shoe_search > 0.0):
            if position_key not in shoe_fades:
                _hit, _normal, _index, distance = shoe_bvh.find_nearest(
                    position, shoe_search)
                # Fade over the outer half of the boot neighborhood. All
                # incident triangles share this value, including PLY parts.
                shoe_fades[position_key] = (1.0 if distance is None else
                    _smoothstep01((distance / shoe_search - 0.5) * 2.0))
            offset *= shoe_fades[position_key]
        depth = shell_depths[key]
        if depth:
            highlight = normal * (shell_epsilon * depth)
            if offset is None or offset.length < highlight.length:
                offset = highlight
        offset_cache[key] = offset
        return offset

    vertex_records = []
    record_positions = []
    vertex_lookup = {}
    tris_by_mat = [[] for _ in mesh.materials]
    removed_faces = 0
    shell_faces = 0
    close_fit_faces = 0
    conducted_faces = 0
    for ordinal, tri in enumerate(visible_loop_tris):
        if ordinal in drop_ordinals:
            removed_faces += 1
            continue
        depth = shell_by_ordinal.get(ordinal, 0)
        kind = layer_of.get(tri.material_index)
        in_boot_cage = tri.material_index in shoe_mats
        if depth:
            shell_faces += 1
        if (kind in {'inner_sheer', 'inner', 'clothing', 'overlay', 'shoe'}
                or in_boot_cage):
            close_fit_faces += 1
        output_triangle = []
        for loop_index, vertex_index in zip(tri.loops, tri.vertices):
            vertex_index = int(vertex_index)
            fallback_normal = mesh.loops[loop_index].normal
            source_normal = game_normals.get(
                (tri.material_index, vertex_index), fallback_normal)
            normal = normal_to_ply @ source_normal
            if normal.length_squared > 1e-20:
                normal.normalize()
            offset = layer_offset(tri.material_index, vertex_index)
            if offset is not None and offset.length_squared > 0.0:
                pos = vertex_positions[vertex_index] + offset
                prefix = bytearray(pack_fff(pos.x, pos.y, pos.z))
                prefix.extend(vertex_prefixes[vertex_index][12:])
                prefix = bytes(prefix)
                out_pos = pos
            else:
                prefix = vertex_prefixes[vertex_index]
                out_pos = vertex_positions[vertex_index]
            if hs2_wrist_sample is not None:
                row = hs2_wrist_sample(tri.material_index, vertex_index, out_pos)
                if row is not None:
                    support = sorted((i for i,value in enumerate(row) if value>0), key=lambda i: (-row[i],i))
                    slots = [slot_by_name[mesh_obj.vertex_groups[int(i)].name] for i in support]
                    slots += [0]*(4-len(slots))
                    prefix = prefix[:12] + pack_f(float(row[support[0]])) + pack_BBBB(*slots)
            uv = uv_layer.data[loop_index].uv
            record = (prefix
                      + pack_fff(normal.x, normal.y, normal.z)
                      + pack_ff(float(uv.x), 1.0 - float(uv.y)))
            if extra_uv is not None:
                second = secondary_uv(mesh, extra_uv, loop_index, tri.material_index)
                record += pack_ff(float(second.x), 1.0 - float(second.y))
            if write_tangents:
                tangent = mesh.loops[loop_index].tangent.copy()
                tangent = normal_to_ply @ tangent
                if tangent.length_squared > 1e-20:
                    tangent.normalize()
                else:
                    tangent = Vector((1.0, 0.0, 0.0))
                sign = float(mesh.loops[loop_index].bitangent_sign)
                if abs(sign) < 1e-6:
                    sign = 1.0
                record = (record
                          + pack_fff(tangent.x, tangent.y, tangent.z)
                          + pack_f(sign))
            output_index = vertex_lookup.get(record)
            if output_index is None:
                output_index = len(vertex_records)
                vertex_lookup[record] = output_index
                vertex_records.append(record)
                record_positions.append(out_pos)
            output_triangle.append(output_index)
        tris_by_mat[tri.material_index].append(tuple(output_triangle))

    if log and (removed_faces or shell_faces or close_fit_faces):
        print('[export] coincident-layer handling: dropped %d pure-duplicate '
              'faces (same diffuse), shelled %d highlight faces (offset %.5f), '
              'close-fit %d faces (eps %.5f), conducted %d outer verts'
              % (removed_faces, shell_faces, shell_epsilon,
                 close_fit_faces, close_fit_epsilon, conducted_faces))

    active_material_indices = _order_game_material_indices(
        mesh, [index for index, triangles in enumerate(tris_by_mat)
               if triangles])
    if log:
        print('[export] mesh parent:', parent_name, '| mesh_to_ply:', mesh_to_ply,
              '| winding:', 'reversed' if reverse_winding else 'reflected-native')
        mode = ('source-split diagnostic' if preserve_source_splits
                else 'compact game')
        print('[export] exact %d-byte records (%s):' % (
              len(vertex_records[0]),
              mode),
              len(mesh.vertices), 'source ->', len(vertex_records), 'output')
        if write_tangents:
            print('[export] bump geometry: stride %d, materials %s'
                  % (len(vertex_records[0]), sorted(bump_mats)))
    if write_tangents:
        try:
            mesh.free_tangents()
        except Exception:
            pass
    return {
        'mesh': mesh,
        'mesh_to_ply': mesh_to_ply,
        'parent_name': parent_name,
        'reverse_winding': reverse_winding,
        'skip_indices': skip_indices,
        'records': vertex_records,
        'positions': record_positions,
        'tris_by_mat': tris_by_mat,
        'active_material_indices': active_material_indices,
        'skin_names': skin_names,
        'bump_mats': sorted(bump_mats),
        'stride': len(vertex_records[0]),
        'uv_count': 2 if extra_uv is not None else 1,
    }


_AUTO_SPLIT_PREFERRED_KW = (
    'hair', 'toufa', '髪', '头发', 'ponytail', 'bang', 'braid',
    'hat', 'helmet', 'ribbon', 'flower', 'ornament', 'accessory',
)
_AUTO_SPLIT_BLOCKED_KW = (
    'face', 'skin', 'body', 'eye', 'mouth', 'tooth', 'teeth', 'tongue',
    'lash', 'brow', 'neck', 'sclera', 'pupil',
)


def _material_record_sets(export_data):
    """Return the exact final-record indices referenced by each material."""
    result = {}
    for material_index in export_data['active_material_indices']:
        used = set()
        for triangle in export_data['tris_by_mat'][material_index]:
            used.update(triangle)
        result[material_index] = used
    return result


def _single_bone_for_record_set(records, record_indices, mesh_obj):
    """Return the sole normalized skin bone used by all compact records."""
    slot = None
    one = pack_f(1.0)
    for record_index in record_indices:
        record = records[record_index]
        if len(record) != 40 or record[12:16] != one:
            return None
        slots = record[16:20]
        if not slots[0] or any(slots[1:]):
            return None
        if slot is None:
            slot = slots[0]
        elif slot != slots[0]:
            return None
    if slot is None:
        return None
    skin_names = _export_skin_names(mesh_obj)
    group_index = int(slot) - 1
    if not 0 <= group_index < len(skin_names):
        return None
    return skin_names[group_index]


def _auto_split_material_priority(material, record_count):
    semantic = str(material.get(
        'mowas2_material_semantic_name', material.name)).casefold()
    preferred = 0 if any(key.casefold() in semantic
                         for key in _AUTO_SPLIT_PREFERRED_KW) else 1
    return preferred, -int(record_count), semantic


def _auto_split_mdl_content(arm_obj):
    mdl_path = str(arm_obj.get('gem2_mdl_path') or '') if arm_obj else ''
    if not mdl_path or not os.path.isfile(mdl_path):
        mdl_path = GOH_DEFAULT_MDL
    if not mdl_path or not os.path.isfile(mdl_path):
        return None
    from .mdl_resources import read_resource_text
    return read_resource_text(mdl_path)


def _plan_game_auto_split_single_bone_legacy(
        mesh_obj, arm_obj, skip_mats=None, log=False, mdl_content=None):
    """Plan one lossless skinned material partition for an over-limit human.

    Only materials whose final compact records all normalize to the same single
    animation bone are eligible. The selected records remain stride-40 skinned
    data and are referenced by a second direct VolumeView on the existing mesh
    parent, matching working GOH/GFA multipart human assets.
    """
    export_data = _build_game_export_data(
        mesh_obj, arm_obj, skip_mats=skip_mats, log=False)
    records = export_data['records']
    total_records = len(records)
    base = {
        'required': total_records > GAME_VERTEX_LIMIT,
        'available': False,
        'total_records': total_records,
    }
    if total_records <= GAME_VERTEX_LIMIT:
        if log:
            print('[auto-split] not required:', total_records,
                  '<=', GAME_VERTEX_LIMIT)
        return base

    if mdl_content is None:
        mdl_content = _auto_split_mdl_content(arm_obj)
    if not mdl_content:
        if log:
            print('[auto-split] target MDL is unavailable for attachment preflight')
        return base
    mesh_parent_name = str(arm_obj.get('gem2_mesh_parent') or '')
    if not mesh_parent_name:
        if log:
            print('[auto-split] mesh parent metadata is unavailable')
        return base
    try:
        mdl_content = _strip_generated_auto_split_attachments(
            mdl_content, mesh_parent_name)
        _append_additional_direct_volume_view(
            mdl_content, mesh_parent_name, '__auto_split_probe__.ply')
    except (RuntimeError, ValueError) as exc:
        if log:
            print('[auto-split] mesh-parent view preflight failed:', exc)
        return base

    mesh = export_data['mesh']
    record_sets = _material_record_sets(export_data)
    active_indices = list(export_data['active_material_indices'])
    eligible_by_bone = {}
    for material_index in active_indices:
        material = mesh.materials[material_index]
        semantic = str(material.get(
            'mowas2_material_semantic_name', material.name)).casefold()
        if (not any(key.casefold() in semantic
                    for key in _AUTO_SPLIT_PREFERRED_KW)
                and any(key.casefold() in semantic
                        for key in _AUTO_SPLIT_BLOCKED_KW)):
            continue
        bone_name = _single_bone_for_record_set(
            records, record_sets[material_index], mesh_obj)
        if not bone_name or bone_name not in arm_obj.data.bones:
            continue
        eligible_by_bone.setdefault(bone_name, []).append(material_index)

    def build_plan(selected, bone_name):
        selected = set(selected)
        part_records = set()
        body_records = set()
        part_triangles = 0
        body_triangles = 0
        for material_index in active_indices:
            triangles = export_data['tris_by_mat'][material_index]
            if material_index in selected:
                part_records.update(record_sets[material_index])
                part_triangles += len(triangles)
            else:
                body_records.update(record_sets[material_index])
                body_triangles += len(triangles)
        if (not selected or not part_records or not body_records
                or len(part_records) > GAME_VERTEX_LIMIT
                or len(body_records) > GAME_VERTEX_LIMIT):
            return None
        material_indices = sorted(selected)
        return {
            **base,
            'available': True,
            'bone_name': bone_name,
            'material_indices': material_indices,
            'material_names': [mesh.materials[index].name
                               for index in material_indices],
            'body_records': len(body_records),
            'part_records': len(part_records),
            'body_triangles': body_triangles,
            'part_triangles': part_triangles,
        }

    solutions = []
    for bone_name, material_indices in eligible_by_bone.items():
        ordered = sorted(
            material_indices,
            key=lambda index: _auto_split_material_priority(
                mesh.materials[index], len(record_sets[index])))
        attempts = 0
        found_for_bone = False
        # Exact subset search for normal character material counts. A bounded
        # search prevents pathological custom files with hundreds of slots from
        # turning an export into an unbounded combinatorial operation.
        for size in range(1, len(ordered) + 1):
            for selected in combinations(ordered, size):
                attempts += 1
                if attempts > 20000:
                    break
                candidate = build_plan(selected, bone_name)
                if candidate:
                    preferred_count = sum(
                        _auto_split_material_priority(
                            mesh.materials[index], len(record_sets[index]))[0]
                        == 0 for index in selected)
                    score = (
                        size, -preferred_count,
                        -candidate['part_records'],
                        tuple(mesh.materials[index].name.casefold()
                              for index in selected),
                    )
                    solutions.append((score, candidate))
                    found_for_bone = True
            if found_for_bone or attempts > 20000:
                break
        if found_for_bone:
            continue
        # Bounded-search fallback: try prefixes under both the semantic and
        # largest-record orderings before declaring this owner bone unusable.
        fallback_orders = (
            ordered,
            sorted(ordered, key=lambda index: -len(record_sets[index])),
        )
        seen_subsets = set()
        for fallback in fallback_orders:
            selected = []
            for material_index in fallback:
                selected.append(material_index)
                key = tuple(sorted(selected))
                if key in seen_subsets:
                    continue
                seen_subsets.add(key)
                candidate = build_plan(selected, bone_name)
                if candidate:
                    preferred_count = sum(
                        _auto_split_material_priority(
                            mesh.materials[index], len(record_sets[index]))[0]
                        == 0 for index in selected)
                    score = (
                        len(selected), -preferred_count,
                        -candidate['part_records'],
                        tuple(mesh.materials[index].name.casefold()
                              for index in selected),
                    )
                    solutions.append((score, candidate))
                    break

    if not solutions:
        if log:
            print('[auto-split] no safe single-bone material partition for',
                  total_records, 'records')
        return base

    plan = None
    active_names = {
        index: mesh.materials[index].name for index in active_indices
    }
    base_skip_mats = set(skip_mats or ())
    for _score, candidate in sorted(solutions, key=lambda item: item[0]):
        selected_indices = set(candidate['material_indices'])
        selected_names = set(candidate['material_names'])
        body_skip_mats = base_skip_mats | selected_names
        part_skip_mats = base_skip_mats | {
            name for index, name in active_names.items()
            if index not in selected_indices
        }
        body_data = _build_game_export_data(
            mesh_obj, arm_obj, skip_mats=body_skip_mats, log=False)
        part_data = _build_game_export_data(
            mesh_obj, arm_obj, skip_mats=part_skip_mats, log=False)
        body_count = len(body_data['records'])
        part_count = len(part_data['records'])
        if (not body_count or not part_count
                or body_count > GAME_VERTEX_LIMIT
                or part_count > GAME_VERTEX_LIMIT):
            continue
        plan = dict(candidate)
        plan['body_records'] = body_count
        plan['part_records'] = part_count
        plan['body_triangles'] = sum(
            len(body_data['tris_by_mat'][index])
            for index in body_data['active_material_indices'])
        plan['part_triangles'] = sum(
            len(part_data['tris_by_mat'][index])
            for index in part_data['active_material_indices'])
        plan['body_skip_mats'] = sorted(body_skip_mats)
        plan['part_skip_mats'] = sorted(part_skip_mats)
        plan['attachment_bone'] = mesh_parent_name
        break
    if plan is None:
        if log:
            print('[auto-split] candidate skinned output still exceeds the limit')
        return base
    if log:
        print('[auto-split] selected:', plan['material_names'],
              '| owner bone:', plan['bone_name'],
              '| direct views on:', plan['attachment_bone'],
              '| body:', plan['body_records'],
              '| part:', plan['part_records'],
              '| total source:', total_records)
    return plan


def _auto_split_material_role(material):
    """Return the soft placement role for one visible material."""
    semantic = str(material.get(
        'mowas2_material_semantic_name', material.name)).casefold()
    protected_unicode = ('脸', '顔', '目', '眼', '瞳', '肌', '口', '嘴',
                         '牙', '齿', '歯', '舌', '眉', '睫')
    if (any(keyword.casefold() in semantic
            for keyword in _AUTO_SPLIT_BLOCKED_KW)
            or any(keyword in semantic for keyword in protected_unicode)
            or _is_pupil_layer(semantic)
            or _is_sclera_layer(semantic)
            or _is_eye_shadow_layer(semantic)
            or _is_eye_lid_layer(semantic)):
        return 'protected'
    preferred_unicode = ('马尾', '馬尾', '辫', '辮', '发饰', '髮飾',
                         '头饰', '頭飾')
    from .close_fit import is_draw_last_material, layer_kind
    kind = layer_kind(material)
    if kind in ('inner_sheer', 'inner'):
        return 'neutral'
    if is_draw_last_material(material):
        return 'preferred'
    if (any(keyword.casefold() in semantic
            for keyword in _AUTO_SPLIT_PREFERRED_KW)
            or any(keyword in semantic for keyword in preferred_unicode)):
        return 'preferred'
    return 'neutral'


def _make_game_export_part(export_data, assignment):
    """Build one local-index PLY payload from immutable global records.

    ``assignment`` stores ``(source_triangle_ordinal, global_triangle)`` items by
    material. Records are copied byte-for-byte and only their u16 indices are
    remapped. A material may appear in several parts, matching working GOH/GFA
    multipart human assets.
    """
    source_records = export_data['records']
    source_positions = export_data['positions']
    mesh = export_data['mesh']
    ordered_by_material = {}
    used_records = set()
    for material_index, items in assignment.items():
        ordered = sorted(items, key=lambda item: item[0])
        triangles = [tuple(item[1]) for item in ordered]
        if not triangles:
            continue
        ordered_by_material[material_index] = triangles
        for triangle in triangles:
            used_records.update(triangle)
    if not used_records:
        raise RuntimeError('Auto-split produced an empty PLY part')
    global_indices = [index for index in range(len(source_records))
                      if index in used_records]
    local_index = {global_index: index
                   for index, global_index in enumerate(global_indices)}
    tris_by_mat = [[] for _ in mesh.materials]
    for material_index, triangles in ordered_by_material.items():
        tris_by_mat[material_index] = [
            tuple(local_index[index] for index in triangle)
            for triangle in triangles
        ]
    active_indices = _order_game_material_indices(
        mesh, [index for index, triangles in enumerate(tris_by_mat)
               if triangles])
    return {
        'mesh': mesh,
        'mesh_to_ply': export_data['mesh_to_ply'],
        'parent_name': export_data['parent_name'],
        'reverse_winding': bool(export_data.get('reverse_winding', True)),
        'skip_indices': set(export_data.get('skip_indices', ())),
        'records': [source_records[index] for index in global_indices],
        'positions': [source_positions[index] for index in global_indices],
        'tris_by_mat': tris_by_mat,
        'active_material_indices': active_indices,
        'global_record_indices': global_indices,
        'bump_mats': list(export_data.get('bump_mats') or ()),
        'stride': export_data.get('stride', GAME_SKIN_STRIDE),
        'uv_count': export_data.get('uv_count', 1),
    }


def _partition_game_export_data(export_data, limit=GAME_VERTEX_LIMIT):
    """Pack finalized skinned triangles into deterministic u16-safe parts.

    Whole materials are kept together whenever possible. If a material alone is
    too large, its triangles are distributed atomically while retaining their
    stable source order inside every emitted MESH block. Placement uses the
    incremental unique-record cost; protected face/body/eye materials prefer the
    main part and hair/accessories prefer later parts, but those are soft rules.
    """
    records = export_data['records']
    mesh = export_data['mesh']
    active_indices = list(export_data['active_material_indices'])
    if not records or not active_indices:
        raise RuntimeError('Auto-split has no visible finalized geometry')
    if limit < 3 or limit > 0xFFFF:
        raise ValueError('Invalid GEM2 auto-split record limit: %r' % limit)

    material_items = {}
    material_records = {}
    for material_index in active_indices:
        items = [(ordinal, tuple(triangle))
                 for ordinal, triangle in enumerate(
                     export_data['tris_by_mat'][material_index])]
        material_items[material_index] = items
        used = set()
        for _ordinal, triangle in items:
            used.update(triangle)
        material_records[material_index] = used

    role_rank = {'protected': 0, 'neutral': 1, 'preferred': 2}
    roles = {index: _auto_split_material_role(mesh.materials[index])
             for index in active_indices}
    ordered_materials = sorted(
        active_indices,
        key=lambda index: (role_rank[roles[index]],
                           -len(material_records[index]), index))

    def new_part():
        if len(parts) >= 100:
            raise RuntimeError(
                'Auto-split needs more than 100 PLY files; simplify the model')
        part = {'records': set(), 'assignment': {}}
        parts.append(part)
        return len(parts) - 1

    def placement_score(part_index, record_set, role):
        part = parts[part_index]
        added = len(record_set - part['records'])
        new_count = len(part['records']) + added
        if new_count > limit:
            return None
        if role == 'protected':
            role_penalty = 0 if part_index == 0 else 1
        elif role == 'preferred':
            role_penalty = 0 if part_index != 0 else 1
        else:
            role_penalty = 0
        # Reuse existing records before considering bin fullness; this minimizes
        # duplicated boundary records and preserves capacity for connected data.
        return role_penalty, added, limit - new_count, part_index

    def place_items(part_index, material_index, items, record_set):
        part = parts[part_index]
        part['records'].update(record_set)
        part['assignment'].setdefault(material_index, []).extend(items)

    parts = []
    new_part()  # Stable main file.
    for material_index in ordered_materials:
        items = material_items[material_index]
        record_set = material_records[material_index]
        role = roles[material_index]
        if len(record_set) <= limit:
            candidates = []
            for part_index in range(len(parts)):
                score = placement_score(part_index, record_set, role)
                if score is not None:
                    candidates.append((score, part_index))
            if not candidates:
                part_index = new_part()
            else:
                _score, part_index = min(candidates)
            place_items(part_index, material_index, items, record_set)
            continue

        # Oversized single material: fill each candidate part by repeatedly
        # selecting the remaining triangle with the fewest missing records. Four
        # lazy heaps (cost 0..3) are updated through record adjacency, avoiding an
        # O(triangle^2) search while keeping connected/overlapping faces together.
        item_by_ordinal = {ordinal: (ordinal, triangle)
                           for ordinal, triangle in items}
        triangle_records = {
            ordinal: set(triangle) for ordinal, triangle in items
        }
        record_to_ordinals = {}
        for ordinal, record_ids in triangle_records.items():
            for record_id in record_ids:
                record_to_ordinals.setdefault(record_id, []).append(ordinal)
        remaining = set(item_by_ordinal)

        def fill_part(part_index):
            part = parts[part_index]
            missing = {
                ordinal: len(triangle_records[ordinal] - part['records'])
                for ordinal in remaining
            }
            heaps = [[] for _ in range(4)]
            for ordinal, cost in missing.items():
                heapq.heappush(heaps[cost], ordinal)
            placed = 0
            while remaining:
                capacity = limit - len(part['records'])
                chosen = None
                for cost in range(min(3, capacity) + 1):
                    heap = heaps[cost]
                    while heap and (heap[0] not in remaining
                                    or missing.get(heap[0]) != cost):
                        heapq.heappop(heap)
                    if heap:
                        chosen = heapq.heappop(heap)
                        break
                if chosen is None:
                    break
                new_records = triangle_records[chosen] - part['records']
                if len(new_records) > capacity:
                    raise RuntimeError(
                        'Auto-split incremental-cost queue exceeded capacity')
                remaining.remove(chosen)
                part['assignment'].setdefault(material_index, []).append(
                    item_by_ordinal[chosen])
                part['records'].update(new_records)
                placed += 1
                for record_id in new_records:
                    for neighbor in record_to_ordinals.get(record_id, ()):
                        if neighbor not in remaining:
                            continue
                        old_cost = missing[neighbor]
                        if old_cost <= 0:
                            continue
                        new_cost = old_cost - 1
                        missing[neighbor] = new_cost
                        heapq.heappush(heaps[new_cost], neighbor)
            return placed

        if role == 'preferred':
            existing_order = list(range(1, len(parts))) + [0]
        else:
            existing_order = list(range(len(parts)))
        for part_index in existing_order:
            if not remaining:
                break
            fill_part(part_index)
        while remaining:
            part_index = new_part()
            if not fill_part(part_index):
                raise RuntimeError(
                    'Auto-split could not place an atomic triangle')

    parts = [part for part in parts if part['assignment']]
    if not parts:
        raise RuntimeError('Auto-split did not assign any triangles')

    # Prove exact triangle ownership before local index remapping. Ordinals are
    # unique within a material even when duplicate triangles exist geometrically.
    for material_index in active_indices:
        assigned = sorted(
            ordinal
            for part in parts
            for ordinal, _triangle in part['assignment'].get(material_index, ()))
        expected = list(range(len(material_items[material_index])))
        if assigned != expected:
            raise RuntimeError(
                'Auto-split lost or duplicated triangles for material %s'
                % mesh.materials[material_index].name)

    payloads = [_make_game_export_part(export_data, part['assignment'])
                for part in parts]
    for payload in payloads:
        if not payload['records'] or len(payload['records']) > limit:
            raise RuntimeError('Auto-split emitted an invalid record count')
    return payloads


def _plan_game_auto_split(mesh_obj, arm_obj, skip_mats=None, log=False,
                          mdl_content=None, entity_name=None,
                          record_limit=GAME_VERTEX_LIMIT,
                          toon_shader=False, bump_mats=None):
    """Plan lossless GOH multipart PLY output from finalized records."""
    record_limit = int(record_limit)
    if record_limit < 3 or record_limit > GAME_VERTEX_LIMIT:
        raise ValueError('Split record limit must be between 3 and 65535')
    export_data = _build_game_export_data(
        mesh_obj, arm_obj, skip_mats=skip_mats, log=False,
        bump_mats=bump_mats, toon_shader=toon_shader)
    total_records = len(export_data['records'])
    total_triangles = sum(
        len(export_data['tris_by_mat'][index])
        for index in export_data['active_material_indices'])
    base = {
        'required': total_records > record_limit,
        'available': False,
        'record_limit': record_limit,
        'total_records': total_records,
        'total_triangles': total_triangles,
    }
    if total_records <= record_limit:
        if log:
            print('[auto-split] not required:', total_records,
                  '<=', record_limit)
        return base

    if mdl_content is None:
        mdl_content = _auto_split_mdl_content(arm_obj)
    mesh_parent_name = str(arm_obj.get('gem2_mesh_parent') or '')
    if not mdl_content or not mesh_parent_name:
        if log:
            print('[auto-split] target MDL/mesh-parent metadata unavailable')
        return base
    try:
        probe = _strip_generated_auto_split_attachments(
            mdl_content, mesh_parent_name, entity_name=entity_name)
        _append_additional_direct_volume_view(
            probe, mesh_parent_name, '__auto_split_probe__.ply')
    except (RuntimeError, ValueError) as exc:
        if log:
            print('[auto-split] mesh-parent view preflight failed:', exc)
        return base

    payloads = _partition_game_export_data(export_data, limit=record_limit)
    if len(payloads) < 2:
        return base
    summaries = []
    for index, payload in enumerate(payloads):
        triangles = sum(len(payload['tris_by_mat'][material_index])
                        for material_index in payload['active_material_indices'])
        summaries.append({
            'index': index,
            'records': len(payload['records']),
            'triangles': triangles,
            'material_indices': list(payload['active_material_indices']),
            'material_names': [
                payload['mesh'].materials[material_index].name
                for material_index in payload['active_material_indices']],
        })
    written_records = sum(item['records'] for item in summaries)
    plan = {
        **base,
        'available': True,
        'attachment_bone': mesh_parent_name,
        'parts': payloads,
        'part_summaries': summaries,
        'written_records': written_records,
        'duplicated_boundary_records': written_records - total_records,
        # Compatibility fields for existing callers/logs.
        'body_records': summaries[0]['records'],
        'part_records': summaries[1]['records'],
        'body_triangles': summaries[0]['triangles'],
        'part_triangles': summaries[1]['triangles'],
    }
    if sum(item['triangles'] for item in summaries) != total_triangles:
        raise RuntimeError('Auto-split triangle total changed during planning')
    if log:
        print('[auto-split] %d finalized records -> %d direct skin views'
              % (total_records, len(payloads)))
        for summary in summaries:
            print('[auto-split] part %02d: %dv/%dt | %s'
                  % (summary['index'], summary['records'],
                     summary['triangles'], summary['material_names']))
        print('[auto-split] duplicated boundary records:',
              plan['duplicated_boundary_records'])
    return plan


def _bone_world_matrix(arm_obj, bone_name):
    """Return one stored MDL rest bone matrix in Blender world space."""
    raw_mats = arm_obj.get('gem2_world_mats') if arm_obj else None
    try:
        world_mats = json.loads(raw_mats) if isinstance(raw_mats, str) else raw_mats
        rows = world_mats.get(bone_name) if world_mats else None
        if rows:
            matrix = arm_obj.matrix_world @ Matrix(rows)
            if abs(matrix.to_3x3().determinant()) > 1e-8:
                return matrix
    except Exception as exc:
        raise RuntimeError(
            'Invalid stored MDL matrix for split bone %r: %s'
            % (bone_name, exc)) from exc
    raise RuntimeError(
        'Missing usable stored MDL matrix for split bone: ' + bone_name)


def _build_game_rigid_export_data(mesh_obj, arm_obj, material_indices,
                                  bone_name, log=False):
    """Build exact 32-byte position/normal/UV records in one bone's space."""
    mesh = mesh_obj.data
    from .sphere_uv import sphere_uv_layer, secondary_uv
    extra_uv = sphere_uv_layer(mesh)
    mesh.update()
    mesh.calc_loop_triangles()
    selected = {int(index) for index in material_indices}
    if not selected:
        raise RuntimeError('Rigid split export has no selected materials')
    invalid = sorted(index for index in selected
                     if not 0 <= index < len(mesh.materials)
                     or mesh.materials[index] is None)
    if invalid:
        raise RuntimeError('Rigid split export has invalid material slots: '
                           + ', '.join(map(str, invalid)))
    visible_loop_tris = [
        tri for tri in mesh.loop_triangles if tri.material_index in selected
    ]
    if not visible_loop_tris:
        raise RuntimeError('Rigid split export has no triangles')
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        raise RuntimeError(_("mowas2.err.no_uv_layer"))

    game_normals = _build_game_normals(mesh, visible_loop_tris, log=log)
    bone_world = _bone_world_matrix(arm_obj, bone_name)
    mesh_to_ply = bone_world.inverted() @ mesh_obj.matrix_world
    linear_determinant = mesh_to_ply.to_3x3().determinant()
    if abs(linear_determinant) <= 1e-8:
        raise RuntimeError('Rigid split transform is singular: ' + bone_name)
    # GEM's established output reverses Blender winding for a proper transform.
    # A reflected bone-local transform already flips handedness, so reversing it
    # again would invert culling relative to the transformed vertex normals.
    reverse_winding = linear_determinant > 0.0
    normal_to_ply = mesh_to_ply.to_3x3().inverted().transposed()
    vertex_positions = [mesh_to_ply @ vertex.co for vertex in mesh.vertices]
    position_bytes = [pack_fff(pos.x, pos.y, pos.z)
                      for pos in vertex_positions]
    parent_inverse, _parent_name = _mesh_parent_local_inverse(arm_obj)
    mesh_to_skinned_ply = parent_inverse @ mesh_obj.matrix_world
    representative_keys = []
    for vertex in mesh.vertices:
        position = mesh_to_skinned_ply @ vertex.co
        representative_keys.append(pack_fff(position.x, position.y, position.z))
    representative_by_position = {}
    representatives = []
    for vertex_index, key in enumerate(representative_keys):
        representatives.append(
            representative_by_position.setdefault(key, vertex_index))

    records = []
    positions = []
    lookup = {}
    tris_by_mat = [[] for _ in mesh.materials]
    for tri in visible_loop_tris:
        output_triangle = []
        for loop_index, vertex_index in zip(tri.loops, tri.vertices):
            vertex_index = int(vertex_index)
            representative = representatives[vertex_index]
            fallback_normal = mesh.vertices[representative].normal
            source_normal = game_normals.get(
                (tri.material_index, vertex_index), fallback_normal)
            normal = normal_to_ply @ source_normal
            if normal.length_squared > 1e-20:
                normal.normalize()
            uv = uv_layer.data[loop_index].uv
            record = (position_bytes[vertex_index]
                      + pack_fff(normal.x, normal.y, normal.z)
                      + pack_ff(float(uv.x), 1.0 - float(uv.y)))
            if extra_uv is not None:
                second = secondary_uv(mesh, extra_uv, loop_index, tri.material_index)
                record += pack_ff(float(second.x), 1.0 - float(second.y))
            output_index = lookup.get(record)
            if output_index is None:
                output_index = len(records)
                lookup[record] = output_index
                records.append(record)
                positions.append(vertex_positions[vertex_index])
            output_triangle.append(output_index)
        tris_by_mat[tri.material_index].append(tuple(output_triangle))
    active_material_indices = [
        index for index, triangles in enumerate(tris_by_mat) if triangles
    ]
    if log:
        print('[auto-split] rigid bone:', bone_name,
              '| materials:', [mesh.materials[index].name
                               for index in active_material_indices],
              '| records:', len(records),
              '| winding:', 'reversed' if reverse_winding else 'reflected-native')
    return {
        'mesh': mesh,
        'mesh_to_ply': mesh_to_ply,
        'bone_name': bone_name,
        'uv_count': 2 if extra_uv is not None else 1,
        'reverse_winding': reverse_winding,
        'records': records,
        'positions': positions,
        'tris_by_mat': tris_by_mat,
        'active_material_indices': active_material_indices,
    }


def _game_export_vertex_count(mesh_obj, arm_obj, skip_mats=None,
                              preserve_source_splits=False):
    """Return the real single-PLY vertex count without changing mesh topology."""
    return len(_build_game_export_data(
        mesh_obj, arm_obj, skip_mats=skip_mats,
        preserve_source_splits=preserve_source_splits)['records'])


def export_ply_game(filepath, mesh_obj, arm_obj, alpha_mats=None,
                    two_sided_mats=None, skip_mats=None,
                    preserve_source_splits=False, prepared_data=None,
                    bump_mats=None):
    """导出游戏原生 per-vertex ply。

    alpha_mats: 可选 set, 材质名 → 需要 MESH_FLAG_ALPHA(0x0002)。
    two_sided_mats: 显式需要 MESH_FLAG_TWO_SIDED(0x0001) 的材质名集合。
    skip_mats: 默认完全不可见的源材质；其 MESH 块、三角形和孤立顶点均不写。
    preserve_source_splits: 诊断模式；保留完整 split 权重/loop 法线，默认关闭。
    prepared_data: 自动多 PLY 分区生成的冻结记录；只重映射局部 u16 索引，
    不重新计算位置、权重、法线或 UV。
    GFA 人皮默认均为单面；不能全局开启双面，否则眼白内侧背面也会写深度。
    alpha_mats 传 None 时用旧关键字兜底 (_material_needs_alpha_flag)。
    0x0002 位语义经 MOWAS2 13533 个 ply + GOH humanskin 122 个 ply 扫描实证:
    - blend 半透明材质 → 带 0x0002 (2b/meihong/alice flags 0x0C16/0x0C17,
      GOH 66 例 0x0C16);
    - test 镂空材质 → 不带 (GOH 304 例 0x0C15);
    - none → 不带 (0x0C14)。
    """
    if prepared_data is None:
        from .export_orientation import inspect_orientation, messages, oriented_object
        orientation = inspect_orientation(mesh_obj, mesh_obj.data)
        for message in messages(orientation.rows(mesh_obj.name)):
            print('[export]', message)
        with oriented_object(mesh_obj, orientation) as current:
            export_data = _build_game_export_data(
                current, arm_obj, skip_mats=skip_mats, log=True,
                preserve_source_splits=preserve_source_splits,
                bump_mats=bump_mats)
            # Only material slots remain live after the vertex/index build.
            export_data['mesh'] = mesh_obj.data
    else:
        if skip_mats or preserve_source_splits:
            raise ValueError(
                'prepared_data cannot be combined with skip/diagnostic options')
        export_data = prepared_data
        print('[export] writing immutable auto-split payload:',
              len(export_data['records']), 'records')
    mesh = export_data['mesh']
    skip_indices = export_data['skip_indices']
    export_records = export_data['records']
    record_positions = export_data['positions']
    tris_by_mat = export_data['tris_by_mat']
    active_material_indices = export_data['active_material_indices']
    reverse_winding = bool(export_data.get('reverse_winding', True))
    if bump_mats is None:
        bump_mats = set(export_data.get('bump_mats') or ())
    else:
        bump_mats = set(bump_mats)
    stride = (len(export_records[0]) if export_records
              else int(export_data.get('stride') or GAME_SKIN_STRIDE))
    uv_count = int(export_data.get('uv_count', 1))
    if bump_mats and stride != GAME_SKIN_BUMP_STRIDE + (uv_count - 1) * 8:
        bump_mats = set()
    if skip_indices:
        skipped = [mesh.materials[i].name for i in sorted(skip_indices)]
        print('[export] skipped invisible materials:', skipped)
    if len(export_records) > GAME_VERTEX_LIMIT:
        raise RuntimeError(_(
            "mowas2.err.unique_vertex_limit",
            vertices=len(export_records)))

    skin_names = _export_skin_names(mesh_obj)
    skin_name_bytes = []
    for group_name in skin_names:
        try:
            encoded = group_name.encode('ascii')
        except UnicodeEncodeError as exc:
            raise RuntimeError('PLY skin group name is not ASCII: ' + group_name) from exc
        if not encoded or len(encoded) >= 128:
            raise RuntimeError(
                'PLY skin group name must contain 1-127 ASCII bytes: ' + group_name)
        skin_name_bytes.append(encoded)
    if len(skin_name_bytes) > 254:
        raise RuntimeError(
            'PLY full palette supports at most 254 skin groups, found %d'
            % len(skin_name_bytes))
    material_name_bytes = {}
    for material_index in active_material_indices:
        material = mesh.materials[material_index]
        material_name = material.name if material else 'mat%d' % material_index
        try:
            encoded = (material_name + '.mtl').encode('ascii')
        except UnicodeEncodeError as exc:
            raise RuntimeError(
                'PLY material name is not ASCII: ' + material_name) from exc
        if not encoded or len(encoded) >= 128:
            raise RuntimeError(
                'PLY material name must contain at most 123 ASCII bytes: '
                + material_name)
        material_name_bytes[material_index] = encoded

    with open(filepath, 'wb') as f:
        f.write(b'EPLY')
        bb0 = Vector((min(v.x for v in record_positions),
                      min(v.y for v in record_positions),
                      min(v.z for v in record_positions)))
        bb1 = Vector((max(v.x for v in record_positions),
                      max(v.y for v in record_positions),
                      max(v.z for v in record_positions)))
        f.write(b'BNDS')
        f.write(pack_fff(*bb0))
        f.write(pack_fff(*bb1))

        f.write(b'SKIN')
        f.write(pack_I(len(skin_names)))
        for name_bytes in skin_name_bytes:
            f.write(pack_B(len(name_bytes)))
            f.write(name_bytes)

        tri_start = 0
        for mi in active_material_indices:
            mat_tris = tris_by_mat[mi]
            f.write(b'MESH')
            f.write(pack_I(D3DFVF_XYZB2 | D3DFVF_NORMAL | (uv_count << 8)
                           | D3DFVF_LASTBETA_UBYTE4))
            f.write(pack_I(tri_start))
            f.write(pack_I(len(mat_tris)))
            tri_start += len(mat_tris)
            mat_name = mesh.materials[mi].name if mesh.materials[mi] else 'mat%d' % mi
            mesh_flags = (MESH_FLAG_LIGHT | MESH_FLAG_SKINNED
                          | MESH_FLAG_MATERIAL | MESH_FLAG_SUBSKIN)
            if two_sided_mats and mat_name in two_sided_mats:
                mesh_flags |= MESH_FLAG_TWO_SIDED
            if alpha_mats is not None:
                needs_alpha = mat_name in alpha_mats
            else:
                needs_alpha = _material_needs_alpha_flag(mat_name)
            if needs_alpha:
                mesh_flags |= MESH_FLAG_ALPHA
            if bump_mats and mat_name in bump_mats:
                mesh_flags |= MESH_FLAG_BUMP
            f.write(pack_I(mesh_flags))
            mtl_name_bytes = material_name_bytes[mi]
            f.write(pack_B(len(mtl_name_bytes)))
            f.write(mtl_name_bytes)
            # ── 权重索引修复(问题4: 麻花+没脑袋根因) ──
            # 游戏约定: 权重字节 = 该 MESH palette 的槽位(0=无骨),
            # palette 值 = 1 基 SKIN 列表索引。zaomiao/medicgirl/vanilla 均如此
            # (zaomiao: byte4→palette[4]=5→SKIN[4]=foot1r; byte13→basis; byte24→head)。
            # 旧写法把 0 基 SKIN 索引直接当字节 + palette 缺前导 0 → 全错位。
            # 这里写全量 palette(所有骨骼 1 基 + 前导 0), 字节 = group+1, 与 vanilla 同款。
            palette_full = [0] + [u + 1 for u in range(len(skin_names))]
            f.write(pack_B(len(palette_full)))
            f.write(bytes(palette_full))

        f.write(b'VERT')
        f.write(pack_I(len(export_records)))
        f.write(pack_H(stride))
        f.write(b'\x07\x00')
        for record in export_records:
            if len(record) != stride:
                raise RuntimeError(
                    'PLY record length %d does not match stride %d'
                    % (len(record), stride))
            f.write(record)

        f.write(b'INDX')
        f.write(pack_I(sum(len(tris_by_mat[mi])
                           for mi in active_material_indices) * 3))
        for mi in active_material_indices:
            for tri in tris_by_mat[mi]:
                if reverse_winding:
                    f.write(pack_HHH(tri[0], tri[2], tri[1]))
                else:
                    f.write(pack_HHH(tri[0], tri[1], tri[2]))

    written_materials = [mesh.materials[mi].name
                         for mi in active_material_indices]
    written_triangles = sum(len(tris_by_mat[mi])
                            for mi in active_material_indices)
    from .sphere_uv import record_export
    record_export(filepath, mesh, uv_count == 2)
    return {'uv_count': uv_count, 'materials': written_materials,
            'triangles': written_triangles,
            'vertices': len(export_records),
            'indices': written_triangles * 3,
            'skin_names': [name.decode('ascii') for name in skin_name_bytes],
            'record_sha256': hashlib.sha256(
                b''.join(export_records)).hexdigest(),
            'bump_mats': sorted(bump_mats),
            'stride': int(stride)}


def export_ply_game_rigid(filepath, mesh_obj, arm_obj, material_indices,
                          bone_name, alpha_mats=None, two_sided_mats=None):
    """Write a static stride-32 PLY attached directly to an existing MDL bone."""
    export_data = _build_game_rigid_export_data(
        mesh_obj, arm_obj, material_indices, bone_name, log=True)
    mesh = export_data['mesh']
    records = export_data['records']
    positions = export_data['positions']
    tris_by_mat = export_data['tris_by_mat']
    active_material_indices = export_data['active_material_indices']
    reverse_winding = export_data['reverse_winding']
    if len(records) > GAME_VERTEX_LIMIT:
        raise RuntimeError(_(
            "mowas2.err.unique_vertex_limit", vertices=len(records)))

    material_name_bytes = {}
    for material_index in active_material_indices:
        material_name = mesh.materials[material_index].name
        try:
            encoded = (material_name + '.mtl').encode('ascii')
        except UnicodeEncodeError as exc:
            raise RuntimeError(
                'Rigid split material name is not ASCII: ' + material_name) from exc
        if not encoded or len(encoded) >= 128:
            raise RuntimeError(
                'Rigid split material name has invalid length: ' + material_name)
        material_name_bytes[material_index] = encoded

    if positions:
        xs = [position.x for position in positions]
        ys = [position.y for position in positions]
        zs = [position.z for position in positions]
        bounds_min = (min(xs), min(ys), min(zs))
        bounds_max = (max(xs), max(ys), max(zs))
    else:
        bounds_min = bounds_max = (0.0, 0.0, 0.0)

    with open(filepath, 'wb') as handle:
        handle.write(b'EPLY')
        handle.write(b'BNDS')
        handle.write(pack_fff(*bounds_min))
        handle.write(pack_fff(*bounds_max))
        triangle_start = 0
        for material_index in active_material_indices:
            triangles = tris_by_mat[material_index]
            material_name = mesh.materials[material_index].name
            handle.write(b'MESH')
            handle.write(pack_I(D3DFVF_XYZ | D3DFVF_NORMAL | (int(export_data.get("uv_count",1)) << 8)))
            handle.write(pack_I(triangle_start))
            handle.write(pack_I(len(triangles)))
            triangle_start += len(triangles)
            flags = MESH_FLAG_LIGHT | MESH_FLAG_MATERIAL
            if two_sided_mats and material_name in two_sided_mats:
                flags |= MESH_FLAG_TWO_SIDED
            needs_alpha = (material_name in alpha_mats
                           if alpha_mats is not None
                           else _material_needs_alpha_flag(material_name))
            if needs_alpha:
                flags |= MESH_FLAG_ALPHA
            handle.write(pack_I(flags))
            encoded = material_name_bytes[material_index]
            handle.write(pack_B(len(encoded)))
            handle.write(encoded)

        handle.write(b'VERT')
        handle.write(pack_I(len(records)))
        handle.write(pack_H(len(records[0])))
        handle.write(b'\x07\x00')
        for record in records:
            handle.write(record)
        handle.write(b'INDX')
        triangle_count = sum(len(tris_by_mat[index])
                             for index in active_material_indices)
        handle.write(pack_I(triangle_count * 3))
        for material_index in active_material_indices:
            for triangle in tris_by_mat[material_index]:
                if reverse_winding:
                    handle.write(pack_HHH(
                        triangle[0], triangle[2], triangle[1]))
                else:
                    handle.write(pack_HHH(
                        triangle[0], triangle[1], triangle[2]))

    written_materials = [mesh.materials[index].name
                         for index in active_material_indices]
    written_triangles = sum(len(tris_by_mat[index])
                            for index in active_material_indices)
    from .sphere_uv import record_export
    record_export(filepath, mesh, export_data.get('uv_count', 1) == 2)
    return {
        'uv_count': export_data.get('uv_count', 1),
        'materials': written_materials,
        'triangles': written_triangles,
        'vertices': len(records),
        'indices': written_triangles * 3,
        'bone_name': bone_name,
        'winding': 'reversed' if reverse_winding else 'reflected-native',
    }


def _validate_exported_ply_contract(filepath, out_sub, hidden_mats,
                                    alpha_mats, two_sided_mats,
                                    material_semantics, mat_diffuse,
                                    expected_written):
    """Parse the written PLY and verify material, flag and index invariants."""
    with open(filepath, 'rb') as handle:
        data = handle.read()

    def require(condition, message):
        if not condition:
            raise RuntimeError(message + ': ' + filepath)

    p = 0
    require(data[p:p + 4] == b'EPLY', 'Exported PLY has no EPLY header')
    p += 4
    require(data[p:p + 4] == b'BNDS' and p + 28 <= len(data),
            'Exported PLY has no valid BNDS block')
    p += 28
    require(data[p:p + 4] == b'SKIN' and p + 8 <= len(data),
            'Exported PLY has no valid SKIN block')
    p += 4
    bone_count = struct.unpack_from('<I', data, p)[0]
    p += 4
    require(bone_count <= 254, 'Exported PLY has an invalid SKIN count')
    parsed_skin_names = []
    for _index in range(bone_count):
        require(p < len(data), 'Exported PLY has a truncated SKIN name')
        name_len = data[p]
        p += 1
        require(0 < name_len < 128 and p + name_len <= len(data),
                'Exported PLY has an invalid SKIN name')
        try:
            skin_name = data[p:p + name_len].decode('ascii')
        except UnicodeDecodeError as exc:
            raise RuntimeError(
                'Exported PLY has a non-ASCII SKIN name: ' + filepath) from exc
        parsed_skin_names.append(skin_name)
        p += name_len

    rows = []
    while data[p:p + 4] == b'MESH':
        p += 4
        require(p + 17 <= len(data), 'Exported PLY has a truncated MESH')
        fvf, tri_start, tri_count, flags = struct.unpack_from('<IIII', data, p)
        p += 16
        name_len = data[p]
        p += 1
        require(0 < name_len < 128 and p + name_len <= len(data),
                'Exported PLY has an invalid MESH material name')
        try:
            name = data[p:p + name_len].decode('ascii')
        except UnicodeDecodeError as exc:
            raise RuntimeError(
                'Exported PLY has a non-ASCII MESH material: ' + filepath) from exc
        p += name_len
        require(name.endswith('.mtl'),
                'Exported PLY MESH material lacks .mtl')
        require(p < len(data), 'Exported PLY has no MESH palette count')
        palette_count = data[p]
        p += 1
        require(p + palette_count <= len(data),
                'Exported PLY has a truncated MESH palette')
        palette = data[p:p + palette_count]
        expected_palette = bytes(range(bone_count + 1))
        require(palette == expected_palette,
                'Exported PLY MESH palette differs from full 1-based SKIN map')
        p += palette_count
        rows.append({
            'name': name[:-4], 'fvf': fvf, 'tri_start': tri_start,
            'tri_count': tri_count, 'flags': flags,
        })

    vert_pos = p
    require(data[vert_pos:vert_pos + 4] == b'VERT'
            and vert_pos + 12 <= len(data),
            'Exported PLY has no valid VERT block')
    vert_count = struct.unpack_from('<I', data, vert_pos + 4)[0]
    stride = struct.unpack_from('<H', data, vert_pos + 8)[0]
    bump_mats = set(expected_written.get('bump_mats') or ())
    expect_stride = ((GAME_SKIN_BUMP_STRIDE if bump_mats else GAME_SKIN_STRIDE)
                     + (int(expected_written.get('uv_count', 1)) - 1) * 8)
    require(stride == expect_stride
            and data[vert_pos + 10:vert_pos + 12] == b'\x07\x00',
            'Exported PLY has an unexpected VERT layout')
    index_pos = vert_pos + 12 + vert_count * stride
    if index_pos + 8 > len(data) or data[index_pos:index_pos + 4] != b'INDX':
        raise RuntimeError('Exported PLY has no valid INDX block: ' + filepath)
    index_count = struct.unpack_from('<I', data, index_pos + 4)[0]
    index_bytes = index_count * 2
    if index_pos + 8 + index_bytes != len(data):
        raise RuntimeError(
            'Exported PLY INDX byte count does not reach EOF: ' + filepath)
    indices = (struct.unpack_from('<%dH' % index_count, data, index_pos + 8)
               if index_count else ())
    expected_skin_names = expected_written.get('skin_names')
    if (expected_skin_names is not None
            and parsed_skin_names != list(expected_skin_names)):
        raise RuntimeError(
            'Exported PLY SKIN order differs from the writer result')
    expected_record_sha = expected_written.get('record_sha256')
    if expected_record_sha is not None:
        record_bytes = data[vert_pos + 12:index_pos]
        if hashlib.sha256(record_bytes).hexdigest() != expected_record_sha:
            raise RuntimeError(
                'Exported PLY VERT records differ from the immutable payload')

    parsed_materials = [row['name'] for row in rows]
    expected_materials = list(expected_written.get('materials', ()))
    if parsed_materials != expected_materials:
        raise RuntimeError(
            'Exported PLY MESH order differs from the writer result: %r != %r'
            % (parsed_materials, expected_materials))

    expected_start = 0
    expected_fvf = (D3DFVF_XYZB2 | D3DFVF_NORMAL | (int(expected_written.get("uv_count", 1)) << 8)
                    | D3DFVF_LASTBETA_UBYTE4)
    expected_base = (MESH_FLAG_LIGHT | MESH_FLAG_SKINNED
                     | MESH_FLAG_MATERIAL | MESH_FLAG_SUBSKIN)
    hidden_folded = {name.casefold() for name in hidden_mats}
    row_names_folded = set()
    for row in rows:
        name = row['name']
        row_names_folded.add(name.casefold())
        if row['fvf'] != expected_fvf:
            raise RuntimeError(
                'Exported PLY FVF mismatch for %s: 0x%04X != 0x%04X'
                % (name, row['fvf'], expected_fvf))
        if row['tri_start'] != expected_start:
            raise RuntimeError(
                'Exported PLY has a non-contiguous triangle span at ' + name)
        expected_start += row['tri_count']
        if name.casefold() in hidden_folded:
            raise RuntimeError(
                'Static alpha=0 material entered PLY MESH: ' + name)
        mtl_path = os.path.join(out_sub, name + '.mtl')
        if not os.path.isfile(mtl_path):
            raise RuntimeError(
                'Exported PLY references a missing local MTL: ' + mtl_path)
        with open(mtl_path, 'r', encoding='utf-8') as handle:
            mtl_text = handle.read()
        header = re.search(r'\{material\s+([^\s{}]+)', mtl_text, re.IGNORECASE)
        shader = header.group(1).casefold() if header else ''
        if name in bump_mats:
            if shader != 'bump' or not re.search(r'\{bump\s+"', mtl_text,
                                                 re.IGNORECASE):
                raise RuntimeError(
                    'Bump material %s did not export {material bump}: %s'
                    % (name, mtl_path))
        elif shader == 'bump':
            raise RuntimeError(
                'Simple material %s exported as bump: %s' % (name, mtl_path))
        expected_flags = expected_base
        if name in alpha_mats:
            expected_flags |= MESH_FLAG_ALPHA
        if name in two_sided_mats:
            expected_flags |= MESH_FLAG_TWO_SIDED
        if name in bump_mats:
            expected_flags |= MESH_FLAG_BUMP
        if row['flags'] != expected_flags:
            raise RuntimeError(
                'Exported PLY flags mismatch for %s: 0x%04X != 0x%04X'
                % (name, row['flags'], expected_flags))
        semantic = material_semantics.get(name, name)
        diffuse = mat_diffuse.get(name, '')
        if (_is_gfa_pupil_overlay(semantic, diffuse)
                and row['flags'] != (expected_base | MESH_FLAG_ALPHA)):
            raise RuntimeError(
                'Eyes+/eyeblend PLY MESH must be exactly 0x0C16: ' + name)
        if ((_is_sclera_layer(semantic) or _is_eye_lid_layer(semantic))
                and row['flags'] != expected_base):
            raise RuntimeError(
                'Opaque eye PLY MESH must be exactly 0x0C14: ' + name)

    if expected_start != expected_written.get('triangles'):
        raise RuntimeError(
            'Exported PLY triangle total differs from the writer result')
    if vert_count != expected_written.get('vertices'):
        raise RuntimeError(
            'Exported PLY VERT count differs from the writer result')
    if index_count != expected_start * 3:
        raise RuntimeError(
            'Exported PLY INDX count does not match MESH triangles')
    if index_count != expected_written.get('indices'):
        raise RuntimeError(
            'Exported PLY INDX count differs from the writer result')
    if indices and max(indices) >= vert_count:
        raise RuntimeError('Exported PLY contains an out-of-range vertex index')
    if len(set(indices)) != vert_count:
        raise RuntimeError(
            'Exported PLY contains unreferenced VERT records: %d used / %d'
            % (len(set(indices)), vert_count))
    for hidden in hidden_mats:
        if hidden.casefold() in row_names_folded:
            raise RuntimeError(
                'Static alpha=0 material survived PLY validation: ' + hidden)
    print('[ply-contract] meshes=%d triangles=%d vertices=%d indices=%d'
          % (len(rows), expected_start, vert_count, index_count))
    return {'meshes': len(rows), 'triangles': expected_start,
            'vertices': vert_count, 'indices': index_count}


def _validate_exported_rigid_ply_contract(
        filepath, out_sub, alpha_mats, two_sided_mats, expected_written):
    """Verify the static stride-32 contract used by automatic split parts."""
    with open(filepath, 'rb') as handle:
        data = handle.read()

    def require(condition, message):
        if not condition:
            raise RuntimeError(message + ': ' + filepath)

    require(data[:4] == b'EPLY', 'Rigid split PLY has no EPLY header')
    require(data[4:8] == b'BNDS' and len(data) >= 32,
            'Rigid split PLY has no valid BNDS block')
    position = 32
    require(data[position:position + 4] != b'SKIN',
            'Rigid split PLY unexpectedly contains SKIN')
    rows = []
    while data[position:position + 4] == b'MESH':
        position += 4
        require(position + 17 <= len(data),
                'Rigid split PLY has a truncated MESH')
        fvf, triangle_start, triangle_count, flags = struct.unpack_from(
            '<IIII', data, position)
        position += 16
        name_length = data[position]
        position += 1
        require(0 < name_length < 128
                and position + name_length <= len(data),
                'Rigid split PLY has an invalid material name')
        name = data[position:position + name_length].decode('ascii')
        position += name_length
        require(name.endswith('.mtl'),
                'Rigid split PLY material lacks .mtl')
        rows.append({
            'name': name[:-4], 'fvf': fvf,
            'tri_start': triangle_start, 'tri_count': triangle_count,
            'flags': flags,
        })

    require(data[position:position + 4] == b'VERT'
            and position + 12 <= len(data),
            'Rigid split PLY has no valid VERT block')
    vertex_count = struct.unpack_from('<I', data, position + 4)[0]
    stride = struct.unpack_from('<H', data, position + 8)[0]
    require(stride == 32 + (int(expected_written.get('uv_count', 1)) - 1) * 8 and data[position + 10:position + 12] == b'\x07\x00',
            'Rigid split PLY has an unexpected VERT layout')
    index_position = position + 12 + vertex_count * stride
    require(index_position + 8 <= len(data)
            and data[index_position:index_position + 4] == b'INDX',
            'Rigid split PLY has no valid INDX block')
    index_count = struct.unpack_from('<I', data, index_position + 4)[0]
    require(index_position + 8 + index_count * 2 == len(data),
            'Rigid split PLY INDX does not reach EOF')
    indices = (struct.unpack_from('<%dH' % index_count,
                                  data, index_position + 8)
               if index_count else ())

    require([row['name'] for row in rows]
            == list(expected_written.get('materials', ())),
            'Rigid split PLY material order differs from writer result')
    expected_fvf = D3DFVF_XYZ | D3DFVF_NORMAL | (int(expected_written.get("uv_count",1)) << 8)
    expected_start = 0
    for row in rows:
        require(row['fvf'] == expected_fvf,
                'Rigid split PLY has an unexpected FVF')
        require(row['tri_start'] == expected_start,
                'Rigid split PLY has a non-contiguous triangle span')
        expected_start += row['tri_count']
        require(os.path.isfile(os.path.join(
                    out_sub, row['name'] + '.mtl')),
                'Rigid split PLY references a missing MTL')
        expected_flags = MESH_FLAG_LIGHT | MESH_FLAG_MATERIAL
        if row['name'] in alpha_mats:
            expected_flags |= MESH_FLAG_ALPHA
        if row['name'] in two_sided_mats:
            expected_flags |= MESH_FLAG_TWO_SIDED
        require(row['flags'] == expected_flags,
                'Rigid split PLY has unexpected MESH flags')

    require(expected_start == expected_written.get('triangles'),
            'Rigid split PLY triangle count differs from writer result')
    require(vertex_count == expected_written.get('vertices'),
            'Rigid split PLY vertex count differs from writer result')
    require(index_count == expected_written.get('indices')
            == expected_start * 3,
            'Rigid split PLY index count differs from writer result')
    require(not indices or max(indices) < vertex_count,
            'Rigid split PLY contains an out-of-range index')
    require(len(set(indices)) == vertex_count,
            'Rigid split PLY contains unreferenced VERT records')
    print('[ply-contract:rigid] meshes=%d triangles=%d vertices=%d indices=%d'
          % (len(rows), expected_start, vertex_count, index_count))
    return {'meshes': len(rows), 'triangles': expected_start,
            'vertices': vertex_count, 'indices': index_count}


# ═══════════════════════════════════════════════════════════════
#  对齐数学（Umeyama 刚性拟合 + 姿态级旋转）
# ═══════════════════════════════════════════════════════════════
def _wpos(a, n):
    return a.matrix_world @ a.pose.bones[n].head


def _rest_wpos(a, n):
    """Return a bone head in world space from the armature rest skeleton.

    The source PMX armature is deliberately read through ``pose.bones`` while
    alignment is in progress, because its pose is the thing being solved.  The
    generated GOH armature is the immutable reference, though: its target
    joints must come from ``data.bones[].head_local`` so earlier source-side
    pose operations can never move the target landmarks we solve against.
    """
    return a.matrix_world @ a.data.bones[n].head_local


def _rest_wtail(a, n):
    """Return a bone tail in world space from the armature rest skeleton."""
    return a.matrix_world @ a.data.bones[n].tail_local


def _mid(a, names):
    pts = [_wpos(a, n) for n in names if n in a.pose.bones]
    return sum(pts, Vector()) / len(pts) if pts else Vector()


def umeyama_fit(src_pts, tgt_pts):
    import numpy as np
    P = np.array([p.to_tuple() for p in src_pts])
    Q = np.array([q.to_tuple() for q in tgt_pts])
    mp = P.mean(axis=0)
    mq = Q.mean(axis=0)
    Pp = P - mp
    Qq = Q - mq
    cov = Pp.T @ Qq
    U, S, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    var_p = np.sum(Pp ** 2)
    s = np.trace(np.diag(S) @ D) / var_p if var_p > 0 else 1.0
    t = mq - s * (R @ mp)
    return s, R, t


def _set_world_rot(arm, bone, pivot, axis, angle_deg):
    b = arm.pose.bones[bone]
    wm = arm.matrix_world @ b.matrix
    r = Matrix.Rotation(math.radians(angle_deg), 4, axis)
    tt = Matrix.Translation(pivot)
    ti = Matrix.Translation(-pivot)
    b.matrix = arm.matrix_world.inverted() @ (tt @ r @ ti @ wm)
    bpy.context.view_layer.update()


def align_rigid(src, tgt, mesh, root_empty, mirrored, ground_z=GROUND_Z):
    """约束刚性拟合（v2.1，E6 修正）：只绕 Z 轴旋转 + 均匀缩放 + 平移。

    E6 血泪：原 3D Umeyama 的点集全部是左右对称中点（面内无前向信息），
    SVD 的面内旋转自由度退化 → 任意角度（实测把正对 +X 的模型转到 +23.4°，
    眼线 -66.6° 应 -90°）。修正：θ 由「源肩线→目标肩线」显式确定（两骨架
    的 up 都是 +z，无需其他旋转），s/t 用固定 R 的最小二乘，最后用 Eye_L
    与 foot1l 同侧判据消除 180° 歧义（顺带修正朝向符号）。
    """
    import numpy as np

    def wp(arm, n):
        return _rest_wpos(arm, n) if arm is tgt else _wpos(arm, n)

    src_names = ['Leg_L', 'Leg_R', 'Knee_L', 'Knee_R', 'Ankle_L', 'Ankle_R',
                 'Shoulder_L', 'Shoulder_R', 'Neck', 'Head',
                 'UpperBody', 'LowerBody']
    tgt_names = ['foot1l', 'foot1r', 'foot2l', 'foot2r', 'foot3l', 'foot3r',
                 'clavicle_left', 'clavicle_right', 'head', 'head',
                 'ik_leftright', 'body']
    P = [wp(src, n) for n in src_names if n in src.pose.bones]
    Q = [wp(tgt, n) for n in tgt_names[:len(P)]]
    if len(P) < 3:
        raise RuntimeError(_("mowas2.err.align_key_bones_missing",
                             count=len(P)))

    # 1) θ: 水平面内 源肩线 → 目标肩线
    def line_dir(arm, a, b):
        v = wp(arm, b) - wp(arm, a)
        v.z = 0.0
        return v
    sline = line_dir(src, 'Shoulder_L', 'Shoulder_R')
    tline = line_dir(tgt, 'clavicle_left', 'clavicle_right')
    if sline.length > 1e-6 and tline.length > 1e-6:
        ang = math.atan2(sline.cross(tline).z, sline.dot(tline))
    else:
        ang = 0.0
    R = Matrix.Rotation(ang, 4, 'Z')

    # 2) GFA 肩高比整体缩放 (替代 v2.1 的全点集 Umeyama 最小二乘 s)。
    #    2026-08-18 夜 (v12, 全盘 GFA): 用户换 model_better2 测试 "全身尺寸
    #    对不上" —— 根因 = Umeyama 的 s 按全部 12 个点平均算, 模型上身比例
    #    与目标不同时会把上身放大过头 (实测 model_better2 头骨 33.0 vs 目标
    #    30.7, 网格顶 42.5 vs 目标 36.2)。GFA Step2 L528-537 的真相:
    #       OverallScale = GOH_ShoulderHeight / (MMD_ShoulderHeight - 鞋底)
    #   只按【净肩高】定整体等比 → 任何模型的肩/头/身高自动精确对齐。
    #   v13 (2026-08-19) 一分不差修正 (GFA L518/L534 原文):
    #     GOH_Shoulder_Name_List = [Hand1L, Hand1R]  → 目标肩用 hand1l/r 均 z
    #       (原用 clavicle —— clavicle 在肩胛根, 比 GFA 的 hand1 肩点高 0.65,
    #       导致整体偏大); MMD_Shoulder_Name_List = [Arm_R, Arm_L] → 源肩用
    #       Arm 均 z (MMD 骨架 Arm 才是肩关节点; ShoulderC 在锁骨处更高)。
    #   缩放锚定源鞋底 (脚不变, 由第4步贴地微调)。
    try:
        def z(name, arm, fallback):
            if name in arm.pose.bones:
                return wp(arm, name).z
            return fallback
        def zmean(arm, names, fallback):
            vals = [z(n, arm, None) for n in names]
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else fallback
        # 源肩: GFA 用 Arm_L/R (肩关节); 回退 Shoulder_L/R
        src_sh = zmean(src, ('Arm_L', 'Arm_R', 'Shoulder_L', 'Shoulder_R'), 0.0)
        src_floor = min((mesh.matrix_world @ v.co).z for v in mesh.data.vertices)
        # 目标肩: GFA 用 Hand1L/R (GOH 骨架肩点 = hand1l/r); 回退 clavicle
        tgt_sh = zmean(tgt, ('hand1l', 'hand1r', 'clavicle_left', 'clavicle_right'), 0.0)
        tgt_floor = ground_z
        s_gfa = (tgt_sh - tgt_floor) / (src_sh - src_floor) if abs(src_sh - src_floor) > 1e-6 else 1.0
        s_gfa = max(0.3, min(3.0, s_gfa))
        print('[rigid] GFA 肩高比整体缩放: src肩(Arm/Shoulder)-鞋底=%.2f → tgt肩(Hand1)-地面=%.2f → s=%.4f'
              % (src_sh - src_floor, tgt_sh - tgt_floor, s_gfa))
    except Exception:
        s_gfa = None
    if s_gfa is not None:
        s = s_gfa
    else:
        # 回退: 固定 R 下的尺度/平移最小二乘 (旧行为)
        Pn = np.array([(R @ p).to_tuple() for p in P])
        Qn = np.array([q.to_tuple() for q in Q])
        mp = Pn.mean(axis=0)
        mq = Qn.mean(axis=0)
        Pp = Pn - mp
        Qq = Qn - mq
        s = float(np.sum(Pp * Qq) / max(np.sum(Pp * Pp), 1e-12))
        t = mq - s * mp
    # 缩放锚定: 源鞋底点 (R 绕 Z 不影响 z, 锚点 z=src_floor)
    anchor = Vector((0.0, 0.0, src_floor)) if s_gfa is not None else Vector((0.0, 0.0, 0.0))
    # 平移最小二乘 (锚定缩放后): t = mq - s*(R·mp - anchor) - anchor
    Pn = np.array([(R @ p).to_tuple() for p in P])
    Qn = np.array([q.to_tuple() for q in Q])
    mp = Pn.mean(axis=0)
    mq = Qn.mean(axis=0)
    anchored_mp = np.array([mp[0], mp[1], mp[2] - anchor.z * (1 - s)])  # R·mp 减锚后缩放
    # 准确: t = mq - [ s*(R@mp - anchor) + anchor ]
    t = mq - (s * (mp - np.array(anchor.to_tuple()[:3])) + np.array(anchor.to_tuple()[:3]))

    M = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            M[i][j] = R[i][j]
    # M = T(t) @ T(anchor) @ S(s) @ T(-anchor) @ R
    S_inv = Matrix.Translation(-anchor) @ M
    S_core = Matrix.Diagonal((s, s, s, 1.0)) @ S_inv
    S_full = Matrix.Translation(anchor) @ S_core
    root_empty.matrix_world = (
        Matrix.Translation(Vector(t)) @ S_full @ root_empty.matrix_world.copy())
    bpy.context.view_layer.update()

    # 3) 面向符号: Eye_L 应与目标左脚同侧, 否则绕 Z 转 180° (mirror 判据)
    try:
        eye_l = wp(src, 'Eye_L')
        foot_l = wp(tgt, 'foot1l')
        if (eye_l.y > 0) != (foot_l.y > 0):
            rz = Matrix.Rotation(math.pi, 4, 'Z')
            root_empty.matrix_world = rz @ root_empty.matrix_world
            bpy.context.view_layer.update()
    except KeyError:
        pass

    # 4) 贴地：网格脚底 bbox → 目标地面
    wpm = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    dz = ground_z - min(v.z for v in wpm)
    root_empty.location = root_empty.location + Vector((0, 0, dz))
    bpy.context.view_layer.update()


def detect_arm_pose(src):
    """检测源骨架手臂 rest 姿态模式 (帧0 分类, 2026-08-17 晚新增)。

    KK/KKS PMX 基准 = T-pose (手臂水平展开, 现有流程按此调优);
    模之屋/崩坏3/原神等标准 MMD 模型基准常为 A-pose (手臂斜下 ~45°)
    或自然垂手 —— 帧0 不同是标准 MMD 源"手陷身体/手扭"的直接原因
    (实测前鬼坊天狗: 臂向量 (0.67,0.08,-0.74) = 斜下 47°)。
    用左臂 肩→肘 世界向量与水平面夹角分类:
        <20°   → 'tpose'  (现有流程: 直接 align_arms)
        20~65° → 'apose'  (先抬到 T-pose 再走现有流程)
        >65°   → 'relax'  (垂手, 同上)
    缺标准骨名时返回 'tpose' (不干预, 交给 align_arms 硬尝试)。
    返回 (pose, angle_deg)。
    """
    try:
        arm_b = src.data.bones['Arm_L']
        elb_b = src.data.bones['Elbow_L']
    except KeyError:
        return 'tpose', 0.0
    wm = src.matrix_world
    v = (wm @ elb_b.head_local) - (wm @ arm_b.head_local)
    if v.length < 1e-6:
        return 'tpose', 0.0
    v.normalize()
    horiz = math.sqrt(v.x * v.x + v.y * v.y)
    angle = math.degrees(math.atan2(abs(v.z), horiz))  # 与水平面夹角(0=水平)
    if angle < 20:
        return 'tpose', angle
    if angle < 65:
        return 'apose', angle
    return 'relax', angle


def _canonical_tpose_lateral(src):
    """World horizontal axis pointing from the left shoulder to the right one.

    Used as the canonical T-pose arm direction so both arms end up pointing
    straight out to the side instead of keeping whatever forward/backward
    slant the source A-pose happened to have.
    """
    for a, b in (('Shoulder_L', 'Shoulder_R'),
                 ('ShoulderC_L', 'ShoulderC_R'),
                 ('ShoulderP_L', 'ShoulderP_R'),
                 ('Arm_L', 'Arm_R')):
        if a in src.pose.bones and b in src.pose.bones:
            pa = src.matrix_world @ src.pose.bones[a].matrix.translation
            pb = src.matrix_world @ src.pose.bones[b].matrix.translation
            v = pb - pa
            v.z = 0.0
            if v.length > 1e-6:
                return v.normalized()
    return None


def _canonical_tpose_roll(src, lateral):
    """Spin both upper arms about their own axes into the canonical T-pose roll.

    Making the shoulder->wrist vector horizontal is not enough: the minimal
    rotation used for that leaves each arm's *axial roll* (hence the elbow
    bend plane and the shoulder->upper-arm junction) at whatever the source
    A-pose happened to be, and it differs per side because a minimal rotation
    from two slightly different start directions lands on two different rolls.
    KK sources never take this path (they are already T-pose), so the
    downstream align_arms() roll iteration -- tuned on KK T-pose input --
    receives a differently rolled arm.  That is the standard-MMD-only source
    of "upper arm does not meet the shoulder" and the twist at the junction.

    Canonical T-pose roll = the elbow sits in the horizontal plane through the
    shoulder->wrist line, and it does so on the same world side for both arms
    (both elbows break the same way, as in any real T-pose).
    """
    up = Vector((0.0, 0.0, 1.0))

    def wpos(n):
        return src.matrix_world @ src.pose.bones[n].matrix.translation

    rows = []
    for side, arm_n, elb_n, wst_n in (('L', 'Arm_L', 'Elbow_L', 'Wrist_L'),
                                      ('R', 'Arm_R', 'Elbow_R', 'Wrist_R')):
        if not all(n in src.pose.bones for n in (arm_n, elb_n, wst_n)):
            continue
        sh = wpos(arm_n)
        el = wpos(elb_n)
        wr = wpos(wst_n)
        axis = wr - sh
        if axis.length < 1e-6:
            continue
        axis.normalize()
        rel = el - sh
        perp = rel - axis * rel.dot(axis)
        if perp.length < 1e-4:
            continue          # elbow essentially straight: no roll to define
        e1 = up - axis * up.dot(axis)
        if e1.length < 1e-6:
            continue
        e1.normalize()
        e2 = axis.cross(e1)
        rows.append({'side': side, 'bone': arm_n, 'pivot': sh, 'axis': axis,
                     'a': perp.dot(e1), 'b': perp.dot(e2), 'e2': e2,
                     'perp': perp.length})
    if len(rows) < 2:
        return 0
    # One shared world direction for both elbows; the first side defines it.
    want = rows[0]['e2'].copy()
    moved = 0
    for row in rows:
        theta = math.atan2(row['a'], row['b'])
        if row['e2'].dot(want) < 0.0:
            theta += math.pi
        deg = math.degrees(theta)
        while deg > 180.0:
            deg -= 360.0
        while deg < -180.0:
            deg += 360.0
        print('[arm-tpose-roll] %s: bend out-of-plane %.3f (perp %.3f) -> '
              'roll %+.2f deg' % (row['side'], row['a'], row['perp'], deg))
        if abs(deg) < 0.25:
            continue
        _set_world_rot(src, row['bone'], row['pivot'], row['axis'], deg)
        bpy.context.view_layer.update()
        moved += 1
    return moved


@_preserve_pose_context
def lift_arms_to_tpose(src):
    """把 A-pose / 垂手源手臂绕肩关节旋转到真正的 T-pose (帧0 归一化)。

    标准 MMD 帧0 常为 A-pose/垂手; align_arms 的配对/迭代按 KK T-pose 调优,
    非 T-pose 起始会让腕落点错误 (实测标准 MMD 源: 手陷进身体)。
    这里先把 肩→腕 整臂绕肩旋转到水平 (腕抬到肩同高、侧向展开),
    得到近 T-pose 输入, 再复用成熟 align_arms 路径 —— 其他步骤
    (casting/绑定/导出) 全部不变。
    只转肩骨 (Arm_L/R), 肘部残余弯曲交给 align_arms 的 roll 迭代修正。

    2026-09-20 修正（标准分支上臂麻花 / 上臂对不上肩膀）:
    旧实现只把 shoulder->wrist 压到水平, 水平方向沿用源 A-pose 自己的投影。
    于是 (a) 手臂常常不是真的侧向展开, 而是带着源姿势的前/后偏角;
        (b) 最小旋转没有约束绕臂轴的滚转, 左右各滚各的。
    两者叠加后 align_arms 拿到的是一个"假 T-pose", 它按 KK 真 T-pose 调的
    roll 迭代在错误输入上收敛 → 肩/上臂接合区被拧成麻花且左右不对称。
    现在改成: 水平方向取骨架的肩线左右轴 (真侧向), 再把滚转归一到
    "肘落在肩-腕连线的水平面内、左右同向" 这一规范 T-pose 姿态。
    """
    bpy.context.view_layer.objects.active = src
    bpy.ops.object.mode_set(mode='POSE')
    lateral = (_canonical_tpose_lateral(src)
               if STANDARD_MMD_TPOSE_CANONICAL else None)
    for side, arm_n, wrist_n, sx in (('L', 'Arm_L', 'Wrist_L', 1.0),
                                     ('R', 'Arm_R', 'Wrist_R', -1.0)):
        if arm_n not in src.pose.bones or wrist_n not in src.pose.bones:
            continue
        pivot = src.matrix_world @ src.pose.bones[arm_n].matrix.translation
        wv = (src.matrix_world @ src.pose.bones[wrist_n].matrix.translation) - pivot
        if wv.length < 1e-6:
            continue
        if lateral is not None:
            # 真 T-pose: 手臂指向骨架肩线的正侧向 (左臂 -lat, 右臂 +lat)。
            proj = lateral.copy() * (-sx * wv.length)
        else:
            # 目标: 水平且保持长度; 水平方向优先沿用当前投影,
            # 投影太弱(垂手)则强制侧向
            proj = wv.copy()
            proj.z = 0.0
            if proj.length < wv.length * 0.2:
                proj = Vector((sx * wv.length, 0.0, 0.0))
            else:
                proj = proj.normalized() * wv.length
        target = proj
        n = wv.cross(target)
        if n.length < 1e-6:
            continue
        n.normalize()
        ang = math.degrees(math.acos(max(-1.0, min(1.0,
                           wv.normalized().dot(target.normalized())))))
        if abs(ang) < 0.1:
            continue
        _set_world_rot(src, arm_n, pivot, n, ang)
        bpy.context.view_layer.update()
    if lateral is not None and STANDARD_MMD_TPOSE_CANONICAL:
        try:
            _canonical_tpose_roll(src, lateral)
        except Exception as e:
            print('[arm-tpose-roll] skip:', e)
    bpy.ops.object.mode_set(mode='OBJECT')


def _finger_bones(src, finger, side):
    """返回源骨架中某根手指存在的关节骨名列表 (按 指根→指尖 顺序)。

    KK/KKS (cf_* 骨, INTERNAL 字典) 有完整 3 节: IndexFinger1/2/3_L + Thumb0/1/2_L;
    标准 MMD / 崩3 (前鬼坊天狗实测) 只有 2 节: IndexFinger1/2_L + Thumb0/1_L
    (无 Finger3 / Thumb2)。统一降级解析:
      四指: [Finger1, Finger2, Finger3?]  (取存在的, 至少 1 节)
      拇指: [Thumb0, Thumb1, Thumb2?]
    返回存在骨名列表; 一根都没有返回 []。
    """
    base = {'IndexFinger': 'IndexFinger', 'MiddleFinger': 'MiddleFinger',
            'RingFinger': 'RingFinger', 'LittleFinger': 'LittleFinger',
            'Thumb': 'Thumb'}[finger]
    if finger == 'Thumb':
        cands = ['%s0_%s' % (base, side), '%s1_%s' % (base, side),
                 '%s2_%s' % (base, side)]
    else:
        cands = ['%s1_%s' % (base, side), '%s2_%s' % (base, side),
                 '%s3_%s' % (base, side)]
    return [n for n in cands if n in src.pose.bones]


def goh_enlarge_head(src, factor=1.06):
    """按源 Head 骨局部尺度放大头部几何。

    只在 N 面板勾选时执行，围绕 Head head 放大带 Head 权重的网格，
    不改身体、颈根或目标骨架 rest；倍率由面板提供。1.25 并非硬性
    上限（Blender pose scale 无限制，PLY 导出只读顶点位置），
    这里仅保留 0.9~2.0 的合理范围防误输入。
    """
    if 'Head' not in src.pose.bones:
        print('[head] enlarge skip (缺 Head)')
        return 0
    factor = max(0.9, min(2.0, float(factor)))
    if abs(factor - 1.0) < 1e-7:
        return 0
    pb = src.pose.bones['Head']
    pb.scale = Vector((pb.scale.x * factor,
                       pb.scale.y * factor,
                       pb.scale.z * factor))
    bpy.context.view_layer.update()
    print('[head] optional enlarge: Head scale ×%.3f' % factor)
    return 1


def goh_normalize_head(src, tgt):
    """GOH 版 (2026-08-18): 头部大小归一化 + 微调 (GFA Step0.5 + Step2 移植)。

    GFA Step0.5 (NormalizeHeadSize): 源头部大小按参考骨架比例缩放——
      EyeLRRatio = 眼距/身长, EyeNeckRatio = 眼-颈/身长;
      RatioOffset = (EyeLR期望/EyeLR实际 × EyeNeck期望/EyeNeck实际)^0.5
      缩放 Neck 骨。
    GFA 用固定期望常数 (EyeLR 0.041682486 / EyeNeck 0.1070825, 从 GOH
    骨架实测)。注意 GOH 目标骨架 (goh_skin.mdl) **没有 Eye_L/R 骨**
    (只有 head), 无法实时算 tgt 比例 → 直接用 GFA 固定常数 (与 GFA 一致)。
    GFA Step2 头部微调 (GF2): Neck scale ×0.925, Head 沿 neck 方向压缩 ×0.85
      (head_pos = neck_pos + (head_pos - neck_pos) * 0.85)。
    在 freeze 之前、手臂对齐之前调用 (只改源骨架姿态)。
    缺 Eye/Neck 骨时跳过 (标准 MMD 有; 个别模型无眼骨时不影响导出)。
    返回 (ratio_offset, head_scale) 或 None。
    """
    def ww(a, n):
        # The source is actively posed; the generated target is a rest-space
        # landmark skeleton and must remain immutable throughout this solve.
        return _rest_wpos(a, n) if a is tgt else (
            a.matrix_world @ a.pose.bones[n].matrix).translation
    need = ('Eye_L', 'Eye_R', 'Neck', 'Head', 'Ankle_L', 'Ankle_R')
    for n in need:
        if n not in src.pose.bones:
            print('[head] skip (缺 %s)' % n)
            return None
    # 肩骨名兼容: GFA/3dsMax 源是 ShoulderP_L/R, KK/MMD 源是 Shoulder_L/R
    # (标准 MMD 甚至只有 Shoulder_L/R 或 ShoulderC_L/R)。取存在者。
    sh_l = next((n for n in ('ShoulderP_L', 'Shoulder_L', 'ShoulderC_L')
                 if n in src.pose.bones), None)
    sh_r = next((n for n in ('ShoulderP_R', 'Shoulder_R', 'ShoulderC_R')
                 if n in src.pose.bones), None)
    if not sh_l or not sh_r:
        print('[head] skip (缺肩骨 ShoulderP/Shoulder)')
        return None

    # GFA 固定期望比例 (从 GOH 骨架实测, TargetSkeleton 常数)
    EYE_LR_EXPECTED = 0.041682486
    EYE_NECK_EXPECTED = 0.1070825

    def ratios(arm):
        eye_l = ww(arm, 'Eye_L'); eye_r = ww(arm, 'Eye_R')
        neck = ww(arm, 'Neck')
        sh_mid = (ww(arm, sh_l) + ww(arm, sh_r)) / 2.0
        an_mid = (ww(arm, 'Ankle_L') + ww(arm, 'Ankle_R')) / 2.0
        body = sh_mid - an_mid
        bl = body.length
        if bl < 1e-3:
            return None
        eye_lr = (eye_l - eye_r).length / bl
        eye_mid = (eye_l + eye_r) / 2.0
        eye_neck = abs((eye_mid - neck).dot(body.normalized())) / bl
        return eye_lr, eye_neck

    s = ratios(src)
    if not s:
        print('[head] skip (比例计算失败)')
        return None
    s_lr, s_nk = s
    if s_lr < 1e-6 or s_nk < 1e-6:
        print('[head] skip (源比例为零)')
        return None
    ratio = math.sqrt((EYE_LR_EXPECTED / s_lr) * (EYE_NECK_EXPECTED / s_nk))
    print('[head] GFA 头部归一化: 源眼距比 %.4f (期望 %.4f) | 源眼颈比 %.4f (期望 %.4f) | ratio=%.3f'
          % (s_lr, EYE_LR_EXPECTED, s_nk, EYE_NECK_EXPECTED, ratio))

    # Step0.5: 缩放 Neck
    bpy.context.view_layer.objects.active = src
    bpy.ops.object.mode_set(mode='POSE')
    nb = src.pose.bones['Neck']
    nb.scale = nb.scale * ratio
    bpy.context.view_layer.update()

    # Step2 头部微调 (GF2): Neck scale 0.925 + Head 沿 neck 方向 0.85 压缩
    neck = ww(src, 'Neck')
    head = ww(src, 'Head')
    v = head - neck
    # 0.925 颈部缩放 (叠加在归一化 ratio 上)
    nb.scale = nb.scale * 0.925
    # Head 位置压缩: head = neck + v * 0.85
    hb = src.pose.bones['Head']
    wm = src.matrix_world @ hb.matrix
    new_head = neck + v * 0.85
    hb.matrix = src.matrix_world.inverted() @ (
        Matrix.Translation(new_head - head) @ wm)
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode='OBJECT')
    print('[head] GFA 头部微调: Neck ×0.925, Head 压缩 ×0.85 (ratio 总=%.3f)'
          % (ratio * 0.925))
    return ratio, ratio * 0.925


@_preserve_pose_context
def goh_align_fingers(src, tgt, source_mode=None):
    """GOH 版 (2026-08-18 v3): 手指姿态 = GFA AutoRotateFinger 逐字移植。

    不再做多层叠加修复 (方向对齐/世界轴卷曲/顶点重映射互相干扰, 实测把
    手指拉偏)。直接按 GFA Step2 FK 的 AutoRotateFinger:

      GetExpectedRotationAxis (GFA 核心):
        对每节手指骨, 探测绕其【局部轴 X/Y/Z】旋转 ±45° 时, 手指前方
        30 单位点沿「卷曲目标方向」位移最大的局部轴 (GFA 用 Max dummy
        试转; Blender 用 bone.matrix 局部列 + 世界变换等价);
      AutoRotateFinger:
        按探测的局部轴旋转固定角度: 拇指 20°, 四指 25°×系数
        (Index 1.0/Middle 1.3/Ring 1.4/Little 1.375), 末节 ×0.75;
        旋转 = bone.matrix 右乘局部旋转 (绕局部轴, 与世界方向无关);
      GFA 手腕姿态角 (Step2 FK): Wrist_L -35° XY / Wrist_R +35° XY;
        Wrist_L +5° YZ / Wrist_R -5° YZ; 双侧 -15° XZ。

    卷曲目标方向 (RotatingTowardsAxis): GFA 用 Max 世界 -Z (掌心向下)。
    Blender 同样用世界 -Z (手心向下时手指向掌心卷 = 向 -Z 弯)。
    不改骨骼长度/平移 (只旋转), 在 goh_roll_hands 之后、freeze 之前调用。
    """
    from . import goh_hand_profile as hand_profile
    operation_scene = _scene_for_objects(src, tgt)
    profile = _goh_hand_profile(operation_scene)
    scene_objects = (operation_scene.objects
                     if operation_scene is not None else ())
    hand_profile.stamp_source_meshes(src, scene_objects, profile)
    if profile != hand_profile.LEGACY:
        if profile == hand_profile.BALANCED:
            hand_profile.prepare_grip_reference(src, scene_objects)
            report = hand_profile.grip_source_fingers(src)
            src['gem2_goh_hand_pose_report'] = json.dumps(report, sort_keys=True)
            print('[hand-profile] anatomical grip:', report)
        if profile == hand_profile.ANATOMICAL:
            report = hand_profile.curl_source_fingers(src)
            src['gem2_goh_hand_pose_report'] = json.dumps(report, sort_keys=True)
            print('[hand-profile] anatomical curl:', report)
        print('[hand-profile] source finger profile:', profile)
        return

    source_mode = source_mode or detect_source_mode(tgt=tgt, src=src)
    def ww(a, n):
        return (a.matrix_world @ a.pose.bones[n].matrix).translation

    def get_expected_rot_axis(bone_name, curl_target, probe_len=30.0):
        """GFA GetExpectedRotationAxis: 返回局部轴索引 (0/1/2) + 符号,
        绕该局部轴旋转能让骨前方点沿 curl_target 位移最大。"""
        pb = src.pose.bones[bone_name]
        world_m = src.matrix_world @ pb.matrix
        pivot = world_m.translation
        # GFA dummy 的前向是当前骨的局部 +Y；只由 pose matrix
        # 变换一次，不能把 armature-space 的 matrix.col 再乘 world_m。
        front_local = Vector((0.0, 1.0, 0.0))
        front_dir = (world_m.to_3x3() @ front_local).normalized()
        front_pt = pivot + front_dir * probe_len
        best = None
        for ci in range(3):
            local_axis = Vector((0.0, 0.0, 0.0))
            local_axis[ci] = 1.0
            for sign in (1.0, -1.0):
                # 右乘真正的局部轴旋转，与 GFA ApplyRotationOnLocalAxis 相同。
                M = pb.matrix @ Matrix.Rotation(math.radians(45.0 * sign),
                                               4, local_axis)
                new_world = src.matrix_world @ M
                new_dir = (new_world.to_3x3() @ front_local).normalized()
                new_pt = new_world.translation + new_dir * probe_len
                val = (new_pt - front_pt).dot(curl_target)
                if best is None or val > best[0]:
                    best = (val, ci, sign)
        return best

    def auto_rotate_finger(chain, curl_target, ang_deg, last_ratio=0.5):
        """GFA AutoRotateFinger: 对链上每节骨绕探测的局部轴旋转固定角度。
        GFA LastBoneRotationRatio = 0.5 (末节 ×0.5)。
        链为空 (标准 MMD 无 Finger3/Thumb2) 或只有 1 节时静默跳过，
        不会 IndexError。"""
        if not chain:
            return
        for i, bn in enumerate(chain):
            pb = src.pose.bones[bn]
            res = get_expected_rot_axis(bn, curl_target)
            if res is None:
                continue
            _val, ci, sign = res
            a = ang_deg * (last_ratio if i == len(chain) - 1 else 1.0)
            a = sign * min(45.0, abs(a))
            local_axis = Vector((0.0, 0.0, 0.0))
            local_axis[ci] = 1.0
            pb.matrix = pb.matrix @ Matrix.Rotation(math.radians(a), 4,
                                                   local_axis)
            bpy.context.view_layer.update()

    # GFA 卷曲目标: 世界 -Z (Max 坐标, 掌心向下 → 手指向掌心弯)
    curl_target = Vector((0, 0, -1.0))

    # ══ v14e: 补全 GFA 段18 两块未移植操作 (审计确认遗漏) ══
    # GFA Step2 L801-833: 四指每节 (Finger1/2) 绕前臂方向对齐
    #   (AlignBoneRotationOnPlane(finger, LowerArm, XY/YZ)) —— 使手指
    #   起始朝向与前臂一致; L858-898: 指间互对齐中指 (Index/Little/Ring
    #   各节绕 MiddleFinger 的 XY/XZ/YZ) —— 四指朝向与中指一致。
    def align_rot_plane_finger(rot_pair, ref_pair, plane):
        """GFA AlignBoneRotationOnPlane 逐字移植:
        旋转 rot_pair[0] 使 (rot_pair[0]→rot_pair[1]) 平面投影与
        (ref_pair[0]→ref_pair[1]) 平行。绕 rot_pair[0] 自身 head。"""
        if not all(n in src.pose.bones for n in rot_pair):
            return 0
        if not all(n in src.pose.bones for n in ref_pair):
            return 0
        def pa(p1, p2, pl):
            d = p2 - p1
            if pl == 'XY':
                return math.degrees(math.atan2(d.y, d.x))
            if pl == 'YZ':
                return math.degrees(math.atan2(d.z, d.y))
            return math.degrees(math.atan2(d.z, d.x))
        a1 = pa(ww(src, rot_pair[0]), ww(src, rot_pair[1]), plane)
        a2 = pa(ww(src, ref_pair[0]), ww(src, ref_pair[1]), plane)
        ang = a2 - a1
        while ang < -180:
            ang += 360
        while ang > 180:
            ang -= 360
        if abs(ang) < 0.05:
            return 0
        pivot = ww(src, rot_pair[0])
        axis = {'XY': Vector((0, 0, 1.0)), 'YZ': Vector((1.0, 0, 0)),
                'XZ': Vector((0, 1.0, 0))}[plane]
        _set_world_rot(src, rot_pair[0], pivot, axis,
                       ang if plane != 'XZ' else -ang)
        return 1

    # 骨对: 每指 1/2 节 = (Finger1, Finger2) / (Finger2, Finger3)
    def finger_pair(finger, seg, side):
        n1 = '%s%s_%s' % (finger, seg, side)
        n2 = '%s%s_%s' % (finger, str(int(seg) + 1), side)
        return (n1, n2)

    # 前臂参考: MMD_LowerArmLeft = (Elbow_L, Wrist_L)
    for side, lower_arm in (('L', ('Elbow_L', 'Wrist_L')),
                            ('R', ('Elbow_R', 'Wrist_R'))):
        if not all(n in src.pose.bones for n in lower_arm):
            continue
        # ① 手指对齐前臂 (L801-833): 四指 1/2 节, XY+YZ
        for finger in ('IndexFinger', 'MiddleFinger', 'RingFinger',
                       'LittleFinger'):
            for seg in ('1', '2'):
                pair = finger_pair(finger, seg, side)
                if all(n in src.pose.bones for n in pair):
                    align_rot_plane_finger(pair, lower_arm, 'XY')
                    align_rot_plane_finger(pair, lower_arm, 'YZ')
        bpy.context.view_layer.update()
    # ② 指间互对齐中指 (L858-898):
    #   L858-863: 整指 (1→3) vs 中指整指, XY
    #   L865-877: Finger1 vs MiddleFinger1, XZ+YZ
    #   L879-891: Finger2 vs MiddleFinger2, XY+XZ
    #   L893-898: Finger2 vs MiddleFinger2, YZ
    for side in ('L', 'R'):
        mid1 = ('MiddleFinger1_' + side, 'MiddleFinger2_' + side)
        mid2 = ('MiddleFinger2_' + side, 'MiddleFinger3_' + side)
        mid_la = ('MiddleFinger1_' + side, 'MiddleFinger3_' + side)
        for finger in ('IndexFinger', 'RingFinger', 'LittleFinger'):
            # L858-863: (Finger1, Finger3) vs (Mid1, Mid3) XY
            la = ('%s1_%s' % (finger, side), '%s3_%s' % (finger, side))
            align_rot_plane_finger(la, mid_la, 'XY')
            # L865-877: Finger1 vs Mid1, XZ + YZ
            f1 = finger_pair(finger, '1', side)
            align_rot_plane_finger(f1, mid1, 'XZ')
            align_rot_plane_finger(f1, mid1, 'YZ')
            # L879-891: Finger2 vs Mid2, XY + XZ
            f2 = finger_pair(finger, '2', side)
            align_rot_plane_finger(f2, mid2, 'XY')
            align_rot_plane_finger(f2, mid2, 'XZ')
            # L893-898: Finger2 vs Mid2, YZ
            align_rot_plane_finger(f2, mid2, 'YZ')
        bpy.context.view_layer.update()

    for side in ('L', 'R'):
        # GFA AutoRotateFinger 逐字还原: 四指 GOH_FingerRotation=40°
        # (无逐指系数), 拇指 GOH_ThumbRotation=20°, 末节 ×0.5。
        # KK/KKS 直接应用 (已达标)；标准 MMD 只有 2 节手指骨, 统一
        # 40° 在一些模型上会外翻 (Shinku 实测), 由面板开关控制。
        GOH_FINGER_ROT = 40.0
        for finger in ('IndexFinger', 'MiddleFinger', 'RingFinger',
                       'LittleFinger'):
            chain = _finger_bones(src, finger, side)
            if source_mode == 'kk' or _goh_finger_curl(operation_scene):
                auto_rotate_finger(chain, curl_target, GOH_FINGER_ROT,
                                   last_ratio=0.5)
        # 拇指 20° 在 GFA 原文中属于 GF2-only。KK/KKS 保留自身拇指
        # 基准姿态，避免拇指根部被固定角度卷进掌心。
        if source_mode != 'kk' and _goh_finger_curl(operation_scene):
            tchain = _finger_bones(src, 'Thumb', side)
            auto_rotate_finger(tchain, curl_target, 20.0, last_ratio=0.5)

    # ── 手腕姿态角 ──────────────────────────────────────────────
    # GFA Step2 FK 对 GF2 (少女前线) 源模型特调: Wrist ±35° XY / ±5° YZ /
    # -15° XZ。2026-08-18 v3: KK/标准 MMD 源【关掉】—— 实测用户模型
    # 手臂肘角 9.7°/11° vs GOH 原版 6.3°/6.6° (近直线), 这组角度把
    # 手腕/前臂掰弯 → "手臂弯曲的弧线过于明显"。KK 源经 align_arms +
    # goh_roll_hands 后手腕已对齐, 不再需要 GFA 的 GF2 特调。
    # 保留常量供 GF2 类源手动开启 (面板暂不暴露, 改这里即可)。
    GOH_WRIST_POSE = False
    if GOH_WRIST_POSE:
        for side, sx in (('L', 1.0), ('R', -1.0)):
            wb_n = 'Wrist_' + side
            if wb_n not in src.pose.bones:
                continue
            piv_w = src.matrix_world @ src.pose.bones[wb_n].matrix.translation
            # XY: 左 -35° 右 +35°
            _set_world_rot(src, wb_n, piv_w, Vector((0, 0, 1.0)), -35.0 * sx)
            bpy.context.view_layer.update()
            # YZ: 左 +5° 右 -5°
            _set_world_rot(src, wb_n, piv_w, Vector((1.0, 0, 0)), 5.0 * sx)
            bpy.context.view_layer.update()
            # XZ: 双侧 -15°
            _set_world_rot(src, wb_n, piv_w, Vector((0, 1.0, 0)), -15.0)
            bpy.context.view_layer.update()


def goh_shoulder_fix(src):
    """GOH 版 (2026-08-18): 肩部微调 (GFA Step2 "Arm Further Fixing" 移植)。

    GFA (GF2): 左臂 +3° XY +1.25° YZ, 右臂 -1.25° YZ —— 补偿源模型肩部
    与 GOH 骨架的微小夹角差 (让手臂更贴合 GOH rest)。
    在 goh_roll_hands 之后、手指对齐之前调用。
    """
    for side, xy, yz in (('L', 3.0, 1.25), ('R', 0.0, -1.25)):
        an = 'Arm_' + side
        if an not in src.pose.bones:
            continue
        piv = src.matrix_world @ src.pose.bones[an].matrix.translation
        if abs(xy) > 0.1:
            _set_world_rot(src, an, piv, Vector((0, 0, 1.0)), xy)
            bpy.context.view_layer.update()
        if abs(yz) > 0.1:
            _set_world_rot(src, an, piv, Vector((1.0, 0, 0)), yz)
            bpy.context.view_layer.update()


@_preserve_pose_context
def goh_gfa_bone_align(src, tgt, mesh=None, source_mode=None):
    """GOH v13 (2026-08-19): GFA Step2 参考版 L503-764 【主流程全文移植】。

    用户第六轮铁律: "必须把所有操作一分不差复刻到 goh 脚本内, 不允许任何
    新增修改和补充" —— 本函数为 GFA Step2_BoneAlignment.py L503 (下体预
    对齐) 到 L764 (Normalize Hand scale) 的逐段逐字 POSE 层翻译。

    v12.4 只实现了其中三段 (逐骨 Z 重排 / Shoulder Final / Neck+Head),
    本次补齐全部:
      a) OverallScale 用 Hand1 目标肩 (GFA L518/L534, 已改在 align_rigid);
      b) 上身缩放 L586-602 (标准 PMX 只保留躯干高度比例；肩宽由目标肩点
         与冻结肩部几何单独处理，不再把 WidthExtra 传进 root/躯干);
      c) Alignment Y L610-617 (ShoulderP/ShoulderC 均分偏移);
      d) Alignment X L634-639 (根平移 ×0.75, 肩+颈 x 差);
      e) BodyDirectionDiff 整体旋转 L539-547 + 腿上骨反向补偿 L550-551
         + 上身旋转分配 L569-584 (UB2BodyDirectionDiff ×0.5 分配);
      f) 腿 AlignBoneLength L656-667 (上腿 OtherAxisScaleFactor=1/3)
         + LowerLeg 膝高缩放 + 腿重旋转 L669-686 (Leg→目标脚方向);
      g) 手臂 L694-746 —— 差异核对: 现有 align_arms/pose_hands/
         goh_roll_hands + goh_align_bone_lengths 已实现其目标 (方向对齐
         + 长度对齐), 且 GOH_GFA_ARMS=False (v9 实证回滚让手臂弯 bug
         回来) → 不回滚, 该段对齐由现有精修流程承担;
      h) Head Further Fixing L754-760: 交由紧随其后的 goh_normalize_head
         与 Step0.5 合并执行一次，避免 Neck 0.925 / Head 0.85 重复应用;
      另补: L642-643 NormalizeScaleBreakLink (ShoulderC/Neck/上腿),
      L688-692 Normalize Foot (Ankle), L763-764 Normalize Hand (Wrist)。
    手指段 L766-898 (AlignBoneRotationOnPlane 各指节 + AutoRotateFinger)
    由 goh_align_fingers 承担 (GFA AutoRotateFinger 逐字移植)。

    坐标对照 (探针 v13_axis_probe 实测): Blender 世界与 GFA 世界一致
    (up=+Z, 左右=±Y, 前后=±X, 模型 face -X), 平面投影/绕轴旋转可直接
    使用。POSE 层操作均以当前骨世界 head 为 pivot 旋转 / 平移矩阵 /
    局部矩阵右乘缩放, 网格随 Armature modifier 自动形变。

    返回 moved 计数 (兼容调用处)。
    """
    # Resolve settings from the scene that owns the operation objects.  This
    # routine is also called by background/transactional paths where the
    # active Blender scene may be unrelated (or may have been restored), so
    # relying on an implicit ``bpy.context.scene`` here makes the alignment
    # nondeterministic.  The value is used below for the IK width controls.
    operation_scene = _scene_for_objects(src, tgt, mesh)
    source_mode = source_mode or detect_source_mode(tgt=tgt, src=src)
    kk_mode = source_mode == 'kk'
    print('[gfa] source branch:', source_mode)
    # v13 修正 (2026-08-19): mmd_tools 导入 (fix_ik_links=True) 会为腿建
    # IK/LIMIT_ROTATION/TRANSFORM 约束 (实测 Knee_L 有 IK+LIMIT_ROTATION、
    # KneeD_L/AnkleD_L 有 TRANSFORM), pose 矩阵写入被约束解算覆盖 →
    # 所有旋转/平移/缩放失效或歪斜 (v13 实测腿歪 15° 的根因之一)。
    # GFA 在 3dsMax 中无此类约束, 移植前必须先清除全部 pose 约束还原环境。
    try:
        for _pb in src.pose.bones:
            for _c in list(_pb.constraints):
                _pb.constraints.remove(_c)
    except Exception:
        pass
    def ww(a, n):
        # Source points are live pose joints; target points are immutable rest
        # landmarks used as the solve reference.
        return _rest_wpos(a, n) if a is tgt else (
            a.matrix_world @ a.pose.bones[n].matrix).translation
    def has(a, n):
        # 可选 D 链缺失时调用方会传 None；Blender 集合的 contains
        # 对 None/嵌套元组会直接抛 TypeError，统一在探测层短路。
        return isinstance(n, str) and n in a.pose.bones

    # ---- 源链骨名自适应 (KK: Shoulder_L/R; MMD: ShoulderP_L/R) ----
    def first(names):
        for n in names:
            if has(src, n):
                return n
        return None
    B_LEG_L = first(['Leg_L', 'LegD_L'])
    B_LEG_R = first(['Leg_R', 'LegD_R'])
    B_KNEE_L = first(['Knee_L', 'KneeD_L'])
    B_KNEE_R = first(['Knee_R', 'KneeD_R'])
    B_ANK_L = first(['Ankle_L', 'AnkleD_L'])
    B_ANK_R = first(['Ankle_R', 'AnkleD_R'])
    # GFA D 链 (L487-499 原文: MMD_UpperLegDLeft=("LegD_L","KneeD_L") 等)。
    # v13 修正: GFA 对 D 链与主链【同步】执行全部腿操作 (旋转/缩放/归一/
    # 腿重旋转), 漏掉会致 D 链 (含 LegTipEX 足尖) 悬空/陷地 —— 实测
    # LegTipEX z=-5.3 陷地的根因。D 骨不存在 (标准 MMD 源) 时为 None,
    # 各操作内部 has() 检查自动跳过。
    B_LEGD_L = 'LegD_L' if has(src, 'LegD_L') else None
    B_LEGD_R = 'LegD_R' if has(src, 'LegD_R') else None
    B_KNED_L = 'KneeD_L' if has(src, 'KneeD_L') else None
    B_KNED_R = 'KneeD_R' if has(src, 'KneeD_R') else None
    B_ANKD_L = 'AnkleD_L' if has(src, 'AnkleD_L') else None
    B_ANKD_R = 'AnkleD_R' if has(src, 'AnkleD_R') else None
    B_UB = first(['UpperBody'])
    B_UB2 = first(['UpperBody2'])
    # GFA: ShoulderP = 肩胛根 (UpperBody2 子), ShoulderC = 锁骨 (手肩点)。
    # KK 单肩骨: 优先 Shoulder_L 作锁骨角色 (v12.4 已验证 Where it aligns).
    B_SHL = first(['ShoulderP_L', 'Shoulder_L', 'ShoulderSolo_L',
                   'ShoulderC_L', 'Arm_L'])
    B_SHR = first(['ShoulderP_R', 'Shoulder_R', 'ShoulderSolo_R',
                   'ShoulderC_R', 'Arm_R'])
    B_SHC_L = first(['ShoulderC_L', 'Shoulder_L', 'ShoulderSolo_L',
                     'ShoulderP_L', 'Arm_L'])
    B_SHC_R = first(['ShoulderC_R', 'Shoulder_R', 'ShoulderSolo_R',
                     'ShoulderP_R', 'Arm_R'])
    B_NCK = first(['Neck'])
    B_HD = first(['Head'])
    B_ARM_L = first(['Arm_L', 'Shoulder_L', 'ShoulderC_L', 'ShoulderP_L'])
    B_ARM_R = first(['Arm_R', 'Shoulder_R', 'ShoulderC_R', 'ShoulderP_R'])
    if not all([B_LEG_L, B_LEG_R, B_UB, B_UB2, B_SHL, B_SHR,
                 B_SHC_L, B_SHC_R, B_ARM_L, B_ARM_R, B_NCK]):
        print('[gfa] skip (缺源链骨: %s)' % [B_LEG_L, B_LEG_R, B_UB, B_UB2,
                                            B_SHL, B_SHR, B_SHC_L, B_SHC_R,
                                            B_ARM_L, B_ARM_R, B_NCK])
        return 0

    # ---- 目标侧 (GOH 骨架, 去 GFA_MWT_SKE_ 前缀) ----
    def tgt_first(names):
        for n in names:
            if has(tgt, n):
                return n
        return None
    T_HD1L = tgt_first(['hand1l'])
    T_HD1R = tgt_first(['hand1r'])
    T_HD2L = tgt_first(['hand2l'])
    T_HD2R = tgt_first(['hand2r'])
    T_F1L = tgt_first(['foot1l'])
    T_F1R = tgt_first(['foot1r'])
    T_F2L = tgt_first(['foot2l'])
    T_F2R = tgt_first(['foot2r'])
    T_F3L = tgt_first(['foot3l'])
    T_F3R = tgt_first(['foot3r'])
    T_HEAD = tgt_first(['head'])
    if not all([T_HD1L, T_HD1R, T_F1L, T_F1R, T_F2L, T_F2R, T_F3L, T_F3R,
                T_HEAD]):
        print('[gfa] skip (缺目标骨 hand1/foot1-3/head)')
        return 0

    # ---- POSE 层工具 (GFA 操作 → Blender 等价, 以骨 head 为 pivot) ----
    def mean_pos(arm, names):
        pts = [ww(arm, n) for n in names if has(arm, n)]
        if not pts:
            return Vector((0.0, 0.0, 0.0))
        return sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)

    def w_angle(p1, p2, plane):
        """GFA GetProjectedRotationOfPos: p1→p2 在 plane 上的投影角 (0..360)."""
        d = p2 - p1
        if plane == 'XY':
            ang = math.degrees(math.atan2(d.y, d.x))
        elif plane == 'YZ':
            ang = math.degrees(math.atan2(d.z, d.y))
        else:  # XZ
            ang = math.degrees(math.atan2(d.z, d.x))
        return ang + 360 if ang < 0 else ang

    def mean_pos_any(names):
        """GFA 场景级全局名语义: 目标侧端点常混用源骨名 (GFA L544 混用
        MMD_NeckBoneName; L573-574 直接用 MMD_UpperBodyChain[0]/[2] =
        源 Leg/UpperBody2), 名字先在目标骨架查, 找不到回退源骨架取位置."""
        pts = []
        for n in names:
            if has(tgt, n):
                pts.append(ww(tgt, n))
            elif has(src, n):
                pts.append(ww(src, n))
        if not pts:
            return Vector((0.0, 0.0, 0.0))
        return sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)

    def dir_diff(arm_pair_start, arm_pair_end, tgt_pair_start, tgt_pair_end,
                 plane):
        """GFA GetMeanPosDirectionDifferenceOnPlaneProjection (±180)."""
        sv = mean_pos(src, arm_pair_start)
        se = mean_pos(src, arm_pair_end)
        tv = mean_pos_any(tgt_pair_start)
        te = mean_pos_any(tgt_pair_end)
        d = w_angle(te, tv, plane) - w_angle(se, sv, plane)
        while d < -180:
            d += 360
        while d > 180:
            d -= 360
        return d

    def rot_plane(bone, angle, plane, pivot=None):
        """GFA ApplyRotationOnPlane: 绕骨 pivot (默认自身 head) 世界轴旋转.
        XY→绕Z, YZ→绕X, XZ→绕Y(负)。可选 D 链缺失时静默跳过。"""
        if not has(src, bone) or abs(angle) < 1e-7:
            return 0
        if pivot is None:
            pivot = ww(src, bone)
        axis = {'XY': Vector((0, 0, 1.0)), 'YZ': Vector((1.0, 0, 0)),
                'XZ': Vector((0, 1.0, 0))}[plane]
        _set_world_rot(src, bone, pivot, axis, angle if plane != 'XZ' else -angle)
        return 1

    def align_rot_plane(rot_pair, tgt_pair, plane):
        """GFA AlignBoneRotationOnPlane: 旋转 rot_pair[0] 使投影与 tgt 平行."""
        if not all(has(src, n) for n in rot_pair) or \
           not all(has(tgt, n) for n in tgt_pair):
            return 0
        sa = w_angle(ww(src, rot_pair[1]), ww(src, rot_pair[0]), plane)
        ta = w_angle(ww(tgt, tgt_pair[1]), ww(tgt, tgt_pair[0]), plane)
        return rot_plane(rot_pair[0], ta - sa, plane)

    def align_rot_plane_seq(rot_pair, tgt_pair, planes):
        n = 0
        for p in planes:
            n += align_rot_plane(rot_pair, tgt_pair, p)
        return n

    def scale_local_uniform(bone, s):
        """局部等比缩放骨骼 (绕骨局部原点, 子骨/网格跟随). GFA rt.scale 节点.
        v13 修正: 3dsMax rt.scale 绕节点 pivot (骨 head) 缩放, head 位置不动,
        只拉近/推远子骨与网格; Blender 局部矩阵右乘会连局部平移列一起缩放
        → head 被拉向父骨 (h 项实测 Neck z 偏 2.7 的根因)。改用 pose scale
        通道 (Loc 不变 → head 不动, 子骨偏移 ×s), 与 GFA 语义一致。"""
        if abs(s - 1.0) < 1e-7 or not has(src, bone):
            return 0
        pb = src.pose.bones[bone]
        pb.scale = Vector((pb.scale.x * s, pb.scale.y * s, pb.scale.z * s))
        bpy.context.view_layer.update()
        return 1

    def scale_local_y(bone, ratio):
        """局部 Y (骨长轴) 缩放 = GFA ApplyScaleOnLocalAxis MainAxis."""
        if abs(ratio - 1.0) < 1e-7 or not has(src, bone):
            return 0
        pb = src.pose.bones[bone]
        pb.matrix = pb.matrix @ Matrix.Scale(ratio, 4, Vector((0, 1.0, 0)))
        bpy.context.view_layer.update()
        return 1

    def scale_bone(bone, sx, sy, sz, pivot=None):
        """绕 pivot (默认骨世界 head) 做世界轴缩放 (≠ 局部):
        用于 UpperBody 宽度补偿 (世界 Y) 与 LowerLeg 膝高缩放 (世界 Z)."""
        if not has(src, bone):
            return 0
        if abs(sx - 1.0) < 1e-7 and abs(sy - 1.0) < 1e-7 and abs(sz - 1.0) < 1e-7:
            return 0
        pb = src.pose.bones[bone]
        pivot = pivot if pivot is not None else ww(src, bone)
        wm = src.matrix_world @ pb.matrix
        S = Matrix.Diagonal((sx, sy, sz, 1.0)).to_4x4()
        Tp = Matrix.Translation(pivot)
        Ti = Matrix.Translation(-pivot)
        pb.matrix = src.matrix_world.inverted() @ (Tp @ S @ Ti @ wm)
        bpy.context.view_layer.update()
        return 1

    def nudge(bone, d):
        """骨世界平移 (子骨跟随), GFA node.pos += d"""
        if d.length < 1e-7 or not has(src, bone):
            return 0
        pb = src.pose.bones[bone]
        wm = src.matrix_world @ pb.matrix
        pb.matrix = src.matrix_world.inverted() @ (Matrix.Translation(d) @ wm)
        bpy.context.view_layer.update()
        return 1

    def normalize_scale(bone):
        """GFA NormalizeScaleBreakLink: 该骨 scale 归一为等比 (各轴几何平均).
        POSE 层 = b.scale 各分量设为几何平均 (父骨缩放不在此骨内, 无需断链)."""
        if not has(src, bone):
            return 0
        pb = src.pose.bones[bone]
        s = pb.scale
        if abs(s.x) < 1e-9 or abs(s.y) < 1e-9 or abs(s.z) < 1e-9:
            return 0
        g = abs(s.x * s.y * s.z) ** (1.0 / 3.0)
        if abs(s.x - s.y) < 1e-7 and abs(s.y - s.z) < 1e-7:
            return 0
        ns = Vector((math.copysign(g, s.x), math.copysign(g, s.y),
                     math.copysign(g, s.z)))
        pb.scale = ns
        bpy.context.view_layer.update()
        return 1

    def _scale_along(arm, bone, pivot, u, sm, so):
        """绕 pivot, 沿世界方向 u 缩放 sm、垂直方向缩放 so (相似变换).
        GFA ApplyScaleOnLocalAxis 的 3dsMax 骨局部 Y = 骨长轴; Blender 中
        mmd_tools 骨骼 rest head→tail 不沿长轴 (实测 LegD rest 方向=+Z 而
        骨长轴=Leg→Knee=-Z) → 局部 Y 右乘会沿错误方向缩放 → 腿被甩飞。
        此函数按世界骨长轴方向缩放, 与 GFA 语义一致。"""
        u = u.normalized()
        ref = Vector((1.0, 0.0, 0.0)) if abs(u.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        v = ref.cross(u)
        if v.length < 1e-9:
            v = Vector((0.0, 0.0, 1.0)).cross(u)
        v.normalize()
        w = u.cross(v).normalized()
        R = Matrix.Identity(3)
        for i in range(3):
            R[i][0] = u[i]; R[i][1] = v[i]; R[i][2] = w[i]
        D = Matrix.Diagonal((sm, so, so, 1.0)).to_4x4()
        S = R.to_4x4() @ D @ R.to_4x4().inverted()
        pb = arm.pose.bones[bone]
        wm = arm.matrix_world @ pb.matrix
        Tp = Matrix.Translation(pivot)
        Ti = Matrix.Translation(-pivot)
        pb.matrix = arm.matrix_world.inverted() @ (Tp @ S @ Ti @ wm)
        bpy.context.view_layer.update()

    def align_bone_length(s_pair, t_pair, main_axis='Y', factor=0.5):
        """GFA AlignBoneLength: 缩放 s_pair[0] 使骨长 (起点→终点距离) 对齐
        t_pair (目标骨长) × LengthRatioToTarget.
        v13 修正 (最终): Blender pose bone 的局部矩阵/scale 通道对"子骨偏移"
        存在坐标交叉耦合 (实测 scale.y 后子骨 x 也偏移 → 腿方向带偏 15°),
        无法直接沿骨长轴保证方向。改【直接平移子骨头】: 保持起点→终点当前
        方向不变, 把终点 (子骨) 平移到 起点 + 方向 × 目标长度 —— 网格经
        Armature 跟随, 与 GFA"缩放骨长"语义等价 (长度对齐 + 方向保持)。"""
        if not all(has(src, n) for n in s_pair) or \
           not all(has(tgt, n) for n in t_pair):
            return 0
        p0 = ww(src, s_pair[0])
        p1 = ww(src, s_pair[1])
        v1 = p1 - p0
        v2 = ww(tgt, t_pair[1]) - ww(tgt, t_pair[0])
        if v1.length < 1e-9 or v2.length < 1e-9:
            return 0
        new_pos = p0 + v1.normalized() * v2.length
        d = new_pos - p1
        if d.length < 1e-7:
            return 0
        nudge(s_pair[1], d)
        return 1

    if src.hide_get():
        src.hide_set(False)
    src.select_set(True)
    bpy.context.view_layer.objects.active = src
    bpy.ops.object.mode_set(mode='POSE')
    moved = 0

    # ============ 0) 根骨 (GFA MMD_Root) ============
    root_bone = None
    for pb in src.pose.bones:
        if not pb.parent:
            root_bone = pb.name
            break
    if root_bone is None:
        print('[gfa] skip (未找到源根骨)')
        bpy.ops.object.mode_set(mode='OBJECT')
        return 0

    # ============ 1) 腿预旋转 L503-514 (Pre-Overall: Lower Body) ============
    # GFA: 上腿/下腿 L/R (含 D 变体) YZ→XZ 对齐目标腿方向
    for s_pair, t_pair in (
        ((B_LEG_L, B_KNEE_L), (T_F1L, T_F2L)),
        ((B_LEG_R, B_KNEE_R), (T_F1R, T_F2R)),
        ((B_KNEE_L, B_ANK_L), (T_F2L, T_F3L)),
        ((B_KNEE_R, B_ANK_R), (T_F2R, T_F3R)),
        ((B_LEGD_L, B_KNED_L), (T_F1L, T_F2L)),
        ((B_LEGD_R, B_KNED_R), (T_F1R, T_F2R)),
        ((B_KNED_L, B_ANKD_L), (T_F2L, T_F3L)),
        ((B_KNED_R, B_ANKD_R), (T_F2R, T_F3R)),
    ):
        moved += align_rot_plane_seq(s_pair, t_pair, ['YZ', 'XZ'])
    bpy.context.view_layer.update()

    if source_mode == 'mmd':
        # Standard PMX can have independent ControlNode/ParentNode roots.
        # The legacy first-root rotation may affect only controls, while its
        # inverse rotations still bend the real legs/chest/neck. Shoulder-width
        # alignment must not re-pose the source standing pitch.
        src['mowas2_standard_source_pitch_preserved'] = True
        print('[gfa-mmd] preserve source standing pitch; skip GF2 root/chest pitch redistribution')
    else:
        # ============ 2) BodyDirectionDiff 整体旋转 L539-547 ============
        # 源 (脚踝 → 肩+颈) vs 目标 (foot3 → hand1+源颈) 在 XZ 面方向差.
        # 注: GFA 原文 TargetNodeListEnd 混用源 Neck (L544), 照抄.
        body_diff = dir_diff(
            [B_ANK_L, B_ANK_R], [B_ARM_L, B_ARM_R, B_NCK, B_NCK],
            [T_F3L, T_F3R], [T_HD1L, T_HD1R, B_NCK, B_NCK], 'XZ')
        if abs(body_diff) > 0.05:   # <0.05° 视为已对齐 (rigid 已绕 Z 转)
            moved += rot_plane(root_bone, body_diff, 'XZ')
            # L550-551: 上腿反向补偿 (含 D 链, 保持腿接地方向)
            for bn in (B_LEG_L, B_LEG_R, B_LEGD_L, B_LEGD_R):
                moved += rot_plane(bn, -body_diff, 'XZ')
            print('[gfa] BodyDirectionDiff=%.2f° (整体绕Y旋转 + 上腿反向)' % body_diff)
        else:
            print('[gfa] BodyDirectionDiff=%.2f° (<0.05°, rigid 已转, 跳过)'
                  % body_diff)
        bpy.context.view_layer.update()

        # ============ 3) 上身旋转分配 L569-584 ============
        # UB2BodyDirectionDiff = (UpperBody2→ShoulderP) vs (腿→UpperBody2) 在 XZ
        # 面差, ×0.5; UpperBody2 +d, Root -d/2, ShoulderP+Neck -d/2, 上腿 +d/2
        ub2_diff = dir_diff(
            [B_UB2], [B_SHL, B_SHR], [B_LEG_L, B_LEG_R], [B_UB2], 'XZ')
        ub2_diff *= 0.5
        moved += rot_plane(B_UB2, ub2_diff, 'XZ')
        moved += rot_plane(root_bone, -ub2_diff / 2, 'XZ')
        for bn in (B_SHL, B_SHR, B_NCK):
            if has(src, bn):
                moved += rot_plane(bn, -ub2_diff / 2, 'XZ')
        # GFA L583-584 原文含 D 链上腿
        for bn in (B_LEG_L, B_LEG_R, B_LEGD_L, B_LEGD_R):
            moved += rot_plane(bn, ub2_diff / 2, 'XZ')
        bpy.context.view_layer.update()

    # ============ 4) 上身缩放 L586-602 (b 项) ============
    # 原 GFA 将这一段按 GF2 源比例硬编码执行。KK/KKS 的肩宽、胸廓和
    # 上身骨链定义不同，刚性肩高拟合后再按肩宽补一次会把躯干横向拉宽，
    # 并把同一 root 下的脚/脚趾一起放大。KK 分支保留测量结果用于诊断，
    # 但不重复应用 GF2 的 root/width scale；肩点在后续由目标端点对齐。
    goh_ub_h = mean_pos(tgt, [T_HD1L, T_HD1R]).z - mean_pos(tgt, [T_F1L, T_F1R]).z
    mmd_ub_h = mean_pos(src, [B_ARM_L, B_ARM_R]).z - mean_pos(src, [B_LEG_L, B_LEG_R]).z
    h_scale = (goh_ub_h / mmd_ub_h) if abs(mmd_ub_h) > 1e-6 else 1.0
    gsv = mean_pos(tgt, [T_HD1L]) - mean_pos(tgt, [T_HD1R])
    msv = mean_pos(src, [B_SHC_L]) - mean_pos(src, [B_SHC_R])
    w_scale = (gsv.length / msv.length) if msv.length > 1e-6 else 1.0
    width_extra = (w_scale / h_scale) if abs(h_scale) > 1e-6 else 1.0
    # GFA Step2 L595-602 的自动基准。即使 KK 分支跳过 GF2 的整体
    # 躯干缩放，也保留这个几何量供 ik_updown 对应区域按需试调。
    gfa_per_step = (width_extra ** (1.0 / 2.5)
                    if width_extra > 0.0 else 1.0)
    gfa_ik_base = gfa_per_step ** 0.5
    if kk_mode:
        per_step = 1.0
        s_all = 1.0
        print('[gfa-kk] skip GF2 upper-body/shoulder-width rescale: '
              'H=%.3f W=%.3f Extra=%.3f (IK base=%.3f)'
              % (h_scale, w_scale, width_extra, gfa_ik_base))
    else:
        per_step = gfa_per_step
        # Standard PMX has a real four-stage shoulder chain.  Feeding
        # WidthExtra into the root and UpperBody made shoulder width, torso
        # bulk and the lower body share one scale.  The later source-shoulder
        # restore and target shoulder pass already solve the lateral span, so
        # keep this pose-level pass responsible for height only.  This also
        # avoids the non-uniform UpperBody scale being normalized away by
        # align_arms_auto and then partially leaking into the chest.
        s_all = h_scale
        anchor = mean_pos(src, [B_LEG_L, B_LEG_R])
        if root_bone and has(src, root_bone):
            moved += scale_bone(root_bone, s_all, s_all, s_all, pivot=anchor)
        elif B_UB and has(src, B_UB):
            moved += scale_bone(B_UB, s_all, s_all, s_all, pivot=anchor)
        src['mowas2_standard_mmd_torso_scale'] = float(h_scale)
        src['mowas2_standard_mmd_shoulder_width_scale'] = float(per_step)
        src['mowas2_standard_mmd_scale_policy'] = STANDARD_MMD_SHOULDER_SCALE_POLICY
        print('[gfa] 标准PMX上身高度缩放: H=%.3f; 肩宽补偿 %.3f 延后到肩点/冻结几何'
              % (h_scale, per_step))

    # 面板 ik_updown 宽度不再写入骨骼非等比 scale：align_arms_auto 会为
    # 保持手腕 roll 正常而把整条上身链 scale 等比化，旧倍率因而会变成整体
    # 放大而不是横向加宽。v133 在 freeze 后按最终 ik_updown 映射权重只改
    # 横向坐标，这里仅记录意图；GFA 自动基准仍由上面的原生步骤负责。
    user_factor = _goh_ik_updown_multiplier(operation_scene)
    src['goh_ik_updown_scale_factor'] = float(
        1.0 if source_mode == 'mmd' else gfa_ik_base)
    src['mowas2_ik_updown_enabled'] = bool(
        _goh_ik_updown_enabled(operation_scene))
    src['mowas2_ik_updown_multiplier'] = float(user_factor)
    print('[gfa] ik_updown 横向倍率 %.3f 延后到冻结网格应用 '
          '(GFA基准 %.3f)' % (user_factor, gfa_ik_base))
    bpy.context.view_layer.update()

    # ============ 5) 整体位置 L606-608 ============
    # Root.pos += mean(GOH 上腿根=foot1) - mean(源腿根)
    g_full = mean_pos(tgt, [T_F1L, T_F1R])
    m_full = mean_pos(src, [B_LEG_L, B_LEG_R])
    moved += nudge(root_bone, g_full - m_full)
    bpy.context.view_layer.update()

    # ============ 6) Alignment Y L610-617 (c 项) ============
    # LeftShoulderOffset = hand1L.y - ShoulderC_L.y; ShoulderP_L/ShoulderC_L
    # 各 +off/2 (右同)。KK 单肩骨时 B_SHL==B_SHC, 只移一次 off/2.
    for shp, shc, hd in ((B_SHL, B_SHC_L, T_HD1L), (B_SHR, B_SHC_R, T_HD1R)):
        if not has(src, shc) or not has(src, shp):
            continue
        off = ww(tgt, hd).y - ww(src, shc).y
        moved += nudge(shp, Vector((0.0, off / 2.0, 0.0)))
        if shc != shp:
            moved += nudge(shc, Vector((0.0, off / 2.0, 0.0)))
    bpy.context.view_layer.update()

    # ============ 7) Alignment Z L619-632 (逐骨重排, v12.4 逻辑更新) ============
    # BaseZ = 源腿根均 z; Ratio = (GOH 肩(hand1) z - BaseZ)/(源 Arm 肩 z - BaseZ)
    # 对 UpperBody/UpperBody2/ShoulderP/ShoulderC/Arm 逐骨 z 重排 (GFA 列表)
    base_z = (ww(src, B_LEG_L).z + ww(src, B_LEG_R).z) / 2.0
    src_shoulder_z = (ww(src, B_ARM_L).z + ww(src, B_ARM_R).z) / 2.0
    tgt_shoulder_z = (ww(tgt, T_HD1L).z + ww(tgt, T_HD1R).z) / 2.0
    if abs(src_shoulder_z - base_z) < 1e-6:
        print('[gfa] skip (源肩-腿根距离为 0)')
    else:
        ratio = (tgt_shoulder_z - base_z) / (src_shoulder_z - base_z)
        align_bones = []
        # GFA L622 原文: MMD_UpperBodyChain[1:] + ShoulderC + MMD_Shoulder_LR
        # = UpperBody, UpperBody2, ShoulderP, ShoulderC, Arm —— 【不含 Neck】。
        # v12.4 曾加 Neck 进 Z 重排 (自创), v13 已按 GFA 去掉 (Neck 由
        # Shoulder Final 链 + 自身比例自然落位)。
        for bname in (B_UB, B_UB2, B_SHL, B_SHR, B_SHC_L, B_SHC_R,
                      B_ARM_L, B_ARM_R):
            if bname and has(src, bname) and bname not in align_bones:
                align_bones.append(bname)
        for bname in align_bones:
            pb = src.pose.bones[bname]
            cur = ww(src, bname)
            new_z = (cur.z - base_z) * ratio + base_z
            dz = new_z - cur.z
            if abs(dz) < 1e-5:
                continue
            wm = src.matrix_world @ pb.matrix
            pb.matrix = src.matrix_world.inverted() @ (
                Matrix.Translation(Vector((0.0, 0.0, dz))) @ wm)
            moved += 1
        bpy.context.view_layer.update()
        print('[gfa] Alignment Z: ratio=%.3f (源肩 %.2f→目标 %.2f, 腿根 %.2f)'
              % (ratio, src_shoulder_z, tgt_shoulder_z, base_z))

    # ============ 8) Alignment X L634-639 (d 项) ============
    # X_AlignmentRatio=0.75; 肩+颈(×2) x 差 → Root x 平移
    # GFA L636-637: GOH 侧 = Hand1×2 + 【源】Neck×2 (L637 原文混用源骨名)
    x_ratio = 0.75
    mdx = mean_pos(src, [B_ARM_L, B_ARM_R, B_NCK, B_NCK]).x
    gdx = mean_pos_any([T_HD1L, T_HD1R, B_NCK, B_NCK]).x
    moved += nudge(root_bone, Vector(((gdx - mdx) * x_ratio, 0.0, 0.0)))
    bpy.context.view_layer.update()

    # ============ 9) NormalizeScaleBreakLink L642-643 ============
    # GFA 原文: ShoulderC_L/R + Neck + 上腿 L/R + 【D 链上腿】
    for bn in (B_SHC_L, B_SHC_R, B_NCK, B_LEG_L, B_LEG_R,
               B_LEGD_L, B_LEGD_R):
        moved += normalize_scale(bn)
    bpy.context.view_layer.update()

    # ============ 10) Shoulder Final L644-650 ============
    # 源 ShoulderC x 不动, y/z → 目标 hand1 y/z
    for bname, tname in ((B_SHC_L, T_HD1L), (B_SHC_R, T_HD1R)):
        if not bname or not has(src, bname):
            continue
        tp = ww(tgt, tname)
        pb = src.pose.bones[bname]
        cur = ww(src, bname)
        d = Vector((0.0, tp.y - cur.y, tp.z - cur.z))
        if d.length < 1e-5:
            continue
        wm = src.matrix_world @ pb.matrix
        pb.matrix = src.matrix_world.inverted() @ (Matrix.Translation(d) @ wm)
        moved += 1
    bpy.context.view_layer.update()

    # ============ 10.5) 肩链最终对齐 (v14b, GFA 段10 语义在 normalize 后重保) ====
    # GFA 审计 (2026-08-20) 结论: GFA 原文的最终肩对齐 = ShoulderC→hand1 硬置
    # (L644-650), 【不】把 ShoulderP/Shoulder 对齐 clavicle (Clavicle 目标列表
    # 是死变量)。v14 曾新增 ShoulderP→clavicle —— 偏离 GFA, 且父骨移动连带
    # ShoulderC 被推离 hand1 (akq3 实测 ShoulderC z=32.79 vs 目标 28.97)。
    # v14b: 只重保 ShoulderC→hand1 y/z (在 align_arms_auto 的 normalize 之后
    # 由调用方再执行一次, 因为 normalize 上身链 scale 会把段10 的结果推走)。
    # 多级肩骨源 (GF2/MMD: ShoulderP→Shoulder→ShoulderC→Arm) 与 KK 单肩骨
    # (B_SHL==B_SHC) 都只依赖 ShoulderC→hand1, 无操作差异。
    for side, hand_t in (('L', 'hand1l'), ('R', 'hand1r')):
        shc = B_SHC_L if side == 'L' else B_SHC_R
        if not shc or not has(src, shc) or not has(tgt, hand_t):
            continue
        tp = ww(tgt, hand_t)
        cur = ww(src, shc)
        d = Vector((0.0, tp.y - cur.y, tp.z - cur.z))
        if d.length < 1e-4:
            continue
        wm = src.matrix_world @ src.pose.bones[shc].matrix
        src.pose.bones[shc].matrix = (
            src.matrix_world.inverted() @ (Matrix.Translation(d) @ wm))
        moved += 1
    bpy.context.view_layer.update()

    # ============ 11) 腿长对齐 L653-667 (f 项) ============
    # UpperLeg: AlignBoneLength(Leg→Knee vs foot1→foot2, Y, factor=1/3)
    # GFA L656-659 原文含 D 链上腿
    for s_pair, t_pair in (
        ((B_LEG_L, B_KNEE_L), (T_F1L, T_F2L)),
        ((B_LEG_R, B_KNEE_R), (T_F1R, T_F2R)),
        ((B_LEGD_L, B_KNED_L), (T_F1L, T_F2L)),
        ((B_LEGD_R, B_KNED_R), (T_F1R, T_F2R)),
    ):
        moved += align_bone_length(s_pair, t_pair, 'Y', factor=1.0 / 3.0)
    # v13 修正 (KK 源适配): GFA 原文下腿只做膝高比例缩放 (L663-667, 对
    # GF2 源≈恒等), 不做长度对齐 —— KK 源 (model_better2) 下腿比目标短
    # 9.2% → Ankle 悬空 0.78 (实测 Ankle 2.01 vs 目标 foot3 1.24)。
    # 补下腿 AlignBoneLength (Knee→Ankle vs foot2→foot3), 与上腿同语义。
    for s_pair, t_pair in (
        ((B_KNEE_L, B_ANK_L), (T_F2L, T_F3L)),
        ((B_KNEE_R, B_ANK_R), (T_F2R, T_F3R)),
        ((B_KNED_L, B_ANKD_L), (T_F2L, T_F3L)),
        ((B_KNED_R, B_ANKD_R), (T_F2R, T_F3R)),
    ):
        moved += align_bone_length(s_pair, t_pair, 'Y', factor=1.0 / 3.0)
    # LowerLeg 膝高缩放 (GFA L663-667): 源膝高 vs 膝高-鞋底; 世界 Z ×s,
    # X/Y ×s^0.25 —— 腿长度相对地面比例归一 (对齐后应≈1, 无操作)
    # GFA L663 原文: 膝高 = 主链+D 链 4 骨均值; L666 缩放 4 骨
    if mesh is not None:
        try:
            floor_z = min((mesh.matrix_world @ v.co).z for v in mesh.data.vertices)
        except Exception:
            floor_z = None
        if floor_z is not None:
            knee_zs = [ww(src, b).z for b in (B_KNEE_L, B_KNEE_R,
                                              B_KNED_L, B_KNED_R)
                       if b and has(src, b)]
            if knee_zs:
                knee_z = sum(knee_zs) / len(knee_zs)
                denom = knee_z - floor_z
                if abs(denom) > 1e-6:
                    leg_s = knee_z / denom
                    if abs(leg_s - 1.0) > 1e-4:
                        for bn in (B_KNEE_L, B_KNEE_R, B_KNED_L, B_KNED_R):
                            moved += scale_bone(bn, leg_s ** 0.25,
                                                leg_s ** 0.25, leg_s)
    bpy.context.view_layer.update()

    # ============ 12) 腿重旋转 L669-686 (f 项) ============
    # GOH_LegFinal = (Leg, foot3) 目标向量 = 源髋→目标脚踝;
    # 源向量 = (Leg, Ankle); YZ→XZ 对齐。GFA L679-686 原文含 D 链。
    # 【v13 修正】GFA L671-677: GOH_LegFinalLeft = ("Leg_L", foot3L) 的
    # 起点固定是【主链】Leg_L (场景全局名语义), D 链对同样用主链 Leg 作
    # 目标起点; 源向量起点才用各自链 (LegD→AnkleD)。原实现 D 链用
    # s_pair[0]=LegD 作目标起点 → 目标方向算错 → LegD 被多转 32°。
    for s_pair, t_f3, leg_root in (((B_LEG_L, B_ANK_L), T_F3L, B_LEG_L),
                                   ((B_LEG_R, B_ANK_R), T_F3R, B_LEG_R),
                                   ((B_LEGD_L, B_ANKD_L), T_F3L, B_LEG_L),
                                   ((B_LEGD_R, B_ANKD_R), T_F3R, B_LEG_R)):
        if not all(has(src, n) for n in s_pair) or not has(tgt, t_f3):
            continue
        if not leg_root or not has(src, leg_root):
            continue
        # 目标方向 = 目标 foot3 相对【主链源 Leg】 (GFA GOH_LegFinal 首元素)
        ta = w_angle(ww(tgt, t_f3), ww(src, leg_root), 'YZ')
        sa = w_angle(ww(src, s_pair[1]), ww(src, s_pair[0]), 'YZ')
        moved += rot_plane(s_pair[0], ta - sa, 'YZ')
        ta = w_angle(ww(tgt, t_f3), ww(src, leg_root), 'XZ')
        sa = w_angle(ww(src, s_pair[1]), ww(src, s_pair[0]), 'XZ')
        moved += rot_plane(s_pair[0], ta - sa, 'XZ')
    bpy.context.view_layer.update()

    # ============ 13) Normalize Foot Scale L688-692 ============
    # GFA 原文含 AnkleD
    for bn in (B_ANK_L, B_ANK_R, B_ANKD_L, B_ANKD_R):
        moved += normalize_scale(bn)
    bpy.context.view_layer.update()

    # GFA 后续腿部旋转/踝归一化会重新移动 Ankle 子骨。KK/KKS
    # 分支在最终姿态上再收敛一次下腿长度，消除流程顺序造成的关节折痕；
    # 方向保持当前源骨方向，不把髋/膝硬拉到目标坐标。
    if kk_mode:
        for s_pair, t_pair in (
            ((B_KNEE_L, B_ANK_L), (T_F2L, T_F3L)),
            ((B_KNEE_R, B_ANK_R), (T_F2R, T_F3R)),
            ((B_KNED_L, B_ANKD_L), (T_F2L, T_F3L)),
            ((B_KNED_R, B_ANKD_R), (T_F2R, T_F3R)),
        ):
            moved += align_bone_length(s_pair, t_pair, 'Y', factor=1.0)
        bpy.context.view_layer.update()
        print('[gfa-kk] final lower-leg endpoint lengths re-aligned')

    # ============ 14) 手臂 L694-746 (g 项, 差异核对, 不回滚) ============
    # GFA 的上臂/前臂/手链长度语义由 align_arms_auto 在步骤 14
    # 统一收敛；KK 使用世界空间端点，标准 MMD 保留旧兼容分支。
    # ============ 15) Head Further Fixing L754-760 (h 项) ============
    # 标准 MMD 的完整 Step0.5 + Step2 由紧接其后的 goh_normalize_head
    # 统一执行一次。旧代码在这里先做 0.925/0.85，随后又做第二次，导致
    # 头颈和不同权重的眼白/瞳孔层发生额外相对位移。KK 仍保持原比例。
    if kk_mode:
        print('[gfa-kk] skip GF2 fixed head/neck correction')
    else:
        print('[gfa] defer single head/neck correction to goh_normalize_head')
    bpy.context.view_layer.update()

    # ============ 16) Normalize Hand Scale L763-764 ============
    # Wrist_L/R 各自几何平均归一 (GFA NormalizeScaleBreakLinkEvenScale)。
    # 旧实现把左右六个 scale 分量合成一个共同平均值，会把源模型有意的
    # 左右差异抹掉；两侧应分别断开缩放链接。
    wl, wr = 'Wrist_L', 'Wrist_R'
    wrist_scale_details = {}
    if source_mode == 'mmd':
        for bn in (wl, wr):
            if not has(src, bn):
                continue
            pb = src.pose.bones[bn]
            sc = list(pb.scale)
            if not all(abs(x) > 1e-9 and math.isfinite(x) for x in sc):
                wrist_scale_details[bn] = {'skipped': 'degenerate scale'}
                continue
            mult = sc[0] * sc[1] * sc[2]
            g = abs(mult) ** (1.0 / 3.0)
            ns = Vector((math.copysign(g, pb.scale.x),
                         math.copysign(g, pb.scale.y),
                         math.copysign(g, pb.scale.z)))
            changed = (ns - pb.scale).length > 1e-7
            if changed:
                pb.scale = ns
                moved += 1
            wrist_scale_details[bn] = {
                'before': [float(value) for value in sc],
                'after': [float(value) for value in ns],
                'geometric_mean': float(g),
                'changed': bool(changed),
            }
        src['mowas2_wrist_scale_version'] = STANDARD_MMD_WRIST_SCALE_VERSION
        src['mowas2_wrist_scale_policy'] = 'independent_per_side'
        src['mowas2_wrist_scale_details'] = json.dumps(
            wrist_scale_details, sort_keys=True)
    elif has(src, wl) and has(src, wr):
        # Keep the established KK/KKS path unchanged.
        sc = (list(src.pose.bones[wl].scale)
              + list(src.pose.bones[wr].scale))
        if all(abs(x) > 1e-9 for x in sc):
            mult = 1.0
            for x in sc:
                mult *= x
            g = abs(mult) ** (1.0 / 6.0)
            for bn in (wl, wr):
                pb = src.pose.bones[bn]
                ns = Vector((math.copysign(g, pb.scale.x),
                             math.copysign(g, pb.scale.y),
                             math.copysign(g, pb.scale.z)))
                if (ns - pb.scale).length > 1e-7:
                    pb.scale = ns
                    moved += 1
        bpy.context.view_layer.update()

    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode='OBJECT')
    print('[gfa] pose align v13 (L503-764 全文移植): moved %d 项' % moved)
    try:
        if src.get('mowas2_leg_lateral_base'):
            del src['mowas2_leg_lateral_base']
        if source_mode == 'mmd':
            # Standard MMD is narrowed by the final pivot-convergence pass.
            # Applying the legacy pose-level 1.06/1.04 spread first would
            # double-count the same lateral correction and leave the hips and
            # knees visibly splayed.  The panel factors remain available to
            # the reversible frozen-mesh geometry pass.
            print('[gfa] standard MMD: skip legacy leg lateral pose spread')
        else:
            lateral = goh_align_leg_lateral(src, tgt)
            if lateral.get('changed'):
                print('[gfa] leg lateral hip %.3f thigh %.3f: %s'
                      % (lateral.get('hip', 1.0), lateral.get('thigh', 1.0),
                         lateral.get('moved')))
    except Exception as exc:
        print('[gfa] leg lateral skip:', exc)
    return moved


def goh_align_leg_lateral(src, tgt):
    """Scale source hip/knee world Y toward a wider stance; ankles stay put.

    Hip/thigh factors multiply the post-GFA head offset from the body
    midline. 1.0 keeps the GFA result; 1.2 is a visible outward move
    toward GOH foot1/foot2 so the two armatures actually close the gap.
    """
    if src is None or tgt is None or src.type != 'ARMATURE':
        return {'changed': 0, 'reason': 'missing armatures'}
    operation_scene = _scene_for_objects(src, tgt)
    hip_f = _goh_foot1_spacing(operation_scene)
    thigh_f = _goh_thigh_width(operation_scene)
    pairs = (
        ('Leg_L', 'Knee_L', 'Ankle_L'),
        ('Leg_R', 'Knee_R', 'Ankle_R'),
        ('LegD_L', 'KneeD_L', 'AnkleD_L'),
        ('LegD_R', 'KneeD_R', 'AnkleD_R'),
        ('WaistCancel_L', None, None),
        ('WaistCancel_R', None, None),
        ('cf_s_leg_L', None, None),
        ('cf_s_leg_R', None, None),
    )

    def world_head(name):
        return src.matrix_world @ src.pose.bones[name].head

    def move_head(name, target_pos):
        pb = src.pose.bones[name]
        current = world_head(name)
        delta = target_pos - current
        if delta.length < 1e-7:
            return
        world = src.matrix_world @ pb.matrix
        pb.matrix = src.matrix_world.inverted() @ (
            Matrix.Translation(delta) @ world)
        bpy.context.view_layer.update()

    names = [n for trio in pairs for n in trio
             if n and n in src.pose.bones]
    if not names:
        return {'changed': 0, 'reason': 'no KK/MMD leg bones'}
    raw = src.get('mowas2_leg_lateral_base')
    base = {}
    if raw:
        try:
            base = json.loads(raw)
        except Exception:
            base = {}
    if not base:
        for name in names:
            loc = world_head(name)
            base[name] = [float(loc.x), float(loc.y), float(loc.z)]
        src['mowas2_leg_lateral_base'] = json.dumps(base)

    for name, xyz in base.items():
        if name in src.pose.bones:
            move_head(name, Vector(xyz))

    center_y = 0.0
    count = 0
    for name in ('foot1l', 'foot1r'):
        if name in tgt.pose.bones:
            center_y += _rest_wpos(tgt, name).y
            count += 1
    if count:
        center_y /= float(count)

    def tgt_head(name):
        return _rest_wpos(tgt, name)

    targets = {
        'Leg_L': 'foot1l', 'Leg_R': 'foot1r',
        'Knee_L': 'foot2l', 'Knee_R': 'foot2r',
        'LegD_L': 'foot1l', 'LegD_R': 'foot1r',
        'KneeD_L': 'foot2l', 'KneeD_R': 'foot2r',
        'WaistCancel_L': 'foot1l', 'WaistCancel_R': 'foot1r',
        'cf_s_leg_L': 'foot1l', 'cf_s_leg_R': 'foot1r',
    }
    k_hip = max(0.0, min(1.0, hip_f - 1.0))
    k_thigh = max(0.0, min(1.0, thigh_f - 1.0))
    moved = []
    for hip, knee, ankle in pairs:
        if hip in src.pose.bones and hip in base and k_hip > 1e-4:
            goal = tgt_head(targets[hip])
            x0, y0, z0 = base[hip]
            move_head(hip, Vector((
                x0 + (goal.x - x0) * k_hip,
                y0 + (goal.y - y0) * k_hip,
                z0)))
            moved.append(hip)
        if (knee and knee in src.pose.bones and knee in base
                and k_thigh > 1e-4):
            goal = tgt_head(targets[knee])
            x0, y0, z0 = base[knee]
            move_head(knee, Vector((
                x0 + (goal.x - x0) * k_thigh,
                y0 + (goal.y - y0) * k_thigh,
                z0)))
            moved.append(knee)
        if ankle and ankle in src.pose.bones and ankle in base:
            move_head(ankle, Vector(base[ankle]))
    src['mowas2_leg_lateral_hip'] = float(hip_f)
    src['mowas2_leg_lateral_thigh'] = float(thigh_f)
    return {'changed': len(moved), 'moved': moved, 'hip': hip_f, 'thigh': thigh_f}


def goh_anchor_standard_mmd_leg_joints(src, tgt, mirrored=False):
    """Converge standard-MMD leg pivots toward GOH rest landmarks.

    The GFA leg pass aligns directions and segment lengths, while
    ``goh_align_leg_lateral`` applies the legacy visual hip/thigh spread.
    Standard MMD rigs expose the same three-joint chain as GOH, so finish the
    pose solve by translating each pivot in parent-to-child order.  X/Z are
    matched exactly; Y uses ``STANDARD_MMD_LEG_LATERAL_REANCHOR`` because the
    GOH leg spacing is wider than many MMD bodies.  Rotation, scale, and the
    user-facing mesh width controls stay untouched.

    Target landmarks are sampled from the immutable rest skeleton.  Moving a
    parent first lets Blender update the child chain before the child is
    converged, so the hip offset cannot accumulate at the knee/ankle.
    """
    if (src is None or tgt is None or src.type != 'ARMATURE'
            or tgt.type != 'ARMATURE'):
        return {'changed': 0, 'max_error': 0.0,
                'skipped': 'missing armatures'}

    pairs = []
    for side in ('L', 'R'):
        target_side = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        pairs.extend((
            # WaistCancel is the visible MMD hip root parent.  Anchor it
            # before the deform chains so both primary and D legs share one
            # GOH foot1 pivot without a parent gap.
            ('WaistCancel_' + side, 'foot1' + target_side),
            ('Leg_' + side, 'foot1' + target_side),
            ('LegD_' + side, 'foot1' + target_side),
            ('Knee_' + side, 'foot2' + target_side),
            ('KneeD_' + side, 'foot2' + target_side),
            ('Ankle_' + side, 'foot3' + target_side),
            ('AnkleD_' + side, 'foot3' + target_side),
        ))

    def world_pose_head(name):
        return (src.matrix_world @ src.pose.bones[name].matrix).translation

    # Snapshot the post-GFA positions before moving any parent.  Children move
    # when WaistCancel/Leg is translated, so using their live Y would make the
    # lateral blend depend on pair ordering and over-shoot the knee.
    initial_heads = {
        source_name: world_pose_head(source_name)
        for source_name, _target_name in pairs
        if source_name in src.pose.bones
    }
    lateral_factor = max(0.0, min(1.0,
                                   float(STANDARD_MMD_LEG_LATERAL_REANCHOR)))

    def move_head(name, target):
        pb = src.pose.bones[name]
        current = world_pose_head(name)
        delta = target - current
        if delta.length <= 1e-7:
            return 0
        wm = src.matrix_world @ pb.matrix
        pb.matrix = src.matrix_world.inverted() @ (
            Matrix.Translation(delta) @ wm)
        bpy.context.view_layer.update()
        return 1

    changed = 0
    max_error = 0.0
    errors = {}
    for source_name, target_name in pairs:
        if (source_name not in src.pose.bones
                or target_name not in tgt.data.bones):
            continue
        target = _rest_wpos(tgt, target_name).copy()
        # Match GOH in depth/height, but narrow the source toward its own
        # post-GFA lateral position.  Ankle Y remains fully matched because
        # the target and source shoe pivots are already nearly coincident.
        if source_name.startswith(('WaistCancel_', 'Leg_', 'LegD_',
                                   'Knee_', 'KneeD_')):
            initial = initial_heads.get(source_name)
            if initial is not None:
                target.y = initial.y + (target.y - initial.y) * lateral_factor
        changed += move_head(source_name, target)
        error = float((world_pose_head(source_name) - target).length)
        errors[source_name] = error
        max_error = max(max_error, error)

    if changed:
        bpy.context.view_layer.update()
        print('[mmd-leg] GOH pivot anchors (Y blend %.2f): %d joints, max %.6g'
              % (lateral_factor, changed, max_error))
    else:
        errors = {}
    src['mowas2_standard_mmd_leg_anchor'] = bool(changed)
    src['mowas2_standard_mmd_leg_lateral_factor'] = lateral_factor
    result = {'changed': changed, 'max_error': max_error,
              'lateral_factor': lateral_factor, 'errors': errors}
    if not changed:
        result['skipped'] = 'standard MMD leg chain not found'
    return result


def _goh_place_hand_chain_world(src, tgt, mirrored=False, tag='hand'):
    """Hard-place source finger joints onto the GOH palm chain in world space.

    Workshop 3799531858 scaled the MiddleFinger2 proxy so the posed hand
    landed on GOH palm3. Doing that with Blender local-Y scale twists MMD
    finger children. Keep the same animation-safe hard alignment by
    translating each finger head around the already-anchored Wrist.
    Wrist itself must already sit on hand_rot1.
    """
    operation_scene = _scene_for_objects(src, tgt)

    def ww(a, n):
        return _rest_wpos(a, n) if a is tgt else _wpos(a, n)

    def wt(a, n):
        return _rest_wtail(a, n) if a is tgt else (
            a.matrix_world @ a.pose.bones[n].tail)

    def move_head_world(bone_name, target_pos):
        if bone_name not in src.pose.bones:
            return 0
        pb = src.pose.bones[bone_name]
        current = (src.matrix_world @ pb.matrix).translation
        delta = target_pos - current
        if delta.length < 1e-6:
            return 0
        world = src.matrix_world @ pb.matrix
        pb.matrix = src.matrix_world.inverted() @ (
            Matrix.Translation(delta) @ world)
        bpy.context.view_layer.update()
        return 1

    changed = 0
    for side in ('L', 'R'):
        tgt_side = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        wrist_name = 'Wrist_' + side
        if wrist_name not in src.pose.bones:
            continue
        hand_tail = None
        for target_name in ('palm3' + tgt_side, 'palm2' + tgt_side,
                            'palm1' + tgt_side):
            if target_name in tgt.pose.bones:
                hand_tail = wt(tgt, target_name)
                break
        middle = _finger_bones(src, 'MiddleFinger', side)
        source_end_name = ('MiddleFinger2_' + side
                           if 'MiddleFinger2_' + side in src.pose.bones
                           else (middle[-1] if middle else None))
        target_wrist_name = 'hand_rot1' + tgt_side
        if (hand_tail is None or source_end_name is None
                or target_wrist_name not in tgt.pose.bones):
            continue
        wrist_pos = ww(src, wrist_name)
        source_end = ww(src, source_end_name)
        source_len = (source_end - wrist_pos).length
        target_len = (hand_tail - _rest_wpos(tgt, target_wrist_name)).length
        if source_len < 1e-6 or target_len < 1e-6:
            continue
        ratio = target_len / source_len
        blend = _goh_hand_clamp(operation_scene)
        if blend:
            _clo, _chi = GOH_HAND_RATIO_CLAMP
            ratio = max(_clo, min(_chi, ratio))
        source_dir = (source_end - wrist_pos).normalized()
        target_dir = (hand_tail - _rest_wpos(tgt, target_wrist_name)).normalized()
        hand_rot = source_dir.rotation_difference(target_dir)
        desired = {}
        for finger in ('IndexFinger', 'MiddleFinger', 'RingFinger',
                       'LittleFinger', 'Thumb'):
            chain = _finger_bones(src, finger, side)
            n = len(chain)
            for i, bone_name in enumerate(chain):
                if blend and n > 1:
                    f = 1.0 + (ratio - 1.0) * (i / (n - 1))
                else:
                    f = ratio
                offset = ww(src, bone_name) - wrist_pos
                desired[bone_name] = wrist_pos + (hand_rot @ offset) * f
        hand_changed = 0
        for bone_name, target_pos in desired.items():
            hand_changed += move_head_world(bone_name, target_pos)
        changed += hand_changed
        final_end = ww(src, source_end_name)
        print('[%s] %s chain ratio=%.4f, end residual=%.5f, moved=%d'
              % (tag, side, ratio, (final_end - hand_tail).length, hand_changed))
    return changed


def goh_align_bone_lengths(src, tgt, mirrored=False, source_mode=None,
                           preserve_source_hand=False):
    """完成源/目标手臂链的几何长度对齐。

    GFA 原版在 3ds Max 中缩放起始骨（Arm、Elbow）；Blender/mmd_tools 的
    rest 轴和子骨偏移并不满足“局部 Y = 骨段方向”。标准 PMX 与 KK/KKS
    均按父→子顺序把 Arm/Elbow/Wrist 定位到目标真实关节；骨段的纵向伸缩
    交给冻结时的连续蒙皮处理，不把非等比缩放传给 twist、手掌和手指。
    标准 PMX 保留已经解算的手掌/手指姿态，KK 保持原来的手链定位流程。
    """
    source_mode = source_mode or detect_source_mode(tgt=tgt, src=src)
    def move_head_world(bone_name, target_pos):
        if bone_name not in src.pose.bones:
            return 0
        pb = src.pose.bones[bone_name]
        current = (src.matrix_world @ pb.matrix).translation
        delta = target_pos - current
        if delta.length < 1e-6:
            return 0
        world = src.matrix_world @ pb.matrix
        pb.matrix = src.matrix_world.inverted() @ (
            Matrix.Translation(delta) @ world)
        bpy.context.view_layer.update()
        return 1

    changed = 0
    # 先锚肩，再定位肘、腕；每次移动后更新父链。肩宽倍率不参与手臂关节。
    for side in ('L', 'R'):
        tgt_side = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        for source_bone, target_bone in (('Arm_' + side, 'hand1' + tgt_side),
                                         ('Elbow_' + side, 'hand2' + tgt_side),
                                         ('Wrist_' + side, 'hand_rot1' + tgt_side)):
            if target_bone not in tgt.pose.bones:
                continue
            changed += move_head_world(source_bone, _rest_wpos(tgt, target_bone))

    # 只保留 KK 已有的手链重定位；标准 PMX 不硬摆手指，也不缩放手掌。
    if source_mode == 'kk' and not preserve_source_hand:
        changed += _goh_place_hand_chain_world(
            src, tgt, mirrored=mirrored, tag='hand-kk')
    print('[arm-%s] target-driven arm endpoints aligned: %d'
          % (source_mode, changed))
    return changed


@_preserve_pose_context
def align_arms_auto(src, tgt, mirrored, source_mode=None, preserve_source_hand=False):
    """帧0 自适应手臂对齐（步骤3 对齐 与 完整导出 共用入口）。

    KK/KKS 源（T-pose）直接走 align_arms（现有成熟流程）；
    标准 MMD 从原始姿势直接求解，不从近直线肘平面推断轴向 roll；
    最后按真实关节端点修正蒙皮段，使肩、上臂、前臂连续。
    KK/KKS 与标准 MMD 额外按源 Wrist rest 法向推导掌心向下 roll；
    不使用固定 180°。
    返回 (pose, angle_deg)。
    """
    source_mode = source_mode or detect_source_mode(tgt=tgt, src=src)
    operation_scene = _scene_for_objects(src, tgt)
    pose, ang = detect_arm_pose(src)
    print('[arm] source arm pose: %s (上臂与水平夹角 %.1f°) | '
          'standard MMD: direct segment solve; KK: existing pose path'
          % (pose, ang))
    # GOH 版 (2026-08-18): 头部归一化 + 微调 (GFA Step0.5 + Step2) ——
    # 在手臂对齐之前做 (源头部大小匹配 GOH 骨架比例, 避免头大/头小)。
    # 还原 GFA: GOH_GFA_SKIP_HEAD_NORM=False → 执行 goh_normalize_head
    # (GFA Step0.5 固定期望比例 + Step2 Neck×0.925 / Head×0.85 微调)。
    if (_goh_hand_split(operation_scene) and source_mode != 'kk'
            and not GOH_GFA_SKIP_HEAD_NORM):
        if _has_standard_mmd_shoulder_chain(src):
            # The GOH MDL has no reference head mesh/eye landmarks.  Applying
            # the GF2 fixed eye/neck constants to a game-character MMD rig made
            # its head 1.668x larger and distorted the visible neck.  Preserve
            # this source's already coherent head/neck proportions instead.
            print('[head-mmd] four-stage shoulder rig: preserve source '
                  'head/neck proportions')
        else:
            try:
                goh_normalize_head(src, tgt)
            except Exception as e:
                print('[head] normalize skip:', e)
    if _goh_enlarge_head(operation_scene):
        try:
            goh_enlarge_head(src, _goh_head_scale(operation_scene))
        except Exception as e:
            print('[head] optional enlarge skip:', e)
    if pose != 'tpose' and source_mode != 'mmd':
        lift_arms_to_tpose(src)
        print('[arm] lifted non-T-pose arms to T-pose')
    # Standard MMD is solved directly from its source pose by align_arms.
    # A pre-lift here was immediately erased by that function's reset. Do
    # not add a second, elbow-plane-derived axial roll to a near-straight arm.
    # v14 (2026-08-19): 手部修复三件套 —— 实测 (v13_step2t_probe) 全部达标:
    #   腕 delta 0.0/0.0、肘 delta 0.008/0.009、肘角 bend 0.13/0.12==目标。
    # ① 上身链 scale 归一【必须放在 align_arms 之前】: goh_gfa_bone_align 段4
    #    对 UpperBody 世界 Y 拉宽 (PerStep^0.5) 在 Blender 中留下【非等比 scale
    #    传递到 Arm 骨架矩阵】 (实测 Arm_L scale=0.998/1.271/0.968)。后续
    #    掌心 roll 绕轴旋转时 R·S≠S·R (旋转与非等比缩放不对易) → 腕会
    #    甩偏。按 GFA NormalizeScaleBreakLink 语义把整条上身链 scale 等比化
    #    (几何平均), roll 旋转变干净 (腕 0.0)。注意: normalize 会改变 UpperBody
    #    子骨位置, 必须在其后由 align_arms 的 E6.2 平移重新对齐 (若放在
    #    align_arms 之后则 Arm 被推离 hand1 → 肘角 12.7° 回归, v13_check 实测)。
    for bn in ('UpperBody', 'UpperBody2', 'Shoulder_L', 'Shoulder_R',
               'Arm_L', 'Arm_R', 'Neck'):
        if bn not in src.pose.bones:
            continue
        _pb = src.pose.bones[bn]
        _s = _pb.scale
        if abs(_s.x) < 1e-9 or abs(_s.y) < 1e-9 or abs(_s.z) < 1e-9:
            continue
        _g = abs(_s.x * _s.y * _s.z) ** (1.0 / 3.0)
        if abs(_s.x - _s.y) < 1e-6 and abs(_s.y - _s.z) < 1e-6:
            continue
        _pb.scale = Vector((math.copysign(_g, _s.x), math.copysign(_g, _s.y),
                            math.copysign(_g, _s.z)))
    bpy.context.view_layer.update()
    # normalize 会移动 UpperBody 子骨 (含 ShoulderC)，所以这里仍只把
    # ShoulderC 对齐到真实 hand1。v133 不再额外缩放中央躯干；体型宽度由
    # 上面的 ik_updown 控制和冻结后的 foot1 腿根间距共同调整。
    src['mowas2_shoulder_scale'] = 1.0
    src['mowas2_shoulder_geometry_version'] = 4
    for side, hand_t in (('L', 'hand1l'), ('R', 'hand1r')):
        _shc = next((x for x in ('ShoulderC_' + side, 'Shoulder_' + side,
                                 'ShoulderSolo_' + side)
                     if x in src.pose.bones), None)
        if not _shc or hand_t not in tgt.pose.bones:
            continue
        _tp = _rest_wpos(tgt, hand_t)
        _cur = (src.matrix_world @ src.pose.bones[_shc].matrix).translation
        _d = Vector((0.0, _tp.y - _cur.y, _tp.z - _cur.z))
        if _d.length > 1e-4:
            _wm = src.matrix_world @ src.pose.bones[_shc].matrix
            src.pose.bones[_shc].matrix = (
                src.matrix_world.inverted() @ (Matrix.Translation(_d) @ _wm))
            bpy.context.view_layer.update()
    align_arms(src, tgt, mirrored, elbow_roll=source_mode != 'mmd')
    # ② 平移落位 (直接移到目标骨位置, 保持当前姿态的旋转)
    #    注意: 每骨移动后必须 view_layer.update() —— pose_bone.matrix 是
    #    骨架空间矩阵 (含父链), 移动 Elbow 后不 update 的话 Wrist.matrix
    #    仍返回旧父链 → Wrist 偏移算错。肘/腕必须使用目标真实枢轴；
    #    肩宽倍率只在冻结后作用于几何，不改变这些动画枢轴。
    for side in ('L', 'R'):
        su = side.upper()
        ts = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        for _bn, _tbn in (('Elbow_' + su, 'hand2' + ts),
                          ('Wrist_' + su, 'hand_rot1' + ts)):
            if (_bn.startswith('Wrist_') and source_mode == 'mmd'
                    and not GOH_DIRECT_MMD_WRIST_REANCHOR):
                continue
            if _bn not in src.pose.bones or _tbn not in tgt.pose.bones:
                continue
            _cur = (src.matrix_world @ src.pose.bones[_bn].matrix).translation
            _tgt = _rest_wpos(tgt, _tbn)
            _d = _tgt - _cur
            if _d.length < 1e-7:
                continue
            _wm = src.matrix_world @ src.pose.bones[_bn].matrix
            src.pose.bones[_bn].matrix = (
                src.matrix_world.inverted() @ (Matrix.Translation(_d) @ _wm))
            bpy.context.view_layer.update()
    bpy.context.view_layer.update()

    # Workshop 3799531858: KK and standard MMD both roll the palm to world -Z
    # around the shoulder→wrist axis. t15 replaced this with a GOH-palm1 frame
    # match that rolled the left wrist -83° and twisted the hand. Reverted.
    if source_mode in ('kk', 'mmd'):
        roll_values = []
        native_palms = {}
        for side in ('L', 'R'):
            arm_name = 'Arm_' + side
            wrist_name = 'Wrist_' + side
            if (arm_name not in src.pose.bones
                    or wrist_name not in src.pose.bones):
                continue
            arm_wm = src.matrix_world @ src.pose.bones[arm_name].matrix
            wrist_wm = src.matrix_world @ src.pose.bones[wrist_name].matrix
            axis = wrist_wm.translation - arm_wm.translation
            if axis.length < 1e-6:
                continue
            axis.normalize()
            rest_wm = (src.matrix_world
                        @ src.pose.bones[wrist_name].bone.matrix_local)
            rest_palm = Vector((0.0, 0.0, -1.0))
            if src.get('gem2_source_game') == 'nz':
                from .nz_rig import palm_reference
                # Preserve the native upper garment frame here. NZ's true
                # palm and its continuous arm surface are solved separately
                # after the final limb endpoints, without flipping wide sleeves.
                reference = palm_reference(src, side)
                if reference is None:
                    print('[arm-nz] missing palm landmarks; keep source roll:', side)
                    native_palms[side] = {'fallback': 'missing native palm landmarks'}
                    continue
                rest_palm = (src.matrix_world.to_3x3() @ -reference).normalized()
            palm_local = rest_wm.to_3x3().inverted() @ rest_palm
            palm_world = (wrist_wm.to_3x3() @ palm_local).normalized()
            palm_proj = palm_world - axis * palm_world.dot(axis)
            down = Vector((0.0, 0.0, -1.0))
            down_proj = down - axis * down.dot(axis)
            if palm_proj.length < 1e-6 or down_proj.length < 1e-6:
                continue
            palm_proj.normalize()
            down_proj.normalize()
            roll = math.atan2(axis.dot(palm_proj.cross(down_proj)),
                              palm_proj.dot(down_proj))
            pivot = arm_wm.translation.copy()
            pb = src.pose.bones[arm_name]
            R = Matrix.Rotation(roll, 4, axis)
            pb.matrix = src.matrix_world.inverted() @ (
                Matrix.Translation(pivot) @ R
                @ Matrix.Translation(-pivot) @ arm_wm)
            bpy.context.view_layer.update()
            roll_values.append((side, math.degrees(roll)))
            if src.get('gem2_source_game') == 'nz':
                native_palms[side] = dict(rest_normal=list(rest_palm),
                    roll_degrees=math.degrees(roll), reference='native_metacarpal_plane')
        if native_palms:
            src['gem2_nz_palm_alignment'] = json.dumps(native_palms, sort_keys=True)
        if roll_values:
            print('[arm-hand] palm-down roll derived:',
                  ', '.join('%s=%.2f°' % v for v in roll_values))

     # v10 实验: GOH_SKIP_POSE_ELBOW=True 时跳过肘弯 (elbow_cap=0), 只保留腕屈。
    if GOH_SKIP_POSE_ELBOW:
        pose_hands(src, tgt, mirrored, elbow_cap=0.0)
    else:
        pose_hands(src, tgt, mirrored)
    # Standard PMX shoulders follow their own anatomical axes. GF2's fixed
    # left/right angles are not a general correction for another source rig.
    if (_goh_hand_split(operation_scene)
            and source_mode not in ('kk', 'mmd')):
        goh_shoulder_fix(src)
        print('[arm] GOH shoulder fix applied (GFA Arm Further Fixing)')
    elif _goh_hand_split(operation_scene):
        print('[arm-%s] skip GF2 shoulder further-fixing' % source_mode)
    # GOH 版 (2026-08-18): 手指姿态对齐 —— 使源手指朝向 GOH palm 骨链方向,
    # 配合分指权重让手部 IK/FK 对得上 (源张开直指 vs GOH 半握 rest 的大角度
    # 变形问题); 含 GFA 角度制卷曲 + 手腕姿态角。
    if _goh_hand_split(operation_scene):
        goh_align_fingers(src, tgt, source_mode=source_mode)
        print('[arm] GOH fingers aligned to palm chain (分指模式, GFA AutoRotateFinger)')
    # 两种 PMX 都按实际目标 rest 收敛关节端点，不依赖长臂模板开关。
    # 简化肩链或自选短臂目标也需要连续蒙皮的真实肩、肘、腕锚点。
    if (_goh_gfa_longarm(operation_scene) or source_mode in ('kk', 'mmd')
            or _target_is_long_arm_rest(tgt)):
        try:
            goh_align_bone_lengths(src, tgt, mirrored=mirrored,
                                    source_mode=source_mode,
                                    preserve_source_hand=preserve_source_hand)
        except Exception as e:
            print('[arm] bone length scale skip:', e)
    if source_mode == 'mmd':
        try:
            goh_match_mmd_arm_to_goh_rest(src, tgt, mirrored=mirrored)
        except Exception as e:
            print('[arm] GOH rest snap skip:', e)
    if source_mode == 'mmd':
        goh_tune_standard_mmd_upper_chest(src, tgt)
    elif source_mode == 'kk':
        try:
            goh_tune_kk_upper_chest(src, tgt)
        except Exception as e:
            print('[shoulder-kk] upper-chest tune skip:', e)
        try:
            goh_attach_kk_bust_accessories(src)
        except Exception as e:
            print('[kk-bust] accessory attach skip:', e)
        if _goh_kk_collar_soften_enabled(operation_scene):
            for obj in (operation_scene.objects
                        if operation_scene is not None else ()):
                if obj.type != 'MESH':
                    continue
                if not any(mod.type == 'ARMATURE' and mod.object is src
                           for mod in obj.modifiers):
                    continue
                try:
                    goh_soften_kk_collar_weights(obj, src)
                except Exception as e:
                    print('[kk-collar] source soften skip:', e)
        else:
            print('[kk-collar] skipped for narrow SKELETON (v34 source collar retained)')
    # Last: Elbow/hand2 and Wrist/hand_rot1 share BOTH endpoints. Must run
    # after length-align, rest-head snap and shoulder tune — those can
    # drag a twist-parented Elbow. Fingers are re-seated inside.
    try:
        goh_hard_align_arm_bone_ends(src, tgt, mirrored=mirrored)
    except Exception as e:
        print('[arm-ends] hard align skip:', e)
    # 标准 PMX 分支：冻结前把扭转骨（捩/ArmTwist*/HandTwist*）的姿势旋转清零，
    # 否则那份旋转会被烤进冻结几何 = 上臂麻花。KK 分支不调用。
    if str(source_mode or '') == 'mmd':
        try:
            twist_result = goh_neutralize_twist_bones(src)
            if twist_result.get('skipped') and isinstance(
                    twist_result.get('skipped'), list):
                print('[twist] kept %d unrelated helper bones'
                      % len(twist_result['skipped']))
        except Exception as e:
            print('[twist] neutralize skip:', e)
        # v1 forced Shoulder/Arm/Elbow skin endpoints onto the target and
        # stretched Chisaki upper arms to 2.10/2.17 local scale while shrinking
        # the shoulder to 0.74/0.76. Preserve the solved source proportions;
        # do not propagate another parent scale through the weighted chain.
        goh_align_standard_upper_arm_deformation(src, tgt, mirrored=mirrored)
        goh_finalize_standard_mmd_arm_pose(src, tgt)
    return pose, ang


# 标准 PMX 分支：冻结前清零扭转骨姿势旋转（见 goh_neutralize_twist_bones）。
# v2 按骨链职责和实际臂段位置筛选，避免把躯干/附件中同名的 twist
# 控制骨一并清掉。
TWIST_NEUTRALIZE_VERSION = 2


def goh_neutralize_twist_bones(src, force=False):
    """Clear only arm/forearm twist rotations before PMX geometry is frozen.

    A name-only ``Twist`` check also catches spine, skirt, weapon and IK helper
    bones.  Those controls can carry weights or drive unrelated descendants, so
    they must keep their pose.  A candidate is accepted when its own canonical
    role/name or its nearest mapped ancestor identifies an upper-arm or
    forearm chain, and its posed head lies in that side's anatomical segment.
    Weights are never removed; mapped twist groups still roll up through the
    normal casting path.
    """
    version = TWIST_NEUTRALIZE_VERSION
    marker = 'mowas2_twist_neutralized_version'
    if src is None or src.type != 'ARMATURE':
        return {'changed': 0, 'skipped': 'missing source'}
    if not force and int(src.get(marker, 0)) >= version:
        return {'changed': 0, 'skipped': 'already applied'}

    def canonical_chain(bone):
        result = []
        current = bone
        while current is not None:
            canonical = resolve_pmx_bone(current.name)
            if canonical:
                result.append(canonical)
            current = current.parent
        return result

    def side_from_name(name):
        lower = str(name).casefold()
        if (lower.endswith(('_l', '.l', ' left', 'left'))
                or lower.endswith('左')):
            return 'L'
        if (lower.endswith(('_r', '.r', ' right', 'right'))
                or lower.endswith('右')):
            return 'R'
        return None

    def role_for(bone):
        lower = bone.name.casefold()
        if 'twist' not in lower and '捩' not in bone.name:
            return None, None, []
        chain = canonical_chain(bone)
        side = side_from_name(bone.name)
        role = None
        # Nearest anatomical/twist ancestor wins. This handles numbered
        # ArmTwist1/2/3 and HandTwist1/2/3 bones which are intentionally not
        # all listed in bone_mapping_v2.py.
        for canonical in chain:
            canonical_side = side_from_name(canonical)
            if canonical_side:
                side = side or canonical_side
            if canonical.startswith('ArmTwist_'):
                role = 'upper'
                break
            if canonical.startswith('HandTwist_'):
                role = 'fore'
                break
            if canonical.startswith(('Elbow_', 'Wrist_')):
                role = 'fore'
                break
            if canonical.startswith(('Arm_', 'ShoulderC_')):
                role = 'upper'
                break
        if role is None:
            if 'armtwist' in lower or '腕捩' in bone.name:
                role = 'upper'
            elif 'handtwist' in lower or 'forearmtwist' in lower or '手捩' in bone.name:
                role = 'fore'
        return role, side, chain

    def world_head(name):
        pb = src.pose.bones.get(name)
        return src.matrix_world @ pb.head if pb is not None else None

    def segment_distance(point, start, finish):
        axis = finish - start
        length_sq = axis.length_squared
        if length_sq <= 1e-12:
            return (point - start).length, 0.0
        t = max(-0.25, min(1.25, (point - start).dot(axis) / length_sq))
        nearest = start + axis * t
        return (point - nearest).length, t

    changed = 0
    skipped = []
    selected = []
    for pb in src.pose.bones:
        role, side, chain = role_for(pb.bone)
        if role is None or side is None:
            if 'twist' in pb.name.casefold() or '捩' in pb.name:
                skipped.append({'bone': pb.name, 'reason': 'unrelated chain'})
            continue
        start_name, end_name = (
            ('Arm_' + side, 'Elbow_' + side)
            if role == 'upper' else
            ('Elbow_' + side, 'Wrist_' + side))
        start, finish = world_head(start_name), world_head(end_name)
        point = src.matrix_world @ pb.head
        if start is not None and finish is not None:
            distance, t = segment_distance(point, start, finish)
            tolerance = max(0.35, (finish - start).length * 0.35)
            if distance > tolerance:
                skipped.append({'bone': pb.name, 'reason': 'outside anatomical arm segment',
                                'distance': round(float(distance), 6),
                                'tolerance': round(float(tolerance), 6)})
                continue
        elif not any(canonical.endswith('_' + side)
                     and canonical.startswith(('ArmTwist', 'HandTwist', 'Arm_',
                                               'Elbow_', 'ShoulderC_'))
                     for canonical in chain):
            skipped.append({'bone': pb.name, 'reason': 'missing arm landmarks'})
            continue
        try:
            if pb.rotation_mode == 'QUATERNION':
                pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            elif pb.rotation_mode == 'AXIS_ANGLE':
                pb.rotation_axis_angle = (0.0, 1.0, 0.0, 0.0)
            else:
                pb.rotation_euler = (0.0, 0.0, 0.0)
            changed += 1
            selected.append({'bone': pb.name, 'role': role, 'side': side,
                             'deform': bool(pb.bone.use_deform)})
        except Exception as exc:
            skipped.append({'bone': pb.name, 'reason': 'rotation reset failed: %s' % exc})
    bpy.context.view_layer.update()
    details = {'version': version, 'selected': selected, 'skipped': skipped}
    src[marker] = version
    src['mowas2_twist_neutralized_details'] = json.dumps(details, sort_keys=True)
    print('[twist] neutralized %d anatomical twist bones; skipped %d unrelated'
          % (changed, len(skipped)))
    return {'changed': changed, 'selected': selected, 'skipped': skipped,
            'details': details}


@_preserve_pose_context
def align_arms(src, tgt, mirrored, iters=4, elbow_roll=True):
    """T-pose 手臂 → 垂手：绕肩关节旋转 + 肘弯 roll 迭代（不缩放骨头）。

    E6 修正：配对必须与 mirrored 一致——mirrored=False 时源左臂 → 目标左臂
    （原表固定交叉配对，非镜像源被转到对侧射线 → 双手交叉落在身体中线/胯下）。
    v12.3: 开头的重置【只重置手臂链骨】—— goh_gfa_bone_align 在躯干骨
    (UpperBody/UpperBody2/Shoulder/Neck) 上留的 pose 必须保留, 否则
    骨骼级 GFA 被清空 (v12.1 教训)。"""
    if mirrored:
        pairs = [
            dict(src_arm='Arm_R', src_elbow='Elbow_R', src_wrist='Wrist_R',
                 tgt_shoulder='hand1l', tgt_elbow='hand2l', tgt_wrist='hand_rot1l'),
            dict(src_arm='Arm_L', src_elbow='Elbow_L', src_wrist='Wrist_L',
                 tgt_shoulder='hand1r', tgt_elbow='hand2r', tgt_wrist='hand_rot1r'),
        ]
    else:
        pairs = [
            dict(src_arm='Arm_L', src_elbow='Elbow_L', src_wrist='Wrist_L',
                 tgt_shoulder='hand1l', tgt_elbow='hand2l', tgt_wrist='hand_rot1l'),
            dict(src_arm='Arm_R', src_elbow='Elbow_R', src_wrist='Wrist_R',
                 tgt_shoulder='hand1r', tgt_elbow='hand2r', tgt_wrist='hand_rot1r'),
        ]
    bpy.context.view_layer.objects.active = src
    bpy.ops.object.mode_set(mode='POSE')
    # v12.3: 只重置手臂/手部链骨 (避免清掉躯干骨的 GFA pose)
    def _is_arm_chain(n):
        l = n.lower()
        return any(k in l for k in ('arm', 'elbow', 'wrist', 'hand', 'finger', 'thumb'))
    for pb in src.pose.bones:
        if _is_arm_chain(pb.name):
            pb.matrix_basis = Matrix.Identity(4)

    # E6.2 手臂链平移: MMD 源肩关节(≈锁骨处)比 GEM2 肩关节高 ~2.4 单位,
    # 直接绕源肩旋转会让手内收 2 单位(贴着腿)。先把整条手臂链平移到目标
    # 肩关节 (hand1l/r), 再旋转下垂。代价: 肩部接缝(三角肌/斜方肌)拉伸。
    for p in pairs:
        src_arm = p['src_arm']
        d = _rest_wpos(tgt, p['tgt_shoulder']) - _wpos(src, src_arm)
        if d.length > 0.05:
            wm = src.matrix_world @ src.pose.bones[src_arm].matrix
            src.pose.bones[src_arm].matrix = (
                src.matrix_world.inverted() @ (Matrix.Translation(d) @ wm))
    bpy.context.view_layer.update()

    for _ in range(iters):
        changed = False
        for p in pairs:
            pivot = _wpos(src, p['src_arm'])
            v_src = _wpos(src, p['src_wrist']) - pivot
            t_sh = _rest_wpos(tgt, p['tgt_shoulder'])
            v_tgt = _rest_wpos(tgt, p['tgt_wrist']) - t_sh
            n = v_src.cross(v_tgt)
            if n.length < 1e-6:
                continue
            n.normalize()
            ang = math.degrees(math.acos(max(-1.0, min(1.0,
                               v_src.normalized().dot(v_tgt.normalized())))))
            if abs(ang) > 0.05:
                _set_world_rot(src, p['src_arm'], pivot, n, ang)
                changed = True
            # ── v4 (2026-08-18): 上臂方向对齐 ─────────────────────────
            # 根因: 源骨骼手臂本身直 (肘角 2.5°), 但【肩→肘方向】与目标差
            # ~11° (align_arms 只对齐了肩→腕方向, 上臂方位由源长度决定)。
            # 网格跟随源骨骼 → 绑到目标骨架上默认姿态手臂"弯" (实测网格
            # 肘角 9.6° vs 原版 4.4°)。这里绕肩旋转使源肘落到目标 肩→肘
            # 方向 (绕 肩→腕 轴旋转, 腕位置不变, 上臂方向对齐)。
            u_src = (_wpos(src, p['src_elbow']) - pivot).normalized()
            u_tgt = (_rest_wpos(tgt, p['tgt_elbow']) - t_sh).normalized()
            axis_w = v_tgt.normalized()      # 肩→腕轴 (旋转不移动腕)
            u_src_p = u_src - axis_w * u_src.dot(axis_w)
            u_tgt_p = u_tgt - axis_w * u_tgt.dot(axis_w)
            if elbow_roll and u_src_p.length > 1e-4 and u_tgt_p.length > 1e-4:
                u_src_p.normalize(); u_tgt_p.normalize()
                roll2 = math.degrees(math.acos(max(-1.0, min(1.0,
                                         u_src_p.dot(u_tgt_p)))))
                sgn2 = 1.0 if u_src_p.cross(u_tgt_p).dot(axis_w) > 0 else -1.0
                if abs(roll2) > 0.1:
                    _set_world_rot(src, p['src_arm'], pivot, axis_w, roll2 * sgn2)
                    changed = True
            v_new = (_wpos(src, p['src_wrist']) - pivot).normalized()
            e_src = (_wpos(src, p['src_elbow']) - pivot
                     - ((_wpos(src, p['src_elbow']) - pivot).dot(v_new)) * v_new)
            e_tgt = (_rest_wpos(tgt, p['tgt_elbow']) - t_sh
                     - ((_rest_wpos(tgt, p['tgt_elbow']) - t_sh).dot(v_tgt.normalized())) * v_tgt.normalized())
            if elbow_roll and e_src.length > 1e-4 and e_tgt.length > 1e-4:
                e_src.normalize()
                e_tgt.normalize()
                sgn = 1.0 if e_src.cross(e_tgt).dot(v_new) > 0 else -1.0
                roll = math.degrees(math.acos(max(-1.0, min(1.0, e_src.dot(e_tgt))))) * sgn
                if abs(roll) > 0.05:
                    _set_world_rot(src, p['src_arm'], pivot, v_new, roll)
                    changed = True
        if not changed:
            break
    bpy.ops.object.mode_set(mode='OBJECT')


def pose_hands(src, tgt, mirrored, elbow_cap=50.0, wrist_cap=18.0, iters=10):
    """E6.3 手腕落位: 肘弯使腕达目标腕 + 腕屈使指尖接近目标掌骨水平。

    源手解剖比 GEM2 长 1.4-2.3 单位 (腕 0.9=臂长差, 掌/指 1.4-1.9=手更长):
    - 刚性卷曲手指够不到掌骨 (需折叠 130°=拳);
    - 肘弯 (GEM2 目标手臂本身带 ~34° 肘弯) 把腕带上目标;
    - 腕屈 ≤18° (自然放松手) 把指尖带向 palm3 水平。
    """
    def ww(a, n):
        return (a.matrix_world @ a.pose.bones[n].matrix).translation

    for side, eb, wb, tn_w, tn_p3 in (('L', 'Elbow_L', 'Wrist_L', 'hand_rot1l', 'palm3l'),
                                      ('R', 'Elbow_R', 'Wrist_R', 'hand_rot1r', 'palm3r')):
        # 1) 肘弯: 腕 → 目标腕
        for _ in range(iters):
            piv = ww(src, eb)
            cur = ww(src, wb)
            tgtp = _rest_wpos(tgt, tn_w)
            v1 = cur - piv
            v2 = tgtp - piv
            if v1.length < 1e-6 or v2.length < 1e-6:
                break
            n = v1.cross(v2)
            if n.length < 1e-6:
                break
            n.normalize()
            ang = math.degrees(math.acos(max(-1.0, min(1.0,
                               v1.normalized().dot(v2.normalized())))))
            if abs(ang) < 0.1:
                break
            if abs(ang) > elbow_cap:
                ang = math.copysign(elbow_cap, ang)
            _set_world_rot(src, eb, piv, n, ang)
            bpy.context.view_layer.update()
        # 2) 腕屈: 中指末节 → palm3 水平 (限 18°)
        #    骨名兼容: KK 有 MiddleFinger3_L, 标准 MMD (崩3) 只有 MiddleFinger2_L
        mchain = _finger_bones(src, 'MiddleFinger', side)
        if len(mchain) < 2:
            continue
        tipn = mchain[-1]   # 指尖 = 最后一节
        for _ in range(iters):
            piv = ww(src, wb)
            cur = ww(src, tipn)
            tgtp = _rest_wpos(tgt, tn_p3)
            v1 = cur - piv
            v2 = tgtp - piv
            if v1.length < 1e-6 or v2.length < 1e-6:
                break
            n = v1.cross(v2)
            if n.length < 1e-6:
                break
            n.normalize()
            ang = math.degrees(math.acos(max(-1.0, min(1.0,
                               v1.normalized().dot(v2.normalized())))))
            if abs(ang) < 0.1:
                break
            if abs(ang) > wrist_cap:
                ang = math.copysign(wrist_cap, ang)
            _set_world_rot(src, wb, piv, n, ang)
            bpy.context.view_layer.update()


def freeze_aligned_mesh(mesh, src, tgt, mirrored=False, source_mode=None):
    """Freeze MMD/KK arms from continuous skin segments, then run sliders."""
    mode = source_mode or detect_source_mode(src=src, tgt=tgt)
    if mode in {'mmd', 'kk'}:
        from .standard_arm_skinning import freeze_arm_skinning
        report = freeze_arm_skinning(
            mesh, src, tgt, mirrored, freeze_mesh,
            align_shoulders=(mode == 'mmd'))
        if mode == 'kk':
            mesh['mowas2_kk_arm_deform_version'] = KK_ARM_DEFORM_VERSION
        else:
            mesh['mowas2_standard_mmd_arm_alignment_version'] = \
                STANDARD_MMD_ARM_ALIGNMENT_VERSION
        return report
    freeze_mesh(mesh)
    return {'changed': 0}


def freeze_mesh(mesh):
    """evaluated 顶点写回法冻结姿态（不要用 modifier_apply——parent 链缩放会双重变换）。"""
    # ``freeze_mesh`` is called by the pipeline with an explicit mesh object,
    # and is also used as a low-level helper in tests/tools.  Never switch the
    # unrelated ``bpy.context.object`` just because another object is in Edit
    # Mode.  The evaluated data path is valid for an object-mode target; an
    # edit-mode target must be made active by its caller before freezing.
    target_mode = getattr(mesh, 'mode', 'OBJECT')
    if target_mode != 'OBJECT':
        active = bpy.context.view_layer.objects.active
        if active is not mesh:
            raise RuntimeError(
                'Cannot freeze a non-active mesh in Edit Mode; make the target active')
        bpy.ops.object.mode_set(mode='OBJECT')
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    if len(ev.data.vertices) != len(mesh.data.vertices):
        # This write-back path preserves the original vertex groups and mesh
        # datablock.  A topology-changing modifier (Mirror, Solidify,
        # Subsurf, Geometry Nodes, ...) cannot be represented by zip-based
        # coordinate assignment; silently truncating it would corrupt the
        # frozen mesh.  Refuse the ambiguous operation and let the caller use
        # a topology-aware evaluated-mesh bake instead.
        raise RuntimeError(
            'Cannot freeze evaluated mesh with changed topology '
            '(%d source vertices, %d evaluated vertices)'
            % (len(mesh.data.vertices), len(ev.data.vertices)))
    # ``ev.data`` belongs to the evaluated object.  Use its world matrix as
    # well; pairing evaluated coordinates with the source object's matrix can
    # bake an object constraint/parent override at the wrong location.
    Mw = ev.matrix_world.copy()
    world_verts = [(Mw @ v.co).copy() for v in ev.data.vertices]
    if mesh.data.shape_keys:
        mesh.shape_key_clear()
    for mod in list(mesh.modifiers):
        mesh.modifiers.remove(mod)
    # parent=None 会保留对象当前 world transform；此时顶点已经是世界坐标，
    # 若只写 matrix_local=I，Blender 仍可能留下源 root 的 scale/旋转，造成
    # 冻结后再次变换。显式清除 object matrix，建立唯一的 world-space bake 契约。
    mesh.parent = None
    mesh.matrix_parent_inverse = Matrix.Identity(4)
    mesh.matrix_world = Matrix.Identity(4)
    mesh.matrix_local = Matrix.Identity(4)
    for v, wv in zip(mesh.data.vertices, world_verts):
        v.co = wv
    # A new freeze is a new neutral aligned state.  Discard any old composite
    # preview baseline so the next slider change cannot restore geometry from a
    # previous alignment snapshot.
    for name in (_LIVE_PREVIEW_BASE,) + _LIVE_PREVIEW_BASELINES:
        _remove_mesh_attribute(mesh, name)
    for name in _LIVE_PREVIEW_MARKERS:
        if name in mesh:
            del mesh[name]
    mesh.data.update()
    bpy.context.view_layer.update()


def _smoothstep01(value):
    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def _ensure_point_vector_attribute(mesh, name):
    """Store a restorable point-coordinate baseline for viewport previews."""
    data = mesh.data
    attribute = data.attributes.get(name)
    if attribute is not None and (attribute.domain != 'POINT'
                                  or attribute.data_type != 'FLOAT_VECTOR'
                                  or len(attribute.data) != len(data.vertices)):
        data.attributes.remove(attribute)
        attribute = None
    if attribute is None:
        attribute = data.attributes.new(name=name, type='FLOAT_VECTOR',
                                        domain='POINT')
        for vertex, item in zip(data.vertices, attribute.data):
            item.vector = vertex.co
    return attribute


def _restore_point_vectors(mesh, attribute, indices):
    restored = 0
    for index in indices:
        baseline = Vector(attribute.data[index].vector)
        vertex = mesh.data.vertices[index]
        if (vertex.co - baseline).length > 1e-9:
            vertex.co = baseline
            restored += 1
    return restored


_BODY_CURVE_FOLLOW_SKIP_KW = (
    'wing', 'sleeve', 'horn', 'jewel', 'earring', 'crown', 'hair',
    'collar', 'coller', 'cape', 'cloak',
)


def _body_curve_layer_vertices(mesh):
    """Body verts for radius sampling; clothing/inner/overlay follow the same scale."""
    from .close_fit import (
        _has_keyword, _slot_vertices, classify_slots, material_semantic,
    )
    overlay, body, _blocker, clothing, _accessory, inner, sheer = classify_slots(
        mesh.data)
    body_verts = _slot_vertices(mesh.data, body)
    follow_slots = []
    for index in list(clothing) + list(inner) + list(sheer) + list(overlay):
        material = (mesh.data.materials[index]
                    if index < len(mesh.data.materials) else None)
        semantic = material_semantic(material) if material else ''
        if _has_keyword(semantic, _BODY_CURVE_FOLLOW_SKIP_KW):
            continue
        follow_slots.append(index)
    follow_verts = _slot_vertices(mesh.data, follow_slots)
    return body_verts, follow_verts


def _cloth_follow_gain(mesh):
    """Per-vertex upper-body follow gain for garment slots. 1.0 = same as skin.

    Two independent decisions, dictionary first:

    1. Name dictionary.  Koikatsu exports keep stable slot tokens
       (``ct_clothesTop``, ``cf_m_bra``, ``s_<character>_body_1`` ...), so a
       token match is a strong prior for tight vs loose.
    2. Measured clearance.  Renamed/custom slots fall back to the median
       distance from the garment to the nearest body vertex, normalised by the
       mesh bounding-box diagonal.  A garment painted on the skin has to move
       with it; a coat or a skirt keeps its own flare.

    Returns {vertex_index: gain}.  Vertices absent from the map are skin.
    """
    gains = {}
    if mesh is None or mesh.type != 'MESH' or not mesh.data.materials:
        return gains
    try:
        from .close_fit import (
            _has_keyword, _slot_vertices, classify_slots, material_semantic,
        )
    except Exception:
        return gains
    try:
        from mathutils.kdtree import KDTree
    except Exception:
        return gains
    _overlay, body, _blocker, clothing, _acs, inner, sheer = classify_slots(
        mesh.data)
    overlay_slots = list(_overlay) if _overlay else []
    slots = [index for index in
             list(clothing) + list(inner) + list(sheer) + overlay_slots
             if 0 <= index < len(mesh.data.materials)]
    if not slots:
        return gains
    mesh_world = mesh.matrix_world
    body_verts = sorted(_slot_vertices(mesh.data, body))
    diag = 0.0
    if mesh.data.vertices:
        xs = [v.co.x for v in mesh.data.vertices]
        ys = [v.co.y for v in mesh.data.vertices]
        zs = [v.co.z for v in mesh.data.vertices]
        diag = ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
                + (max(zs) - min(zs)) ** 2) ** 0.5
    if diag <= 1e-6:
        diag = 1.0
    tree = None
    if body_verts:
        tree = KDTree(len(body_verts))
        for order, index in enumerate(body_verts):
            tree.insert(mesh_world @ mesh.data.vertices[index].co, order)
        tree.balance()
    per_slot = {}
    for index in slots:
        material = mesh.data.materials[index]
        semantic = material_semantic(material) if material else ''
        if _has_keyword(semantic, _BODY_CURVE_FOLLOW_SKIP_KW):
            continue
        verts = sorted(_slot_vertices(mesh.data, [index]))
        if not verts:
            continue
        if _has_keyword(semantic, CLOTH_TIGHT_KW):
            gain = CLOTH_GAIN_TIGHT
        elif _has_keyword(semantic, CLOTH_LOOSE_KW):
            gain = CLOTH_GAIN_LOOSE
        elif tree is None:
            gain = CLOTH_GAIN_SEMI
        else:
            step = max(1, len(verts) // CLOTH_FIT_SAMPLE_LIMIT)
            samples = []
            for vertex_index in verts[::step]:
                _co, _idx, dist = tree.find(
                    mesh_world @ mesh.data.vertices[vertex_index].co)
                if dist is not None:
                    samples.append(dist)
            if len(samples) < 8:
                gain = CLOTH_GAIN_SEMI
            else:
                samples.sort()
                clearance = samples[len(samples) // 2] / diag
                if clearance <= CLOTH_FIT_TIGHT:
                    gain = CLOTH_GAIN_TIGHT
                elif clearance >= CLOTH_FIT_LOOSE:
                    gain = CLOTH_GAIN_LOOSE
                else:
                    gain = CLOTH_GAIN_SEMI
        per_slot[index] = gain
    for index, gain in per_slot.items():
        if gain <= 1e-6:
            continue
        for vertex_index in _slot_vertices(mesh.data, [index]):
            if gain > gains.get(vertex_index, 0.0):
                gains[vertex_index] = gain
    return gains



def _restore_body_curve_arm_contamination(mesh, src, tgt, mirrored=False):
    """Undo only the old lower-body field baked into source arm vertices.

    The ankle baseline is captured immediately after body_curve. Its difference
    from the foot baseline isolates that pass without rebuilding the source or
    touching skin weights. Move later arm baselines with the correction, then
    recompute radial arm thickness from the corrected baseline.
    """
    if (not 0 < int(mesh.get('mowas2_body_curve_version', 0)) < 13
            or detect_source_mode(src=src, tgt=tgt) != 'mmd'):
        return 0
    before = mesh.data.attributes.get('gem2_foot1_spacing_base')
    arm_region = mesh.data.attributes.get('gem2_source_arm_weight')
    if before is None:
        return 0
    after = mesh.data.attributes.get('gem2_ankle_smooth_base')
    if after is None or arm_region is None:
        raise RuntimeError('旧身形快照缺少手臂恢复基准，请从原 PMX 重新执行步骤3。')
    later = [mesh.data.attributes.get(name) for name in (
        'gem2_ankle_smooth_base', 'gem2_arm_inset_base',
        'gem2_arm_thickness_base', 'gem2_shoulder_inset_base')]
    later = [a for a in later if a is not None]
    corrections = []
    for vertex in mesh.data.vertices:
        i = vertex.index
        if arm_region.data[i].value <= 1e-7:
            continue
        delta = after.data[i].vector - before.data[i].vector
        if delta.length > 1e-7:
            corrections.append((i, delta.copy()))
    for i, delta in corrections:
        mesh.data.vertices[i].co -= delta
        for attribute in later:
            attribute.data[i].vector -= delta
    if corrections and mesh.data.attributes.get('gem2_arm_thickness_base') is not None:
        # The old radial result was evaluated around the displaced glove.
        # Re-evaluate it so exposed fingers and their cuffs share one field.
        goh_adjust_arm_thickness_geometry(mesh, src, tgt, mirrored, force=True)
    if corrections:
        mesh.data.update()
        bpy.context.view_layer.update()
        print('[body] restored arm/glove vertices affected by leg sliders:',
              len(corrections))
    return len(corrections)

def goh_adjust_body_curve_geometry(mesh, src, tgt, mirrored=False, force=False):
    """Apply reversible body geometry without changing the target rest rig.

    Width is evaluated from each source group after walking unmapped bones to the
    same mapped ancestor used by bone_casting(). UpperBody2 descendants scale only
    along the target lateral axis. foot1 descendants move away from the center at
    the thigh root and fade at both the pelvis and foot2 ends. Both sides are
    accumulated from one baseline so centerline vertices cannot drift by order.
    GOH narrow mode keeps pelvis/spacing neutral and uses a separate safe leg
    width-led radius field with proportional depth follow; close garments
    follow that skin displacement, not their own legacy radial expansion.
    """
    operation_scene = _scene_for_objects(mesh, src, tgt)
    safe_leg_radius = _goh_preserve_narrow_lower_body(operation_scene)
    if mesh is not None:
        _assert_goh_lower_body_current(mesh, operation_scene)
    migration_version = 4
    # 10 = garments now follow the upper-body sliders by their measured fit.
    standard = detect_source_mode(src=src, tgt=tgt) == 'mmd' if src else False
    # v13/v11 restrict lower-body clothing follow to its anatomical region.
    from . import goh_clothing_geometry, goh_leg_thickness
    tight_lower_follow = safe_leg_radius or goh_clothing_geometry.enabled(
        detect_source_mode(src=src, tgt=tgt) if src else '',
        _goh_route_from_scene(scene=operation_scene))
    version = (goh_leg_thickness.BODY_CURVE_VERSION if safe_leg_radius else
               13 if standard else
               goh_clothing_geometry.BODY_CURVE_VERSION if tight_lower_follow else 11)
    torso_settings = (_standard_mmd_torso_settings(operation_scene)
                      if standard else {})
    torso_signature = json.dumps(torso_settings, sort_keys=True)
    ik_enabled = _goh_ik_updown_enabled(operation_scene)
    ik_factor = (_goh_ik_updown_multiplier(operation_scene)
                 if ik_enabled else 1.0)
    foot_factor = _goh_foot1_spacing(operation_scene)
    thigh_factor = _goh_thigh_width(operation_scene)
    calf_factor = _goh_calf_width(operation_scene)
    # Once standard MMD leg pivots are narrowed in the skeleton pass, the
    # historical 1.06/1.04 defaults would widen the frozen mesh a second time.
    # Keep custom panel values active, but neutralize only those old defaults.
    if (src is not None and src.get('mowas2_standard_mmd_leg_anchor')
            and detect_source_mode(src=src, tgt=tgt) == 'mmd'):
        if abs(foot_factor - 1.06) <= 1e-6:
            foot_factor = 1.0
        if abs(thigh_factor - 1.04) <= 1e-6:
            thigh_factor = 1.0
        if abs(calf_factor - 1.03) <= 1e-6:
            calf_factor = 1.0
    hip_thick = _goh_hip_thickness(operation_scene)
    thigh_thick = _goh_thigh_thickness(operation_scene)
    calf_thick = _goh_calf_thickness(operation_scene)
    if mesh is None or src is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/source/target'}

    legacy_version = int(mesh.get('mowas2_shoulder_geometry_version', 0))
    if (force and bool(mesh.get('mowas2_frozen'))
            and legacy_version < migration_version):
        return {'changed': 0, 'skipped': 'v132 body preview requires re-align'}
    stored_version = int(mesh.get('mowas2_body_curve_version', 0))
    if standard and 0 < stored_version < version:
        _restore_body_curve_arm_contamination(mesh, src, tgt, mirrored)
    if (not force and stored_version >= version
            and (not standard or mesh.get('mowas2_standard_torso_settings') == torso_signature)
            and bool(mesh.get('mowas2_ik_updown_enabled', False)) == ik_enabled
            and abs(float(mesh.get('mowas2_ik_updown_multiplier', 1.0))
                    - ik_factor) <= 1e-6
            and abs(float(mesh.get('mowas2_foot1_spacing', 1.0))
                    - foot_factor) <= 1e-6
            and abs(float(mesh.get('mowas2_thigh_width', 1.0))
                    - thigh_factor) <= 1e-6
            and abs(float(mesh.get('mowas2_calf_width', 1.0))
                    - calf_factor) <= 1e-6
            and abs(float(mesh.get('mowas2_hip_thickness', 1.0))
                    - hip_thick) <= 1e-6
            and abs(float(mesh.get('mowas2_thigh_thickness', 1.0))
                    - thigh_thick) <= 1e-6
            and abs(float(mesh.get('mowas2_calf_thickness', 1.0))
                    - calf_thick) <= 1e-6):
        return {'changed': 0, 'skipped': 'already adjusted'}

    required = ('foot1l', 'foot1r', 'foot2l', 'foot2r', 'foot3l', 'foot3r',
                'body')
    if (not mesh.vertex_groups
            or not all(name in tgt.pose.bones for name in required)):
        return {'changed': 0, 'skipped': 'missing groups/target leg bones'}

    direct_targets = set(TGT_VG_ORDER)

    def eventual_targets(group_name):
        if group_name in direct_targets:
            return {group_name: 1.0}
        bone = src.data.bones.get(group_name)
        while bone is not None:
            canonical = resolve_pmx_bone(bone.name) or bone.name
            mapping = GFA_TO_GEM2_TARGET.get(canonical)
            if mapping:
                return {name: float(weight) for name, weight in mapping}
            bone = bone.parent
        canonical = resolve_pmx_bone(group_name) or group_name
        mapping = GFA_TO_GEM2_TARGET.get(canonical)
        return ({name: float(weight) for name, weight in mapping}
                if mapping else {})

    def target_name(name):
        if not mirrored:
            return name
        swaps = {
            'foot1l': 'foot1r', 'foot1r': 'foot1l',
            'foot2l': 'foot2r', 'foot2r': 'foot2l',
            'foot3l': 'foot3r', 'foot3r': 'foot3l',
        }
        return swaps.get(name, name)

    ik_groups = {}
    arm_block_groups = set()
    block_limits = {}
    foot_groups = {'l': {}, 'r': {}}
    knee_groups = {'l': {}, 'r': {}}
    ankle_groups = {'l': {}, 'r': {}}
    body_groups = {}
    for group in mesh.vertex_groups:
        raw_targets = eventual_targets(group.name)
        targets = (raw_targets if group.name in direct_targets else
                   {target_name(name): weight
                    for name, weight in raw_targets.items()})
        if any(name.startswith(('clavicle', 'hand', 'palm', 'finger'))
               for name in targets):
            arm_block_groups.add(group.index)
            block_limits[group.index] = (0.25 if standard and all(
                name.startswith('clavicle') for name in targets) else 1e-7)
        if standard and targets.get('head', 0.0) > 0.0:
            arm_block_groups.add(group.index)
            block_limits[group.index] = 1e-7
        if targets.get('ik_updown', 0.0) > 0.0:
            ik_groups[group.index] = targets['ik_updown']
        if standard and targets.get('ik_leftright', 0.0) > 0.0:
            ik_groups[group.index] = max(ik_groups.get(group.index, 0.0),
                                          targets['ik_leftright'] * 0.7)
        if targets.get('body', 0.0) > 0.0:
            body_groups[group.index] = targets['body']
        for side in ('l', 'r'):
            foot_weight = targets.get('foot1' + side, 0.0)
            knee_weight = targets.get('foot2' + side, 0.0)
            ankle_weight = targets.get('foot3' + side, 0.0)
            if foot_weight > 0.0:
                foot_groups[side][group.index] = foot_weight
            if knee_weight > 0.0:
                knee_groups[side][group.index] = knee_weight
            if ankle_weight > 0.0:
                ankle_groups[side][group.index] = ankle_weight
    if not ik_groups and not foot_groups['l'] and not foot_groups['r']:
        return {'changed': 0, 'skipped': 'no body-curve vertex groups'}

    source_regions = {}
    if standard:
        for role in ('neck', 'head', 'torso', 'clavicle', 'arm', 'body'):
            attr = mesh.data.attributes.get('gem2_source_' + role + '_weight')
            if attr is None:
                raise RuntimeError('标准 PMX 缺少源身形区域基准，请重新执行步骤3。')
            source_regions[role] = [v.value for v in attr.data]
    def source_blocked(index):
        return (source_regions['neck'][index] >= .99999
                or source_regions['arm'][index] > 1e-7
                or source_regions['head'][index] >= .99999)
    ik_vertices = {
        vertex.index for vertex in mesh.data.vertices
        if (any(assignment.group in ik_groups and assignment.weight > 1e-7
                for assignment in vertex.groups)
            and not any(assignment.group in arm_block_groups
                        and assignment.weight > block_limits.get(assignment.group, 1e-7)
                        for assignment in vertex.groups))
    }
    if standard:
        ik_vertices = {v.index for v in mesh.data.vertices
                       if source_regions['torso'][v.index] > 1e-7 and not source_blocked(v.index)}
    foot_vertices = {
        vertex.index for vertex in mesh.data.vertices
        if any(assignment.group in foot_groups['l']
               or assignment.group in foot_groups['r']
               or assignment.group in knee_groups['l']
               or assignment.group in knee_groups['r']
               or assignment.group in ankle_groups['l']
               or assignment.group in ankle_groups['r']
               or (assignment.group in body_groups and (
                   not standard or source_regions['body'][vertex.index] > 1e-7))
               for assignment in vertex.groups)
    }
    body_verts, follow_verts = _body_curve_layer_vertices(mesh)
    # Clothing at thigh height can belong to an arm (long gloves/sleeves).
    # Exclude it by source anatomy, even after casting removed source groups.
    protected = {v.index for v in mesh.data.vertices
                 if any(a.group in arm_block_groups
                        and a.weight > block_limits.get(a.group, 1e-7)
                        for a in v.groups)}
    if standard:
        protected.update(i for i in range(len(mesh.data.vertices))
                         if source_blocked(i))
    follow_verts -= protected
    foot_vertices -= protected
    ik_attribute = mesh.data.attributes.get('gem2_ik_updown_width_base')
    foot_attribute = mesh.data.attributes.get('gem2_foot1_spacing_base')
    restored = 0
    if ik_attribute is not None:
        restored += _restore_point_vectors(mesh, ik_attribute, ik_vertices)
    if foot_attribute is not None:
        # Include garment-only vertices: they can move with zero leg weight.
        restored += _restore_point_vectors(
            mesh, foot_attribute, foot_vertices | follow_verts)
    torso_factor = 1.0
    torso_auto = 1.0
    if standard and torso_settings['mode'] != 'OFF':
        # Sample neutral/restored torso geometry so moving a slider does not
        # cancel itself via a remeasured, already-enlarged chest.
        center = (_rest_wpos(tgt, 'foot1l') + _rest_wpos(tgt, 'foot1r')) * 0.5
        waist_z = _rest_wpos(tgt, 'body').z
        top_z = min(_rest_wpos(tgt, 'hand1l').z, _rest_wpos(tgt, 'hand1r').z)
        span = max(top_z - waist_z, 1e-4)
        hip_samples, chest_samples = [], []
        for vertex in mesh.data.vertices:
            weights = {g.group: g.weight for g in vertex.groups}
            if source_blocked(vertex.index):
                continue
            point = mesh.matrix_world @ vertex.co
            radius = ((point.x-center.x)**2 + (point.y-center.y)**2)**0.5
            u = (point.z-waist_z)/span
            chest_weight = source_regions['torso'][vertex.index]
            hip_weight = sum(weights.get(i, 0.0)*w for i,w in body_groups.items())
            if -.15 <= u <= .25 and hip_weight >= .3:
                hip_samples.append(radius)
            if .35 <= u <= .85 and chest_weight >= .3:
                chest_samples.append(radius)
        if len(hip_samples) >= 12 and len(chest_samples) >= 12:
            hip_samples.sort(); chest_samples.sort()
            hip = hip_samples[int(.8*(len(hip_samples)-1))]
            chest = chest_samples[int(.8*(len(chest_samples)-1))]
            ratio = hip / max(chest, 1e-4)
            if ratio > 1.05:
                torso_auto = min(1.20, ratio)
        torso_factor = torso_settings['bulk'] * (
            torso_auto if torso_settings['mode'] == 'AUTO' else 1.0)
    ik_active = abs(ik_factor - 1.0) > 1e-6 or abs(torso_factor - 1.0) > 1e-6
    foot_active = (abs(foot_factor - 1.0) > 1e-6
                   or abs(thigh_factor - 1.0) > 1e-6
                   or abs(calf_factor - 1.0) > 1e-6
                   or abs(hip_thick - 1.0) > 1e-6
                   or abs(thigh_thick - 1.0) > 1e-6
                   or abs(calf_thick - 1.0) > 1e-6)
    if ik_attribute is None and ik_active:
        ik_attribute = _ensure_point_vector_attribute(
            mesh, 'gem2_ik_updown_width_base')
    if foot_attribute is None and foot_active:
        foot_attribute = _ensure_point_vector_attribute(
            mesh, 'gem2_foot1_spacing_base')

    def world_head(name):
        return _rest_wpos(tgt, name)

    left = world_head('foot1l')
    right = world_head('foot1r')
    body_z = world_head('body').z
    lateral = left - right
    if lateral.length <= 1e-7:
        return {'changed': 0, 'skipped': 'zero foot1 span'}
    lateral.normalize()
    center = (left + right) * 0.5
    torso_center = _standard_mmd_torso_center(tgt) if standard else center
    neck_fade_start = neck_fade_end = None
    if standard and all(n in src.pose.bones for n in ('Neck', 'Head')):
        neck_z = _pose_head_world(src, 'Neck').z
        neck_length = max(.25, abs(_pose_head_world(src, 'Head').z - neck_z))
        neck_fade_end = neck_z - .5 * neck_length
        neck_fade_start = neck_fade_end - neck_length
    mesh_world = mesh.matrix_world
    world_to_local = mesh_world.inverted_safe().to_3x3()
    foot_geometry = {}
    for side in ('l', 'r'):
        root = world_head('foot1' + side)
        knee = world_head('foot2' + side)
        ankle = world_head('foot3' + side)
        thigh = knee - root
        calf = ankle - knee
        if thigh.length <= 1e-7 or calf.length <= 1e-7:
            continue
        foot_geometry[side] = {
            'root': root, 'knee': knee, 'ankle': ankle,
            'thigh_axis': thigh.normalized(), 'thigh_len': thigh.length,
            'calf_axis': calf.normalized(), 'calf_len': calf.length,
        }

    def _leg_axis_radius(point, geo):
        t_th = (point - geo['root']).dot(geo['thigh_axis']) / geo['thigh_len']
        t_cf = 1.0 + (point - geo['knee']).dot(geo['calf_axis']) / geo['calf_len']
        t = t_th if t_th <= 1.02 else t_cf
        if t <= 1.0:
            along = max(-0.45, min(1.05, t)) * geo['thigh_len']
            origin = geo['root'] + geo['thigh_axis'] * along
            axis = geo['thigh_axis']
        else:
            along = max(0.0, min(1.05, t - 1.0)) * geo['calf_len']
            origin = geo['knee'] + geo['calf_axis'] * along
            axis = geo['calf_axis']
        radial = point - origin
        radial = radial - axis * radial.dot(axis)
        radial.z = 0.0
        return t, origin, axis, radial

    # Per-garment upper-body follow strength (tight = same as skin).
    cloth_gain = _cloth_follow_gain(mesh) if ik_active and follow_verts else {}
    radius_source = (foot_vertices & body_verts) if body_verts else foot_vertices
    radius_bins = {'l': {}, 'r': {}}
    for index in radius_source:
        point = mesh_world @ mesh.data.vertices[index].co
        signed = (point - center).dot(lateral)
        side = 'l' if signed >= 0.0 else 'r'
        if side not in foot_geometry:
            continue
        t, _origin, _axis, radial = _leg_axis_radius(point, foot_geometry[side])
        if radial.length < 0.12:
            continue
        key = round(t * 16.0) / 16.0
        radius_bins[side].setdefault(key, []).append(radial.length)
    radius_profile = {'l': {}, 'r': {}}
    region_peak = {'l': {'hip': 1.0, 'thigh': 1.0, 'calf': 1.0},
                   'r': {'hip': 1.0, 'thigh': 1.0, 'calf': 1.0}}
    for side in ('l', 'r'):
        med = {}
        for key, samples in radius_bins[side].items():
            if len(samples) < 3:
                continue
            samples.sort()
            med[key] = samples[len(samples) // 2]
        keys = sorted(med)
        smooth = {}
        for i, key in enumerate(keys):
            neigh = [med[keys[j]] for j in (i - 1, i, i + 1)
                     if 0 <= j < len(keys)]
            smooth[key] = sum(neigh) / float(len(neigh))
        radius_profile[side] = smooth
        if smooth:
            hip_vals = [v for k, v in smooth.items() if k <= 0.30]
            thigh_vals = [v for k, v in smooth.items() if 0.0 <= k <= 1.05]
            calf_vals = [v for k, v in smooth.items() if 0.85 <= k <= 1.90]
            region_peak[side]['hip'] = max(hip_vals) if hip_vals else 1.0
            region_peak[side]['thigh'] = max(thigh_vals) if thigh_vals else 1.0
            region_peak[side]['calf'] = max(calf_vals) if calf_vals else 1.0

    def _sample_radius(side, t):
        smooth = radius_profile.get(side) or {}
        if not smooth:
            return 1.0
        keys = sorted(smooth)
        if t <= keys[0]:
            return smooth[keys[0]]
        if t >= keys[-1]:
            return smooth[keys[-1]]
        for left_key, right_key in zip(keys, keys[1:]):
            if left_key <= t <= right_key:
                span = right_key - left_key
                mix = 0.0 if span <= 1e-8 else (t - left_key) / span
                return smooth[left_key] + (smooth[right_key] - smooth[left_key]) * mix
        return 1.0

    changed_vertices = set()
    ik_changed = set()
    foot_changed = set()
    maximum_move = 0.0
    union_vertices = ik_vertices | foot_vertices | follow_verts
    lower_displacements = {}
    clothing_plan = {'matches': []}
    if tight_lower_follow and foot_active:
        # Match the pre-slider skin field. Fitted crotches must not use the
        # loose-skirt inward expansion. Upper-body and arm passes stay intact.
        clothing_plan = goh_clothing_geometry.build_plan(
            mesh, body_verts & (foot_vertices | ik_vertices), follow_verts,
            protected, _cloth_follow_gain(mesh),
            min(_rest_wpos(tgt, 'foot3l' if safe_leg_radius else 'foot2l').z,
                _rest_wpos(tgt, 'foot3r' if safe_leg_radius else 'foot2r').z),
            body_z + 0.5 * max(g['thigh_len'] for g in foot_geometry.values()))
        if safe_leg_radius:
            clothing_plan = goh_leg_thickness.protect_clothing_plan(
                mesh, clothing_plan, foot_geometry, center, lateral,
                (left - right).length * 0.5)
    for index in union_vertices:
        vertex = mesh.data.vertices[index]
        point_world = mesh_world @ vertex.co
        delta_world = Vector()
        ik_weight = 0.0
        arm_blocked = False
        foot_weights = {'l': 0.0, 'r': 0.0}
        knee_weights = {'l': 0.0, 'r': 0.0}
        ankle_weights = {'l': 0.0, 'r': 0.0}
        body_weight = 0.0
        for assignment in vertex.groups:
            if (assignment.group in arm_block_groups
                    and assignment.weight > block_limits.get(assignment.group, 1e-7)):
                arm_blocked = True
            ik_weight += (assignment.weight
                          * ik_groups.get(assignment.group, 0.0))
            body_weight += (assignment.weight
                            * body_groups.get(assignment.group, 0.0))
            for side in ('l', 'r'):
                foot_weights[side] += (
                    assignment.weight
                    * foot_groups[side].get(assignment.group, 0.0))
                knee_weights[side] += (
                    assignment.weight
                    * knee_groups[side].get(assignment.group, 0.0))
                ankle_weights[side] += (
                    assignment.weight
                    * ankle_groups[side].get(assignment.group, 0.0))
        follow = index in follow_verts
        if standard:
            ik_weight = source_regions['torso'][index]
            # A binary neck/clavicle cutoff leaves a visible collar ring when
            # adjacent chest vertices receive the user's width/bulk settings.
            # Fade mixed weights continuously; full neck/head and arms stay fixed.
            collar_share = min(1.0, source_regions['neck'][index]
                               + source_regions['head'][index]
                               + source_regions['clavicle'][index])
            ik_weight *= 1.0 - _smoothstep01(collar_share)
            # Shoulder reweighting can peel armpit mass to body. That must
            # never turn upper torso vertices into hip-slider candidates.
            body_weight = source_regions['body'][index]
            arm_blocked = source_blocked(index)
            if neck_fade_end is not None:
                ik_weight *= 1.0 - _smoothstep01(
                    (point_world.z - neck_fade_start) / (neck_fade_end - neck_fade_start))
        if ik_active and ik_weight > 1e-7 and not arm_blocked:
            # Garments ride the torso slider by their measured fit: a tight
            # top expands by exactly the skin factor, a coat keeps most of its
            # own flare, and skipped shells (wings/capes/sleeves) stay put.
            # The vertex's own ik_updown weight already keeps skirts and
            # trousers out of this pass.
            gain = cloth_gain.get(index, 0.0) if follow else 1.0
            if gain > 1e-6:
                signed_width = (point_world - torso_center).dot(lateral)
                contribution = (lateral * signed_width * (ik_factor * torso_factor - 1.0)
                                * min(1.0, ik_weight) * gain)
                if standard:
                    # Thickness uses the same baseline/selection as width;
                    # neither pass can restore away the other one's slider.
                    depth = point_world - torso_center - lateral * signed_width
                    depth.z = 0.0
                    contribution += (depth * (torso_factor - 1.0)
                                     * min(1.0, ik_weight) * gain)
                delta_world += contribution
                if contribution.length > 1e-9:
                    ik_changed.add(index)
        upper_delta = delta_world.copy() if tight_lower_follow else None
        if safe_leg_radius and foot_active and index not in protected:
            # Only skin uses the analytic leg field. Fitted underwear/tights/
            # socks receive the matched skin delta below; unmatched/loose
            # layers are kept rather than expanded across the crotch.
            if not follow and (not body_verts or index in body_verts):
                signed = (point_world - center).dot(lateral)
                side = 'l' if signed >= 0.0 else 'r'
                if side in foot_geometry:
                    leg_weight = (foot_weights[side] + knee_weights[side]
                                  + ankle_weights[side] + body_weight)
                    # Source pelvis/thigh blends must not make proximal thigh
                    # shape adjustment patchy. The spatial field covers the
                    # whole hip-to-knee segment, with an independent central
                    # groin lock; bone-casting weights themselves stay intact.
                    contribution = goh_leg_thickness.displacement(
                        point_world, foot_geometry[side], center, lateral,
                        (left - right).length * 0.5, leg_weight,
                        thigh_thick, calf_thick)
                    if contribution.length > 1e-9:
                        delta_world += contribution
                        foot_changed.add(index)
        elif foot_active and index not in protected:
            signed = (point_world - center).dot(lateral)
            side = 'l' if signed >= 0.0 else 'r'
            if side in foot_geometry:
                pair = (foot_weights[side] + knee_weights[side]
                        + ankle_weights[side])
                influence = min(1.0, pair + body_weight)
                geo = foot_geometry[side]
                t_th = ((point_world - geo['root']).dot(geo['thigh_axis'])
                        / geo['thigh_len'])
                t_cf = 1.0 + ((point_world - geo['knee']).dot(geo['calf_axis'])
                              / geo['calf_len'])
                t = t_th if t_th <= 1.02 else t_cf
                if pair <= 0.05 and body_weight > 0.08:
                    t = min(t, -0.15)
                # Clothing/skirt on the lower body follows the sliders even
                # when bone weights are weak. Do not drag sleeves/wings:
                # only hip→calf parameter range.
                if follow and -0.30 <= t <= 1.80:
                    influence = max(influence, 0.92)
                w_hip = 1.0 - _smoothstep01((t + 0.05) / 0.42)
                w_calf = _smoothstep01((t - 0.82) / 0.50)
                w_thigh = max(0.0, 1.0 - w_hip - w_calf)
                w_sum = w_hip + w_thigh + w_calf
                if w_sum > 1e-8:
                    w_hip /= w_sum
                    w_thigh /= w_sum
                    w_calf /= w_sum
                f_out = (foot_factor * w_hip
                         + thigh_factor * w_thigh
                         + calf_factor * w_calf)
                f_th = (hip_thick * w_hip
                        + thigh_thick * w_thigh
                        + calf_thick * w_calf)
                if influence > 1e-7 and abs(f_out - 1.0) > 1e-6:
                    lat_fade = 1.0
                    if (not follow and body_weight > 0.08
                            and pair <= 0.20):
                        lat_fade = _smoothstep01((abs(signed) - 0.45) / 0.50)
                    # Inner crotch / tights / groin stay put on SKIN only.
                    # Applying this fade to a skirt hem tears the inner rim.
                    crotch_fade = 1.0 if follow else _smoothstep01(
                        (abs(signed) - 0.90) / 0.95)
                    # Do not carry calf outward onto the foot; that made a
                    # wider stump at the ankle junction.
                    ankle_out_fade = 1.0 - _smoothstep01((t - 1.48) / 0.50)
                    contribution = (lateral * signed * (f_out - 1.0)
                                    * influence * lat_fade * crotch_fade
                                    * ankle_out_fade)
                    if contribution.length > 1e-9:
                        delta_world += contribution
                        foot_changed.add(index)
                if influence > 1e-7 and abs(f_th - 1.0) > 1e-6:
                    t, _origin, _axis, radial = _leg_axis_radius(
                        point_world, geo)
                    ankle_fade = 1.0 - _smoothstep01((t - 1.72) / 0.28)
                    r_loc = _sample_radius(side, t)
                    r_ref = (region_peak[side]['hip'] * w_hip
                             + region_peak[side]['thigh'] * w_thigh
                             + region_peak[side]['calf'] * w_calf)
                    # Skirt/clothes already have their own flare. Multiplying
                    # by r_loc/r_ref exaggerates existing hem wobble into a
                    # sawtooth. Use uniform slider scale on clothing.
                    if follow:
                        shape = 1.0
                    else:
                        shape = max(0.28, min(1.0, r_loc / max(r_ref, 1e-6)))
                    crotch_fade = 1.0 if follow else _smoothstep01(
                        (abs(signed) - 0.90) / 0.95)
                    thick = 1.0 + ((f_th - 1.0) * influence
                                   * ankle_fade * shape * crotch_fade)
                    # Skin: only expand away from the midline so the inner
                    # thigh does not puff into the groin. Clothing keeps the
                    # full radial so inner/outer skirt hem stay together.
                    if not follow:
                        outward = lateral if signed >= 0.0 else -lateral
                        inward = max(0.0, -radial.dot(outward))
                        radial = radial + outward * inward
                    contribution = radial * (thick - 1.0)
                    contribution.z = 0.0
                    if contribution.length > 1e-9:
                        delta_world += contribution
                        foot_changed.add(index)
        if tight_lower_follow:
            lower_displacements[index] = delta_world - upper_delta
        delta_local = world_to_local @ delta_world
        if delta_local.length <= 1e-9:
            continue
        vertex.co += delta_local
        changed_vertices.add(index)
        maximum_move = max(maximum_move, delta_local.length)

    clothing_result = None
    if tight_lower_follow:
        clothing_result = goh_clothing_geometry.apply_plan(
            mesh, clothing_plan, lower_displacements)
        changed_vertices.update(clothing_result.pop('changed_indices'))
        maximum_move = max(maximum_move, clothing_result['maximum_correction'])
        mesh['gem2_goh_tight_lower_clothing_version'] = goh_clothing_geometry.VERSION
    if changed_vertices or restored:
        mesh.data.update()
        bpy.context.view_layer.update()
    details = {
        'mode': 'body_curve_v4',
        'ik_enabled': bool(ik_enabled),
        'ik_factor': round(float(ik_factor), 7),
        'ik_vertices': len(ik_changed),
        'foot1_spacing': round(float(foot_factor), 7),
        'thigh_width': round(float(thigh_factor), 7),
        'calf_width': round(float(calf_factor), 7),
        'hip_thickness': round(float(hip_thick), 7),
        'thigh_thickness': round(float(thigh_thick), 7),
        'calf_thickness': round(float(calf_thick), 7),
        'foot1_vertices': len(foot_changed),
        'vertices': len(changed_vertices),
        'restored': int(restored),
        'maximum_move': round(float(maximum_move), 7),
        'mirrored_source': bool(mirrored),
    }
    if _goh_preserve_narrow_lower_body(operation_scene):
        details['lower_body_policy'] = _goh_lower_body_policy(operation_scene)
        details['safe_leg_radius_version'] = goh_leg_thickness.VERSION
        details['safe_leg_radius_depth_follow_ratio'] = goh_leg_thickness.DEPTH_FOLLOW_RATIO
        details['safe_leg_radius_thigh_full_range'] = [goh_leg_thickness.ROOT_FULL,
                                                     goh_leg_thickness.THIGH_TO_CALF_START]
        details['safe_leg_radius_weight_policy'] = 'leg_plus_pelvis_membership_spatial_groin_lock'
    if clothing_result is not None:
        details['tight_lower_clothing'] = clothing_result
        if safe_leg_radius:
            clothing_result['groin_ankle_protected_matches'] = clothing_plan.get(
                'groin_ankle_protected_matches', 0)
    mesh['mowas2_body_curve_version'] = version
    mesh['mowas2_shoulder_geometry_version'] = migration_version
    mesh['mowas2_shoulder_scale'] = 1.0
    mesh['mowas2_ik_updown_enabled'] = bool(ik_enabled)
    mesh['mowas2_ik_updown_multiplier'] = float(ik_factor)
    mesh['mowas2_foot1_spacing'] = float(foot_factor)
    mesh['mowas2_thigh_width'] = float(thigh_factor)
    mesh['mowas2_calf_width'] = float(calf_factor)
    mesh['mowas2_hip_thickness'] = float(hip_thick)
    mesh['mowas2_thigh_thickness'] = float(thigh_thick)
    mesh['mowas2_calf_thickness'] = float(calf_thick)
    if standard:
        details.update(torso_mode=torso_settings['mode'], torso_auto=torso_auto, torso_factor=torso_factor)
        mesh['mowas2_standard_torso_settings'] = torso_signature
    mesh['mowas2_body_curve_details'] = json.dumps(details, sort_keys=True)
    mesh['mowas2_shoulder_geometry_details'] = mesh['mowas2_body_curve_details']
    print('[body] ik %.3f hip %.3f thigh %.3f calf %.3f: %d verts, max %.6f'
          % (ik_factor, foot_factor, thigh_factor, calf_factor,
             len(changed_vertices), maximum_move))
    return {'changed': len(changed_vertices), 'restored': restored,
            'details': details}


def goh_adjust_shoulder_geometry(mesh, src, tgt, mirrored=False, force=False):
    """Compatibility wrapper for v132 callers."""
    return goh_adjust_body_curve_geometry(mesh, src, tgt, mirrored, force)


def goh_adjust_upper_body_xy_thickness(mesh, src, tgt, mirrored=False,
                                       force=False):
    """Thicken torso, neck and head in world XY to match hip bulk.

    GFA's KK branch skips the GF2 root/width scale (it would also enlarge
    the feet) and instead records PerStep^0.5 for an optional ik_updown
    XY pass. This always-on freeze pass does that for the whole upper
    column, including Head/Neck, without changing Z.
    """
    if src is not None and detect_source_mode(src=src, tgt=tgt) == 'mmd':
        return {'changed': 0, 'skipped': 'standard torso handled by body sliders'}
    version = UPPER_BODY_XY_THICK_VERSION
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    stored = int(mesh.get('mowas2_upper_xy_thick_version', 0))
    if not force and stored >= version:
        return {'changed': 0, 'skipped': 'already adjusted'}
    if 'body' not in tgt.data.bones:
        return {'changed': 0, 'skipped': 'missing body bone'}

    direct_targets = set(TGT_VG_ORDER)

    def eventual_targets(group_name):
        if group_name in direct_targets:
            return {group_name: 1.0}
        if src is None:
            return {}
        bone = src.data.bones.get(group_name)
        while bone is not None:
            canonical = resolve_pmx_bone(bone.name) or bone.name
            mapping = GFA_TO_GEM2_TARGET.get(canonical)
            if mapping:
                return {name: float(weight) for name, weight in mapping}
            bone = bone.parent
        canonical = resolve_pmx_bone(group_name) or group_name
        mapping = GFA_TO_GEM2_TARGET.get(canonical)
        return ({name: float(weight) for name, weight in mapping}
                if mapping else {})

    upper_ids = {}
    hip_ids = {}
    arm_ids = set()
    for group in mesh.vertex_groups:
        targets = eventual_targets(group.name)
        if any(name.startswith(('hand', 'palm', 'finger'))
               for name in targets):
            arm_ids.add(group.index)
        if targets.get('head', 0.0) > 0.0 or targets.get('ik_updown', 0.0) > 0.0:
            upper_ids[group.index] = max(targets.get('head', 0.0),
                                         targets.get('ik_updown', 0.0),
                                         upper_ids.get(group.index, 0.0))
        if targets.get('body', 0.0) > 0.0:
            upper_ids[group.index] = max(targets.get('body', 0.0) * 0.55,
                                         upper_ids.get(group.index, 0.0))
            hip_ids[group.index] = max(targets.get('body', 0.0),
                                       hip_ids.get(group.index, 0.0))
        if targets.get('ik_leftright', 0.0) > 0.0:
            upper_ids[group.index] = max(targets.get('ik_leftright', 0.0) * 0.70,
                                         upper_ids.get(group.index, 0.0))
        if targets.get('clavicle_left', 0.0) > 0.0 or targets.get(
                'clavicle_right', 0.0) > 0.0:
            upper_ids[group.index] = max(
                0.35 * max(targets.get('clavicle_left', 0.0),
                           targets.get('clavicle_right', 0.0)),
                upper_ids.get(group.index, 0.0))
        for name, weight in targets.items():
            if name.startswith('foot1') and weight > 0.0:
                hip_ids[group.index] = max(hip_ids.get(group.index, 0.0),
                                           float(weight))
    if not upper_ids:
        return {'changed': 0, 'skipped': 'no upper-body groups'}

    mesh_world = mesh.matrix_world
    body_xy = (_rest_wpos(tgt, 'body').x, _rest_wpos(tgt, 'body').y)
    hip_r = []
    chest_r = []
    for vertex in mesh.data.vertices:
        weights = {item.group: float(item.weight) for item in vertex.groups}
        if any(weights.get(i, 0.0) >= 0.35 for i in arm_ids):
            continue
        world = mesh_world @ vertex.co
        radius = math.sqrt((world.x - body_xy[0]) ** 2
                           + (world.y - body_xy[1]) ** 2)
        hip_w = sum(weights.get(i, 0.0) * hip_ids[i] for i in hip_ids)
        up_w = sum(weights.get(i, 0.0) * upper_ids[i] for i in upper_ids)
        if hip_w >= 0.30 and 14.5 <= world.z <= 22.5 and radius >= 0.45:
            hip_r.append(radius)
        if up_w >= 0.30 and 24.0 <= world.z <= 30.5 and radius >= 0.35:
            chest_r.append(radius)

    def p80(values):
        if len(values) < 12:
            return None
        values = sorted(values)
        return values[int((len(values) - 1) * 0.80)]

    hip = p80(hip_r)
    chest = p80(chest_r)
    auto = 1.0
    if hip is not None and chest is not None and chest > 1e-4:
        auto = hip / chest
    gfa_base = 1.0
    if src is not None:
        try:
            gfa_base = float(src.get('goh_ik_updown_scale_factor', 1.0) or 1.0)
        except (TypeError, ValueError):
            gfa_base = 1.0
    if gfa_base > 1.02:
        auto = max(auto, 1.0 + (gfa_base - 1.0) * 0.50)
    factor = max(UPPER_BODY_XY_THICK_MIN,
                 min(UPPER_BODY_XY_THICK_MAX, auto))
    attribute = mesh.data.attributes.get('gem2_upper_xy_thick_base')
    restored = (_restore_point_vectors(
        mesh, attribute, set(range(len(mesh.data.vertices))))
                if attribute is not None else 0)
    if abs(factor - 1.0) <= 1e-4:
        mesh['mowas2_upper_xy_thick_version'] = version
        mesh['mowas2_upper_xy_thick_factor'] = 1.0
        print('[upper-xy] factor 1.000 (already matches hip), skip')
        return {'changed': 0, 'restored': restored, 'factor': 1.0}
    if attribute is None:
        attribute = _ensure_point_vector_attribute(
            mesh, 'gem2_upper_xy_thick_base')

    world_to_local = mesh_world.inverted_safe().to_3x3()
    changed = 0
    maximum = 0.0
    for vertex in mesh.data.vertices:
        weights = {item.group: float(item.weight) for item in vertex.groups}
        if any(weights.get(i, 0.0) >= 0.40 for i in arm_ids):
            continue
        strength = sum(weights.get(i, 0.0) * upper_ids[i] for i in upper_ids)
        if strength < 0.12:
            continue
        world = mesh_world @ vertex.co
        # Fade out toward the hips so the already-thick legs stay put.
        fade_hip = _smoothstep01((world.z - 18.5) / 4.0)
        strength = min(1.0, strength) * fade_hip
        if strength < 1e-4:
            continue
        dx = world.x - body_xy[0]
        dy = world.y - body_xy[1]
        delta_world = Vector((dx * (factor - 1.0) * strength,
                              dy * (factor - 1.0) * strength,
                              0.0))
        local = world_to_local @ delta_world
        if local.length <= 1e-9:
            continue
        vertex.co += local
        changed += 1
        maximum = max(maximum, local.length)

    if changed or restored:
        mesh.data.update()
        bpy.context.view_layer.update()
    details = {
        'mode': 'upper_body_xy_thick_v1',
        'factor': round(float(factor), 6),
        'auto': round(float(auto), 6),
        'hip_p80': None if hip is None else round(float(hip), 6),
        'chest_p80': None if chest is None else round(float(chest), 6),
        'gfa_ik_base': round(float(gfa_base), 6),
        'vertices': int(changed),
        'restored': int(restored),
        'maximum_move': round(float(maximum), 6),
    }
    mesh['mowas2_upper_xy_thick_version'] = version
    mesh['mowas2_upper_xy_thick_factor'] = float(factor)
    mesh['mowas2_upper_xy_thick_details'] = json.dumps(details, sort_keys=True)
    print('[upper-xy] factor %.3f (hip/chest auto %.3f, GFA base %.3f): '
          '%d verts, max %.4f'
          % (factor, auto, gfa_base, changed, maximum))
    return {'changed': changed, 'restored': restored, 'details': details}


def goh_smooth_ankle_junction(mesh, tgt, force=False):
    """Blend calf XY radius into the foot so the ankle is not a wide step.

    Calf outward used to continue onto the shoe, and the foot mesh is already
    much wider than the shaft.  Around foot3, lerp radius from the lower-calf
    measurement toward the native foot, keeping Z (alignment height) unchanged.
    """
    version = 5
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'reason': 'missing mesh/target'}
    operation_scene = _scene_for_objects(mesh, tgt)
    if not force and int(mesh.get('mowas2_ankle_smooth_version', 0)) >= version:
        return {'changed': 0, 'reason': 'already applied'}
    required = ('foot2l', 'foot2r', 'foot3l', 'foot3r')
    if not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'reason': 'missing foot bones'}
    groups = {group.name: group for group in mesh.vertex_groups}

    def eventual_targets(group_name):
        if group_name in ('foot2l', 'foot2r', 'foot3l', 'foot3r'):
            return {group_name: 1.0}
        bone = None
        src = None
        try:
            from .bone_mapping_v2 import resolve_pmx_bone, GFA_TO_GEM2_TARGET
        except Exception:
            resolve_pmx_bone = None
            GFA_TO_GEM2_TARGET = {}
        # Walk the source bone chain when present so KK cf_s_leg* count.
        for obj in (operation_scene.objects
                    if operation_scene is not None else ()):
            if obj.type == 'ARMATURE' and group_name in obj.data.bones:
                src = obj
                bone = obj.data.bones.get(group_name)
                break
        while bone is not None:
            canonical = (resolve_pmx_bone(bone.name) if resolve_pmx_bone
                         else bone.name) or bone.name
            mapping = GFA_TO_GEM2_TARGET.get(canonical)
            if mapping:
                return {name: float(weight) for name, weight in mapping}
            bone = bone.parent
        canonical = (resolve_pmx_bone(group_name) if resolve_pmx_bone
                     else group_name) or group_name
        mapping = GFA_TO_GEM2_TARGET.get(canonical)
        return ({name: float(weight) for name, weight in mapping}
                if mapping else {})

    knee_ids = {'l': set(), 'r': set()}
    ankle_ids = {'l': set(), 'r': set()}
    seed_ids = set()
    for group in mesh.vertex_groups:
        targets = eventual_targets(group.name)
        for name, weight in targets.items():
            if weight <= 0.0:
                continue
            if name.startswith('foot2'):
                knee_ids['l' if name.endswith('l') else 'r'].add(group.index)
                seed_ids.add(group.index)
            elif name.startswith('foot3'):
                ankle_ids['l' if name.endswith('l') else 'r'].add(group.index)
                seed_ids.add(group.index)
    mesh_world = mesh.matrix_world.copy()
    mesh_inv = mesh_world.inverted_safe()
    seed = [vertex.index for vertex in mesh.data.vertices
            if any(a.group in seed_ids and a.weight > 0.08
                   for a in vertex.groups)]
    attribute = mesh.data.attributes.get('gem2_ankle_smooth_base')
    restored = 0
    if attribute is None and seed:
        _ensure_point_vector_attribute(mesh, 'gem2_ankle_smooth_base')
    elif attribute is not None:
        restored = _restore_point_vectors(mesh, attribute, seed)
    # v5: keep the modeled calf-to-instep curve.  Earlier radius meets
    # either flared into a mushroom or cinched the ankle off the foot.
    # Outward still fades at the ankle in body_curve; no extra XY scale.
    details = {'mode': 'restore_modeled_ankle', 'restored': int(restored)}
    mesh['mowas2_ankle_smooth_version'] = version
    mesh['mowas2_ankle_smooth_details'] = json.dumps(details, sort_keys=True)
    if restored:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[ankle] restored modeled junction: %d verts' % restored)
    return {'changed': int(restored), 'details': details}


def goh_adjust_arm_inset_geometry(mesh, src, tgt, mirrored=False, force=False):
    """Rigidly translate each complete arm toward/away from the body center.

    Pure arm vertices receive one constant side translation, so upper arm,
    forearm, wrist, hand, fingers and attached accessories keep their internal
    lengths and proportions. Mixed clavicle/torso seam vertices blend by arm
    weight. Target rest bones and animation pivots are never edited.
    """
    version = 1
    operation_scene = _scene_for_objects(mesh, src, tgt)
    factor = _goh_arm_span_scale(operation_scene)
    if mesh is None or src is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/source/target'}
    stored_version = int(mesh.get('mowas2_arm_inset_version', 0))
    stored_factor = float(mesh.get('mowas2_arm_span_scale', factor))
    if (not force and stored_version >= version
            and abs(stored_factor - factor) <= 1e-6):
        return {'changed': 0, 'skipped': 'already adjusted'}
    required = ('hand1l', 'hand1r', 'foot1l', 'foot1r')
    if not all(name in tgt.pose.bones for name in required):
        return {'changed': 0, 'skipped': 'missing target arm/lateral bones'}

    direct_targets = set(TGT_VG_ORDER)

    def eventual_targets(group_name):
        if group_name in direct_targets:
            return {group_name: 1.0}
        bone = src.data.bones.get(group_name)
        while bone is not None:
            canonical = resolve_pmx_bone(bone.name) or bone.name
            mapping = GFA_TO_GEM2_TARGET.get(canonical)
            if mapping:
                return {name: float(weight) for name, weight in mapping}
            bone = bone.parent
        canonical = resolve_pmx_bone(group_name) or group_name
        mapping = GFA_TO_GEM2_TARGET.get(canonical)
        return ({name: float(weight) for name, weight in mapping}
                if mapping else {})

    def mirrored_target(name):
        if not mirrored:
            return name
        if name == 'clavicle_left':
            return 'clavicle_right'
        if name == 'clavicle_right':
            return 'clavicle_left'
        if name.startswith(('hand', 'palm', 'finger')):
            if name.endswith('l'):
                return name[:-1] + 'r'
            if name.endswith('r'):
                return name[:-1] + 'l'
        return name

    arm_groups = {'l': {}, 'r': {}}
    for group in mesh.vertex_groups:
        raw_targets = eventual_targets(group.name)
        targets = (raw_targets if group.name in direct_targets else
                   {mirrored_target(name): weight
                    for name, weight in raw_targets.items()})
        for name, weight in targets.items():
            if not name.startswith(('clavicle', 'hand', 'palm', 'finger')):
                continue
            side = ('l' if name.endswith(('l', '_left')) else
                    ('r' if name.endswith(('r', '_right')) else None))
            if side is not None and weight > 0.0:
                arm_groups[side][group.index] = max(
                    arm_groups[side].get(group.index, 0.0), weight)
    if not arm_groups['l'] and not arm_groups['r']:
        return {'changed': 0, 'skipped': 'no arm vertex groups'}

    candidates = {
        vertex.index for vertex in mesh.data.vertices
        if any(assignment.group in arm_groups['l']
               or assignment.group in arm_groups['r']
               for assignment in vertex.groups)
    }
    attribute = mesh.data.attributes.get('gem2_arm_inset_base')
    active = abs(factor - 1.0) > 1e-6
    restored = (_restore_point_vectors(mesh, attribute, candidates)
                if attribute is not None and force else 0)
    if attribute is None and active:
        attribute = _ensure_point_vector_attribute(mesh, 'gem2_arm_inset_base')

    def world_head(name):
        return _rest_wpos(tgt, name)

    left = world_head('hand1l')
    right = world_head('hand1r')
    lateral = world_head('foot1l') - world_head('foot1r')
    if lateral.length <= 1e-7:
        return {'changed': 0, 'skipped': 'zero body lateral axis'}
    lateral.normalize()
    if (left - right).dot(lateral) < 0.0:
        lateral.negate()
    center = (left + right) * 0.5
    translations = {
        'l': lateral * (left - center).dot(lateral) * (factor - 1.0),
        'r': lateral * (right - center).dot(lateral) * (factor - 1.0),
    }
    world_to_local = mesh.matrix_world.inverted_safe().to_3x3()
    local_translations = {
        side: world_to_local @ delta for side, delta in translations.items()
    }
    changed_vertices = set()
    side_vertices = {'l': set(), 'r': set()}
    maximum_move = 0.0
    if active:
        for index in candidates:
            vertex = mesh.data.vertices[index]
            weights = {'l': 0.0, 'r': 0.0}
            for assignment in vertex.groups:
                for side in ('l', 'r'):
                    weights[side] += (assignment.weight
                                      * arm_groups[side].get(
                                          assignment.group, 0.0))
            delta = Vector()
            for side in ('l', 'r'):
                influence = min(1.0, weights[side])
                if influence <= 1e-7:
                    continue
                delta += local_translations[side] * influence
                side_vertices[side].add(index)
            if delta.length <= 1e-9:
                continue
            vertex.co += delta
            changed_vertices.add(index)
            maximum_move = max(maximum_move, delta.length)

    if changed_vertices or restored:
        mesh.data.update()
        bpy.context.view_layer.update()
    details = {
        'mode': 'rigid_whole_arm_inset',
        'factor': round(float(factor), 7),
        'vertices': len(changed_vertices),
        'left_vertices': len(side_vertices['l']),
        'right_vertices': len(side_vertices['r']),
        'restored': int(restored),
        'maximum_move': round(float(maximum_move), 7),
        'left_translation': tuple(round(float(value), 7)
                                  for value in local_translations['l']),
        'right_translation': tuple(round(float(value), 7)
                                   for value in local_translations['r']),
        'mirrored_source': bool(mirrored),
    }
    mesh['mowas2_arm_inset_version'] = version
    mesh['mowas2_arm_span_scale'] = float(factor)
    mesh['mowas2_arm_inset_details'] = json.dumps(details, sort_keys=True)
    print('[arm-inset] factor %.3f: %d vertices, max %.6f'
          % (factor, len(changed_vertices), maximum_move))
    return {'changed': len(changed_vertices), 'restored': restored,
            'details': details}


def _goh_upper_arm_thickness(scene=None):
    """Additional radial factor for the upper arm; independent of forearm/hand."""
    scene = scene or bpy.context.scene
    props = getattr(scene, 'mowas2_props', None)
    return max(0.20, min(5.0, float(getattr(
        props, 'goh_upper_arm_thickness', 1.0))))


def _goh_arm_thickness(scene=None):
    """Radial arm-thickness factor. 1.0 = unchanged; >1 thicker, <1 thinner."""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props, 'goh_arm_thickness', 1.0))
            return max(0.20, min(5.0, value))
    except Exception:
        pass
    return 1.0


def _goh_hand_thickness(scene=None):
    """Independent radial palm/finger factor; never inherits the arm slider."""
    scene = scene or bpy.context.scene
    props = getattr(scene, 'mowas2_props', None)
    return max(0.20, min(5.0, float(getattr(
        props, 'goh_hand_thickness', 1.0))))


@_readable_mesh_export
def goh_adjust_arm_thickness_geometry(mesh, src, tgt, mirrored=False,
                                      force=False, *, continuous_hs2=False):
    """Reversible radial adjustment with independent arm and hand factors.

    The optional upper-arm factor multiplies the arm factor only between
    shoulder and elbow, fading at both joints. The hand factor is absolute,
    not a multiplier of the arm factor. Anatomical weights blend the two
    factors at the wrist, including after binding and top-two reduction.
    Each region uses its own bone axis:

    * hand1 → hand2          upper arm
    * hand2 → hand_rot1      forearm + wrist cuff
    * hand_rot1 → palm3      palm / fingers

    Shoulder root still fades so the chest does not balloon. Wrist is an
    interior joint now, so it is NOT faded. Target rest bones stay put.
    v5 clavicle/shoulder follow is reverted.
    """
    continuous_hs2 = continuous_hs2 or bool(
        mesh is not None and str(mesh.get('mowas2_source_mode','')) == 'hs2')
    source_mode = (str(mesh.get('mowas2_source_mode', ''))
                   if mesh is not None and mesh.get('mowas2_source_mode') else
                   (detect_source_mode(src=src, tgt=tgt) if src else ''))
    source_profile = continuous_hs2 or source_mode in {'mmd', 'kk'}
    recover_segments = source_mode == 'mmd' and not continuous_hs2
    version = 15 if recover_segments else (14 if continuous_hs2 else (13 if source_profile else 8))
    operation_scene = _scene_for_objects(mesh, src, tgt)
    factor = _goh_arm_thickness(operation_scene)
    hand_factor = _goh_hand_thickness(operation_scene)
    upper_factor = _goh_upper_arm_thickness(operation_scene)
    if mesh is None or src is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/source/target'}
    stored_version = int(mesh.get('mowas2_arm_thickness_version', 0))
    stored_factor = float(mesh.get('mowas2_arm_thickness', 1.0))
    stored_upper = float(mesh.get('mowas2_upper_arm_thickness', 1.0))
    stored_include_hands = bool(mesh.get(
        'mowas2_arm_thickness_include_hands', stored_version != 11))
    stored_hand = float(mesh.get('mowas2_hand_thickness',
                                 stored_factor if stored_include_hands else 1.0))
    if (not force and stored_version >= version
            and abs(stored_factor - factor) <= 1e-6
            and abs(stored_hand - hand_factor) <= 1e-6
            and abs(stored_upper - upper_factor) <= 1e-6):
        result = {'changed': 0, 'skipped': 'already adjusted'}
        if recover_segments:
            result['warnings'] = json.loads(mesh.get(
                'mowas2_arm_thickness_details', '{}')).get('warnings', [])
        return result
    required = ('hand1l', 'hand1r', 'hand2l', 'hand2r',
                'hand_rot1l', 'hand_rot1r')
    if not recover_segments and not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'skipped': 'missing target arm bones'}

    direct_targets = set(TGT_VG_ORDER)

    def eventual_targets(group_name):
        if group_name in direct_targets:
            return {group_name: 1.0}
        bone = src.data.bones.get(group_name)
        while bone is not None:
            canonical = resolve_pmx_bone(bone.name) or bone.name
            if source_profile and canonical in {'HandTwist_L', 'HandTwist_R'}:
                return {'hand2' + canonical[-1].lower(): 1.0}
            mapping = GFA_TO_GEM2_TARGET.get(canonical)
            if mapping:
                return {name: float(weight) for name, weight in mapping}
            bone = bone.parent
        canonical = resolve_pmx_bone(group_name) or group_name
        mapping = GFA_TO_GEM2_TARGET.get(canonical)
        return ({name: float(weight) for name, weight in mapping}
                if mapping else {})

    def mirrored_target(name):
        if not mirrored:
            return name
        if name.endswith('l'):
            return name[:-1] + 'r'
        if name.endswith('r'):
            return name[:-1] + 'l'
        return name

    upper_ids = {'l': {}, 'r': {}}
    fore_ids = {'l': {}, 'r': {}}
    palm_ids = {'l': {}, 'r': {}}
    for group in mesh.vertex_groups:
        raw = eventual_targets(group.name)
        targets = (raw if group.name in direct_targets else
                   {mirrored_target(name): weight
                    for name, weight in raw.items()})
        for name, weight in targets.items():
            side = ('l' if name.endswith('l') else
                    ('r' if name.endswith('r') else None))
            if side is None or weight <= 0.0:
                continue
            if name.startswith('hand1'):
                upper_ids[side][group.index] = max(
                    upper_ids[side].get(group.index, 0.0), weight)
            elif name.startswith(('hand2', 'hand_rot1')):
                # Wrist cuff stays on the forearm axis so it matches the arm.
                fore_ids[side][group.index] = max(
                    fore_ids[side].get(group.index, 0.0), weight)
            elif (name.startswith(('palm', 'finger'))
                  or name.startswith('hand3')):
                palm_ids[side][group.index] = max(
                    palm_ids[side].get(group.index, 0.0), weight)

    def world_head(name):
        return tgt.matrix_world @ tgt.data.bones[name].head_local

    def world_tail(name):
        return tgt.matrix_world @ tgt.data.bones[name].tail_local

    warnings = []
    if recover_segments:
        from .standard_arm_skinning import thickness_segments
        segments, warnings = thickness_segments(mesh, tgt)
        props = getattr(operation_scene, 'mowas2_props', None)
        for message in warnings:
            print('[arm-thick] WARNING:', message)
            if props is not None and message not in props.report:
                props.report += '\nWARNING: ' + message
    else:
        frozen_frames = json.loads(mesh.get('mowas2_frozen_arm_geometry_frame', '{}')) if source_profile else {}
        if source_profile and set(frozen_frames) != {'l', 'r'}:
            raise RuntimeError('PMX 缺少冻结臂轴基准，请重新执行步骤3。')
        segments = {}
        for side in ('l', 'r'):
            h1 = world_head('hand1' + side)
            h2 = world_head('hand2' + side)
            hr = world_head('hand_rot1' + side)
            palm_end = hr
            for hn in ('palm3' + side, 'palm2' + side, 'palm1' + side):
                if hn in tgt.data.bones:
                    palm_end = world_tail(hn)
                    break
            upper_end = h2
            if source_profile:
                frame = frozen_frames[side]
                h1 = Vector(frame['upper_head'])
                upper_end = Vector(frame['upper_end'])
                h2 = Vector(frame['fore_head'])
                hr = Vector(frame['wrist'])
                palm_end = Vector(frame['palm_end'])
            upper = upper_end - h1
            fore = hr - h2
            palm = palm_end - hr
            segments[side] = {
                'upper_o': h1, 'upper_a': upper.normalized(),
                'upper_l': upper.length,
                'fore_o': h2, 'fore_a': (fore.normalized()
                                         if fore.length > 1e-6 else upper.normalized()),
                'fore_l': max(fore.length, 1e-6),
                'palm_o': hr, 'palm_a': (palm.normalized()
                                         if palm.length > 1e-6 else
                                         (fore.normalized() if fore.length > 1e-6
                                          else upper.normalized())),
                'palm_l': max(palm.length, 1e-6),
            }

    def in_arm_groups(assignment):
        gid = assignment.group
        return (gid in upper_ids['l'] or gid in upper_ids['r']
                or gid in fore_ids['l'] or gid in fore_ids['r']
                or gid in palm_ids['l'] or gid in palm_ids['r'])

    # Keep source anatomical influence through casting, shoulder reweighting
    # and the game's top-two reduction. Bound animation previews then use the
    # same thickness field as step 3, without changing gloves or fingers.
    weights_attr = mesh.data.attributes.get('gem2_arm_thickness_weights')
    side_attr = mesh.data.attributes.get('gem2_arm_thickness_side')
    if source_profile and (weights_attr is None or side_attr is None):
        weights_attr = weights_attr or mesh.data.attributes.new(
            name='gem2_arm_thickness_weights', type='FLOAT_VECTOR', domain='POINT')
        side_attr = side_attr or mesh.data.attributes.new(
            name='gem2_arm_thickness_side', type='FLOAT', domain='POINT')
        for vertex in mesh.data.vertices:
            weights = [0.0, 0.0, 0.0]
            scores = {'l': 0.0, 'r': 0.0}
            for assignment in vertex.groups:
                for side in ('l', 'r'):
                    for index, ids in enumerate((upper_ids, fore_ids, palm_ids)):
                        value = assignment.weight * ids[side].get(assignment.group, 0.0)
                        weights[index] += value
                        scores[side] += value
            weights_attr.data[vertex.index].vector = weights
            side_attr.data[vertex.index].value = 1.0 if scores['l'] >= scores['r'] else -1.0
    candidates = ({v.index for v in mesh.data.vertices
                   if sum(weights_attr.data[v.index].vector) > 1e-8}
                  if source_profile else
                  {v.index for v in mesh.data.vertices
                   if any(in_arm_groups(g) for g in v.groups)})
    preserved = set()
    if recover_segments:
        for index in candidates:
            side = 'l' if side_attr.data[index].value > 0.0 else 'r'
            available = segments[side]['available']
            if any(kind not in available and weights_attr.data[index].vector[component] >= 0.05
                   for component, kind in enumerate(('upper', 'fore', 'palm'))):
                preserved.add(index)
        # Keep the current surface when an influential axis cannot be recovered,
        # including on repeated slider changes. Do not reset it to an old base.
        candidates -= preserved
    attribute = mesh.data.attributes.get('gem2_arm_thickness_base')
    active = (abs(factor - 1.0) > 1e-6
              or abs(hand_factor - 1.0) > 1e-6
              or abs(upper_factor - 1.0) > 1e-6)
    need_restore = (attribute is not None
                    and (force or stored_version < version
                         or abs(stored_factor - factor) > 1e-6
                         or abs(stored_hand - hand_factor) > 1e-6
                         or abs(stored_upper - upper_factor) > 1e-6))
    # Version bump must restore EVERY baseline vertex: v2 moved palms that
    # are no longer in *candidates*, so a candidate-only restore would
    # leave the collapsed hand in place.
    restore_ids = (set(range(len(mesh.data.vertices)))
                   if (need_restore and stored_version < version)
                   else candidates)
    restore_ids -= preserved
    restored = (_restore_point_vectors(mesh, attribute, restore_ids)
                if need_restore else 0)
    if attribute is None and active:
        attribute = _ensure_point_vector_attribute(
            mesh, 'gem2_arm_thickness_base')

    mesh_world = mesh.matrix_world.copy()
    mesh_inv = mesh_world.inverted_safe()
    changed_vertices = set()
    maximum_move = 0.0
    if active and not continuous_hs2:
        for index in candidates:
            vertex = mesh.data.vertices[index]
            upper_w = fore_w = palm_w = 0.0
            side_score = {'l': 0.0, 'r': 0.0}
            for assignment in vertex.groups:
                for side in ('l', 'r'):
                    u = upper_ids[side].get(assignment.group, 0.0)
                    f = fore_ids[side].get(assignment.group, 0.0)
                    p = palm_ids[side].get(assignment.group, 0.0)
                    upper_w += assignment.weight * u
                    fore_w += assignment.weight * f
                    palm_w += assignment.weight * p
                    side_score[side] += assignment.weight * (u + f + p)
            if source_profile:
                upper_w, fore_w, palm_w = weights_attr.data[index].vector
                side_score = ({'l': 1.0, 'r': 0.0}
                              if side_attr.data[index].value > 0.0 else
                              {'l': 0.0, 'r': 1.0})
            pair = upper_w + fore_w + palm_w
            if pair < 0.18:
                continue
            side = 'l' if side_score['l'] >= side_score['r'] else 'r'
            seg = segments[side]
            world = mesh_world @ vertex.co
            delta = Vector()
            for kind, origin, axis, length, weight, t_lo, t_hi in (
                    ('upper', seg['upper_o'], seg['upper_a'],
                     seg['upper_l'], upper_w, -0.08, 1.08),
                    ('fore', seg['fore_o'], seg['fore_a'],
                     seg['fore_l'], fore_w, -0.08, 1.12),
                    ('palm', seg['palm_o'], seg['palm_a'],
                     seg['palm_l'], palm_w, -0.20, 1.40)):
                if weight < 0.05 or length <= 1e-6:
                    continue
                rel = world - origin
                along = float(rel.dot(axis))
                t = along / length
                if t < t_lo or t > t_hi:
                    continue
                fade = 1.0
                if kind == 'upper' and t < 0.12:
                    fade = _smoothstep01((t + 0.08) / 0.20)
                elif kind == 'palm' and t > 1.08:
                    fade = _smoothstep01((t_hi - t) / max(1e-6, t_hi - 1.08))
                influence = min(1.0, (weight / pair) * fade)
                if source_profile:
                    # The PMX shoulder cap has a real clavicle→upper-arm
                    # transition. Do not apply the full arm-radius factor to
                    # clavicle-dominant vertices: clothing there otherwise
                    # shows a thickness step at the shoulder seam.
                    arm_attr = mesh.data.attributes.get('gem2_source_arm_weight')
                    clav_attr = mesh.data.attributes.get(
                        'gem2_source_clavicle_weight')
                    if arm_attr is not None and clav_attr is not None:
                        arm_mass = max(0.0, float(arm_attr.data[index].value))
                        clav_mass = max(0.0, float(clav_attr.data[index].value))
                        support = arm_mass / max(1e-6, arm_mass + clav_mass)
                        influence *= _smoothstep01((support - 0.30) / 0.50)
                if influence <= 1e-4:
                    continue
                radial = rel - axis * along
                if radial.length <= 1e-8 or radial.length > 3.5:
                    continue
                local_factor = hand_factor if kind == 'palm' else factor
                if kind == 'upper':
                    # Smoothly meet the unchanged shoulder and elbow sections.
                    upper_fade = (_smoothstep01(t / 0.20)
                                  * (1.0 - _smoothstep01((t - 0.75) / 0.25)))
                    local_factor *= 1.0 + (upper_factor - 1.0) * upper_fade
                scale = 1.0 + (local_factor - 1.0) * influence
                delta += radial * (scale - 1.0)
            if delta.length <= 1e-9:
                continue
            vertex.co = mesh_inv @ (world + delta)
            changed_vertices.add(index)
            maximum_move = max(maximum_move, delta.length)

    if active and continuous_hs2:
        from .hs2_arm_surface import thicken
        changed_vertices, maximum_move = thicken(
            mesh, segments, [item.vector[:] for item in weights_attr.data],
            [item.value for item in side_attr.data], factor, hand_factor, upper_factor)
    if changed_vertices or restored:
        mesh.data.update()
        bpy.context.view_layer.update()
    details = {
        'mode': ('hs2_continuous_absolute_anatomical_mass' if continuous_hs2
                 else 'radial_arm_upper_and_hand_thickness'),
        'factor': round(float(factor), 6),
        'hand_factor': round(float(hand_factor), 6),
        'upper_factor': round(float(upper_factor), 6),
        'vertices': len(changed_vertices),
        'restored': int(restored),
        'maximum_move': round(float(maximum_move), 6),
    }
    if recover_segments:
        details['warnings'] = warnings
        details['preserved_vertices'] = len(preserved)
    mesh['mowas2_arm_thickness_version'] = version
    mesh['mowas2_arm_thickness'] = float(factor)
    mesh['mowas2_hand_thickness'] = float(hand_factor)
    mesh['mowas2_upper_arm_thickness'] = float(upper_factor)
    from .source_attachment_weights import preserve_kk_rigid_arm_details
    rigid_details = preserve_kk_rigid_arm_details(mesh, src)
    details['rigid_arm_details'] = rigid_details
    mesh['mowas2_arm_thickness_details'] = json.dumps(details, sort_keys=True)
    print('[arm-thick] arm %.3f hand %.3f upper %.3f: %d vertices, max %.6f'
          % (factor, hand_factor, upper_factor, len(changed_vertices), maximum_move))
    result = {'changed': len(changed_vertices) + rigid_details['changed'], 'restored': restored,
              'details': details}
    if recover_segments:
        result['warnings'] = warnings
    return result


def _find_frozen_pmx_mesh(scene=None):
    scene = scene or bpy.context.scene
    if scene is None:
        return None
    for obj in scene.objects:
        if obj.type == 'MESH' and obj.get('mowas2_frozen'):
            return obj
    return None


def _goh_shoulder_inset(scene=None):
    """读取肩部/锁骨/上臂横向缩窄倍率。<1 = 往身体收，rest 不动。

    GEOMETRY：直接用 inset 滑条。
    SKELETON：用肩宽系数相对冻结时的 clone 系数，避免和 Plan-C 叠乘；
    冻结后拖系数即可即时预览，不必重新对齐。
    """
    try:
        sc = scene or bpy.context.scene
        if not (sc and hasattr(sc, 'mowas2_props')):
            return 1.0
        props = sc.mowas2_props
        mode = str(getattr(props, 'goh_shoulder_mode', 'SKELETON'))
        if mode == 'GEOMETRY':
            return max(0.6, min(1.15, float(getattr(props, 'goh_shoulder_inset', 1.0))))
        if mode != 'SKELETON':
            return 1.0
        current = max(0.5, min(1.5, float(getattr(
            props, 'goh_shoulder_narrow_ratio', SHOULDER_NARROW_RATIO_DEFAULT))))
        baked = current
        mesh = _find_frozen_pmx_mesh(scene)
        if mesh is not None:
            stored = mesh.get('mowas2_shoulder_narrow_ratio')
            if stored is not None:
                baked = float(stored)
        if abs(baked) < 1e-6:
            baked = 1.0
        return max(0.55, min(1.15, current / baked))
    except Exception:
        pass
    return 1.0


def goh_adjust_shoulder_inset_geometry(mesh, src, tgt, mirrored=False,
                                       force=False):
    """Reversible shoulder+upper-arm+forearm inset; palms stay put (v6).

    Pull the shoulder band, upper arm and forearm toward the body centerline
    along the clavicle lateral axis as one unit:
    - clavicle / hand1 / hand2 / hand_rot1 vertices share the same inset;
    - palm / finger / hand3 / IK vertices stay on the GOH hand bones.

    The animation skeleton rest is never touched. Reversible baseline pattern
    (gem2_shoulder_inset_base) so the viewport slider moves both ways without
    accumulation.
    """
    operation_scene = _scene_for_objects(mesh, src, tgt)
    standard = detect_source_mode(src=src, tgt=tgt) == 'mmd' if src else False
    if standard and _goh_shoulder_mode(operation_scene) == 'SKELETON':
        return {'changed': 0, 'skipped': 'standard narrow width is baked at step 3; forearm pinned'}
    version = 6
    factor = _goh_shoulder_inset(operation_scene)
    if mesh is None or src is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/source/target'}
    stored_version = int(mesh.get('mowas2_shoulder_inset_version', 0))
    stored_factor = float(mesh.get('mowas2_shoulder_inset_factor', 1.0))
    if (not force and stored_version >= version
            and abs(stored_factor - factor) <= 1e-6):
        return {'changed': 0, 'skipped': 'already adjusted'}

    required = ('clavicle_left', 'clavicle_right',
                'hand1l', 'hand1r')
    if not all(name in tgt.pose.bones for name in required):
        return {'changed': 0, 'skipped': 'missing target clavicle/hand1 bones'}

    direct_targets = set(TGT_VG_ORDER)

    def eventual_targets(group_name):
        if group_name in direct_targets:
            return {group_name: 1.0}
        bone = src.data.bones.get(group_name)
        while bone is not None:
            canonical = resolve_pmx_bone(bone.name) or bone.name
            mapping = GFA_TO_GEM2_TARGET.get(canonical)
            if mapping:
                return {name: float(weight) for name, weight in mapping}
            bone = bone.parent
        canonical = resolve_pmx_bone(group_name) or group_name
        mapping = GFA_TO_GEM2_TARGET.get(canonical)
        return ({name: float(weight) for name, weight in mapping}
                if mapping else {})

    # 手掌/手指保持在 GOH 手骨上；上臂+前臂作为一整体内收。
    def is_palm_hand(name):
        ln = name.lower()
        if standard and (ln.startswith('hand2') or ln.startswith('hand_rot')):
            return True
        return (ln.startswith('palm') or ln.startswith('hand_ik')
                or ln.startswith('palm_ik') or ln.startswith('finger')
                or ln in ('right_hand', 'left_hand', 'hand3l', 'hand3r'))

    clavicle_groups = {}
    hand1_groups = {}
    hand2_groups = {}
    hand_rot_groups = {}
    hard_exclude_groups = set()
    for group in mesh.vertex_groups:
        raw_targets = eventual_targets(group.name)
        targets = raw_targets if group.name in direct_targets else raw_targets
        for name, w in targets.items():
            ln = name.lower()
            if ln.startswith('clavicle'):
                clavicle_groups[group.index] = max(
                    clavicle_groups.get(group.index, 0.0), float(w))
            elif ln.startswith('hand1'):
                hand1_groups[group.index] = max(
                    hand1_groups.get(group.index, 0.0), float(w))
            elif ln.startswith('hand2'):
                hand2_groups[group.index] = max(
                    hand2_groups.get(group.index, 0.0), float(w))
            elif ln.startswith('hand_rot'):
                hand_rot_groups[group.index] = max(
                    hand_rot_groups.get(group.index, 0.0), float(w))
            if is_palm_hand(name):
                hard_exclude_groups.add(group.index)

    candidate_strength = {}
    for vertex in mesh.data.vertices:
        cl = h1 = h2 = hr = 0.0
        excluded = False
        for assignment in vertex.groups:
            if assignment.group in hard_exclude_groups and assignment.weight > 0.15:
                excluded = True
                break
            if assignment.group in clavicle_groups:
                cl = max(cl, clavicle_groups[assignment.group]
                         * assignment.weight)
            if assignment.group in hand1_groups:
                h1 = max(h1, hand1_groups[assignment.group]
                         * assignment.weight)
            if assignment.group in hand2_groups:
                h2 = max(h2, hand2_groups[assignment.group]
                         * assignment.weight)
            if assignment.group in hand_rot_groups:
                hr = max(hr, hand_rot_groups[assignment.group]
                         * assignment.weight)
        if excluded:
            continue
        if cl > 0.0 or h1 > 0.0 or h2 > 0.0 or hr > 0.0:
            candidate_strength[vertex.index] = {
                'cl': cl, 'h1': h1, 'h2': h2, 'hr': hr}
    if not candidate_strength:
        return {'changed': 0, 'skipped': 'no shoulder/upper-arm vertices'}

    attribute = mesh.data.attributes.get('gem2_shoulder_inset_base')
    active = abs(factor - 1.0) > 1e-6
    restored = (_restore_point_vectors(mesh, attribute,
                                       set(candidate_strength))
                if attribute is not None else 0)
    if attribute is None and active:
        attribute = _ensure_point_vector_attribute(mesh,
                                                   'gem2_shoulder_inset_base')

    def world_head(name):
        return _rest_wpos(tgt, name)

    cl = world_head('clavicle_left')
    cr = world_head('clavicle_right')
    lateral = cr - cl
    if lateral.length <= 1e-7:
        return {'changed': 0, 'skipped': 'zero clavicle lateral axis'}
    lateral.normalize()
    center = (cl + cr) * 0.5
    # z 带：锁骨上到手腕（覆盖上臂+前臂，不含手掌）
    cl_z = (cl.z + cr.z) * 0.5
    wrist_z = min(world_head('hand_rot1l').z, world_head('hand_rot1r').z)
    z_lo = min(cl_z, wrist_z) - 1.5
    z_hi = cl_z + 2.5
    # 横向作用范围：覆盖到肘/腕外缘。旧值 cl_half*4 裁掉了 blend 衔接
    # 下外张的上臂，正是相对 KK/t2 看起来更宽的那一圈。
    cl_half = (cr - cl).length * 0.5
    arm_half = 0.0
    for name in ('hand2l', 'hand2r', 'hand_rot1l', 'hand_rot1r'):
        rel = abs((world_head(name) - center).dot(lateral))
        arm_half = max(arm_half, rel)
    lateral_limit = max(cl_half * 4.0, arm_half) + 1.5
    world_to_local = mesh.matrix_world.inverted_safe().to_3x3()

    changed_vertices = set()
    side_weights = {'l': 0.0, 'r': 0.0}
    maximum_move = 0.0
    if active:
        for index, stren in candidate_strength.items():
            vertex = mesh.data.vertices[index]
            v = mesh.matrix_world @ vertex.co
            if not (z_lo <= v.z <= z_hi):
                continue
            rel = (v - center).dot(lateral)
            if abs(rel) > lateral_limit:
                continue
            cl_s = stren['cl']
            h1_s = stren['h1']
            h2_s = stren['h2']
            hr_s = stren.get('hr', 0.0)
            # 上臂+前臂同一平移，避免按中心缩放把手臂剪成三角。
            strength = cl_s
            arm_unit = max(h1_s, h2_s, hr_s) > 0.15
            if arm_unit:
                strength = 1.0
            strength = min(1.0, strength)
            # Keep the armpit from collapsing into the ribcage: under-arm
            # verts near the shoulder joint keep their medial position.
            h1_ref = (world_head('hand1l') if rel < 0 else world_head('hand1r'))
            h2_ref = (world_head('hand2l') if rel < 0 else world_head('hand2r'))
            arm_vec = h2_ref - h1_ref
            if arm_vec.length > 1e-6:
                arm_dir = arm_vec / arm_vec.length
                up = Vector((0.0, 0.0, 1.0))
                up = up - arm_dir * up.dot(arm_dir)
                if up.length > 1e-6:
                    up.normalize()
                    off = v - h1_ref
                    pit = _smoothstep01(max(0.0, -off.dot(up)) / 0.85)
                    along = _smoothstep01(off.dot(arm_dir) / max(0.8, arm_vec.length * 0.45))
                    strength *= (1.0 - 0.92 * pit * (1.0 - along))
            if strength <= 1e-4:
                continue
            if arm_unit:
                h1l_rel = (world_head('hand1l') - center).dot(lateral)
                h1r_rel = (world_head('hand1r') - center).dot(lateral)
                ref = (h1l_rel if abs(rel - h1l_rel) <= abs(rel - h1r_rel)
                       else h1r_rel)
                new_rel = rel + ref * (factor - 1.0) * strength
            else:
                new_rel = rel * (1.0 + (factor - 1.0) * strength)
            delta_world = lateral * (new_rel - rel)
            delta = world_to_local @ delta_world
            if delta.length <= 1e-9:
                continue
            vertex.co += delta
            changed_vertices.add(index)
            side_weights['l' if rel < 0 else 'r'] = max(
                side_weights['l' if rel < 0 else 'r'], abs(delta.length))
            maximum_move = max(maximum_move, delta.length)

    if changed_vertices or restored:
        mesh.data.update()
        bpy.context.view_layer.update()
    details = {
        'mode': 'shoulder_upper_forearm_inset_v6',
        'factor': round(float(factor), 6),
        'vertices': len(changed_vertices),
        'candidates': len(candidate_strength),
        'excluded_forearm_hand': len(
            {v.index for v in mesh.data.vertices
             if any(a.group in hard_exclude_groups for a in v.groups)}),
        'z_band': [round(z_lo, 2), round(z_hi, 2)],
        'left_max': round(float(side_weights['l']), 6),
        'right_max': round(float(side_weights['r']), 6),
        'restored': int(restored),
        'maximum_move': round(float(maximum_move), 6),
    }
    mesh['mowas2_shoulder_inset_version'] = version
    mesh['mowas2_shoulder_inset_factor'] = float(factor)
    mesh['mowas2_shoulder_inset_details'] = json.dumps(details, sort_keys=True)
    print('[shoulder-inset] v6 factor %.3f: %d verts (shoulder+upper+forearm), '
          'max %.6f' % (factor, len(changed_vertices), maximum_move))
    return {'changed': len(changed_vertices), 'restored': restored,
            'details': details}


def goh_adjust_shoulder_height_geometry(mesh, src, tgt, mirrored=False,
                                        force=False):
    """Keep GOH shoulder height and fill the M-dip the KK way (v2).

    v1 dropped the shoulder pad and made a two-peak M in animation. v2
    restores that drop, then lengthens waist/chest by body weights (waist
    first) so the sternum meets the clavicle line. Neck/Head translate up
    with that lift so body weights do not squash them.
    """
    version = STANDARD_MMD_SHOULDER_HEIGHT_VERSION
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    if str(mesh.get('mowas2_source_mode', '')) == 'kk':
        return {'changed': 0, 'skipped': 'kk keeps its own shoulder tune'}
    if not STANDARD_MMD_ARM_SHOULDER_ENABLED and not force:
        mesh['mowas2_shoulder_height_version'] = \
            STANDARD_MMD_SHOULDER_HEIGHT_VERSION
        return {'changed': 0,
                'skipped': 'standard-MMD shoulder-height off (arm rebuild)'}
    stored_version = int(mesh.get('mowas2_shoulder_height_version', 0))
    if not force and stored_version >= version:
        return {'changed': 0, 'skipped': 'already adjusted'}
    required = ('clavicle_left', 'clavicle_right', 'hand1l', 'hand1r')
    if not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'skipped': 'missing target shoulder bones'}

    def world_head(name):
        return _rest_wpos(tgt, name)

    clz = 0.5 * (world_head('clavicle_left').z + world_head('clavicle_right').z)
    h1z = 0.5 * (world_head('hand1l').z + world_head('hand1r').z)
    groups = {group.name: group.index for group in mesh.vertex_groups}
    body_ids = {groups[n] for n in ('body', 'ik_leftright') if n in groups}
    chest_ids = {groups[n] for n in ('ik_updown',) if n in groups}
    head_ids = {groups[n] for n in ('head',) if n in groups}
    cl_ids = {groups[n] for n in ('clavicle_left', 'clavicle_right')
              if n in groups}
    h1_ids = {groups[n] for n in ('hand1l', 'hand1r') if n in groups}
    arm_ids = {groups[n] for n in ('hand2l', 'hand2r', 'hand_rot1l',
                                   'hand_rot1r', 'palm1l', 'palm1r',
                                   'palm2l', 'palm2r', 'palm3l', 'palm3r')
               if n in groups}

    baked = bool(mesh.get('mowas2_standard_mmd_torso_baked'))
    if baked:
        mesh['mowas2_shoulder_height_version'] = version
        return {'changed': 0, 'skipped': 'torso height already baked in pose'}

    drop_attr = mesh.data.attributes.get('gem2_shoulder_height_base')
    restored_drop = 0
    if drop_attr is not None and stored_version <= 1:
        restored_drop = _restore_point_vectors(
            mesh, drop_attr, set(range(len(mesh.data.vertices))))
        try:
            mesh.data.attributes.remove(drop_attr)
        except (RuntimeError, AttributeError):
            pass

    waist_zs = []
    chest_zs = []
    for vertex in mesh.data.vertices:
        weights = {item.group: float(item.weight) for item in vertex.groups}
        z = (mesh.matrix_world @ vertex.co).z
        if sum(weights.get(i, 0.0) for i in body_ids) >= 0.35 and 16.0 <= z <= 24.5:
            waist_zs.append(z)
        if sum(weights.get(i, 0.0) for i in chest_ids) >= 0.35 and 24.0 <= z <= 30.0:
            chest_zs.append(z)
    waist_z = (sorted(waist_zs)[len(waist_zs) // 2] if waist_zs else 21.0)
    chest_z = (sorted(chest_zs)[len(chest_zs) // 2] if chest_zs else 27.0)
    chest_lift = max(0.0, min(STANDARD_MMD_TORSO_CHEST_LIFT_MAX,
                              (clz - chest_z) * STANDARD_MMD_TORSO_CHEST_LIFT_SCALE))
    neck_follow = STANDARD_MMD_TORSO_NECK_FOLLOW
    neck_extra = STANDARD_MMD_TORSO_NECK_EXTRA
    center_extra = STANDARD_MMD_TORSO_CENTER_EXTRA
    span = max(1e-3, chest_z - waist_z)
    # Pose-baked freeze already has the waist/chest bone lift; only add the
    # extra neck/head and midline rise so shoulders stay put.
    pose_baked = baked
    geom_chest = 0.0 if pose_baked else chest_lift
    geom_neck = (neck_extra + max(0.0, chest_lift * (neck_follow - 0.80))
                 if pose_baked else chest_lift * neck_follow + neck_extra)

    torso_attr = mesh.data.attributes.get('gem2_torso_height_base')
    restored_torso = 0
    if torso_attr is not None and not pose_baked:
        restored_torso = _restore_point_vectors(
            mesh, torso_attr, set(range(len(mesh.data.vertices))))
    if torso_attr is None:
        torso_attr = _ensure_point_vector_attribute(mesh, 'gem2_torso_height_base')

    world_to_local = mesh.matrix_world.inverted_safe().to_3x3()
    changed = 0
    maximum = 0.0
    torso_n = 0
    head_n = 0
    if geom_chest > 1e-5 or geom_neck > 1e-5 or center_extra > 1e-5:
        for vertex in mesh.data.vertices:
            weights = {item.group: float(item.weight) for item in vertex.groups}
            if any(weights.get(i, 0.0) >= 0.40 for i in arm_ids):
                continue
            cl_w = sum(weights.get(i, 0.0) for i in cl_ids)
            h1_w = sum(weights.get(i, 0.0) for i in h1_ids)
            body_w = sum(weights.get(i, 0.0) for i in body_ids)
            chest_w = sum(weights.get(i, 0.0) for i in chest_ids)
            head_w = sum(weights.get(i, 0.0) for i in head_ids)
            world = mesh.matrix_world @ vertex.co
            dz = 0.0
            if head_w >= 0.20:
                dz = geom_neck * min(1.0, head_w / 0.55)
                head_n += 1
            else:
                # Keep the aligned shoulder line; only raise the center column.
                if cl_w + h1_w >= 0.45:
                    continue
                torso_w = body_w + chest_w
                midline = 1.0 - _smoothstep01(abs(world.y) / 2.15)
                fade_shoulder = 1.0 - _smoothstep01(
                    (world.z - (clz - 2.2)) / 2.2)
                if geom_chest > 1e-5 and torso_w >= 0.12 and world.z > waist_z + 0.15:
                    t = max(0.0, min(1.0, (world.z - waist_z) / span))
                    waist_t = _smoothstep01(
                        t / max(1e-6, STANDARD_MMD_TORSO_WAIST_SHARE))
                    dz = geom_chest * min(1.0, torso_w) * waist_t * fade_shoulder
                if center_extra > 1e-5 and chest_w >= 0.12:
                    dz += (center_extra * min(1.0, chest_w)
                           * midline * fade_shoulder)
                if dz > 1e-5:
                    torso_n += 1
            if dz <= 1e-5:
                continue
            local = world_to_local @ Vector((0.0, 0.0, dz))
            if local.length <= 1e-9:
                continue
            vertex.co += local
            changed += 1
            maximum = max(maximum, dz)

    if changed or restored_drop or restored_torso:
        mesh.data.update()
        bpy.context.view_layer.update()
    details = {
        'mode': 'torso_center_neck_extra_v3',
        'clavicle_z': round(float(clz), 6),
        'hand1_z': round(float(h1z), 6),
        'waist_z': round(float(waist_z), 6),
        'chest_z': round(float(chest_z), 6),
        'chest_lift': round(float(chest_lift), 6),
        'neck_follow': round(float(neck_follow), 6),
        'torso_vertices': int(torso_n),
        'head_vertices': int(head_n),
        'vertices': int(changed),
        'restored_drop': int(restored_drop),
        'restored_torso': int(restored_torso),
        'maximum_lift': round(float(maximum), 6),
    }
    mesh['mowas2_shoulder_height_version'] = version
    mesh['mowas2_standard_mmd_chest_lift'] = float(chest_lift)
    mesh['mowas2_shoulder_height_details'] = json.dumps(details, sort_keys=True)
    print('[shoulder-height] v3 center/neck +%.3f / +%.3f, %d verts, max %.4f'
          % (geom_chest + center_extra, geom_neck, changed, maximum))
    return {'changed': changed, 'restored': restored_drop + restored_torso,
            'details': details}


def _goh_shoulder_mode(scene=None):
    """读取肩宽控制模式：'OFF'(默认) / 'GEOMETRY'(方案B 冻结几何内收) /
    'SKELETON'(方案C 窄肩对齐骨架)。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return str(getattr(sc.mowas2_props, 'goh_shoulder_mode', 'OFF'))
    except Exception:
        pass
    return 'OFF'


def _goh_shoulder_narrow_ratio(scene=None):
    """方案 C 目标肩宽系数：1.0 = KK 源骨骼测量肩宽；<1 更窄、>1 更宽。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            value = float(getattr(sc.mowas2_props,
                                  'goh_shoulder_narrow_ratio',
                                  SHOULDER_NARROW_RATIO_DEFAULT))
            return max(0.5, min(1.5, value))
    except Exception:
        pass
    return SHOULDER_NARROW_RATIO_DEFAULT


def _goh_tip_tuck_amount(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.0, min(1.0, float(getattr(
                sc.mowas2_props, 'goh_tip_tuck_amount',
                SHOULDER_TIP_TUCK_AMOUNT))))
    except Exception:
        pass
    return SHOULDER_TIP_TUCK_AMOUNT


def _goh_tip_tuck_keep(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.0, min(0.95, float(getattr(
                sc.mowas2_props, 'goh_tip_tuck_keep',
                SHOULDER_TIP_TUCK_KEEP))))
    except Exception:
        pass
    return SHOULDER_TIP_TUCK_KEEP


def _goh_tip_tuck_h2_share(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.0, min(1.0, float(getattr(
                sc.mowas2_props, 'goh_tip_tuck_h2_share',
                SHOULDER_TIP_TUCK_H2_SHARE))))
    except Exception:
        pass
    return SHOULDER_TIP_TUCK_H2_SHARE


def _goh_blade_guard_deep_medial(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.30, min(0.90, float(getattr(
                sc.mowas2_props, 'goh_blade_guard_deep_medial',
                SHOULDER_BLADE_GUARD_DEEP_MEDIAL))))
    except Exception:
        pass
    return SHOULDER_BLADE_GUARD_DEEP_MEDIAL


def _goh_girdle_smooth_band(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.05, min(0.60, float(getattr(
                sc.mowas2_props, 'goh_girdle_smooth_band',
                SHOULDER_GIRDLE_SMOOTH_BAND))))
    except Exception:
        pass
    return SHOULDER_GIRDLE_SMOOTH_BAND


def _goh_kk_shoulder_pad_fraction(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.0, min(1.0, float(getattr(
                sc.mowas2_props, 'goh_kk_shoulder_pad_fraction',
                KK_SHOULDER_PAD_CLAVICLE_FRACTION))))
    except Exception:
        pass
    return KK_SHOULDER_PAD_CLAVICLE_FRACTION


def _goh_kk_chest_lift_scale(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.0, min(1.0, float(getattr(
                sc.mowas2_props, 'goh_kk_chest_lift_scale',
                KK_CHEST_LIFT_SCALE))))
    except Exception:
        pass
    return KK_CHEST_LIFT_SCALE


def _goh_kk_shoulder_min_above_arm(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.0, min(0.40, float(getattr(
                sc.mowas2_props, 'goh_kk_shoulder_min_above_arm',
                KK_SHOULDER_PAD_MIN_ABOVE_ARM))))
    except Exception:
        pass
    return KK_SHOULDER_PAD_MIN_ABOVE_ARM


def _goh_shoulder_round_strength(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0.0, min(1.0, float(getattr(
                sc.mowas2_props, 'goh_shoulder_round_strength',
                SHOULDER_ROUND_STRENGTH))))
    except Exception:
        pass
    return SHOULDER_ROUND_STRENGTH


def _goh_shoulder_round_passes(scene=None):
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return max(0, min(8, int(getattr(
                sc.mowas2_props, 'goh_shoulder_round_passes',
                SHOULDER_ROUND_PASSES))))
    except Exception:
        pass
    return SHOULDER_ROUND_PASSES


def _goh_shoulder_attach(scene=None):
    """方案 C 手链衔接方式：'full'=整链平移（keepfrozen 现状）；
    'blend'=综合方案（肩缩放 + 前臂/手原位 + 上臂共线衔接）。"""
    try:
        sc = scene or bpy.context.scene
        if sc and hasattr(sc, 'mowas2_props'):
            return str(getattr(sc.mowas2_props, 'goh_shoulder_attach', 'blend'))
    except Exception:
        pass
    return 'blend'


_SHOULDER_PASS_SIGNATURE_SCHEMA = 1


def _shoulder_pass_signature(name, scene=None):
    """Return a persistent signature for an irreversible weight pass.

    The old implementation compared a mesh marker with a module-global counter.
    That counter is reset by a Blender restart, while the marker is saved in the
    blend file; a changed slider could therefore be reported as already applied.
    Signatures make the decision depend on the saved inputs instead of process
    lifetime.
    """
    values = {
        'blade_guard': {
            'deep_medial': _goh_blade_guard_deep_medial(scene),
        },
        'girdle_smooth': {
            'band': _goh_girdle_smooth_band(scene),
            'passes': SHOULDER_GIRDLE_SMOOTH_PASSES,
        },
        'tip_tuck': {
            'amount': _goh_tip_tuck_amount(scene),
            'keep': _goh_tip_tuck_keep(scene),
            'h2_share': _goh_tip_tuck_h2_share(scene),
        },
        'round': {
            'strength': _goh_shoulder_round_strength(scene),
            'passes': _goh_shoulder_round_passes(scene),
        },
        'kk_line': {
            'pad_fraction': _goh_kk_shoulder_pad_fraction(scene),
            'chest_lift_scale': _goh_kk_chest_lift_scale(scene),
            'min_above_arm': _goh_kk_shoulder_min_above_arm(scene),
        },
    }
    if name not in values:
        raise ValueError('unknown shoulder pass: ' + str(name))
    return json.dumps({'schema': _SHOULDER_PASS_SIGNATURE_SCHEMA,
                       'pass': name, 'values': values[name]},
                      sort_keys=True, separators=(',', ':'))


def _shoulder_pass_state(mesh, marker, signature_key, version, signature,
                         force=False):
    """Return a skip reason for a previously-mutated mesh, or ``None``.

    A marker with a missing/different signature is stale.  Reapplying an
    irreversible weight pass on that mesh would compound the weights, so the
    caller must rebuild from the PMX baseline instead.
    """
    if force or marker not in mesh:
        return None
    try:
        applied = int(mesh.get(marker, 0))
    except (TypeError, ValueError):
        applied = 0
    if (applied >= int(version)
            and mesh.get(signature_key) == signature):
        return 'already applied'
    return 'settings or algorithm changed; rebuild from source'


def goh_measure_source_shoulder(src, scene=None):
    """测量源骨架肩宽（世界横向距离），供方案 C 窄肩目标换算。

    标准 PMX 的 Arm_L/R 是真正上臂关节；缺少 ShoulderP 或 ShoulderC
    不改变这个含义。KK/KKS 保持原候选顺序和原算法不变。
    """
    if src is None:
        return None
    standard_mmd = detect_source_mode(src=src) == 'mmd'
    fallback = (
        ('ShoulderP_L', 'ShoulderP_R'),
        ('Shoulder_L', 'Shoulder_R'),
        ('ShoulderC_L', 'ShoulderC_R'),
    )
    if standard_mmd:
        candidates = (('Arm_L', 'Arm_R'),) + fallback
    else:
        candidates = fallback + (('Arm_L', 'Arm_R'),)
    for left, right in candidates:
        if (left in src.pose.bones and right in src.pose.bones):
            wl = (src.matrix_world @ src.pose.bones[left].matrix).translation
            wr = (src.matrix_world @ src.pose.bones[right].matrix).translation
            # Shoulder width is the body lateral distance.  Using the full
            # 3D distance includes residual front/back or height offsets from
            # pose solving and can make a narrow target wider than GOH.
            joint_span = standard_mmd and left == 'Arm_L'
            span = abs(float(wl.y - wr.y)) if joint_span else (wl - wr).length
            if joint_span:
                anim_factor = _goh_animation_shoulder_width(scene)
                adjusted = (span * STANDARD_MMD_SHOULDER_WIDTH_FACTOR
                            * anim_factor)
                print('[shoulder-mmd] animation-aware joint span %.4f -> %.4f '
                      '(base %.2f × animation %.3f)' % (
                          span, adjusted, STANDARD_MMD_SHOULDER_WIDTH_FACTOR,
                          anim_factor))
                return adjusted
            if standard_mmd:
                print('[shoulder-mmd] WARNING: upper-arm joint pair missing; '
                      'using %s/%s for shoulder width' % (left, right))
            print('[shoulder-C] source span %s~%s = %.4f'
                  % (left, right, span))
            return span
    print('[shoulder-C] no source shoulder bone pair found')
    return None


def goh_build_narrow_target_from_mdl(tgt, source_span, ratio=1.0,
                                     attach='full', center_on_reference=False):
    """方案 C：从原目标骨架的 MDL 重建一份只改肩宽的窄肩骨架。

    肩宽由 hand1（肩关节）横向位置决定。实现分两部分：
    - **整体平移**：hand1 及其全部后裔（hand2/hand_rot1/palm*/hand3/left,
      right_hand + _hide 变体）+ palm_ik_holder_* IK 载体，每侧整体平移
      同一位移 d，使 hand1 精确落在目标肩宽。手链段间 Δy 绝对偏移完全
      保持 → 手臂斜率/长度/形态不变，不扭曲不拉伸；
    - **锁骨单独缩放**：clavicle 按比例内收（保持锁骨窝形状、不过中线）。

    ``attach='blend'``（综合方案）：肩宽按缩放收窄（hand1 精确落目标位），
    但**前臂/手腕/手掌/手指与 IK 载体保持原 GOH rest 位置**（附件安全、
    动画零偏移）；**hand2（肘）沿「窄 hand1 → 原 hand_rot1」连线**按原
    上臂:前臂比例放置 → 上臂绕肩旋转衔接窄肩与原腕，整条手臂共线伸直，
    视觉连续；允许整链轻微延展（原比例 ×~1.07，feel 接近原版）。

    理由：等比缩放 y 会压缩手链横向范围（实测 hand2-hand1 Δy 4.08→2.26，
    上臂内弯+手部挤压）；整体平移保持形态，只把整条手臂向身体靠拢。
    """
    if tgt is None or source_span is None or source_span <= 1e-6:
        return {'target': None, 'reason': 'no source span'}
    mdl_path = tgt.get('gem2_mdl_path') or ''
    if not mdl_path or not os.path.isfile(mdl_path):
        return {'target': None, 'reason': 'missing gem2_mdl_path: %r' % mdl_path}
    narrow = build_target_from_mdl(mdl_path, name='skin_Armature_narrow')
    if center_on_reference:
        narrow.matrix_world = tgt.matrix_world.copy()

    mode = bpy.context.object.mode if bpy.context.object else 'OBJECT'
    if mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.objects.active = narrow
    bpy.ops.object.mode_set(mode='EDIT')
    eb = narrow.data.edit_bones
    required = ('clavicle_left', 'clavicle_right',
                'hand1l', 'hand1r')
    if not all(n in eb for n in required):
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.data.objects.remove(narrow, do_unlink=True)
        return {'target': None, 'reason': 'missing target shoulder bones'}

    # 半宽（手链肩点横向）：hand1l=+3.07 / hand1r=-3.30 → half=3.19
    h1l0 = eb['hand1l'].head.y
    h1r0 = eb['hand1r'].head.y
    orig_half = abs(h1r0 - h1l0) / 2.0
    if abs(orig_half) < 1e-6:
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.data.objects.remove(narrow, do_unlink=True)
        return {'target': None, 'reason': 'zero original hand1 half span'}
    # The source rig has already passed rigid/body fitting by the time plan-C
    # runs, so its measured span may include the old GFA lateral stretch. A
    # narrow target must never become wider than the GOH rest it replaces.
    lateral_scale = ((narrow.matrix_world.to_3x3() @ Vector((0, 1, 0))).length
                     if center_on_reference else 1.0)
    requested_half = float(source_span) * float(ratio) / (2.0 * max(lateral_scale, 1e-8))
    target_half = min(requested_half, orig_half * float(ratio))
    center_y = (_standard_mmd_torso_center(tgt, world=False).y
                if center_on_reference else
                (eb['clavicle_left'].head.y + eb['clavicle_right'].head.y) / 2.0)

    # Standard PMX uses the spine midline, not the asymmetric shoulder-pair
    # midpoint. The legacy KK branch below is unchanged.
    if center_on_reference:
        # Spine-centered destinations need different L/R corrections because
        # the reference hand1 offsets differ. Do not average their bias into
        # the center or force equal translation magnitudes.
        sign_l = 1.0 if h1l0 > h1r0 else -1.0
        per_side = {'l': center_y + sign_l * target_half - h1l0,
                    'r': center_y - sign_l * target_half - h1r0}
    else:
        # Existing KK behavior remains independently selectable.
        per_side = {'l': (target_half - h1l0) if h1l0 > center_y else None,
                    'r': (-target_half - h1r0) if h1r0 < center_y else None}
    d_l = per_side['l'] if per_side['l'] is not None else 0.0
    d_r = per_side['r'] if per_side['r'] is not None else 0.0

    # clavicle 按比例内收（相对中线），保持锁骨窝形状
    cl_l0 = eb['clavicle_left'].head.y
    cl_r0 = eb['clavicle_right'].head.y
    cl_scale = target_half / orig_half  # 与手链半宽同比例
    moved = 0

    def move_bone(name, dy):
        if name not in eb or abs(dy) < 1e-9:
            return 0
        b = eb[name]
        b.head.y += dy
        b.tail.y += dy
        return 1

    def place_bone(name, head):
        """整体平移 edit bone 到目标 head（保持 tail 方向/长度）。"""
        if name not in eb:
            return 0
        b = eb[name]
        delta = head - b.head
        b.head = head.copy()
        b.tail = b.tail + delta
        return 1

    if attach == 'blend':
        # v2 (2026-09-18): the elbow, wrist, palm chain and every hand IK
        # carrier stay EXACTLY on the reference rest; the whole narrowing is
        # absorbed by the upper-arm segment alone.
        #
        # v1 placed hand2 on the line "narrow hand1 -> original hand_rot1" at
        # the original upper:fore ratio. Moving the shoulder inward lengthens
        # that line, so v1 stretched the upper arm AND the forearm together
        # (measured forearm 5.591 against a 5.2574 rest, +6.3%). The frozen
        # wrist/palm then sat outboard of the real hand_rot1/palm1 pivots,
        # which shows up as weapon-hold misalignment and flipped hand IK.
        #
        # The clavicle share is no longer a plain lateral rescale either. A
        # jump in displacement between two neighbouring joints is what reads
        # as "an extra joint between the shoulder and the upper arm": v1 moved
        # the clavicle 0.43 but hand1 1.04 across only ~2.0 of bone, so the
        # gradient broke at the shoulder. Equal strain per unit length gives
        #     d_clav / d = 1 - L_clavicle_to_hand1 / L_upper_arm
        # which spreads the same total narrowing without a gradient step.
        orig = {}
        for side in ('l', 'r'):
            hand1_name = 'hand1' + side
            hand2_name = 'hand2' + side
            hand_rot_name = 'hand_rot1' + side
            if (hand1_name not in eb or hand2_name not in eb
                    or hand_rot_name not in eb):
                print('[shoulder-C] blend: missing %s/%s/%s, fallback full'
                      % (hand1_name, hand2_name, hand_rot_name))
                bpy.ops.object.mode_set(mode='OBJECT')
                bpy.data.objects.remove(narrow, do_unlink=True)
                return goh_build_narrow_target_from_mdl(
                    tgt, source_span, ratio=ratio, attach='full',
                    center_on_reference=center_on_reference)
            orig[side] = (eb[hand1_name].head.copy(),
                          eb[hand2_name].head.copy(),
                          eb[hand_rot_name].head.copy())

        clavicle_moves = {}
        for side, d, cl_name, cl_y0 in (('l', d_l, 'clavicle_left', cl_l0),
                                        ('r', d_r, 'clavicle_right', cl_r0)):
            o_h1, o_h2, _o_hr = orig[side]
            upper_len = (o_h2 - o_h1).length
            socket_len = (o_h1 - Vector((o_h1.x, cl_y0, o_h1.z))).length
            if cl_name in eb:
                socket_len = (o_h1 - eb[cl_name].head).length
            share = 0.0
            if upper_len > 1e-6:
                share = max(0.0, 1.0 - socket_len / upper_len)
            dy = ((cl_y0 - center_y) * (cl_scale - 1.0)
                  if center_on_reference else d * share)
            # Guard: never pull the clavicle root past this fraction of its
            # original lateral offset, so the shoulder cap cannot be dragged
            # into the neck on an aggressive narrow ratio.
            offset0 = cl_y0 - center_y
            if not center_on_reference and abs(offset0) > 1e-6:
                limit = abs(offset0) * (1.0 - NARROW_CLAVICLE_MIN_HALF_FRACTION)
                if abs(dy) > limit:
                    dy = limit if dy > 0.0 else -limit
            clavicle_moves[side] = (cl_name, dy, share)

        for side in ('l', 'r'):
            cl_name, dy, _share = clavicle_moves[side]
            moved += move_bone(cl_name, dy)
        moved += place_bone('hand1l', eb['hand1l'].head + Vector((0, d_l, 0)))
        moved += place_bone('hand1r', eb['hand1r'].head + Vector((0, d_r, 0)))
        for side in ('l', 'r'):
            hand2_name = 'hand2' + side
            hand_rot_name = 'hand_rot1' + side
            _o_h1, o_h2, o_hr = orig[side]
            # Detach from the parent tail first: a connected child would be
            # dragged by the hand1 move and silently re-stretch the forearm.
            for name in (hand2_name, hand_rot_name):
                if name in eb:
                    eb[name].use_connect = False
            # Elbow and wrist pinned to the reference rest -> forearm keeps its
            # exact rest length, and the entire hand/IK chain below stays put.
            moved += place_bone(hand2_name, o_h2.copy())
            moved += place_bone(hand_rot_name, o_hr.copy())
        print('[shoulder-C] attach=blend v2: clavicle share L=%.3f R=%.3f | '
              'elbow/wrist/hand pinned to reference | narrowing absorbed by '
              'the upper arm'
              % (clavicle_moves['l'][2], clavicle_moves['r'][2]))
    else:
        # ── 默认：手链整体平移（keepfrozen 行为）──
        dy_cl_l = (cl_l0 - center_y) * (cl_scale - 1.0)
        dy_cl_r = (cl_r0 - center_y) * (cl_scale - 1.0)
        moved += move_bone('clavicle_left', dy_cl_l)
        moved += move_bone('clavicle_right', dy_cl_r)
        for root_name, d in (('hand1l', d_l), ('hand1r', d_r)):
            if abs(d) < 1e-9:
                continue
            moved += move_bone(root_name, d)
            pending = [c.name for c in eb[root_name].children]
            while pending:
                name = pending.pop()
                if name not in eb:
                    continue
                moved += move_bone(name, d)
                for child in eb[name].children:
                    pending.append(child.name)
        ik_map = {
            'palm_ik_holder_left': d_l, 'palm_ik_holder_left01': d_l,
            'palm_ik_holder_left02': d_l,
            'palm_ik_holder_right': d_r, 'palm_ik_holder_right01': d_r,
            'palm_ik_holder_right02': d_r,
        }
        for name, d in ik_map.items():
            if abs(d) < 1e-9:
                continue
            moved += move_bone(name, d)
            if name in eb:
                for child in eb[name].children:
                    moved += move_bone(child.name, d)

    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    narrow['gem2_narrow_shoulder'] = True
    narrow['gem2_original_target'] = tgt.name
    narrow['gem2_shoulder_reference_centered'] = bool(center_on_reference)
    narrow['gem2_shoulder_center_y'] = float(center_y)
    print('[shoulder-C] narrow target: hand1 half %.3f -> %.3f | '
          'translate L d=%.4f R d=%.4f | clavicle scale x%.4f | bones: %d | '
          'attach=%s'
          % (orig_half, target_half, d_l, d_r, cl_scale, moved, attach))
    return {'target': narrow, 'reason': 'built', 'half_from': orig_half,
            'half_to': target_half, 'scale': cl_scale,
            'translate_l': d_l, 'translate_r': d_r,
            'bones_moved': moved, 'attach': attach}


def goh_commit_narrow_target_rest(narrow, original):
    """Copy a Plan-C clone rest into another armature (legacy helper).

    The pipeline must not call this on the animation target. GOH ANM is keyed
    to the original rest; writing a narrow rest made in-game shoulders wider
    than vanilla GOH (standard-PMX / t4 Daiyan). Kept so old committed scenes
    can still be restored by goh_restore_original_target_rest.
    """
    if (narrow is None or original is None or narrow.type != 'ARMATURE'
            or original.type != 'ARMATURE'):
        return {'changed': 0, 'reason': 'missing armatures'}
    if narrow is original:
        return {'changed': 0, 'reason': 'already original'}
    source = {bone.name: bone for bone in narrow.data.bones}
    if not source or any(name not in original.data.bones for name in source):
        return {'changed': 0, 'reason': 'target bone sets differ'}

    active = bpy.context.view_layer.objects.active
    active_mode = getattr(active, 'mode', 'OBJECT') if active is not None else 'OBJECT'
    if active_mode != 'OBJECT' and active is not original:
        raise RuntimeError(
            'Cannot commit narrow rest while another object is in Edit Mode; '
            'leave that edit session first')
    if active_mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    original.select_set(True)
    bpy.context.view_layer.objects.active = original
    bpy.ops.object.mode_set(mode='EDIT')
    eb = original.data.edit_bones
    original_inv = original.matrix_world.inverted_safe()
    # Disconnect while writing coordinates; connected children otherwise move
    # their heads implicitly and lose the exact clone rest.
    for bone in eb:
        bone.use_connect = False
    for name, src_bone in source.items():
        bone = eb.get(name)
        if bone is None:
            continue
        head_world = narrow.matrix_world @ src_bone.head_local
        tail_world = narrow.matrix_world @ src_bone.tail_local
        bone.head = original_inv @ head_world
        bone.tail = original_inv @ tail_world
        # The clone inherits the original edit-bone roll; only head/tail are
        # changed here because Blender data Bone exposes no writable roll.
    for name, src_bone in source.items():
        bone = eb.get(name)
        if bone is not None:
            bone.use_connect = bool(src_bone.use_connect)
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()

    # build_target_from_mdl stores the unmirrored MDL world frames while the
    # Blender rest uses the historical Y mirror. Replace the stored frames with
    # the committed rest so mdl_io.write_mdl_file exports the narrow skeleton.
    stored = original.get('gem2_world_mats')
    if stored:
        try:
            backup = original.get('gem2_narrow_shoulder_original_world_mats')
            if not backup:
                backup = str(stored)
                original['gem2_narrow_shoulder_original_world_mats'] = backup
            base_mats = json.loads(backup) if isinstance(backup, str) else dict(backup)
            mirror = Matrix.Diagonal((1.0, -1.0, 1.0, 1.0))
            world_mats = dict(base_mats)
            for name, src_bone in source.items():
                # Keep the MDL's original world orientation. The plan-C clone
                # only changes bone origins; exporting display-bone matrices
                # here would replace raw MDL axes with Blender's child-aimed
                # display axes and corrupt animation rotations.
                raw_world = Matrix(base_mats[name])
                display_head = narrow.matrix_world @ src_bone.head_local
                raw_world.translation = mirror @ display_head
                world_mats[name] = [[float(value) for value in row]
                                     for row in raw_world]
            original['gem2_world_mats'] = json.dumps(world_mats)
        except (TypeError, ValueError, KeyError, IndexError):
            print('[shoulder-C] warning: failed to update stored MDL rest')
    original['gem2_narrow_shoulder_committed'] = True
    original['gem2_narrow_shoulder_commit_version'] = \
        NARROW_TARGET_COMMIT_VERSION
    original['gem2_narrow_shoulder_source'] = narrow.name
    print('[shoulder-C] committed narrow rest into target:', original.name)
    return {'changed': 1, 'target': original.name,
            'bones': len(source), 'version': NARROW_TARGET_COMMIT_VERSION}


def goh_restore_original_target_rest(target):
    """Restore the original wide target after leaving standard-MMD SKELETON mode."""
    if target is None or target.type != 'ARMATURE':
        return {'changed': 0, 'reason': 'missing target'}
    if not bool(target.get('gem2_narrow_shoulder_committed')):
        return {'changed': 0, 'reason': 'target rest is not committed narrow'}
    backup = target.get('gem2_narrow_shoulder_original_world_mats')
    if not backup:
        return {'changed': 0, 'reason': 'missing original MDL rest backup'}
    try:
        target['gem2_world_mats'] = str(backup)
        _legacy_rest_from_raw_metadata(target)
    except (RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print('[shoulder-C] warning: failed to restore wide target:', exc)
        return {'changed': 0, 'reason': 'restore failed'}
    for key in ('gem2_narrow_shoulder_committed',
                'gem2_narrow_shoulder_commit_version',
                'gem2_narrow_shoulder_source'):
        try:
            del target[key]
        except KeyError:
            pass
    print('[shoulder-C] restored original wide target rest:', target.name)
    return {'changed': 1, 'target': target.name}


def goh_ensure_standard_mmd_narrow_rest(src, tgt, mesh=None):
    """Keep the bound/exported target on the original GOH rest.

    Plan-C freeze may still use a temporary narrow clone. An older session
    copied that clone into the animation armature so the preview looked
    narrow, but GOH ANM is keyed to the vanilla rest, so playback expanded
    shoulders past the original GOH skeleton. Restore any leftover commit
    and never write a narrow rest back.
    """
    if tgt is None or tgt.type != 'ARMATURE':
        return {'changed': 0, 'reason': 'missing target'}
    restored = goh_restore_original_target_rest(tgt)
    if restored.get('changed') and mesh is not None:
        if 'gem2_narrow_target_commit_version' in mesh:
            del mesh['gem2_narrow_target_commit_version']
    return restored


def _plan_c_bind_back_to_original(mesh, tgt):
    """After freeze on a temp narrow clone, return the original animation target.

    KK already bind-back without committing. Standard PMX must do the same so
    preview rest and animation rest stay identical.
    """
    bind_name = mesh.get('gem2_bind_target_name') if mesh is not None else None
    if bind_name and tgt is not None and bind_name != tgt.name:
        restored = next((obj for obj in bpy.data.objects
                         if obj.type == 'ARMATURE' and obj.name == bind_name),
                        None)
        if restored is not None:
            print('[5.05] plan-C bind-back to original target:', bind_name)
            tgt = restored
        else:
            print('[5.05] plan-C warn: original target %r missing' % bind_name)
        for narrow_obj in [obj for obj in bpy.data.objects
                           if obj.type == 'ARMATURE'
                           and obj.get('gem2_narrow_shoulder')]:
            print('[5.05] plan-C removing narrow temp:', narrow_obj.name)
            narrow_data = narrow_obj.data
            bpy.data.objects.remove(narrow_obj, do_unlink=True)
            if narrow_data.users == 0:
                bpy.data.armatures.remove(narrow_data)
    return tgt


def goh_scale_neck_follow_geometry(mesh, src, force=False):
    """Let neck skin/accessories follow head scale with reversible preview.

    The baseline attribute is captured after head scaling and before this pass.
    Reapplying the control first restores that baseline, so the viewport slider
    can move in either direction without accumulating deformation.
    """
    version = 2
    operation_scene = _scene_for_objects(mesh, src)
    enabled = _goh_enlarge_head(operation_scene)
    factor = _goh_head_scale(operation_scene)
    follow = _goh_head_neck_follow(operation_scene)
    if mesh is None or src is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/source'}
    stored_version = int(mesh.get('mowas2_neck_follow_version', 0))
    if (not force
            and stored_version >= version
            and bool(mesh.get('mowas2_head_enlarge_enabled', False)) == enabled
            and abs(float(mesh.get('mowas2_head_scale', factor)) - factor) <= 1e-6
            and abs(float(mesh.get('mowas2_head_neck_follow', follow))
                    - follow) <= 1e-6):
        return {'changed': 0, 'skipped': 'already adjusted'}

    def find_bone(canonical):
        if canonical in src.pose.bones:
            return canonical
        for bone in src.pose.bones:
            if resolve_pmx_bone(bone.name) == canonical:
                return bone.name
        return None

    neck_name = find_bone('Neck')
    head_name = find_bone('Head')
    if not neck_name or not head_name:
        return {'changed': 0, 'skipped': 'missing Neck/Head'}

    def under(bone, ancestor_name):
        while bone is not None:
            if bone.name == ancestor_name:
                return True
            bone = bone.parent
        return False

    head_groups = set()
    neck_groups = set()
    for group in mesh.vertex_groups:
        source_bone = src.data.bones.get(group.name)
        canonical = resolve_pmx_bone(group.name)
        if ((source_bone and under(source_bone, head_name))
                or canonical in ('Head', 'Eye_L', 'Eye_R')):
            head_groups.add(group.index)
        elif ((source_bone and under(source_bone, neck_name))
              or canonical == 'Neck'):
            neck_groups.add(group.index)

    accessory_materials = {
        index for index, material in enumerate(mesh.data.materials)
        if material and _kw_hit(
            material.get('mowas2_material_semantic_name', material.name),
            _NECK_ACCESSORY_KW)
    }
    accessory_vertices = set()
    if accessory_materials:
        for polygon in mesh.data.polygons:
            if polygon.material_index in accessory_materials:
                accessory_vertices.update(polygon.vertices)
    if not neck_groups and not accessory_vertices:
        return {'changed': 0, 'skipped': 'no neck weights/accessory materials'}

    candidate_vertices = set(accessory_vertices)
    for vertex in mesh.data.vertices:
        if any(assignment.group in neck_groups and assignment.weight > 1e-7
               for assignment in vertex.groups):
            candidate_vertices.add(vertex.index)
    attribute = mesh.data.attributes.get('gem2_neck_follow_base')
    if stored_version == 1 and attribute is None:
        return {'changed': 0, 'skipped': 'legacy neck preview requires re-align'}
    active = enabled and follow > 1e-6 and abs(factor - 1.0) > 1e-6
    if attribute is None and active:
        attribute = _ensure_point_vector_attribute(mesh,
                                                   'gem2_neck_follow_base')
    restored = (_restore_point_vectors(mesh, attribute, candidate_vertices)
                if attribute is not None and force else 0)

    if not active:
        if restored:
            mesh.data.update()
            bpy.context.view_layer.update()
        mesh['mowas2_neck_follow_version'] = version
        mesh['mowas2_head_enlarge_enabled'] = bool(enabled)
        mesh['mowas2_head_scale'] = float(factor)
        mesh['mowas2_head_neck_follow'] = float(follow)
        mesh['mowas2_neck_follow_changed'] = 0
        mesh['mowas2_neck_follow_max_move'] = 0.0
        return {'changed': 0, 'restored': restored,
                'skipped': 'disabled/no scale'}

    mesh_inv = mesh.matrix_world.inverted_safe()
    neck_world = (src.matrix_world @
                  src.pose.bones[neck_name].matrix).translation
    head_world = (src.matrix_world @
                  src.pose.bones[head_name].matrix).translation
    neck_world.z += float(mesh.get('mowas2_neck_profile_root_lift', 0.0))
    head_world.z += float(mesh.get('mowas2_neck_profile_head_lift', 0.0))
    neck = mesh_inv @ neck_world
    head = mesh_inv @ head_world
    axis = head - neck
    axis_length_sq = axis.length_squared
    if axis_length_sq <= 1e-10:
        return {'changed': 0, 'skipped': 'zero neck axis'}
    delta_scale = (factor - 1.0) * follow
    changed = 0
    accessory_changed = 0
    maximum_move = 0.0
    for index in candidate_vertices:
        vertex = mesh.data.vertices[index]
        head_weight = 0.0
        neck_weight = 0.0
        for assignment in vertex.groups:
            if assignment.group in head_groups:
                head_weight += assignment.weight
            elif assignment.group in neck_groups:
                neck_weight += assignment.weight
        is_accessory = index in accessory_vertices
        candidate = max(neck_weight, 1.0 if is_accessory else 0.0)
        available = max(0.0, 1.0 - min(1.0, head_weight))
        influence = min(1.0, candidate, available)
        if influence <= 1e-6:
            continue
        relative = vertex.co - neck
        axial_t = relative.dot(axis) / axis_length_sq
        if axial_t <= -0.25 or axial_t >= 1.25:
            continue
        root_falloff = _smoothstep01((axial_t + 0.25) / 0.9)
        top_falloff = (1.0 - _smoothstep01((axial_t - 1.0) / 0.25)
                       if axial_t > 1.0 else 1.0)
        influence *= root_falloff * top_falloff
        if influence <= 1e-6:
            continue
        center = neck + axis * axial_t
        radial = vertex.co - center
        delta = radial * (delta_scale * influence)
        if delta.length <= 1e-9:
            continue
        vertex.co += delta
        changed += 1
        maximum_move = max(maximum_move, delta.length)
        if is_accessory:
            accessory_changed += 1

    if changed or restored:
        mesh.data.update()
        bpy.context.view_layer.update()
    mesh['mowas2_neck_follow_version'] = version
    mesh['mowas2_head_enlarge_enabled'] = bool(enabled)
    mesh['mowas2_head_scale'] = float(factor)
    mesh['mowas2_head_neck_follow'] = float(follow)
    mesh['mowas2_neck_follow_changed'] = int(changed)
    mesh['mowas2_neck_follow_max_move'] = float(maximum_move)
    print('[head] neck preview %.3f (head %.3f): %d vertices, %d accessory'
          % (follow, factor, changed, accessory_changed))
    return {'changed': changed, 'restored': restored,
            'accessory': accessory_changed, 'maximum_move': maximum_move,
            'effective_scale': 1.0 + delta_scale}


def goh_fix_pupil_depth_geometry(mesh, src=None, force=False):
    """Project pupils outside sclera with reversible viewport preview."""
    from mathutils.bvhtree import BVHTree

    version = 3
    operation_scene = _scene_for_objects(mesh, src)
    enabled = _goh_fix_pupil_depth(operation_scene)
    clearance = _goh_pupil_clearance(operation_scene)
    if mesh is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh'}
    stored_version = int(mesh.get('mowas2_pupil_depth_version', 0))
    if (not force
            and stored_version >= version
            and bool(mesh.get('mowas2_pupil_depth_enabled', True)) == enabled
            and abs(float(mesh.get('mowas2_pupil_clearance', clearance))
                    - clearance) <= 1e-7):
        return {'changed': 0, 'skipped': 'already adjusted'}

    data = mesh.data
    data.calc_loop_triangles()

    def semantic_name(material):
        return str(material.get('mowas2_material_semantic_name', material.name))

    sclera_materials = {
        index for index, material in enumerate(data.materials)
        if material and _is_sclera_layer(semantic_name(material))
    }
    pupil_materials = {
        index for index, material in enumerate(data.materials)
        if material and _is_pupil_layer(semantic_name(material))
    }
    if not sclera_materials or not pupil_materials:
        return {'changed': 0, 'skipped': 'no sclera/pupil material pair'}

    sclera_tris = [tuple(triangle.vertices)
                   for triangle in data.loop_triangles
                   if triangle.material_index in sclera_materials]
    if not sclera_tris:
        return {'changed': 0, 'skipped': 'empty sclera geometry'}
    sclera_vertices = {index for triangle in sclera_tris for index in triangle}
    desired_clearance = {}
    pupil_vertices = set()
    for triangle in data.loop_triangles:
        if triangle.material_index not in pupil_materials:
            continue
        material = data.materials[triangle.material_index]
        name = semantic_name(material).casefold() if material else ''
        layer_clearance = clearance * (1.5 if ('+' in name
                                               or name == 'eyes_'
                                               or 'glint' in name
                                               or 'highlight' in name) else 1.0)
        for index in triangle.vertices:
            if index in sclera_vertices:
                continue
            pupil_vertices.add(index)
            desired_clearance[index] = max(
                desired_clearance.get(index, 0.0), layer_clearance)
    if not desired_clearance:
        return {'changed': 0, 'skipped': 'empty pupil geometry'}

    attribute = data.attributes.get('gem2_pupil_depth_base')
    # A v1 mesh was already moved without a baseline. Treating its current
    # coordinates as the baseline would double the correction; require a clean
    # re-align instead of silently damaging it.
    if stored_version > 0 and attribute is None:
        return {'changed': 0, 'skipped': 'legacy preview requires re-align'}
    attribute_was_present = attribute is not None
    if attribute is None and enabled:
        attribute = _ensure_point_vector_attribute(mesh,
                                                   'gem2_pupil_depth_base')
    restored = 0
    if attribute is not None and (force or attribute_was_present):
        restored = _restore_point_vectors(mesh, attribute, pupil_vertices)

    if not enabled:
        if restored:
            data.update()
            bpy.context.view_layer.update()
        mesh['mowas2_pupil_depth_version'] = version
        mesh['mowas2_pupil_depth_enabled'] = False
        mesh['mowas2_pupil_clearance'] = float(clearance)
        mesh['mowas2_pupil_depth_changed'] = 0
        mesh['mowas2_pupil_depth_min_before'] = 0.0
        mesh['mowas2_pupil_depth_min_front_before'] = 0.0
        mesh['mowas2_pupil_depth_min_front_after'] = 0.0
        mesh['mowas2_pupil_depth_min_normal_after'] = 0.0
        mesh['mowas2_pupil_depth_front_guarded'] = 0
        mesh['mowas2_pupil_depth_front_misses'] = 0
        mesh['mowas2_pupil_depth_normal_errors'] = 0
        mesh['mowas2_pupil_depth_front_errors'] = 0
        mesh['mowas2_pupil_depth_max_move'] = 0.0
        return {'changed': 0, 'restored': restored, 'skipped': 'disabled'}

    coords = [vertex.co.copy() for vertex in data.vertices]

    # Split the sclera mesh into connected eye components so a nearest/ray query
    # can never land on the opposite eye.
    vertex_triangles = {}
    for triangle_index, triangle in enumerate(sclera_tris):
        for vertex_index in triangle:
            vertex_triangles.setdefault(vertex_index, set()).add(triangle_index)
    unvisited = set(range(len(sclera_tris)))
    components = []
    while unvisited:
        pending = [unvisited.pop()]
        component_indices = set(pending)
        while pending:
            triangle_index = pending.pop()
            for vertex_index in sclera_tris[triangle_index]:
                for neighbor in vertex_triangles.get(vertex_index, ()):
                    if neighbor in unvisited:
                        unvisited.remove(neighbor)
                        component_indices.add(neighbor)
                        pending.append(neighbor)
        component_tris = [sclera_tris[index]
                          for index in component_indices]
        component_vertices = {
            index for triangle in component_tris for index in triangle
        }
        components.append((component_tris, component_vertices))
    components.sort(key=lambda value: len(value[1]), reverse=True)

    centers = []
    bone_axes = []
    mesh_inverse = mesh.matrix_world.inverted_safe()
    if src is not None and src.type == 'ARMATURE':
        seen = set()
        for bone in src.pose.bones:
            canonical = resolve_pmx_bone(bone.name) or bone.name
            if canonical not in ('Eye_L', 'Eye_R') or canonical in seen:
                continue
            world = src.matrix_world @ bone.head
            centers.append(mesh_inverse @ world)
            direction_world = (src.matrix_world.to_3x3()
                               @ (bone.tail - bone.head))
            direction_local = mesh_inverse.to_3x3() @ direction_world
            bone_axes.append(direction_local)
            seen.add(canonical)
    if not centers:
        component = components[0][1]
        centers = [sum((coords[index] for index in component), Vector())
                   / len(component)]
        bone_axes = [Vector()]

    component_centers = [
        sum((coords[index] for index in vertices), Vector()) / len(vertices)
        for _triangles, vertices in components
    ]
    eye_components = []
    unused_components = set(range(len(components)))
    for eye_center in centers:
        pool = unused_components or set(range(len(components)))
        component_index = min(
            pool,
            key=lambda value: (
                component_centers[value] - eye_center).length_squared)
        unused_components.discard(component_index)
        eye_components.append(components[component_index])
    eye_bvhs = [BVHTree.FromPolygons(coords, triangles,
                                     all_triangles=True)
                 for triangles, _vertices in eye_components]

    center_assignments = {}
    assigned_points = [[] for _center in centers]
    for index in desired_clearance:
        center_index = min(range(len(centers)),
                           key=lambda value: (
                               coords[index] - centers[value]).length_squared)
        center_assignments[index] = center_index
        assigned_points[center_index].append(coords[index])

    forward_axes = []
    eye_radii = []
    ray_extents = []
    correction_caps = []
    for center_index, eye_center in enumerate(centers):
        points = assigned_points[center_index]
        _triangles, component_vertices = eye_components[center_index]
        component_center = sum(
            (coords[index] for index in component_vertices), Vector())
        component_center /= len(component_vertices)
        pupil_direction = ((sum(points, Vector()) / len(points)) - eye_center
                           if points else component_center - eye_center)
        bone_direction = bone_axes[center_index]
        use_bone = (bone_direction.length_squared > 1e-12
                    and pupil_direction.length_squared > 1e-12)
        if use_bone:
            bone_direction.normalize()
            pupil_unit = pupil_direction.normalized()
            alignment = bone_direction.dot(pupil_unit)
            if alignment < 0.0:
                bone_direction.negate()
                alignment = -alignment
            # MMD eye bones often point roughly, but not exactly, along gaze.
            # Only trust the bone axis when it is nearly collinear with the
            # actual pupil surface; otherwise the centroid axis avoids edge-ray
            # misses at the upper iris.
            forward = (bone_direction if alignment >= 0.95
                       else pupil_direction)
        else:
            forward = pupil_direction
        if forward.length_squared <= 1e-12:
            forward = component_center - eye_center
        if forward.length_squared <= 1e-12 and points:
            forward = points[0] - component_center
        if forward.length_squared <= 1e-12:
            return {'changed': 0, 'skipped': 'cannot derive eye forward axis'}
        forward.normalize()
        forward_axes.append(forward)
        radius = max((coords[index] - eye_center).length
                     for index in component_vertices)
        projections = [(coords[index] - eye_center).dot(forward)
                       for index in component_vertices]
        depth = max(projections) - min(projections)
        eye_radii.append(radius)
        ray_extents.append(max(0.25, depth + radius * 0.5
                               + clearance * 2.0))
        correction_caps.append(min(
            max(clearance * 4.0, radius * 0.35), radius * 0.75))
    changed_vertices = set()
    clamped_vertices = set()
    minimum_before = None
    move_totals = {}
    # Re-query after every projection because the nearest sclera triangle can
    # change once the pupil crosses a neighboring face boundary.
    for pass_index in range(3):
        pass_changed = 0
        for index, target_clearance in desired_clearance.items():
            point = data.vertices[index].co
            center_index = center_assignments[index]
            nearest = eye_bvhs[center_index].find_nearest(point)
            if nearest is None or nearest[0] is None:
                continue
            location, normal, _face_index, _distance = nearest
            normal = normal.copy()
            eye_center = centers[center_index]
            radial = location - eye_center
            if radial.length_squared > 1e-12 and normal.dot(radial) < 0.0:
                normal.negate()
            signed = (point - location).dot(normal)
            if pass_index == 0:
                minimum_before = signed if minimum_before is None else min(
                    minimum_before, signed)
            effective_clearance = target_clearance * 1.05
            move = effective_clearance - signed
            if move <= 1e-7:
                continue
            moved_so_far = move_totals.get(index, 0.0)
            remaining = max(0.0, correction_caps[center_index]
                            - moved_so_far)
            if remaining <= 1e-7:
                clamped_vertices.add(index)
                continue
            if move > remaining:
                move = remaining
                clamped_vertices.add(index)
            point += normal * move
            move_totals[index] = moved_so_far + move
            changed_vertices.add(index)
            pass_changed += 1
        if pass_changed == 0:
            break

    # The normal projection can change the pupil centroid enough to matter at
    # its outer rim. Recompute the actual gaze axis from the corrected points
    # immediately before the forward-depth pass.
    for center_index, eye_center in enumerate(centers):
        indices = [index for index, assigned in center_assignments.items()
                   if assigned == center_index]
        if not indices:
            continue
        centroid = sum((data.vertices[index].co for index in indices), Vector())
        forward = centroid / len(indices) - eye_center
        if forward.length_squared > 1e-12:
            forward.normalize()
            forward_axes[center_index] = forward

    minimum_front_before = None
    front_guarded_vertices = set()
    front_misses = set()

    def front_gap(index, point):
        center_index = center_assignments[index]
        forward = forward_axes[center_index]
        extent = ray_extents[center_index]
        origin = point + forward * extent
        hit = eye_bvhs[center_index].ray_cast(
            origin, -forward, extent * 2.5)
        if hit is None or hit[0] is None:
            return None, forward
        return (point - hit[0]).dot(forward), forward

    for index, target_clearance in desired_clearance.items():
        point = data.vertices[index].co
        signed, forward = front_gap(index, point)
        if signed is None:
            front_misses.add(index)
            continue
        minimum_front_before = (signed if minimum_front_before is None else
                                min(minimum_front_before, signed))
        move = target_clearance * 1.05 - signed
        if move <= 1e-7:
            continue
        moved_so_far = move_totals.get(index, 0.0)
        center_index = center_assignments[index]
        remaining = max(0.0, correction_caps[center_index]
                        - moved_so_far)
        if remaining <= 1e-7:
            clamped_vertices.add(index)
            continue
        if move > remaining:
            move = remaining
            clamped_vertices.add(index)
        point += forward * move
        move_totals[index] = moved_so_far + move
        changed_vertices.add(index)
        front_guarded_vertices.add(index)

    minimum_front_after = None
    minimum_normal_after = None
    normal_errors = []
    front_errors = []
    for index, target_clearance in desired_clearance.items():
        point = data.vertices[index].co
        center_index = center_assignments[index]
        signed_front, _forward = front_gap(index, point)
        if signed_front is not None:
            minimum_front_after = (
                signed_front if minimum_front_after is None else
                min(minimum_front_after, signed_front))
            if signed_front + 1e-5 < target_clearance * 1.05:
                front_errors.append(index)
        nearest = eye_bvhs[center_index].find_nearest(point)
        if nearest is None or nearest[0] is None:
            normal_errors.append(index)
            continue
        location, normal, _face_index, _distance = nearest
        normal = normal.copy()
        radial = location - centers[center_index]
        if radial.length_squared > 1e-12 and normal.dot(radial) < 0.0:
            normal.negate()
        signed_normal = (point - location).dot(normal)
        minimum_normal_after = (
            signed_normal if minimum_normal_after is None else
            min(minimum_normal_after, signed_normal))
        if signed_normal + 1e-5 < target_clearance * 1.05:
            normal_errors.append(index)

    changed = len(changed_vertices)
    clamped = len(clamped_vertices)
    maximum_move = max(move_totals.values()) if move_totals else 0.0
    if changed or restored:
        data.update()
        bpy.context.view_layer.update()
    mesh['mowas2_pupil_depth_version'] = version
    mesh['mowas2_pupil_depth_enabled'] = True
    mesh['mowas2_pupil_clearance'] = float(clearance)
    mesh['mowas2_pupil_depth_changed'] = int(changed)
    mesh['mowas2_pupil_depth_min_before'] = float(minimum_before or 0.0)
    mesh['mowas2_pupil_depth_min_front_before'] = float(
        minimum_front_before or 0.0)
    mesh['mowas2_pupil_depth_min_front_after'] = float(
        minimum_front_after or 0.0)
    mesh['mowas2_pupil_depth_min_normal_after'] = float(
        minimum_normal_after or 0.0)
    mesh['mowas2_pupil_depth_front_guarded'] = len(front_guarded_vertices)
    mesh['mowas2_pupil_depth_front_misses'] = len(front_misses)
    mesh['mowas2_pupil_depth_normal_errors'] = len(normal_errors)
    mesh['mowas2_pupil_depth_front_errors'] = len(front_errors)
    mesh['mowas2_pupil_depth_max_move'] = float(maximum_move)
    print('[eye] pupil preview: %d vertices, normal %.6f->%.6f (%d err), '
          'front %.6f->%.6f (%d moved/%d miss/%d err), max %.6f, clamp %d'
          % (changed, minimum_before or 0.0,
             minimum_normal_after or 0.0, len(normal_errors),
             minimum_front_before or 0.0, minimum_front_after or 0.0,
             len(front_guarded_vertices), len(front_misses),
             len(front_errors), maximum_move, clamped))
    return {'changed': changed, 'restored': restored,
            'minimum_before': minimum_before,
            'minimum_normal_after': minimum_normal_after,
            'minimum_front_before': minimum_front_before,
            'minimum_front_after': minimum_front_after,
            'front_guarded': len(front_guarded_vertices),
            'front_misses': len(front_misses),
            'normal_errors': len(normal_errors),
            'front_errors': len(front_errors),
            'maximum_move': maximum_move, 'clamped': clamped}


def _pose_head_world(arm, name):
    """World-space posed bone head (not matrix.translation — they can differ)."""
    return arm.matrix_world @ arm.pose.bones[name].head


def _translate_pose_head_to(arm, name, target_world):
    pb = arm.pose.bones[name]
    head = arm.matrix_world @ pb.head
    delta = target_world - head
    if delta.length < 1e-7:
        return 0
    world = arm.matrix_world @ pb.matrix
    pb.matrix = arm.matrix_world.inverted() @ (Matrix.Translation(delta) @ world)
    bpy.context.view_layer.update()
    return 1


def _place_pose_bone_ends(arm, name, target_head, target_tail, iters=8):
    """Hard-align a pose bone's world head AND tail to two world points.

    Model-agnostic: only needs a pose bone and two endpoints. Works for
    KK, standard MMD, twist-parented Elbow (ArmTwist/HandTwist), connected
    or disconnected bones. Never uses local-Y scale — mmd_tools rest axes
    are not the visual bone. Each iteration:

      1) translate visual head to *target_head*
      2) min-rotate around the head so head→tail matches target direction
      3) world-axis scale from the head so length matches

    Parent-scale coupling is absorbed by repeating until both residuals
    fall under 1e-5 or *iters* is exhausted. Ratio is clamped only as a
    safety net against zero-length stub bones, not as a per-model tweak.
    """
    if name not in arm.pose.bones:
        return {'changed': 0, 'skipped': 'missing source'}
    target_vec = target_tail - target_head
    target_len = target_vec.length
    if target_len < 1e-6:
        return {'changed': 0, 'skipped': 'degenerate target'}

    pb = arm.pose.bones[name]
    world_mat = arm.matrix_world
    world_inv = world_mat.inverted()
    eps = 1e-5
    min_ratio, max_ratio = 0.08, 12.0

    def head_tail():
        bpy.context.view_layer.update()
        return (world_mat @ pb.head, world_mat @ pb.tail)

    changed = 0
    clamped = False
    head_err = tail_err = 0.0
    for _ in range(max(1, int(iters))):
        head, tail = head_tail()
        head_err = (head - target_head).length
        tail_err = (tail - target_tail).length
        if head_err < eps and tail_err < eps:
            break

        delta = target_head - head
        if delta.length > 1e-8:
            pb.matrix = world_inv @ (
                Matrix.Translation(delta) @ (world_mat @ pb.matrix))
            changed += 1
            head, tail = head_tail()

        source_dir = tail - head
        if source_dir.length > 1e-6:
            rotation = source_dir.rotation_difference(target_vec)
            if abs(rotation.angle) > 1e-6:
                rot_mat = rotation.to_matrix().to_4x4()
                posed = world_mat @ pb.matrix
                pb.matrix = world_inv @ (
                    Matrix.Translation(head) @ rot_mat
                    @ Matrix.Translation(-head) @ posed)
                changed += 1
                head, tail = head_tail()

        source_len = (tail - head).length
        if source_len > 1e-6:
            ratio = target_len / source_len
            if ratio < min_ratio or ratio > max_ratio:
                ratio = max(min_ratio, min(max_ratio, ratio))
                clamped = True
            if abs(ratio - 1.0) > 1e-5:
                axis = (tail - head).normalized()
                if axis.dot(target_vec.normalized()) < 0.0:
                    axis = -axis
                scale_mat = Matrix.Scale(ratio, 4, axis)
                posed = world_mat @ pb.matrix
                pb.matrix = world_inv @ (
                    Matrix.Translation(head) @ scale_mat
                    @ Matrix.Translation(-head) @ posed)
                changed += 1

    head, tail = head_tail()
    return {
        'changed': changed,
        'head_err': (head - target_head).length,
        'tail_err': (tail - target_tail).length,
        'clamped': clamped,
    }


def goh_align_standard_upper_arm_deformation(src, tgt, mirrored=False):
    """Swing each arm independently, preserving its roll, volume and hand pose."""
    original = bpy.data.objects.get(str(tgt.get('gem2_original_target', ''))) or tgt
    inv = src.matrix_world.inverted()
    details, warnings = {}, []
    for side in ('L', 'R'):
        arm = src.pose.bones.get('Arm_' + side)
        elbow = src.pose.bones.get('Elbow_' + side)
        ts = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        if (arm is None or elbow is None
                or not all(n + ts in original.data.bones for n in ('hand1', 'hand2'))):
            warnings.append('%s upper arm: missing joints; keeping fitted pose' % side)
            continue
        world = src.matrix_world @ arm.matrix
        deform = world @ arm.bone.matrix_local.inverted()
        posed_axis = deform.to_3x3() @ (elbow.bone.head_local - arm.bone.head_local)
        native_axis = (_rest_wpos(original, 'hand2' + ts)
                       - _rest_wpos(original, 'hand1' + ts))
        if min(posed_axis.length, native_axis.length) < 1e-6:
            warnings.append('%s upper arm: degenerate axis; keeping fitted pose' % side)
            continue
        saved = {bone.name: (src.matrix_world @ bone.matrix).copy()
                 for bone in [elbow] + list(elbow.children_recursive)}
        # Premultiply only a swing. Keep this side's transverse scale and
        # axial roll instead of averaging the two source skin transforms.
        swing = posed_axis.rotation_difference(native_axis).to_matrix()
        linear = swing @ deform.to_3x3()
        transform = linear.to_4x4()
        transform.translation = world.translation - linear @ arm.bone.head_local
        arm.matrix = inv @ transform @ arm.bone.matrix_local
        bpy.context.view_layer.update()
        for name in sorted(saved, key=lambda n: len(src.pose.bones[n].parent_recursive)):
            src.pose.bones[name].matrix = inv @ saved[name]
            bpy.context.view_layer.update()
        lower_error = max(abs((src.matrix_world @ src.pose.bones[n].matrix)[i][j]-m[i][j])
                          for n, m in saved.items() for i in range(4) for j in range(4))
        if lower_error > 2e-4:
            warnings.append('%s upper arm: lower-chain residual %.6g' % (side, lower_error))
        details[side] = {'swing_degrees': math.degrees(posed_axis.angle(native_axis)),
                         'lower_chain_error': lower_error}
    src['mowas2_upper_arm_deform_policy'] = 'independent_source_arm_axes'
    src['mowas2_standard_mmd_arm_pose_warnings'] = json.dumps(warnings)
    for message in warnings:
        print('[arm-mmd] WARNING:', message)
    print('[arm-mmd] independent upper-arm axes:', details)
    return details


def goh_symmetrize_standard_upper_arm_deformation(src, tgt):
    """Legacy API: fit each side without forcing source symmetry."""
    return goh_align_standard_upper_arm_deformation(src, tgt)


def goh_finalize_standard_mmd_arm_pose(src, tgt):
    """Capture hand frames before continuous arm skinning at the freeze boundary.

    The skin solver replaces the temporary upper/forearm axes after this call.
    It distributes the length change over the anatomical segment and never
    propagates nonuniform scale through the source bone hierarchy.
    """
    details = {'version': STANDARD_MMD_DEFORM_SEGMENTS_VERSION,
               'policy': 'continuous_anatomical_skin_segments',
               'forced_segment_scale': False}
    frames = {}
    for side in ('l', 'r'):
        arm = src.pose.bones.get('Arm_' + side.upper())
        elbow = src.data.bones.get('Elbow_' + side.upper())
        if (arm is None or elbow is None
                or not all(n + side in tgt.data.bones for n in ('hand2', 'hand_rot1'))):
            continue
        upper_head = src.matrix_world @ arm.head
        upper_end = src.matrix_world @ arm.matrix @ arm.bone.matrix_local.inverted() @ elbow.head_local
        frames[side] = {'upper_head': list(upper_head), 'upper_end': list(upper_end),
                        'fore_head': list(_rest_wpos(tgt, 'hand2' + side)),
                        'wrist': list(_rest_wpos(tgt, 'hand_rot1' + side))}
        palm = next((n + side for n in ('palm3', 'palm2', 'palm1')
                     if n + side in tgt.data.bones), None)
        frames[side]['palm_end'] = list(_rest_wtail(tgt, palm) if palm else _rest_wpos(tgt, 'hand_rot1' + side))
    frame_json = json.dumps(frames, sort_keys=True)
    scene = _scene_for_objects(src, tgt)
    for obj in (scene.objects if scene is not None else ()):
        if obj.type == 'MESH' and any(
                mod.type == 'ARMATURE' and mod.object is src
                for mod in obj.modifiers):
            obj['mowas2_frozen_arm_geometry_frame'] = frame_json
            obj['mowas2_standard_mmd_deform_segments_version'] = STANDARD_MMD_DEFORM_SEGMENTS_VERSION
            obj['mowas2_standard_mmd_deform_segments'] = json.dumps(details, sort_keys=True)
    print('[arm-mmd] hand frames captured; continuous arm skinning at freeze')


def _place_standard_mmd_segment(src, name, endpoint, head, tail):
    """Solve an anatomical segment in parent space without matrix shear.

    Assigning world-axis scale through a nonuniform parent loses shear during
    Blender's TRS decomposition and can diverge. Solve the endpoint in the
    actual parent/rest frame instead, changing one dominant local scale axis
    and the minimum necessary rotation. Bone display tails are irrelevant.
    """
    pb = src.pose.bones[name]
    rest = pb.bone.matrix_local
    kwargs = ({'parent_matrix': pb.parent.matrix,
               'parent_matrix_local': pb.parent.bone.matrix_local}
              if pb.parent else {})
    frame = pb.bone.convert_local_to_pose(Matrix.Identity(4), rest, **kwargs)
    to_local = (src.matrix_world @ frame).inverted()
    local_head = to_local @ head
    target = (to_local @ tail) - local_head
    point = rest.inverted() @ src.data.bones[endpoint].head_local
    if point.length < 1e-6 or target.length < 1e-6:
        raise RuntimeError('Degenerate standard PMX segment: ' + name)
    _location, rotation, scale = pb.matrix_basis.decompose()
    dominant = max(range(3), key=lambda i: abs(point[i] * scale[i]))
    other = sum((point[i] * scale[i]) ** 2 for i in range(3) if i != dominant)
    if target.length_squared > other + 1e-10:
        scale[dominant] = math.copysign(
            math.sqrt(target.length_squared - other) / abs(point[dominant]),
            scale[dominant])
    else:
        # A very short custom target cannot retain the transverse component.
        current = Vector(tuple(point[i] * scale[i] for i in range(3)))
        scale *= target.length / current.length
    current = rotation @ Vector(tuple(point[i] * scale[i] for i in range(3)))
    rotation = current.rotation_difference(target) @ rotation
    pb.matrix_basis = (Matrix.Translation(local_head)
                       @ rotation.to_matrix().to_4x4()
                       @ Matrix.Diagonal((*scale, 1.0)))
    bpy.context.view_layer.update()
    end = src.matrix_world @ pb.matrix @ rest.inverted() @ src.data.bones[endpoint].head_local
    return {'changed': 1, 'head_err': (_pose_head_world(src, name) - head).length,
            'tail_err': (end-tail).length}


def goh_align_standard_mmd_deform_segments(src, tgt, mirrored=False):
    """Diagnostic-only endpoint solver; NOT part of the production pipeline.

    This can severely stretch upper arms despite near-zero endpoint errors.
    Make the skinning transforms meet, not merely the translated joints.

    Standard PMX Elbow may be a child of ArmTwist, and helper bone tails are
    arbitrary. Use the next anatomical joint in REST space as the endpoint.
    Scaling Elbow to fix the upper-arm length left Arm and all its weighted
    twist children short; translating Elbow then hid that gap in joint tests.
    Keep the solved wrist/finger world matrices when repairing their parents.
    """
    if detect_source_mode(src=src, tgt=tgt) != 'mmd':
        return {'changed': 0, 'reason': 'not standard MMD'}
    details = {}
    for side in ('L', 'R'):
        ts = ('r' if side == 'L' else 'l') if mirrored else side.lower()
        arm, elbow, wrist = (name + '_' + side for name in ('Arm', 'Elbow', 'Wrist'))
        if not all(n in src.pose.bones for n in (arm, elbow, wrist)):
            continue
        if not all(n + ts in tgt.data.bones for n in ('hand1', 'hand2', 'hand_rot1')):
            continue
        wrist_pb = src.pose.bones[wrist]
        hand = [wrist_pb] + list(wrist_pb.children_recursive)
        saved_hand = [(b.name, b.matrix.copy()) for b in hand]
        targets = [_rest_wpos(tgt, n + ts) for n in ('hand1', 'hand2', 'hand_rot1')]
        # ShoulderP/C are cancel/control bones, not anatomical segments.
        # Repair the weighted clavicle's endpoint while keeping its root.
        shoulder = 'Shoulder_' + side
        if shoulder in src.pose.bones:
            info = _place_standard_mmd_segment(
                src, shoulder, arm, _pose_head_world(src, shoulder), targets[0])
            details[shoulder] = info
        for bone, next_bone, head, tail in (
                (arm, elbow, targets[0], targets[1]),
                (elbow, wrist, targets[1], targets[2])):
            details[bone] = _place_standard_mmd_segment(
                src, bone, next_bone, head, tail)
        # Parent-first restoration preserves the existing palm/finger solve.
        for name, matrix in saved_hand:
            src.pose.bones[name].matrix = matrix
            bpy.context.view_layer.update()
        _translate_pose_head_to(src, wrist, targets[2])
    failures = {n: d for n, d in details.items()
                if max(d.get('head_err', 0), d.get('tail_err', 0)) > 2e-4}
    if failures:
        raise RuntimeError('Standard PMX deform-segment alignment failed: %s' % failures)
    scene = _scene_for_objects(src, tgt)
    for obj in (scene.objects if scene is not None else ()):
        if obj.type == 'MESH' and any(m.type == 'ARMATURE' and m.object == src
                                      for m in obj.modifiers):
            obj['mowas2_standard_mmd_deform_segments_version'] = 1
            obj['mowas2_standard_mmd_deform_segments'] = json.dumps(details, sort_keys=True)
    print('[arm-mmd] continuous deform segments:', details)
    return {'changed': len(details), 'bones': details}


def _goh_arm_end_pairs(mirrored=False):
    """Elbow → hand2, Wrist → hand_rot1. hand1 inferred from hand2 side."""
    if mirrored:
        return (
            ('Elbow_L', 'hand2r', 'Wrist_L', 'hand_rot1r', 'hand1r'),
            ('Elbow_R', 'hand2l', 'Wrist_R', 'hand_rot1l', 'hand1l'),
        )
    return (
        ('Elbow_L', 'hand2l', 'Wrist_L', 'hand_rot1l', 'hand1l'),
        ('Elbow_R', 'hand2r', 'Wrist_R', 'hand_rot1r', 'hand1r'),
    )


def _src_driven_mesh(src):
    if src is None:
        return None
    scene = _scene_for_objects(src)
    if scene is None:
        return None
    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        if any(mod.type == 'ARMATURE' and mod.object is src
               for mod in obj.modifiers):
            return obj
    return None


def _group_weight_by_name(vertex, groups, name):
    group = groups.get(name)
    if group is None:
        return 0.0
    for assignment in vertex.groups:
        if assignment.group == group.index:
            return float(assignment.weight)
    return 0.0


def _vertex_chest_blocked(vertex, groups):
    """True when torso weights dominate — arm remaps must not drag the chest."""
    chest = 0.0
    for name in ('body', 'ik_updown', 'ik_leftright', 'UpperBody', 'UpperBody2'):
        chest += _group_weight_by_name(vertex, groups, name)
    arm = 0.0
    for name in groups:
        lower = name.lower()
        if lower.startswith(('arm', 'elbow', 'hand', 'wrist', 'palm',
                             'finger', 'clavicle')):
            arm += _group_weight_by_name(vertex, groups, name)
    return chest >= 0.28 and chest >= arm


def _aim_pose_bone_at(arm, name, target_world):
    """Rotate a pose bone around its head so the tail aims at target. No scale."""
    if name not in arm.pose.bones:
        return 0
    pb = arm.pose.bones[name]
    world_mat = arm.matrix_world
    world_inv = world_mat.inverted()
    bpy.context.view_layer.update()
    head = world_mat @ pb.head
    tail = world_mat @ pb.tail
    source_dir = tail - head
    target_dir = target_world - head
    if source_dir.length < 1e-6 or target_dir.length < 1e-6:
        return 0
    rotation = source_dir.rotation_difference(target_dir)
    if abs(rotation.angle) < 1e-6:
        return 0
    rot_mat = rotation.to_matrix().to_4x4()
    posed = world_mat @ pb.matrix
    pb.matrix = world_inv @ (
        Matrix.Translation(head) @ rot_mat
        @ Matrix.Translation(-head) @ posed)
    bpy.context.view_layer.update()
    return 1


def goh_hard_align_arm_bone_ends(src, tgt, mirrored=False):
    """Seat animation joints; do not touch ShoulderC/ArmTwist/fingers.

    Elbow onto hand2 (head and tail). Wrist HEAD onto hand_rot1 only —
    scaling Wrist onto the tail collapses finger children (squid hands).
    Arm is already on hand1 from the length/rest snap; moving ShoulderC
    (parent of Arm) or ArmTwist afterwards drags the whole hand off.
    """
    if src is None or tgt is None:
        return {'changed': 0, 'skipped': 'missing armatures'}
    report = {}
    changed = 0
    for elbow, hand2, wrist, hand_rot, _hand1 in _goh_arm_end_pairs(mirrored):
        if elbow in src.pose.bones and hand2 in tgt.data.bones:
            info = _place_pose_bone_ends(
                src, elbow,
                _rest_wpos(tgt, hand2),
                _rest_wtail(tgt, hand2))
            report[elbow] = {
                'target': hand2,
                'head_err': round(float(info.get('head_err', 0.0)), 6),
                'tail_err': round(float(info.get('tail_err', 0.0)), 6),
                'clamped': bool(info.get('clamped')),
            }
            changed += int(info.get('changed', 0) or 0)
        if wrist in src.pose.bones and hand_rot in tgt.data.bones:
            moved = _translate_pose_head_to(
                src, wrist, _rest_wpos(tgt, hand_rot))
            head = _pose_head_world(src, wrist)
            err = (head - _rest_wpos(tgt, hand_rot)).length
            report[wrist] = {
                'target': hand_rot,
                'head_err': round(float(err), 6),
                'head_only': True,
            }
            changed += int(moved)
    if report:
        print('[arm-ends] Elbow↔hand2 both ends, Wrist head-only:', report)
    return {'changed': changed, 'bones': report}


def _rotate_pose_around(arm, name, pivot_world, axis, angle_rad):
    if abs(angle_rad) < 1e-6 or axis.length < 1e-8:
        return 0
    pb = arm.pose.bones[name]
    world = arm.matrix_world @ pb.matrix
    R = Matrix.Rotation(angle_rad, 4, axis.normalized())
    pb.matrix = arm.matrix_world.inverted() @ (
        Matrix.Translation(pivot_world) @ R
        @ Matrix.Translation(-pivot_world) @ world)
    bpy.context.view_layer.update()
    return 1


def _frame_from_axis_normal(origin, along, normal):
    """4x4 whose Z is *along*, X is the palm normal, origin at *origin*."""
    z = along.normalized()
    x = normal - z * normal.dot(z)
    if x.length < 1e-6:
        x = z.orthogonal()
    x.normalize()
    y = z.cross(x)
    if y.length < 1e-6:
        y = z.orthogonal()
        x = y.cross(z).normalized()
        y = z.cross(x)
    else:
        y.normalize()
    mat = Matrix.Identity(4)
    mat.col[0][:3] = x
    mat.col[1][:3] = y
    mat.col[2][:3] = z
    mat.translation = origin
    return mat


def _goh_palm_normal(tgt, side, along):
    along = along.normalized()
    palm = 'palm1' + side
    if palm in tgt.data.bones:
        rot = (tgt.matrix_world @ tgt.data.bones[palm].matrix_local).to_3x3()
        axes = [rot.col[i].normalized() for i in range(3)]
        normal = min(axes, key=lambda axis: abs(axis.dot(along)))
        normal = normal - along * normal.dot(along)
        if normal.length > 1e-6:
            return normal.normalized()
    p3 = 'palm3' + side
    wr = 'hand_rot1' + side
    if p3 in tgt.data.bones and wr in tgt.data.bones:
        bend = ((tgt.matrix_world @ tgt.data.bones[p3].head_local)
                - (tgt.matrix_world @ tgt.data.bones[wr].head_local))
        normal = along.cross(bend)
        if normal.length > 1e-6:
            return normal.normalized()
    return along.orthogonal().normalized()


def _source_palm_normal(src, side, along):
    along = along.normalized()
    index = _finger_bones(src, 'IndexFinger', side)
    little = _finger_bones(src, 'LittleFinger', side)
    if index and little:
        a = src.matrix_world @ src.pose.bones[index[0]].head
        b = src.matrix_world @ src.pose.bones[little[0]].head
        width = a - b
        width = width - along * width.dot(along)
        normal = along.cross(width)
        if normal.length > 1e-6:
            return normal.normalized()
    wrist = 'Wrist_' + side
    if wrist in src.pose.bones:
        rest = (src.matrix_world
                @ src.pose.bones[wrist].bone.matrix_local).to_3x3()
        posed = (src.matrix_world @ src.pose.bones[wrist].matrix).to_3x3()
        local = rest.inverted() @ Vector((0.0, 0.0, -1.0))
        world = (posed @ local)
        world = world - along * world.dot(along)
        if world.length > 1e-6:
            return world.normalized()
    return along.orthogonal().normalized()


def goh_match_mmd_arm_to_goh_rest(src, tgt, mirrored=False):
    """Translate MMD Elbow/Wrist heads onto GOH hand2/hand_rot1. No roll.

    t15 rolled Wrist to a guessed GOH palm1 normal and twisted the left hand
    -83°. Orientation is the workshop palm-down roll (world -Z on Arm). This
    only closes the head-vs-matrix.translation gap so the freeze sits on the
    GOH joints.
    """
    if src is None or tgt is None:
        return {'changed': 0}
    changed = 0
    report = {}
    for source_side in ('L', 'R'):
        target_side = (('r' if source_side == 'L' else 'l')
                       if mirrored else source_side.lower())
        elbow_n = 'Elbow_' + source_side
        wrist_n = 'Wrist_' + source_side
        h2_n = 'hand2' + target_side
        wr_n = 'hand_rot1' + target_side
        if (elbow_n not in src.pose.bones or wrist_n not in src.pose.bones
                or h2_n not in tgt.data.bones or wr_n not in tgt.data.bones):
            continue
        dst_elbow = tgt.matrix_world @ tgt.data.bones[h2_n].head_local
        dst_wrist = tgt.matrix_world @ tgt.data.bones[wr_n].head_local
        changed += _translate_pose_head_to(src, elbow_n, dst_elbow)
        changed += _translate_pose_head_to(src, wrist_n, dst_wrist)
        report[target_side] = {
            'elbow_err': round(float(
                (_pose_head_world(src, elbow_n) - dst_elbow).length), 4),
            'wrist_err': round(float(
                (_pose_head_world(src, wrist_n) - dst_wrist).length), 4),
        }
    if report:
        print('[arm] GOH rest snap (heads only, no roll):', report)
    return {'changed': changed, 'sides': report}


def _source_arm_group_names(source_side, segment='upper'):
    """Vertex-group candidates for one arm segment, covering KK
    (cf_j/cf_d/cf_s), MMD (Arm/Elbow/Wrist) and the twist chains.

    Measured on a real KK run: the cf_j / Arm / ArmTwist / Elbow groups are all
    EMPTY, and upper-arm weight actually lives on ArmTwist1/2/3 while forearm
    lives on HandTwist1/2/3.  A pass that asks only for ``Arm_L`` / ``Elbow_L``
    therefore runs on an empty group and silently does nothing.
    """
    if segment == 'upper':
        return ('Arm_' + source_side, 'cf_j_arm_' + source_side,
                'cf_d_arm_' + source_side, 'cf_s_arm_' + source_side,
                'ArmTwist_' + source_side, 'ArmTwist1_' + source_side,
                'ArmTwist2_' + source_side, 'ArmTwist3_' + source_side,
                'arm_' + source_side.lower())
    if segment == 'elbow':
        return ('Elbow_' + source_side, 'ElbowD_' + source_side,
                'cf_j_elbo_' + source_side, 'cf_d_elbo_' + source_side,
                'cf_s_elbo_' + source_side, 'cf_s_elboback_' + source_side,
                'elbow_' + source_side.lower())
    if segment == 'forearm':
        return ('HandTwist_' + source_side, 'HandTwist1_' + source_side,
                'HandTwist2_' + source_side, 'HandTwist3_' + source_side,
                'cf_j_elbo_' + source_side, 'cf_d_elbo_' + source_side)
    if segment == 'wrist':
        return ('Wrist_' + source_side, 'cf_j_wrist_' + source_side,
                'cf_s_hand_' + source_side, 'cf_d_hand_' + source_side,
                'wrist_' + source_side.lower())
    return ()


def _livest_group(groups, names, mesh):
    """Return the candidate vertex group carrying the most weight.

    ``first_group`` / ``groups.get`` return the first name that EXISTS, which
    on a twist-chain rig is often an empty group (Arm_L / Elbow_L).  Pick the
    group that actually carries vertices instead; returns None when all the
    candidates are empty.
    """
    present = [(groups[name].index, groups[name]) for name in names
               if name in groups]
    if not present:
        return None
    if len(present) == 1:
        return present[0][1]
    id_to_pos = {gid: i for i, (gid, _g) in enumerate(present)}
    counts = [0] * len(present)
    for vertex in mesh.data.vertices:
        seen = {}
        for assignment in vertex.groups:
            pos = id_to_pos.get(assignment.group)
            if pos is not None:
                seen[pos] = seen.get(pos, 0.0) + float(assignment.weight)
        for pos, total in seen.items():
            if total >= 0.25:
                counts[pos] += 1
    best = max(range(len(present)), key=lambda i: counts[i])
    if counts[best] <= 0:
        return None
    return present[best][1]


def goh_retarget_mmd_forearm_geometry(mesh, src, tgt, mirrored=False,
                                      source_mode=None, force=False):
    """Map each frozen MMD forearm onto the GOH rest; keep source hands.

    t7 (妮基塔, good palm) vs t16 (twisted): scaling the palm onto GOH
    palm3 reshaped/twisted the hand. Directly translating Wrist also tears
    the forearm/hand seam. Keep the aligned elbow fixed and map:

    * elbow→wrist axial coordinates scale to target hand2→hand_rot1;
    * beyond the wrist the slope is 1, preserving source hand length/shape
      (t7 / workshop 3799531858 v1);
    * radial coordinates only rotate with the forearm, preserving thickness.

    The target rest skeleton is never edited. KK/KKS keep their established
    branch; this repair is for standard MMD/GF2 sources only.
    """
    version = MMD_FOREARM_RETARGET_VERSION
    if mesh is None or src is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/source/target'}
    if not force and int(mesh.get('mowas2_forearm_retarget_version', 0)) >= version:
        return {'changed': 0, 'skipped': 'already retargeted'}
    source_mode = source_mode or detect_source_mode(tgt=tgt, src=src)
    if source_mode != 'mmd':
        return {'changed': 0, 'skipped': source_mode}
    if not STANDARD_MMD_ARM_SHOULDER_ENABLED and not force:
        # 打 marker，否则 _align_options_changed 会一直判定"版本旧"→ 反复重建。
        mesh['mowas2_forearm_retarget_version'] = MMD_FOREARM_RETARGET_VERSION
        return {'changed': 0,
                'skipped': 'standard-MMD forearm retarget off (arm rebuild)'}

    mesh_world = mesh.matrix_world.copy()
    mesh_inv = mesh_world.inverted_safe()
    groups = {group.name: group for group in mesh.vertex_groups}
    used = set()
    total = 0
    details = {}
    for source_side in ('L', 'R'):
        target_side = (('r' if source_side == 'L' else 'l')
                       if mirrored else source_side.lower())
        elbow_name = 'Elbow_' + source_side
        wrist_name = 'Wrist_' + source_side
        target_wrist = 'hand_rot1' + target_side
        if (elbow_name not in src.pose.bones or wrist_name not in src.pose.bones
                or target_wrist not in tgt.data.bones):
            continue

        elbow = src.matrix_world @ src.pose.bones[elbow_name].head
        wrist = src.matrix_world @ src.pose.bones[wrist_name].head
        desired = tgt.matrix_world @ tgt.data.bones[target_wrist].head_local
        source_vec = wrist - elbow
        target_vec = desired - elbow
        source_len = source_vec.length
        target_len = target_vec.length
        if source_len < 1e-6 or target_len < 1e-6:
            continue

        axis = source_vec.normalized()
        rotation = source_vec.rotation_difference(target_vec)
        radial_limit = max(2.0, min(3.2, source_len * 0.51))
        hand_reach = max(4.0, min(5.5, target_len * 0.95))
        moved = 0
        max_displacement = 0.0
        for vertex in mesh.data.vertices:
            if vertex.index in used:
                continue
            if _vertex_chest_blocked(vertex, groups):
                continue
            position = mesh_world @ vertex.co
            relative = position - elbow
            axial = relative.dot(axis)
            radial = relative - axis * axial
            if (axial < 0.02 or axial > source_len + hand_reach
                    or radial.length > radial_limit):
                continue

            if axial <= source_len:
                mapped_axial = axial * target_len / source_len
            else:
                mapped_axial = target_len + (axial - source_len)
            mapped = elbow + rotation @ (radial + axis * mapped_axial)
            blend = (max(0.0, min(1.0, (axial + 0.05) / 0.25))
                     if axial < 0.20 else 1.0)
            mapped = position.lerp(mapped, blend)
            displacement = (mapped - position).length
            if displacement <= 1e-7:
                continue
            vertex.co = mesh_inv @ mapped
            used.add(vertex.index)
            moved += 1
            total += 1
            max_displacement = max(max_displacement, displacement)

        mapped_wrist = elbow + rotation @ (axis * target_len)
        details[target_side] = {
            'source_length': source_len,
            'target_length': target_len,
            'ratio': target_len / source_len,
            'angle_deg': math.degrees(source_vec.angle(target_vec)),
            'moved': moved,
            'max_displacement': max_displacement,
            'mapped_wrist_error': float((mapped_wrist - desired).length),
            'hand_scale': 1.0,
        }

    mesh['mowas2_forearm_retarget_version'] = version
    mesh['mowas2_forearm_retarget_count'] = total
    mesh['mowas2_forearm_retarget_details'] = json.dumps(details)
    if total:
        mesh.data.update()
        bpy.context.view_layer.update()
        print('[wrist-seam] spatial forearm retarget v%d:' % version,
              details, '| unique vertices', total)
    return {'changed': total, 'details': details}


def goh_share_elbow_stretch_geometry(mesh, src, tgt, mirrored=False,
                                     force=False):
    """Move the visual elbow a bit toward GOH hand2; share upper+forearm.

    Shoulder and wrist ends stay put. Palm / hand_rot1 vertices are not
    moved, so GOH bind positions for forearm-end and hand stay. The crease
    parameter on the mesh shoulder→wrist axis is blended toward the GOH
    elbow parameter; piecewise linear remap gives each half of the arm
    its share of that shift.
    """
    version = ELBOW_SHARE_VERSION
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    if not ELBOW_SHARE_ENABLED and not force:
        return {'changed': 0, 'skipped': 'disabled; triangle crease'}
    if (not STANDARD_MMD_ARM_SHOULDER_ENABLED and not force
            and str(mesh.get('mowas2_source_mode', '')) != 'kk'):
        mesh['mowas2_elbow_share_version'] = ELBOW_SHARE_VERSION
        return {'changed': 0,
                'skipped': 'standard-MMD elbow share off (arm rebuild)'}
    if not force and int(mesh.get('mowas2_elbow_share_version', 0)) >= version:
        return {'changed': 0, 'skipped': 'already applied'}
    required = ('hand1l', 'hand1r', 'hand2l', 'hand2r',
                'hand_rot1l', 'hand_rot1r')
    if not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'skipped': 'missing target arm bones'}

    mesh_world = mesh.matrix_world.copy()
    mesh_inv = mesh_world.inverted_safe()
    groups = {group.name: group for group in mesh.vertex_groups}

    def group_weight(vertex, group):
        if group is None:
            return 0.0
        for assignment in vertex.groups:
            if assignment.group == group.index:
                return float(assignment.weight)
        return 0.0

    def first_group(*names):
        for name in names:
            group = groups.get(name)
            if group is not None:
                return group
        return None

    def centroid(group, threshold=0.35):
        if group is None:
            return None
        points = []
        for vertex in mesh.data.vertices:
            if group_weight(vertex, group) >= threshold:
                points.append(mesh_world @ vertex.co)
        if len(points) < 8:
            return None
        acc = Vector((0.0, 0.0, 0.0))
        for point in points:
            acc += point
        return acc / len(points)

    def palm_weight(vertex, side):
        total = 0.0
        for name in ('palm1' + side, 'palm2' + side, 'palm3' + side,
                     'hand3' + side, 'Wrist_' + side.upper(),
                     'hand_rot1' + side):
            total += group_weight(vertex, groups.get(name))
        return total

    def crease_axial(origin, axis, length, arm_group, elbow_group):
        rows = []
        if arm_group is not None and elbow_group is not None:
            for vertex in mesh.data.vertices:
                arm_w = group_weight(vertex, arm_group)
                elb_w = group_weight(vertex, elbow_group)
                pair = arm_w + elb_w
                if pair < 0.20:
                    continue
                share = elb_w / pair
                if not 0.35 < share < 0.65:
                    continue
                axial = float((mesh_world @ vertex.co - origin).dot(axis))
                if 0.20 * length < axial < 0.80 * length:
                    rows.append(axial)
        if len(rows) >= 8:
            rows.sort()
            return rows[len(rows) // 2]
        buckets = {}
        for vertex in mesh.data.vertices:
            relative = mesh_world @ vertex.co - origin
            axial = float(relative.dot(axis))
            if axial < 0.20 * length or axial > 0.80 * length:
                continue
            radial = float((relative - axis * axial).length)
            if radial > 2.4:
                continue
            key = round(axial / length, 2)
            buckets.setdefault(key, []).append(radial)
        profile = []
        for key, radii in buckets.items():
            if len(radii) < 8:
                continue
            radii.sort()
            profile.append((key * length, radii[len(radii) // 2]))
        if not profile:
            return None
        return min(profile, key=lambda item: item[1])[0]

    details = {}
    changed = 0
    for source_side in ('L', 'R'):
        target_side = (('r' if source_side == 'L' else 'l')
                       if mirrored else source_side.lower())
        hand1 = 'hand1' + target_side
        hand2 = 'hand2' + target_side
        hand_rot = 'hand_rot1' + target_side
        goh_elbow = tgt.matrix_world @ tgt.data.bones[hand2].head_local
        goh_wrist = tgt.matrix_world @ tgt.data.bones[hand_rot].head_local
        goh_shoulder = tgt.matrix_world @ tgt.data.bones[hand1].head_local
        posed_elbow = None
        elbow_bone = 'Elbow_' + source_side
        if src is not None and elbow_bone in src.pose.bones:
            posed_elbow = src.matrix_world @ src.pose.bones[elbow_bone].head
        target_elbow = posed_elbow if posed_elbow is not None else goh_elbow
        # Reverted 2026-09-19: the _livest_group refactor made this pass
        # actually fire on KK (where Arm_L/Elbow_L were empty before), which
        # distorted arms on export. Restore the original selection so KK keeps
        # the old no-op behaviour; MMD still resolves via first_group.
        arm_group = first_group('Arm_' + source_side, hand1)
        elbow_group = first_group('Elbow_' + source_side,
                                  'ElbowD_' + source_side, hand2)
        wrist_group = first_group('Wrist_' + source_side, hand_rot)
        shoulder_c = centroid(arm_group) or goh_shoulder
        wrist_c = centroid(wrist_group) or goh_wrist
        span = wrist_c - shoulder_c
        length = span.length
        if length < 1e-4:
            details[target_side] = {'reason': 'zero arm span'}
            continue
        axis = span.normalized()
        crease = crease_axial(shoulder_c, axis, length, arm_group, elbow_group)
        if crease is None:
            details[target_side] = {'reason': 'elbow crease not found'}
            continue
        t_c = max(0.18, min(0.82, crease / length))
        t_e = (target_elbow - shoulder_c).dot(axis) / length
        t_e = max(0.20, min(0.80, t_e))
        if abs(t_e - t_c) < 0.03:
            details[target_side] = {
                'reason': 'crease already near new elbow',
                't_crease': round(t_c, 4), 't_elbow': round(t_e, 4)}
            continue
        t_new = t_c + (t_e - t_c) * ELBOW_SHARE_BLEND
        upper_len = max(1e-4, (goh_elbow - goh_shoulder).length)
        cap = ELBOW_SHARE_CAP * upper_len / length
        t_new = max(t_c - cap, min(t_c + cap, t_new))
        if abs(t_new - t_c) < 0.008:
            details[target_side] = {'reason': 'shift below threshold'}
            continue
        radial_limit = max(1.7, min(2.8, length * 0.28))
        side_changed = 0
        max_move = 0.0
        for vertex in mesh.data.vertices:
            if palm_weight(vertex, target_side) >= 0.25:
                continue
            if _vertex_chest_blocked(vertex, groups):
                continue
            position = mesh_world @ vertex.co
            relative = position - shoulder_c
            axial = float(relative.dot(axis))
            t = axial / length
            if t < -0.04 or t > 0.96:
                continue
            radial = relative - axis * axial
            if radial.length > radial_limit:
                continue
            if t <= t_c:
                t_mapped = t * (t_new / t_c) if t_c > 1e-6 else t_new
            else:
                t_mapped = t_new + (t - t_c) * (1.0 - t_new) / max(1e-6, 1.0 - t_c)
            fade = 1.0
            if t < 0.10:
                fade = _smoothstep01(t / 0.10)
            elif t > 0.88:
                fade = _smoothstep01((0.96 - t) / 0.08)
            t_mapped = t + (t_mapped - t) * fade
            mapped = shoulder_c + axis * (t_mapped * length) + radial
            displacement = (mapped - position).length
            if displacement <= 1e-7:
                continue
            vertex.co = mesh_inv @ mapped
            side_changed += 1
            changed += 1
            max_move = max(max_move, displacement)
        details[target_side] = {
            't_crease': round(t_c, 4),
            't_elbow': round(t_e, 4),
            't_new': round(t_new, 4),
            'vertices': side_changed,
            'max_displacement': round(float(max_move), 6),
        }

    mesh['mowas2_elbow_share_version'] = version
    mesh['mowas2_elbow_share_details'] = json.dumps(details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[elbow-share] upper/forearm split toward GOH elbow: %d | %s'
          % (changed, details))
    return {'changed': changed, 'details': details}


def goh_retarget_standard_mmd_upper_arm_geometry(mesh, src, tgt,
                                                 mirrored=False, force=False):
    """Put the frozen source elbow crease on the GOH hand2 pivot.

    Four-stage MMD upper arms are shorter than the GFA rest.  Bone-length
    scaling moves Elbow to hand2, but Arm-weighted vertices stay behind, so
    the original elbow texture sits near mid-upper-arm.  Stretch only the
    shoulder→crease interval onto hand1→hand2.  Vertices already at or past
    the target elbow (forearm/hand) are left untouched.
    """
    version = STANDARD_MMD_ARM_SEGMENT_VERSION
    marker = 'mowas2_standard_mmd_arm_segment_version'
    if (mesh is None or mesh.type != 'MESH' or src is None
            or src.type != 'ARMATURE' or tgt is None
            or tgt.type != 'ARMATURE'):
        return {'changed': 0, 'reason': 'missing mesh/source/target'}
    if not STANDARD_MMD_ARM_SEGMENT_ENABLED and not force:
        return {'changed': 0, 'reason': 'disabled; use arm/forearm inset'}
    if not force and int(mesh.get(marker, 0)) >= version:
        return {'changed': 0, 'reason': 'already applied'}
    if (not _has_standard_mmd_shoulder_chain(src)
            or str(mesh.get('mowas2_source_mode', '') or detect_source_mode(
                tgt=tgt, src=src)) != 'mmd'):
        return {'changed': 0, 'reason': 'not standard four-stage MMD'}
    if not STANDARD_MMD_ARM_SHOULDER_ENABLED and not force:
        mesh['mowas2_standard_mmd_arm_segment_version'] = \
            STANDARD_MMD_ARM_SEGMENT_VERSION
        return {'changed': 0,
                'reason': 'standard-MMD upper-arm retarget off (arm rebuild)'}

    mesh_world = mesh.matrix_world.copy()
    mesh_inv = mesh_world.inverted_safe()
    groups = {group.name: group for group in mesh.vertex_groups}
    details = {}
    changed = 0

    def group_weight(vertex, group):
        if group is None:
            return 0.0
        for assignment in vertex.groups:
            if assignment.group == group.index:
                return float(assignment.weight)
        return 0.0

    def crease_from_groups(shoulder, axis, segment, arm_group, elbow_group):
        rows = []
        if arm_group is None or elbow_group is None:
            return None
        for vertex in mesh.data.vertices:
            arm_w = group_weight(vertex, arm_group)
            elb_w = group_weight(vertex, elbow_group)
            pair = arm_w + elb_w
            if pair < 0.20:
                continue
            share = elb_w / pair
            if not 0.35 < share < 0.65:
                continue
            axial = float((mesh_world @ vertex.co - shoulder).dot(axis))
            if 0.22 * segment < axial < 0.78 * segment:
                rows.append(axial)
        if len(rows) < 8:
            return None
        rows.sort()
        return rows[len(rows) // 2]

    def crease_from_radius(shoulder, axis, segment):
        buckets = {}
        for vertex in mesh.data.vertices:
            relative = mesh_world @ vertex.co - shoulder
            axial = float(relative.dot(axis))
            if axial < 0.22 * segment or axial > 0.78 * segment:
                continue
            radial = float((relative - axis * axial).length)
            if radial > 2.2:
                continue
            key = round(axial / segment, 2)
            buckets.setdefault(key, []).append(radial)
        profile = []
        for key, radii in buckets.items():
            if len(radii) < 8:
                continue
            radii.sort()
            profile.append((key * segment, radii[len(radii) // 2], len(radii)))
        if not profile:
            return None
        return min(profile, key=lambda item: item[1])[0]

    for source_side in ('L', 'R'):
        target_side = (('r' if source_side == 'L' else 'l')
                       if mirrored else source_side.lower())
        hand1_name = 'hand1' + target_side
        hand2_name = 'hand2' + target_side
        if (hand1_name not in tgt.data.bones
                or hand2_name not in tgt.data.bones):
            continue
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1_name].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2_name].head_local
        segment = (elbow - shoulder).length
        if segment <= 1e-6:
            details[target_side] = {'reason': 'zero upper-arm length'}
            continue
        axis = (elbow - shoulder).normalized()
        arm_group = _livest_group(
            groups, list(_source_arm_group_names(source_side, 'upper'))
            + [hand1_name], mesh)
        elbow_group = _livest_group(
            groups, list(_source_arm_group_names(source_side, 'elbow')), mesh)
        # Bound meshes already recentered hand1/hand2 onto GOH hand2, so those
        # groups cannot mark the original crease.
        if elbow_group is not None and elbow_group.name.startswith('hand2'):
            elbow_group = None
        crease = crease_from_groups(
            shoulder, axis, segment, arm_group, elbow_group)
        if crease is None:
            crease = crease_from_radius(shoulder, axis, segment)
        if crease is None:
            details[target_side] = {'reason': 'elbow crease not found'}
            continue
        crease = max(0.28 * segment, min(0.72 * segment, float(crease)))
        scale = segment / crease
        if abs(scale - 1.0) < 0.04:
            details[target_side] = {
                'reason': 'crease already at target elbow',
                'crease': round(float(crease), 6), 'segment': round(float(segment), 6)}
            continue
        radial_limit = max(1.6, min(2.6, segment * 0.42))
        fade = max(0.18, min(0.45, segment * 0.06))
        side_changed = 0
        max_move = 0.0
        for vertex in mesh.data.vertices:
            position = mesh_world @ vertex.co
            relative = position - shoulder
            axial = float(relative.dot(axis))
            radial = relative - axis * axial
            if axial < -fade or axial > segment + 0.08:
                continue
            if radial.length > radial_limit:
                continue
            if axial > segment:
                continue
            mapped_axial = min(segment, max(0.0, axial * scale))
            if axial < fade:
                mapped_axial = axial + (mapped_axial - axial) * _smoothstep01(
                    (axial + fade) / (2.0 * fade))
            mapped = shoulder + axis * mapped_axial + radial
            displacement = (mapped - position).length
            if displacement <= 1e-7:
                continue
            vertex.co = mesh_inv @ mapped
            side_changed += 1
            changed += 1
            max_move = max(max_move, displacement)
        details[target_side] = {
            'crease': round(float(crease), 6),
            'segment': round(float(segment), 6),
            'scale': round(float(scale), 6),
            'vertices': side_changed,
            'max_displacement': round(float(max_move), 6),
        }

    mesh[marker] = version
    mesh['mowas2_standard_mmd_arm_segment_details'] = json.dumps(
        details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[arm-mmd] upper-arm crease retarget: %d vertices | %s'
          % (changed, details))
    return {'changed': changed, 'details': details}


def goh_revert_standard_mmd_upper_arm_geometry(mesh, tgt, mirrored=False):
    """Undo a previous shoulder→crease axial stretch; forearm stays put."""
    marker = 'mowas2_standard_mmd_arm_segment_version'
    if mesh is None or tgt is None or int(mesh.get(marker, 0)) < 1:
        return {'changed': 0, 'reason': 'nothing to revert'}
    raw = mesh.get('mowas2_standard_mmd_arm_segment_details')
    try:
        details = json.loads(raw) if raw else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        details = {}
    mesh_world = mesh.matrix_world.copy()
    mesh_inv = mesh_world.inverted_safe()
    changed = 0
    for source_side in ('L', 'R'):
        target_side = (('r' if source_side == 'L' else 'l')
                       if mirrored else source_side.lower())
        side = details.get(target_side) or {}
        scale = float(side.get('scale') or 0.0)
        if scale <= 1e-6:
            continue
        hand1_name = 'hand1' + target_side
        hand2_name = 'hand2' + target_side
        if (hand1_name not in tgt.data.bones
                or hand2_name not in tgt.data.bones):
            continue
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1_name].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2_name].head_local
        segment = (elbow - shoulder).length
        axis = (elbow - shoulder).normalized()
        radial_limit = max(1.6, min(2.6, segment * 0.42))
        fade = max(0.18, min(0.45, segment * 0.06))
        for vertex in mesh.data.vertices:
            position = mesh_world @ vertex.co
            relative = position - shoulder
            axial = float(relative.dot(axis))
            radial = relative - axis * axial
            if axial < -fade or axial > segment + 0.08:
                continue
            if radial.length > radial_limit or axial > segment:
                continue
            mapped_axial = axial / scale
            if axial < fade:
                mapped_axial = axial + (mapped_axial - axial) * _smoothstep01(
                    (axial + fade) / (2.0 * fade))
            mapped = shoulder + axis * mapped_axial + radial
            if (mapped - position).length <= 1e-7:
                continue
            vertex.co = mesh_inv @ mapped
            changed += 1
    if marker in mesh:
        del mesh[marker]
    if 'mowas2_standard_mmd_arm_segment_details' in mesh:
        del mesh['mowas2_standard_mmd_arm_segment_details']
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[arm-mmd] upper-arm crease reverted:', changed)
    return {'changed': changed}


def normalize_foot_geometry(mesh, src, tgt, ground_z=GROUND_Z):
    """Ground the source foot while preserving its modeled proportions.

    The foot/ankle descendants form one rigid appendage after the armature pose
    has been baked.  Earlier versions applied the ground lift through the raw
    skin weight, so sole vertices moved by the full amount while low-weight
    instep vertices moved only part way; that sheared the ankle and shortened
    the visible foot.  v2 keeps every meaningful ankle-descendant vertex on one
    rigid transform.  The high-confidence foot core only determines the lift,
    so stray seam weights cannot pull the whole foot down.
    v3 shares that rigid lift with the calf through a C1 ramp (1 at the ankle,
    0 at the knee).  A KK lower leg is ~9% shorter than the GOH rest, so the
    ankle lands above foot3 and the lift is large enough to be visible; moving
    the ankle descendants alone opened a gap at the calf/foot junction.  The
    ramp stretches the calf into place instead, which is also the length the
    original model has, and no cross-section is rescaled.
    """
    version = FOOT_NORMALIZATION_VERSION
    if mesh is None or src is None or tgt is None or not mesh.vertex_groups:
        return {'changed': 0, 'skipped': 'missing mesh/source/target'}
    if (mesh.get('mowas2_foot_normalized')
            and int(mesh.get('mowas2_foot_normalization_version', 0)) >= version):
        return {'changed': 0, 'skipped': 'already normalized'}

    def gfa_name(group_name):
        try:
            return resolve_pmx_bone(group_name) or group_name
        except Exception:
            return group_name

    def is_under(bone_name, roots):
        b = src.data.bones.get(bone_name)
        if b is None:
            return False
        seen = set()
        while b and b.name not in seen:
            if b.name in roots:
                return True
            seen.add(b.name)
            b = b.parent
        return False

    source_root_names = {
        'L': {'Ankle_L', 'AnkleD_L'},
        'R': {'Ankle_R', 'AnkleD_R'},
    }
    group_side = {'L': set(), 'R': set()}
    for vg in mesh.vertex_groups:
        mapped = gfa_name(vg.name)
        for side in ('L', 'R'):
            if (mapped.endswith('_' + side)
                    and (mapped.startswith('Ankle')
                         or mapped.startswith('LegTip'))):
                group_side[side].add(vg.index)
            elif is_under(vg.name, source_root_names[side]):
                group_side[side].add(vg.index)

    if not group_side['L'] and not group_side['R']:
        return {'changed': 0, 'skipped': 'no ankle descendant weights'}

    # Calf (knee-side) groups.  The bridge needs them as well: moving only the
    # ankle descendants is exactly what tore the calf off the foot.
    calf_side = {'L': set(), 'R': set()}
    for vg in mesh.vertex_groups:
        mapped = gfa_name(vg.name)
        for side in ('L', 'R'):
            if not mapped.endswith('_' + side):
                continue
            if mapped.startswith('Knee') or mapped.startswith('LegTip'):
                calf_side[side].add(vg.index)
            elif is_under(vg.name, {'Knee_' + side, 'KneeD_' + side}):
                calf_side[side].add(vg.index)
    for side in ('L', 'R'):
        calf_side[side] -= group_side[side]

    world = [mesh.matrix_world @ v.co for v in mesh.data.vertices]
    acc = [Vector((0.0, 0.0, 0.0)) for _ in world]
    # Number of sides that claimed a vertex (1, or 2 on a rare seam).  The
    # bridge ramp is already inside ``acc``; dividing by it again would undo
    # the ramp and move every vertex by the full lift.
    contributions = [0.0] * len(world)
    ratios = {}
    selected = 0
    bridged = 0
    operation_scene = _scene_for_objects(mesh, src, tgt)
    F = _goh_foot_scale(operation_scene)
    for side in ('L', 'R'):
        foot_groups = group_side[side]
        calf_groups = calf_side[side]
        target_name = 'foot3' + side.lower()
        knee_name = 'foot2' + side.lower()
        if not foot_groups or target_name not in tgt.pose.bones:
            continue
        anchor = _rest_wpos(tgt, target_name).copy()
        knee_pt = None
        bridge_axis = None
        bridge_len = 0.0
        if knee_name in tgt.pose.bones:
            knee_pt = _rest_wpos(tgt, knee_name).copy()
            segment = anchor - knee_pt
            bridge_len = segment.length
            if bridge_len > 1e-6:
                bridge_axis = segment / bridge_len
        # The scale control remains an intentional, optional shape change.  At
        # its default 1.0 this reduces to a pure ground translation.
        FADE = 3.0
        weights = {}
        for v in mesh.data.vertices:
            fw = sum(g.weight for g in v.groups if g.group in foot_groups)
            if fw >= 0.05 and world[v.index].z <= anchor.z + FADE:
                weights[v.index] = min(1.0, float(fw))
        if not weights:
            continue
        base = Vector((anchor.x, anchor.y, (ground_z + anchor.z) * 0.5))
        targets = {}
        for vi in weights:
            point = world[vi]
            dz = point.z - anchor.z
            if dz > 0.0:
                fade = max(0.0, 1.0 - dz / FADE)
                f = 1.0 + (F - 1.0) * fade
            else:
                f = F
            targets[vi] = base + (point - base) * f

        # Derive the lift from the high-confidence foot core.  A low-weight
        # stray seam vertex must not determine the ground plane for the whole
        # foot, otherwise the ankle gets an avoidable vertical squeeze.
        core_z = [targets[vi].z for vi, fw in weights.items() if fw >= 0.50]
        if not core_z:
            core_z = [target.z for target in targets.values()]
        lift = ground_z - min(core_z)
        ratios[side] = F

        def _rigid_target(point, u, _F=F, _FADE=FADE, _base=base,
                          _anchor=anchor, _lift=lift):
            dz = point.z - _anchor.z
            if dz > 0.0:
                fade = max(0.0, 1.0 - dz / _FADE)
                f = 1.0 + (_F - 1.0) * fade
            else:
                f = _F
            # The optional foot scale must not reach up into the calf; fade it
            # out with the same bridge parameter so the field stays C1.
            f = 1.0 + (f - 1.0) * max(0.0, min(1.0, u))
            target = _base + (point - _base) * f
            target.z += _lift
            return target

        for vertex in mesh.data.vertices:
            vi = vertex.index
            fw = 0.0
            cw = 0.0
            for g in vertex.groups:
                if g.group in foot_groups:
                    fw += float(g.weight)
                elif g.group in calf_groups:
                    cw += float(g.weight)
            leg_w = fw + cw
            if leg_w < FOOT_BRIDGE_MIN_LEG_WEIGHT:
                continue
            point = world[vi]
            u = 1.0
            if bridge_axis is not None:
                u = float((point - knee_pt).dot(bridge_axis) / bridge_len)
            if u >= 1.0:
                # Foot: one rigid transform, unchanged from v2.
                w = _smoothstep01((fw - 0.02) / 0.18)
            else:
                # Calf bridge: a C1 ramp that is 1 at the ankle and 0 at the
                # knee.  Every vertex of one ring receives the same shift, so
                # the modelled cross-section and surface detail survive; only
                # the junction step disappears.
                bridge = _smoothstep01(max(0.0, u) ** FOOT_BRIDGE_EXP)
                w = bridge * _smoothstep01((leg_w - 0.05) / 0.20)
            if w <= 1e-6:
                continue
            delta = _rigid_target(point, u) - point
            if delta.length <= 1e-9:
                continue
            acc[vi] += delta * w
            contributions[vi] += 1.0
            if u >= 1.0:
                selected += 1
            else:
                bridged += 1

    changed = 0
    inv = mesh.matrix_world.inverted()
    for vi, count in enumerate(contributions):
        if count <= 1e-8:
            continue
        # Average only when a vertex carries both side masks (rare seam case).
        # The ramp itself is the interpolation weight; re-scaling the shift by
        # it a second time would move every vertex by the full lift.
        new_world = world[vi] + acc[vi] / count
        mesh.data.vertices[vi].co = inv @ new_world
        if (new_world - world[vi]).length > 1e-7:
            changed += 1
    mesh.data.update()
    mesh['mowas2_foot_normalized'] = True
    mesh['mowas2_foot_normalization_version'] = version
    mesh['mowas2_foot_scale'] = _goh_foot_scale(operation_scene)
    bpy.context.view_layer.update()
    print('[foot] geometry grounded: foot=%d calf-bridge=%d moved=%d '
          'ratios=%s ground=%.3f'
          % (selected, bridged, changed, ratios, ground_z))
    return {'changed': changed, 'ratios': ratios, 'selected': selected,
            'bridged': bridged, 'version': version}

def _merge_weights_to_parent(mesh_obj, arm_obj, bone_name_target_list):
    """未映射骨权重上卷到最近已映射祖先（GFA Step1 RemoveUnusedBones 的
    Blender 等价：非映射骨的权重按 1.0 合并到最近已映射父骨）。
    原位于 transfer.py，现随该冗余模块一并并入本文件。"""
    import numpy as np
    mesh = mesh_obj.data
    num_verts = len(mesh.vertices)
    target_set = set(bone_name_target_list)
    for bone in arm_obj.data.bones:
        if bone.name not in mesh_obj.vertex_groups or bone.name in target_set:
            continue
        parent = bone.parent
        while parent and parent.name not in target_set:
            parent = parent.parent
        if parent and mesh_obj.vertex_groups.get(parent.name) is None:
            mesh_obj.vertex_groups.new(name=parent.name)
    vg_name_to_id = {vg.name: vg.index for vg in mesh_obj.vertex_groups}
    current_w = np.zeros((num_verts, len(mesh_obj.vertex_groups)), dtype=float)
    for vert in mesh.vertices:
        for g in vert.groups:
            current_w[vert.index, g.group] = g.weight
    target_set = set(bone_name_target_list)
    bone_to_merge_parent = {}
    for b in arm_obj.data.bones:
        if b.name in target_set:
            continue
        parent = b.parent
        while parent and parent.name not in target_set:
            parent = parent.parent
        if parent and parent.name in target_set:
            bone_to_merge_parent[b.name] = parent.name
    merged = set()
    for src_name, parent_name in bone_to_merge_parent.items():
        src_idx = vg_name_to_id.get(src_name)
        parent_idx = vg_name_to_id.get(parent_name)
        if src_idx is not None and parent_idx is not None:
            col = current_w[:, src_idx]
            mask = col > 1e-10
            if mask.any():
                current_w[mask, parent_idx] += col[mask]
            current_w[:, src_idx] = 0
            merged.add(src_name)
    # MMD Tools stores edge scale and source vertex order in vertex groups.
    # They are metadata, not skinning mass: neither normalize their values
    # nor remove/recreate their zero-valued assignments while casting bones.
    deform_ids = [vg.index for vg in mesh_obj.vertex_groups
                  if not vg.name.startswith('mmd_')]
    deform_w = current_w[:, deform_ids]
    row_sums = np.sum(deform_w, axis=-1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    deform_w /= row_sums
    deform_w[deform_w < 1e-10] = 0
    current_w[:, deform_ids] = deform_w
    vg_id_to_name = {v: k for k, v in vg_name_to_id.items()}
    for vg in list(mesh_obj.vertex_groups):
        if not vg.name.startswith('mmd_'):
            mesh_obj.vertex_groups.remove(vg)
    for vg_id in deform_ids:
        col = current_w[:, vg_id]
        mask = col >= 1e-10
        if mask.any():
            name = vg_id_to_name.get(vg_id, "")
            if name:
                new_vg = mesh_obj.vertex_groups.new(name=name)
                for vert_id in np.where(mask)[0]:
                    new_vg.add([int(vert_id)], col[vert_id], "REPLACE")
    return len(merged)


def bone_casting(mesh, src):
    """未映射骨权重上卷到最近已映射祖先（必须先跑，否则 cf_s_* 躯干权重全丢）。"""
    from .source_attachment_weights import prepare_source_attachment_weights
    prepare_source_attachment_weights(mesh, src)
    mapped = set()
    for b in src.data.bones:
        gfa = resolve_pmx_bone(b.name)
        if gfa and GFA_TO_GEM2_TARGET.get(gfa) is not None:
            mapped.add(b.name)
    return _merge_weights_to_parent(mesh, src, list(mapped))


def _recover_missing_bind_weights(mesh, tgt, weights, valid):
    """Fill unmapped rows from connected skin, same-material skin, then bones."""
    from mathutils.kdtree import KDTree

    pending = {i for i, mapped in enumerate(valid) if not mapped}
    report = {'vertices': len(pending), 'adjacent': 0, 'nearest_vertex': 0,
              'nearest_bone': 0}
    neighbors = {i: set() for i in pending}
    for edge in mesh.data.edges:
        a, b = edge.vertices
        if a in neighbors:
            neighbors[a].add(b)
        if b in neighbors:
            neighbors[b].add(a)
    while pending:
        replacements = {}
        for i in pending:
            donors = sorted(j for j in neighbors[i] if valid[j])
            if donors:
                replacements[i] = weights[donors].mean(axis=0)
        if not replacements:
            break
        for i, row in replacements.items():
            weights[i] = row
            valid[i] = True
        pending.difference_update(replacements)
        report['adjacent'] += len(replacements)
    if not pending:
        return report

    positions = [mesh.matrix_world @ vertex.co for vertex in mesh.data.vertices]
    donors = [i for i, mapped in enumerate(valid) if mapped]
    if donors:
        materials = {i: set() for i in pending}
        material_donors = {}
        for polygon in mesh.data.polygons:
            pool = material_donors.setdefault(polygon.material_index, set())
            for i in polygon.vertices:
                if valid[i]:
                    pool.add(i)
                elif i in materials:
                    materials[i].add(polygon.material_index)
        trees = {}
        for i in sorted(pending):
            key = tuple(sorted(materials[i]))
            if key not in trees:
                pool = sorted({j for material in key for j in material_donors[material]}) or donors
                tree = KDTree(len(pool))
                for j in pool:
                    tree.insert(positions[j], j)
                tree.balance()
                trees[key] = tree
            _point, donor, _distance = trees[key].find(positions[i])
            weights[i] = weights[donor]
            valid[i] = True
        report['nearest_vertex'] = len(pending)
    else:
        segments = [(TGT_VG_ORDER.index(bone.name),
                     tgt.matrix_world @ bone.head_local, tgt.matrix_world @ bone.tail_local)
                    for bone in tgt.data.bones if bone.name in TGT_VG_ORDER]

        def distance(point, segment):
            _column, head, tail = segment
            axis = tail - head
            factor = max(0., min(1., (point - head).dot(axis) / max(axis.length_squared, 1e-20)))
            return (point - head - axis * factor).length_squared

        for i in sorted(pending):
            column, _head, _tail = min(segments, key=lambda segment: distance(positions[i], segment))
            weights[i, column] = 1.
            valid[i] = True
        report['nearest_bone'] = len(pending)
    return report


def bind_and_transfer(mesh, tgt, mirrored):
    """绑定目标骨架 + 权重转移（镜像换名 + Wrist→hand_rot1 + top2 归一化）。"""
    import numpy as np
    operation_scene = _scene_for_objects(mesh, tgt)
    vg_names = [g.name for g in mesh.vertex_groups]
    n_vg = len(vg_names)
    n_verts = len(mesh.data.vertices)
    W = np.zeros((n_verts, n_vg), dtype=np.float64)
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.group < n_vg:
                W[v.index, g.group] = g.weight
    target_cols = {name: [] for name in TGT_VG_ORDER}
    for ci, name in enumerate(vg_names):
        if name.startswith('mmd_'):
            continue
        mapping = pmx_vg_to_gem2(name, mirrored, operation_scene)
        canonical = resolve_pmx_bone(name) or name
        if (str(mesh.get('mowas2_source_mode', '')) == 'hs2'
                and canonical in {'Ankle_L', 'Ankle_R', 'AnkleD_L', 'AnkleD_R'}):
            # HS2 has a real foot subtree: its authored ankle/foot/toe mass
            # must follow the native foot. The generic GFA 50/50 shin/foot
            # approximation deforms even a rigid shoe during crouching and
            # makes the ankle appear to be part of the bending shin. Keep
            # the source calf/ankle blend; replace only this mapped mass.
            # Ordinary PMX/KKS mappings and every other joint stay unchanged.
            side = canonical[-1].lower()
            if mirrored:
                side = 'r' if side == 'l' else 'l'
            mapping = [('foot3' + side, 1.0)]
        if ((str(mesh.get('mowas2_source_mode', '')) in {'mmd', 'kk'}
                or mesh.get('gem2_source_game') == 'nz')
                and canonical in {'HandTwist_L', 'HandTwist_R'}):
            # NZ ForeArmRoll is an elbow-coincident forearm helper. Giving it
            # the generic extra palm1 share pulls sleeve/elbow vertices around
            # a distant palm pivot, then top2 drops real elbow contributions.
            side = canonical[-1].lower()
            if mirrored:
                side = 'r' if side == 'l' else 'l'
            mapping = [('hand2' + side, 1.0)]
        if mapping is None:
            continue
        for gem2_name, w in mapping:
            if gem2_name in target_cols:
                target_cols[gem2_name].append((ci, w))
    Tw = np.zeros((n_verts, len(TGT_VG_ORDER)), dtype=np.float64)
    for ti, name in enumerate(TGT_VG_ORDER):
        for ci, w in target_cols[name]:
            Tw[:, ti] += W[:, ci] * w
    if _goh_hand_profile(operation_scene) == 'BALANCED':
        from .goh_hand_profile import refine_pivot_weights
        to_mesh = mesh.matrix_world.inverted_safe() @ tgt.matrix_world
        pivots = {name: np.array(to_mesh @ tgt.data.bones[name].head_local)
                  for name in ('palm2l', 'palm3l', 'palm2r', 'palm3r')
                  if name in tgt.data.bones}
        from .goh_hand_profile import GRIP_REFERENCE
        reference = mesh.data.attributes.get(GRIP_REFERENCE)
        if reference is None or len(reference.data) != n_verts:
            raise RuntimeError('GOH grip reference missing; rebuild from original PMX with step 3')
        inverse = mesh.matrix_world.inverted_safe()
        positions = np.array([inverse @ item.vector for item in reference.data])
        hand_report = refine_pivot_weights(
            W, [resolve_pmx_bone(name) or name for name in vg_names],
            Tw, list(TGT_VG_ORDER), positions,
            pivots, _goh_hand_profile(operation_scene), mirrored)
        hand_report['reference'] = 'pregrip_world_positions'
        mesh['gem2_goh_hand_weight_report'] = json.dumps(hand_report, sort_keys=True)
        print('[hand-profile] pivot weights:', hand_report)
    # GFA Step3 忠实还原映射分配，不做模型名特例、手部单骨强制或
    # GOH 原版形态重映射（ik_leftright 合并/上臂归躯干/脚踝收窄等）。
    # 但不同 PMX 的未映射补充骨可能让映射后的行和小于 1；必须显式按
    # 顶点归一化，避免 Blender/引擎用隐式 identity 权重制造关节折痕。
    T2 = Tw
    T2[T2 < 1e-6] = 0
    row_sum = T2.sum(axis=1)
    valid = row_sum > 1e-8
    T2[valid] /= row_sum[valid, None]
    if not valid.all():
        recovery = _recover_missing_bind_weights(mesh, tgt, T2, valid)
        mesh['gem2_bind_weight_recovery'] = json.dumps(recovery, sort_keys=True)
        print('[bind] automatically recovered missing weights:', recovery)
    # 大角度弯腰（上下身近 90°）时 ik_leftright/ik_updown 两骨大幅错动，
    # 腰腹渐变区顶点被拉开成尖角/撕裂。GOH 原版躯干几乎全部挂在
    # ik_updown（ik_leftright 仅 0-3.5%）。开启后按面板保留比例把
    # ik_leftright 权重按比例并入 ik_updown：不是"拆掉"，而是降低
    # ik_leftright 的拉扯影响，腰腹主体随 ik_updown 转动。默认关闭。
    if _goh_torso_ik_merge(operation_scene):
        idx_lr = TGT_VG_ORDER.index('ik_leftright')
        idx_ud = TGT_VG_ORDER.index('ik_updown')
        keep = _goh_iklr_keep(operation_scene)
        moved = 0
        if keep < 1.0 - 1e-6:
            for i in range(n_verts):
                wlr = T2[i, idx_lr]
                if wlr > 1e-6:
                    T2[i, idx_ud] += wlr * (1.0 - keep)
                    T2[i, idx_lr] = wlr * keep
                    moved += 1
        if moved:
            T2[T2 < 1e-6] = 0
            row_sum = T2.sum(axis=1)
            valid = row_sum > 1e-8
            T2[valid] /= row_sum[valid, None]
            print('[bind] torso ik merge (ik_leftright×%.2f → ik_updown): '
                  '%d verts' % (keep, moved))
    print('[bind] mapped weight sums normalized: valid=%d fallback_body=%d'
          % (int(valid.sum()), int((~valid).sum())))
    if str(mesh.get('mowas2_source_mode', '')) == 'hs2':
        from . import hs2_skin_weights
        T2, skin_report = hs2_skin_weights.project(T2, list(TGT_VG_ORDER))
        mesh[hs2_skin_weights.PROPERTY] = json.dumps(skin_report, sort_keys=True)
        print('[hs2-skin] native two-bone shoulder weights:', skin_report)
    mesh.parent = tgt
    mesh.matrix_parent_inverse = Matrix.Identity(4)
    mod = mesh.modifiers.new(name='Armature', type='ARMATURE')
    mod.object = tgt
    for vg in list(mesh.vertex_groups):
        mesh.vertex_groups.remove(vg)
    vg_objs = [mesh.vertex_groups.new(name=n) for n in TGT_VG_ORDER]
    for ti in range(len(TGT_VG_ORDER)):
        mask = T2[:, ti] > 0
        for vi in np.where(mask)[0]:
            vg_objs[ti].add([int(vi)], float(T2[vi, ti]), 'REPLACE')
    bpy.context.view_layer.update()


def goh_preserve_narrow_armpit_geometry(mesh, tgt, force=False):
    """Keep armpits from following plan-C shoulder inset into the torso.

    The frozen mesh already moved with the narrow clavicle/hand1 rest. Outer
    deltoid/shoulder cap stays inset (animation width); under-arm verts near
    the joint are slid back by the stored hand1 translation.
    """
    version = 1
    if mesh is None or mesh.type != 'MESH' or tgt is None:
        return {'changed': 0, 'reason': 'missing mesh/target'}
    if not bool(mesh.get('gem2_narrow_shoulder_mesh')):
        return {'changed': 0, 'reason': 'not plan-C narrow shoulder'}
    if (not force
            and int(mesh.get('mowas2_armpit_preserve_version', 0)) >= version):
        return {'changed': 0, 'reason': 'already applied'}
    d_l = float(mesh.get('mowas2_narrow_translate_l', 0.0) or 0.0)
    d_r = float(mesh.get('mowas2_narrow_translate_r', 0.0) or 0.0)
    if abs(d_l) <= 1e-6 and abs(d_r) <= 1e-6:
        return {'changed': 0, 'reason': 'no stored shoulder translate'}
    required = ('clavicle_left', 'hand1l', 'hand2l',
                'clavicle_right', 'hand1r', 'hand2r')
    groups = {group.name: group for group in mesh.vertex_groups}
    if not all(name in groups for name in required):
        return {'changed': 0, 'reason': 'missing target shoulder groups'}
    body_group = groups.get('body')
    axis_y = tgt.matrix_world.to_3x3() @ Vector((0.0, 1.0, 0.0))
    if axis_y.length <= 1e-7:
        return {'changed': 0, 'reason': 'zero armature Y'}
    axis_y.normalize()
    world_to_local = mesh.matrix_world.inverted_safe().to_3x3()

    def world_head(name):
        return tgt.matrix_world @ tgt.data.bones[name].head_local

    changed = 0
    maximum = 0.0
    for target_side, delta in (('l', d_l), ('r', d_r)):
        if abs(delta) <= 1e-6:
            continue
        hand1_name = 'hand1' + target_side
        hand2_name = 'hand2' + target_side
        clavicle_name = 'clavicle_' + ('left' if target_side == 'l' else 'right')
        ids = {
            'h1': groups[hand1_name].index,
            'h2': groups[hand2_name].index,
            'cl': groups[clavicle_name].index,
            'body': body_group.index if body_group else None,
        }
        shoulder = world_head(hand1_name)
        elbow = world_head(hand2_name)
        arm_vec = elbow - shoulder
        arm_len = arm_vec.length
        if arm_len <= 1e-6:
            continue
        arm_dir = arm_vec / arm_len
        up = Vector((0.0, 0.0, 1.0))
        up = up - arm_dir * up.dot(arm_dir)
        if up.length <= 1e-7:
            continue
        up.normalize()
        pit_height = max(0.35, arm_len * 0.22)
        delta_world = axis_y * delta
        for vertex in mesh.data.vertices:
            weights = {item.group: float(item.weight) for item in vertex.groups}
            shoulder_w = (weights.get(ids['h1'], 0.0)
                          + weights.get(ids['cl'], 0.0))
            if shoulder_w <= 0.04:
                continue
            if weights.get(ids['h2'], 0.0) >= 0.45:
                continue
            world = mesh.matrix_world @ vertex.co
            offset = world - shoulder
            along = offset.dot(arm_dir)
            u = along / arm_len
            if u <= -0.18 or u >= 0.42:
                continue
            height = offset.dot(up)
            if height >= -0.02:
                continue
            under = _smoothstep01(max(0.0, -height) / pit_height)
            joint = 1.0 - _smoothstep01((u - 0.02) / 0.38)
            body_w = weights.get(ids['body'], 0.0) if ids['body'] is not None else 0.0
            fade = under * joint * min(1.0, shoulder_w * 1.35)
            if body_w > 0.04:
                fade = min(1.0, fade * (1.0 + 0.55 * body_w))
            if fade <= 1e-4:
                continue
            local = world_to_local @ (delta_world * fade)
            if local.length <= 1e-9:
                continue
            vertex.co -= local
            changed += 1
            maximum = max(maximum, local.length)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    mesh['mowas2_armpit_preserve_version'] = version
    print('[shoulder-C] armpit preserve: %d verts, max %.4f' % (changed, maximum))
    return {'changed': changed, 'maximum': maximum}


def goh_bridge_standard_mmd_neck_weights(mesh, src, tgt):
    """Split only the source Neck contribution between head and chest.

    Never collapse existing clavicle/spine weights on the basis of a nonzero
    Neck weight: a tiny Neck influence on a shoulder vertex must yield a tiny
    change, not redirect the entire shoulder patch to the chest (v10-v13).
    The continuous coefficient retains the source transitions at skin pieces.
    """
    version = 2
    if mesh.get('mowas2_source_mode') != 'mmd' or int(mesh.get('mowas2_neck_bridge_version', 0)) >= version:
        return {'changed': 0}
    neck_attr = mesh.data.attributes.get('gem2_source_neck_weight')
    lower_attr = mesh.data.attributes.get('gem2_source_lower_arm_weight')
    if neck_attr is None or lower_attr is None:
        raise RuntimeError('标准 PMX 缺少源颈部区域记录，请重新步骤3。')
    if not all(n in src.pose.bones for n in ('Neck', 'Head')):
        return {'changed': 0, 'reason': 'missing source neck anchors'}
    groups = {g.name: g for g in mesh.vertex_groups}
    if not all(n in groups for n in ('head', 'ik_updown')):
        return {'changed': 0, 'reason': 'mesh not bound'}
    base = _pose_head_world(src, 'Neck')
    top = _pose_head_world(src, 'Head')
    axis = top-base
    length2 = axis.length_squared
    if length2 < 1e-8:
        return {'changed': 0, 'reason': 'zero neck length'}
    head_group, chest_group = groups['head'], groups['ik_updown']
    changed = 0
    maximum = 0.0
    for v in mesh.data.vertices:
        source_neck = min(1.0, max(0.0, neck_attr.data[v.index].value))
        if source_neck <= 1e-7 or lower_attr.data[v.index].value > 1e-7:
            continue
        weights = {g.group: float(g.weight) for g in v.groups}
        head = weights.get(head_group.index, 0.0)
        chest = weights.get(chest_group.index, 0.0)
        world = mesh.matrix_world @ v.co
        share = _smoothstep01((world-base).dot(axis)/length2)
        moved = min(head, source_neck)*(1.0-share)
        if moved <= 1e-7:
            continue
        head_group.add([v.index], max(0.0, head-moved), 'REPLACE')
        chest_group.add([v.index], chest+moved, 'REPLACE')
        maximum = max(maximum, moved)
        changed += 1
    mesh['mowas2_neck_bridge_version'] = version
    details = {'changed': changed, 'maximum_neck_share_moved': maximum,
               'policy': 'source_neck_mass_only',
               'clavicle_and_other_weights_unchanged': True}
    mesh['mowas2_neck_bridge_details'] = json.dumps(details, sort_keys=True)
    print('[neck-mmd] source neck contribution only:', details)
    return details


def _snapshot_standard_mmd_narrow_shoulder_weights(mesh, src, tgt,
                                                mirrored=False, force=False):
    """Preserve source arm mass and make the local shoulder two-bone safe.

    Width is already baked into geometry. The old extra hand1 -> clavicle/body
    field folded the cap. Also, a source shoulder may contain both clavicles:
    top-two reduction can then discard hand1 or switch between left/right
    clavicle on adjacent rings. Consolidate only that opposite-clavicle mass
    into the arm's own clavicle in the anatomical shoulder, preserving the
    source arm/clavicle totals. Central chest, neck and lower arms are excluded.
    """
    mode = (str(mesh.get('mowas2_source_mode', '')) if mesh is not None else '')
    if mode not in {'mmd', 'kk'}:
        mode = detect_source_mode(src=src, tgt=tgt)
    version = (STANDARD_MMD_SHOULDER_ANIM_WEIGHT_VERSION if mode == 'kk'
               else STANDARD_MMD_SHOULDER_SUPPORT_VERSION)
    if mesh is None or mesh.type != 'MESH':
        return {'changed': 0, 'reason': 'missing mesh'}
    stored_version = int(mesh.get('mowas2_standard_mmd_anim_weight_version', 0))
    if 0 < stored_version < version:
        raise RuntimeError(
            'PMX 仍含旧版肩根锁骨补偿，会在持枪时挤出折痕。'
            '请从原 PMX 执行步骤3重新对齐，再完整导出；不能叠加到旧权重。')
    if not force and stored_version >= version:
        return {'changed': 0, 'reason': 'already applied'}
    groups = {g.name: g for g in mesh.vertex_groups}
    required = ('hand1l', 'hand1r', 'clavicle_left', 'clavicle_right')
    if not all(n in groups for n in required):
        return {'changed': 0, 'reason': 'missing target shoulder groups'}
    attrs = mesh.data.attributes
    positions = attrs.get('gem2_source_body_world')
    neck = attrs.get('gem2_source_neck_weight')
    lower = attrs.get('gem2_source_lower_arm_weight')
    shape = json.loads(src.get('mowas2_source_shoulder_shape', '{}')) if src else {}
    matrices = shape.get('matrices', {})
    if (positions is None or neck is None or lower is None
            or not all(n in matrices for n in ('Arm_L', 'Arm_R'))):
        raise RuntimeError('PMX 缺少源肩部基准，请从原 PMX 重新执行步骤3。')
    left = Matrix(matrices['Arm_L']).translation
    right = Matrix(matrices['Arm_R']).translation
    center = (left + right) * 0.5
    lateral = left - right
    half_span = lateral.length * 0.5
    if half_span <= 1e-6:
        raise RuntimeError('源 PMX 肩关节间距为零，不能判断左右肩权重。')
    lateral.normalize()
    cl_ids = (groups['clavicle_left'].index, groups['clavicle_right'].index)
    arm_ids = (groups['hand1l'].index, groups['hand1r'].index)
    baseline = attrs.get('gem2_shoulder_clavicle_base')
    if baseline is None:
        baseline = attrs.new(name='gem2_shoulder_clavicle_base',
                             type='FLOAT_VECTOR', domain='POINT')
        for vertex in mesh.data.vertices:
            weights = {g.group: g.weight for g in vertex.groups}
            baseline.data[vertex.index].vector = (
                weights.get(cl_ids[0], 0.0), weights.get(cl_ids[1], 0.0), 0.0)
    changed = 0
    maximum = 0.0
    for vertex in mesh.data.vertices:
        i = vertex.index
        if neck.data[i].value > 1e-6 or lower.data[i].value > 1e-6:
            continue
        weights = {g.group: float(g.weight) for g in vertex.groups}
        arms = [weights.get(g, 0.0) for g in arm_ids]
        total_arm = sum(arms)
        if total_arm <= 1e-6:
            continue
        own = 0 if arms[0] >= arms[1] else 1
        other = 1 - own
        source_sign = 1.0 if own == 0 else -1.0
        if mirrored:
            source_sign = -source_sign
        side_position = ((positions.data[i].vector - center).dot(lateral)
                         * source_sign / half_span)
        # A position field, independent of current pose and width/thickness
        # sliders, fades through the chest and reaches one before the cap.
        local = _smoothstep01((side_position - 0.35) / 0.40)
        ownership = _smoothstep01((abs(arms[0] - arms[1]) / total_arm - 0.80) / 0.20)
        cl = list(baseline.data[i].vector[:2])
        moved = cl[other] * local * ownership
        cl[own] += moved
        cl[other] -= moved
        if max(abs(cl[j] - weights.get(cl_ids[j], 0.0)) for j in (0, 1)) <= 1e-7:
            continue
        for j, name in enumerate(('clavicle_left', 'clavicle_right')):
            if cl[j] > 1e-8:
                groups[name].add([i], cl[j], 'REPLACE')
            else:
                groups[name].remove([i])
        maximum = max(maximum, moved)
        changed += 1
    details = {
        'version': version,
        'changed': changed,
        'policy': 'source_arm_mass_with_same_side_shoulder_clavicle',
        'width_policy': 'aligned_geometry_only',
        'maximum_opposite_clavicle_moved': maximum,
    }
    mesh['mowas2_standard_mmd_anim_weight_version'] = version
    mesh['mowas2_standard_mmd_anim_weight_details'] = json.dumps(
        details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[shoulder-%s] same-side clavicle pairing: %d vertices; arm mass preserved' % (mode, changed))
    return {'changed': changed, 'details': details}


def goh_preserve_kk_animated_shoulder(mesh, tgt, force=False):
    """Keep source arm mass; restore older KK animation-pivot corrections.

    Continuous segment freezing is retained. Extra hand1-to-clavicle blending
    narrowed shoulders but bent the arm, so v34 leaves that compensation off.
    Upgrade from the saved weights, including zero-clavicle shaft vertices.
    No geometry or animation/rest matrices are changed.
    """
    version = 4
    key = 'mowas2_kk_animated_shoulder_version'
    if (mesh is None or tgt is None
            or str(mesh.get('mowas2_source_mode', '')) != 'kk'):
        return {'changed': 0, 'reason': 'not KK'}
    if int(mesh.get('mowas2_kk_arm_pivot_bridge_version', 0)) > 0:
        raise RuntimeError('KK 模型含实验几何桥接，请从原 PMX 执行步骤3重新对齐。')
    stored_version = int(mesh.get(key, 0))
    if not force and stored_version >= version:
        return {'changed': 0, 'reason': 'already applied'}
    groups = {g.name: g for g in mesh.vertex_groups}
    required = ('hand1l', 'hand1r', 'clavicle_left', 'clavicle_right')
    if not all(name in groups for name in required):
        raise RuntimeError('KK 缺少目标肩部权重组，请从原 PMX 执行步骤3重新对齐。')
    attrs = mesh.data.attributes
    if stored_version > 0 and any(
            attrs.get('gem2_kk_shoulder_weight_base_' + side) is None
            for side in ('l', 'r')):
        raise RuntimeError('KK 旧肩部补偿缺少原始权重基准，请从原 PMX 执行步骤3重新对齐。')
    changed = 0
    sides = {}
    for side in ('l', 'r'):
        hand = groups['hand1' + side]
        clavicle = groups['clavicle_' + ('left' if side == 'l' else 'right')]
        name = 'gem2_kk_shoulder_weight_base_' + side
        baseline = attrs.get(name)
        if baseline is None:
            baseline = attrs.new(name=name, type='FLOAT_VECTOR', domain='POINT')
            for v in mesh.data.vertices:
                weights = {g.group: g.weight for g in v.groups}
                baseline.data[v.index].vector = (
                    weights.get(hand.index, 0.0),
                    weights.get(clavicle.index, 0.0), 0.0)
        count = 0
        for v in mesh.data.vertices:
            hw, cw, _unused = baseline.data[v.index].vector
            current = {g.group: g.weight for g in v.groups}
            if max(abs(current.get(hand.index, 0.0) - hw),
                   abs(current.get(clavicle.index, 0.0) - cw)) <= 1e-7:
                continue
            for group, weight in ((hand, hw), (clavicle, cw)):
                if weight > 0.0:
                    group.add([v.index], weight, 'REPLACE')
                else:
                    group.remove([v.index])
            count += 1
        sides[side] = {'restored_vertices': count}
        changed += count
    mesh[key] = version
    details = {'changed': changed, 'version': version, 'sides': sides,
               'animation_compensation': False,
               'policy': 'kk_source_arm_weights_no_animation_compensation'}
    mesh['mowas2_kk_animated_shoulder_details'] = json.dumps(details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[shoulder-kk] source arm weights retained:', details)
    return details


def goh_reweight_standard_mmd_narrow_shoulder(mesh, src, tgt,
                                            mirrored=False, force=False):
    """Pair source shoulder bones and keep KK source arm weights."""
    paired = _snapshot_standard_mmd_narrow_shoulder_weights(
        mesh, src, tgt, mirrored=mirrored, force=force)
    if mesh is None or str(mesh.get('mowas2_source_mode', '')) != 'kk':
        return paired
    kk = goh_preserve_kk_animated_shoulder(mesh, tgt, force=force)
    return {'changed': paired.get('changed', 0) + kk.get('changed', 0),
            'pairing': paired, 'kk_shoulder': kk}


def goh_fit_narrow_shoulder_pivot_weights(mesh, tgt, force=False):
    """WITHDRAWN. Least-squares clavicle/hand1 split for the frozen joint.

    弃用原因（2026-09-18 实测否证）：本函数的前提是"hand1 枢轴落在肩盖壳外，
    所以要把权重拟合到冻结关节"。该前提来自一次被躯干顶点污染的质心测量。
    改用 BVH 射线包含性测试后结论相反：

        vanilla hand1 rest  左 signed_normal -0.098 (壳内, 距面 0.098)
                            右 signed_normal +0.087 (基本在面上)
        frozen joint        左 signed_normal +0.218 (壳外, 距面 0.514)
                            右 signed_normal +0.016

    真正在壳外的是**冻结关节**，不是 vanilla 枢轴。把蒙皮拟合到一个壳外的
    目标枢轴，等于让肩盖绕一个体外点转 —— 用户实测"上臂肩周直接炸了、像被
    砍了一截"。RMS 相对"理想刚性绕冻结关节"确实下降，但那个理想本身就是错的
    参照系，所以指标改善是假的。

    保留函数体仅供诊断（force=True）。生产路径不再调用。
    """
    if not force:
        return {'changed': 0,
                'reason': 'withdrawn; frozen joint is outside the cap shell'}
    version = MOWAS2_NARROW_PIVOT_FIT_VERSION
    marker = 'mowas2_narrow_pivot_fit_version'
    if mesh is None or mesh.type != 'MESH':
        return {'changed': 0, 'reason': 'missing mesh'}
    if tgt is None or tgt.type != 'ARMATURE':
        return {'changed': 0, 'reason': 'missing target'}
    if not force and int(mesh.get(marker, 0)) >= version:
        return {'changed': 0, 'reason': 'already applied'}
    if not bool(mesh.get('gem2_narrow_shoulder_mesh')):
        return {'changed': 0, 'reason': 'not plan-C narrow shoulder'}
    required = ('clavicle_left', 'clavicle_right', 'hand1l', 'hand1r',
                'hand2l', 'hand2r')
    groups = {group.name: group for group in mesh.vertex_groups}
    if (not all(name in tgt.data.bones for name in required)
            or not all(name in groups for name in required)):
        return {'changed': 0, 'reason': 'missing target bones/groups'}

    deltas = {'l': float(mesh.get('mowas2_narrow_translate_l', 0.0) or 0.0),
              'r': float(mesh.get('mowas2_narrow_translate_r', 0.0) or 0.0)}
    if max(abs(deltas['l']), abs(deltas['r'])) <= 1e-6:
        mesh[marker] = version
        return {'changed': 0, 'reason': 'no stored narrow translate'}

    def rest_world(name):
        return tgt.matrix_world @ tgt.data.bones[name].head_local

    mesh_world = mesh.matrix_world.copy()
    details = {'version': version, 'sides': {}}
    changed = 0
    for side in ('l', 'r'):
        delta = deltas[side]
        if abs(delta) <= 1e-6:
            continue
        clav_n = 'clavicle_' + ('left' if side == 'l' else 'right')
        hand1_n = 'hand1' + side
        hand2_n = 'hand2' + side
        clav_group = groups[clav_n]
        hand1_group = groups[hand1_n]
        hand2_group = groups[hand2_n]

        hand1 = rest_world(hand1_n)
        # Where the shoulder joint actually sits in the frozen mesh.
        joint = hand1 + Vector((0.0, delta, 0.0))
        elbow = rest_world(hand2_n)
        arm_vec = elbow - joint
        arm_len = arm_vec.length
        if arm_len <= 1e-6:
            details['sides'][side] = {'reason': 'zero upper-arm axis'}
            continue
        arm_dir = arm_vec / arm_len

        rotations = []
        for kind, degrees, weight in NARROW_PIVOT_FIT_BASIS:
            if kind == 'abduct':
                axis = Vector((1.0, 0.0, 0.0))
            elif kind == 'twist':
                axis = Vector((0.0, 0.0, 1.0))
            else:
                axis = Vector((0.0, 1.0, 0.0))
            rotations.append(
                (Matrix.Rotation(math.radians(degrees), 4, axis), weight))

        side_changed = 0
        shares = []
        for vertex in mesh.data.vertices:
            weights = {item.group: float(item.weight)
                       for item in vertex.groups}
            clav_w = weights.get(clav_group.index, 0.0)
            hand1_w = weights.get(hand1_group.index, 0.0)
            pair = clav_w + hand1_w
            if pair <= 1e-6:
                continue
            # Never fight the elbow: the forearm is not part of the cap.
            if weights.get(hand2_group.index, 0.0) >= 0.45:
                continue
            world = mesh_world @ vertex.co
            offset = world - joint
            along = offset.dot(arm_dir)
            u = along / arm_len
            if u < -0.70 or u > 0.55:
                continue
            if (offset - arm_dir * along).length > 3.0:
                continue

            numerator = 0.0
            denominator = 0.0
            for rotation, weight in rotations:
                moved = (rotation @ (world - hand1) + hand1) - world
                ideal = (rotation @ (world - joint) + joint) - world
                numerator += weight * moved.dot(ideal)
                denominator += weight * moved.dot(moved)
            if denominator <= 1e-12:
                continue
            share = max(0.05, min(1.0, numerator / denominator))
            new_hand1 = pair * share
            new_clav = pair - new_hand1
            if (abs(new_hand1 - hand1_w) <= 1e-6
                    and abs(new_clav - clav_w) <= 1e-6):
                continue
            hand1_group.add([vertex.index], new_hand1, 'REPLACE')
            clav_group.add([vertex.index], new_clav, 'REPLACE')
            shares.append(share)
            side_changed += 1
            changed += 1

        shares.sort()
        count = len(shares)
        details['sides'][side] = {
            'vertices': side_changed,
            'narrow_delta': round(delta, 6),
            'share_median': (round(shares[count // 2], 4)
                             if count else None),
            'share_p10': (round(shares[int(count * 0.10)], 4)
                          if count else None),
            'share_p90': (round(shares[int(count * 0.90)], 4)
                          if count else None),
        }
        print('[shoulder-pivot] %s: %d verts | share p10/med/p90 %s' % (
            side, side_changed,
            details['sides'][side].get('share_median')))

    mesh[marker] = version
    mesh['mowas2_narrow_pivot_fit_details'] = json.dumps(
        details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[shoulder-pivot] least-squares clavicle/hand1 fit: %d vertices'
          % changed)
    return {'changed': changed, 'details': details}


def goh_peel_arm_weights_from_chest(mesh, force=False):
    """Move arm/clavicle weights off torso-dominant verts onto body.

    Alignment remaps skipped these verts; bind can still leave hand1 on
    the chest so posing the arm drags the ribcage.
    """
    version = CHEST_ARM_PEEL_VERSION
    if mesh is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh'}
    if (not force
            and int(mesh.get('mowas2_chest_arm_peel_version', 0)) >= version):
        return {'changed': 0, 'skipped': 'already applied'}
    groups = {group.name: group for group in mesh.vertex_groups}
    if 'body' not in groups:
        return {'changed': 0, 'skipped': 'no body group'}
    arm_names = [name for name in groups
                 if name.startswith(('hand1', 'hand2', 'clavicle'))]
    if not arm_names:
        return {'changed': 0, 'skipped': 'no arm groups'}
    changed = 0
    for vertex in mesh.data.vertices:
        body_w = _group_weight_by_name(vertex, groups, 'body')
        body_w += _group_weight_by_name(vertex, groups, 'ik_updown')
        body_w += _group_weight_by_name(vertex, groups, 'ik_leftright')
        arm_w = 0.0
        parts = []
        for name in arm_names:
            weight = _group_weight_by_name(vertex, groups, name)
            if weight > 1e-6:
                parts.append((name, weight))
                arm_w += weight
        if body_w < 0.32 or arm_w < 0.12 or body_w < arm_w:
            continue
        steal = arm_w * min(1.0, 0.35 + 0.65 * (body_w / max(body_w + arm_w, 1e-6)))
        if steal <= 1e-4:
            continue
        scale = max(0.0, 1.0 - steal / arm_w)
        for name, weight in parts:
            groups[name].add([vertex.index], weight * scale, 'REPLACE')
        groups['body'].add([vertex.index], body_w + steal, 'REPLACE')
        changed += 1
    mesh['mowas2_chest_arm_peel_version'] = version
    mesh['mowas2_chest_arm_peel_count'] = int(changed)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[chest-arm] peeled arm weights off torso verts:', changed)
    return {'changed': changed}


def goh_blend_elbow_joint_weights(mesh, tgt, mirrored=False, force=False):
    """Soften the hand1/hand2 switch at the elbow (weights only, no verts).

    Bones can sit on GOH rest while the crease still pinches: MMD Arm/Elbow
    map 1:1 onto hand1/hand2, so the joint is often a hard 100/0 cliff.
    Redistribute only existing hand1+hand2 mass along the mesh arm axis.
    """
    version = ELBOW_WEIGHT_BLEND_VERSION
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    if (not force
            and int(mesh.get('mowas2_elbow_weight_blend_version', 0))
            >= version):
        return {'changed': 0, 'skipped': 'already applied'}
    required = ('hand1l', 'hand1r', 'hand2l', 'hand2r')
    groups = {group.name: group for group in mesh.vertex_groups}
    if (not all(name in tgt.data.bones for name in required)
            or not all(name in groups for name in required)):
        return {'changed': 0, 'skipped': 'missing hand1/hand2'}

    mesh_world = mesh.matrix_world
    details = {}
    changed = 0
    for side in ('l', 'r'):
        h1_n = 'hand1' + side
        h2_n = 'hand2' + side
        h1 = tgt.matrix_world @ tgt.data.bones[h1_n].head_local
        h2 = tgt.matrix_world @ tgt.data.bones[h2_n].head_local
        axis = h2 - h1
        length = axis.length
        if length < 1e-6:
            continue
        axis.normalize()
        side_changed = 0
        for vertex in mesh.data.vertices:
            if _vertex_chest_blocked(vertex, groups):
                continue
            palm = (_group_weight_by_name(vertex, groups, 'palm1' + side)
                    + _group_weight_by_name(vertex, groups, 'palm2' + side)
                    + _group_weight_by_name(vertex, groups, 'palm3' + side))
            if palm >= 0.25:
                continue
            w1 = _group_weight_by_name(vertex, groups, h1_n)
            w2 = _group_weight_by_name(vertex, groups, h2_n)
            pair = w1 + w2
            if pair < 0.25:
                continue
            t = float((mesh_world @ vertex.co - h1).dot(axis) / length)
            if t < 0.45 or t > 1.25:
                continue
            # Smooth 0→1 across a wide band around the GOH elbow (t=1).
            target_share = _smoothstep01((t - 0.62) / 0.50)
            current_share = w2 / pair
            # Stronger near the cliff (t≈1), weaker on the shaft.
            strength = 0.40 + 0.45 * math.exp(-((t - 1.0) / 0.22) ** 2)
            new_share = current_share + (target_share - current_share) * strength
            new_share = max(0.0, min(1.0, new_share))
            new2 = pair * new_share
            new1 = pair - new2
            if abs(new1 - w1) <= 1e-4 and abs(new2 - w2) <= 1e-4:
                continue
            groups[h1_n].add([vertex.index], new1, 'REPLACE')
            groups[h2_n].add([vertex.index], new2, 'REPLACE')
            side_changed += 1
            changed += 1
        details[side] = side_changed
    mesh['mowas2_elbow_weight_blend_version'] = version
    mesh['mowas2_elbow_weight_blend_details'] = json.dumps(details)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[elbow-w] hand1/hand2 crease blend: %d | %s' % (changed, details))
    return {'changed': changed, 'details': details}


def _mesh_vertex_neighbours(mesh):
    """vertex index -> list of adjacent vertex indices (mesh edges)."""
    count = len(mesh.data.vertices)
    neighbours = [[] for _ in range(count)]
    for edge in mesh.data.edges:
        a = edge.vertices[0]
        b = edge.vertices[1]
        if a < count and b < count:
            neighbours[a].append(b)
            neighbours[b].append(a)
    return neighbours


def _geodesic_distances(mesh, seeds):
    """Multi-source Dijkstra over mesh edges. Returns {vertex_index: distance}.

    Used to separate "on the arm" from "behind the arm": on a thick deltoid the
    shoulder blade can be closer to the arm axis in a straight line than a
    bulging deltoid vertex is, so Euclidean radius misclassifies both.
    """
    import heapq
    neighbours = _mesh_vertex_neighbours(mesh)
    coords = mesh.data.vertices
    dist = {}
    heap = []
    for seed in seeds:
        if seed in dist:
            continue
        dist[seed] = 0.0
        heap.append((0.0, seed))
    heapq.heapify(heap)
    while heap:
        d, vertex = heapq.heappop(heap)
        if d > dist.get(vertex, 1e30) + 1e-12:
            continue
        origin = coords[vertex].co
        for nb in neighbours[vertex]:
            step = d + (coords[nb].co - origin).length
            if step < dist.get(nb, 1e30) - 1e-12:
                dist[nb] = step
                heapq.heappush(heap, (step, nb))
    return dist


def goh_protect_shoulder_blade_weights(mesh, tgt, mirrored=False, force=False):
    """Move arm weight that sits on the shoulder blade back to the clavicle.

    A KK shoulder blade is skinned almost entirely by ``cf_d_shoulder_*`` and
    ``cf_s_shoulder0*``, which map to ``clavicle_left`` / ``clavicle_right``.
    The plan-C cap dump (and the KK weight spread in general) leaves a lot of
    ``hand1`` on that shell, so swinging the arm drags the blade, the
    shoulder and the upper back with it.

    Two independent tests decide whether a vertex is guarded:

    * medial -- ``s`` is the lateral offset normalised so the shoulder joint is
      1.0; below SHOULDER_BLADE_GUARD_MEDIAL the vertex is on the torso.
    * geodesic -- distance measured *along the surface* from the true
      upper-arm shell (vertices that are already ~pure hand1 out on the arm),
      in upper-arm lengths. A thick deltoid is far from the blade even when it
      is laterally inboard of it.

    Guarded weight goes to the clavicle, or to ik_updown / body for vertices
    that are already deep on the chest near the spine. A small hand1 residue
    is kept so the shoulder line still breathes. No vertex moves.
    """
    version = SHOULDER_BLADE_GUARD_VERSION
    marker = 'mowas2_shoulder_blade_guard_version'
    signature_key = 'mowas2_shoulder_blade_guard_signature'
    operation_scene = _scene_for_objects(mesh, tgt)
    signature = _shoulder_pass_signature('blade_guard', operation_scene)
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    state = _shoulder_pass_state(mesh, marker, signature_key, version,
                                 signature, force=force)
    if state:
        return {'changed': 0, 'skipped': state}
    if tgt.type != 'ARMATURE':
        return {'changed': 0, 'skipped': 'missing target armature'}
    required = ('hand1l', 'hand1r', 'hand2l', 'hand2r',
                'clavicle_left', 'clavicle_right')
    if not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'skipped': 'missing shoulder bones'}
    groups = {group.name: group for group in mesh.vertex_groups}
    if not all(name in groups for name in required):
        return {'changed': 0, 'skipped': 'missing shoulder groups'}

    mesh_world = mesh.matrix_world
    world = [mesh_world @ v.co for v in mesh.data.vertices]
    hand1l = tgt.matrix_world @ tgt.data.bones['hand1l'].head_local
    hand1r = tgt.matrix_world @ tgt.data.bones['hand1r'].head_local
    lateral = hand1l - hand1r
    if lateral.length <= 1e-7:
        return {'changed': 0, 'skipped': 'zero lateral axis'}
    lateral = lateral.normalized()
    mid = (hand1l + hand1r) * 0.5
    half = max(1e-6, (hand1l - mid).dot(lateral))
    details = {}
    _deep_medial = _goh_blade_guard_deep_medial(operation_scene)
    changed = 0
    for side in ('l', 'r'):
        hand1 = 'hand1' + side
        hand2 = 'hand2' + side
        clavicle = 'clavicle_' + ('left' if side == 'l' else 'right')
        shoulder = hand1l if side == 'l' else hand1r
        elbow = tgt.matrix_world @ tgt.data.bones[hand2].head_local
        arm_len = (elbow - shoulder).length
        if arm_len <= 1e-6:
            details[side] = {'reason': 'zero upper arm'}
            continue
        arm_axis = (elbow - shoulder) / arm_len
        h1_id = groups[hand1].index
        h2_id = groups[hand2].index
        seeds = []
        for index, point in enumerate(world):
            weight = 0.0
            for assignment in mesh.data.vertices[index].groups:
                if assignment.group == h1_id:
                    weight = float(assignment.weight)
                    break
            if weight < 0.75:
                continue
            if abs((point - mid).dot(lateral)) / half >= 1.05:
                seeds.append(index)
        if len(seeds) < 16:
            details[side] = {'reason': 'no upper-arm seeds', 'seeds': len(seeds)}
            continue
        geo = _geodesic_distances(mesh, seeds)
        deep = 'ik_updown' if 'ik_updown' in groups else None
        if deep is None:
            deep = 'body' if 'body' in groups else clavicle
        side_changed = 0
        moved = 0.0
        candidates = 0
        unreachable = 0
        geo_samples = []
        for index, point in enumerate(world):
            row = {}
            for assignment in mesh.data.vertices[index].groups:
                row[assignment.group] = float(assignment.weight)
            w1 = row.get(h1_id, 0.0)
            w2 = row.get(h2_id, 0.0)
            if w1 <= 1e-4 and w2 <= 1e-4:
                continue
            s = abs((point - mid).dot(lateral)) / half
            # Full clear inboard of the deltoid, fading to zero as the vertex
            # approaches the arm shell. 1 at s <= CLEAR, 0 at s >= MEDIAL.
            guard = 1.0 - _smoothstep01(
                (s - SHOULDER_BLADE_GUARD_CLEAR)
                / SHOULDER_BLADE_GUARD_FADE)
            if guard <= 1e-4:
                continue
            candidates += 1
            distance = geo.get(index)
            if distance is None:
                unreachable += 1
            else:
                geo_samples.append(distance / arm_len)
            amount = guard
            if amount <= 1e-4:
                continue
            take1 = max(0.0, w1 - SHOULDER_BLADE_GUARD_KEEP) * amount
            take2 = w2 * amount
            if take1 <= 1e-5 and take2 <= 1e-5:
                continue
            target = deep if s < _deep_medial else clavicle
            target_id = groups[target].index
            groups[hand1].add([index], max(0.0, w1 - take1), 'REPLACE')
            groups[hand2].add([index], max(0.0, w2 - take2), 'REPLACE')
            groups[target].add(
                [index], row.get(target_id, 0.0) + take1 + take2, 'REPLACE')
            moved += take1 + take2
            side_changed += 1
            changed += 1
        geo_samples.sort()
        summary = {}
        if geo_samples:
            summary = {
                'geo_p10': round(geo_samples[len(geo_samples) // 10], 4),
                'geo_p50': round(geo_samples[len(geo_samples) // 2], 4),
                'geo_p90': round(geo_samples[len(geo_samples) * 9 // 10], 4),
            }
        details[side] = {'vertices': side_changed,
                         'weight_moved': round(float(moved), 4),
                         'seeds': len(seeds),
                         'candidates': candidates,
                         'unreachable': unreachable,
                         'arm_len': round(float(arm_len), 4)}
        details[side].update(summary)
    mesh[marker] = version
    mesh[signature_key] = signature
    mesh['mowas2_shoulder_blade_guard_details'] = json.dumps(
        details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[blade-guard] arm weight off the shoulder blade: %d | %s'
          % (changed, details))
    return {'changed': changed, 'details': details}


def goh_smooth_shoulder_girdle_weights(mesh, tgt, mirrored=False, force=False):
    """Smooth clavicle/hand1/hand2/ik_updown across the deltoid shell.

    A hard boundary between the clavicle-dominated shoulder cap and the
    hand1-dominated shaft reads in game as several short rigid segments
    instead of one rounded deltoid — the "multi-joint shoulder" that shows up
    on models with a large shoulder build, and on narrow-shoulder outputs
    where the cap has been moved inward by hand.  Laplacian-smooth only those
    four groups inside the girdle:

    * the region fades in and out along the arm axis, so the outside of the
      region is untouched and the field stays continuous;
    * each vertex keeps its total mass on these bones, so nothing starts
      following a different bone;
    * no vertex moves, so the frozen geometry is untouched.
    """
    version = SHOULDER_GIRDLE_SMOOTH_VERSION
    marker = 'mowas2_shoulder_girdle_smooth_version'
    signature_key = 'mowas2_shoulder_girdle_smooth_signature'
    operation_scene = _scene_for_objects(mesh, tgt)
    signature = _shoulder_pass_signature('girdle_smooth', operation_scene)
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    state = _shoulder_pass_state(mesh, marker, signature_key, version,
                                 signature, force=force)
    if state:
        return {'changed': 0, 'skipped': state}
    if tgt.type != 'ARMATURE':
        return {'changed': 0, 'skipped': 'missing target armature'}
    groups = {group.name: group for group in mesh.vertex_groups}
    required = ('clavicle_left', 'clavicle_right', 'hand1l', 'hand1r',
                'hand2l', 'hand2r')
    if not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'skipped': 'missing shoulder bones'}
    if not mesh.vertex_groups:
        return {'changed': 0, 'skipped': 'no vertex groups'}
    mesh_world = mesh.matrix_world
    world = [mesh_world @ v.co for v in mesh.data.vertices]
    neighbours = _mesh_vertex_neighbours(mesh)
    _band = _goh_girdle_smooth_band(operation_scene)
    details = {}
    total_changed = 0
    for side in ('l', 'r'):
        clavicle = 'clavicle_' + ('left' if side == 'l' else 'right')
        hand1 = 'hand1' + side
        hand2 = 'hand2' + side
        # Smooth the full deltoid triad (clavicle/hand1/hand2) so the
        # shoulder-cap -> deltoid -> upper-arm seam reads as one rounded
        # shoulder instead of two hard ledges where the weights interweave.
        # ik_updown/body stay out of the set on purpose: folding the chest bone
        # in would spread hand1 back onto the blade (the blade guard artefact).
        names = [clavicle, hand1, hand2]
        if not all(name in groups for name in names):
            details[side] = {'reason': 'missing girdle groups'}
            continue
        ids = [groups[name].index for name in names]
        clavicle_id = ids[0]
        hand1_id = ids[1]
        hand2_id = ids[2]

        def weight_of(vertex_index, group_id):
            for assignment in mesh.data.vertices[vertex_index].groups:
                if assignment.group == group_id:
                    return float(assignment.weight)
            return 0.0
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2].head_local
        axis = elbow - shoulder
        seg = axis.length
        if seg <= 1e-6:
            details[side] = {'reason': 'zero upper arm'}
            continue
        axis = axis / seg
        radial_limit = max(1.5, min(3.2, seg * 0.75))
        # Never smooth inboard of the shoulder joint.  Diffusion is two-way:
        # an inboard vertex that mixes clavicle and hand1 is the shoulder
        # blade, and smoothing there spreads hand1 back onto it -- undoing
        # exactly what goh_protect_shoulder_blade_weights just removed.
        ref_l = tgt.matrix_world @ tgt.data.bones['hand1l'].head_local
        ref_r = tgt.matrix_world @ tgt.data.bones['hand1r'].head_local
        lateral_axis = ref_l - ref_r
        if lateral_axis.length > 1e-7:
            lateral_axis = lateral_axis.normalized()
        else:
            lateral_axis = Vector((1.0, 0.0, 0.0))
        torso_centre = (ref_l + ref_r) * 0.5
        half_span = max(1e-6, (ref_l - torso_centre).dot(lateral_axis))
        region = []
        strength = {}
        for vi, point in enumerate(world):
            medial = abs((point - torso_centre).dot(lateral_axis)) / half_span
            # Hard floor at the torso: never smooth inboard of the shoulder
            # joint (that is blade-guard territory).  But taper the smoothing
            # *into* the floor with a soft falloff so the Laplacian meets no
            # hard edge to step against -- a hard region cut reads in game as a
            # crease, i.e. rougher than no girdle at all.
            if medial < 0.80:
                continue
            medial_fall = _smoothstep01((medial - 0.80) / 0.18)
            offset = point - shoulder
            u = float(offset.dot(axis) / seg)
            if u < -0.30 or u > 0.60:
                continue
            radial = (offset - axis * offset.dot(axis)).length
            if radial > radial_limit * 1.05:
                continue
            radial_fall = 1.0 - _smoothstep01(
                (radial - (radial_limit - 0.45)) / 0.45)
            fade = (_smoothstep01((u + 0.30) / 0.20)
                    * (1.0 - _smoothstep01((u - 0.35) / 0.25)))
            # Taper to zero at the medial and radial region edges so the seam
            # smoothing blends continuously instead of stepping.
            fade *= medial_fall * radial_fall
            if fade <= 1e-3:
                continue
            # Smooth the full triad, preserving the total mass on these three
            # bones per vertex so nothing starts following a different bone.
            tri = (weight_of(vi, clavicle_id)
                   + weight_of(vi, hand1_id)
                   + weight_of(vi, hand2_id))
            if tri <= 1e-6:
                continue
            # Seam-only: strongest where no single bone owns the vertex -- that
            # covers BOTH the clavicle/hand1 cap seam and the hand1/hand2
            # deltoid->shaft seam -- and zero once one bone clearly owns the
            # vertex (pure cap or pure shaft), so the field stays continuous.
            mx = max(weight_of(vi, clavicle_id),
                     weight_of(vi, hand1_id),
                     weight_of(vi, hand2_id)) / tri
            seam = 1.0 - _smoothstep01(
                (mx - (1.0 - _band)) / 0.22)
            fade *= seam
            if fade <= 1e-3:
                continue
            region.append(vi)
            strength[vi] = fade
        if len(region) < 24:
            details[side] = {'reason': 'shoulder region too small',
                             'vertices': len(region)}
            continue
        in_region = set(region)
        current = {}
        for vi in region:
            row = {}
            for assignment in mesh.data.vertices[vi].groups:
                row[assignment.group] = float(assignment.weight)
            current[vi] = {gid: row.get(gid, 0.0) for gid in ids}
        for _pass in range(SHOULDER_GIRDLE_SMOOTH_PASSES):
            updated = {}
            for vi in region:
                row = current[vi]
                total_old = sum(row.values())
                blended = {}
                for gid in ids:
                    acc = row[gid]
                    count = 1
                    for nb in neighbours[vi]:
                        if nb in in_region:
                            acc += current[nb][gid]
                            count += 1
                    blended[gid] = acc / count
                total_new = sum(blended.values())
                if total_new <= 1e-9 or total_old <= 1e-9:
                    updated[vi] = row
                    continue
                scale = total_old / total_new
                fade = strength[vi]
                updated[vi] = {
                    gid: row[gid] + (blended[gid] * scale - row[gid]) * fade
                    for gid in ids}
            current = updated
        changed = 0
        for vi in region:
            row = current[vi]
            before = {}
            for assignment in mesh.data.vertices[vi].groups:
                before[assignment.group] = float(assignment.weight)
            moved = False
            for gid in ids:
                if abs(before.get(gid, 0.0) - row[gid]) > 1e-6:
                    moved = True
                    break
            if not moved:
                continue
            for name, gid in zip(names, ids):
                groups[name].add([vi], max(0.0, float(row[gid])), 'REPLACE')
            changed += 1
        details[side] = {'vertices': len(region), 'changed': changed}
        total_changed += changed
    mesh[marker] = version
    mesh[signature_key] = signature
    mesh['mowas2_shoulder_girdle_smooth_details'] = json.dumps(
        details, sort_keys=True)
    if total_changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[shoulder-girdle] clavicle/hand1/hand2/ik_updown smoothed: %d | %s'
          % (total_changed, details))
    return {'changed': total_changed, 'details': details}


def goh_tuck_shoulder_tip_inward_down(mesh, tgt, mirrored=False, force=False):
    """Pull the shoulder tip (deltoid apex) inward and slightly down.

    The deltoid apex is currently dominated by clavicle, whose rest position is
    the lateral/high acromion.  Shifting a tunable fraction of that clavicle
    weight onto hand1 (the upper arm, inferior-medial to the acromion) nudges
    the tip inward and down while it still follows the arm -- unlike pushing it
    to ik_updown/body, which would freeze the tip to the chest.  Mass on
    {clavicle, hand1, hand2} is preserved per vertex, so no bone is introduced
    and no vertex moves.  A clavicle residue is kept so the shoulder line still
    reads.
    """
    version = SHOULDER_TIP_TUCK_VERSION
    marker = 'mowas2_shoulder_tip_tuck_version'
    signature_key = 'mowas2_shoulder_tip_tuck_signature'
    operation_scene = _scene_for_objects(mesh, tgt)
    signature = _shoulder_pass_signature('tip_tuck', operation_scene)
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    state = _shoulder_pass_state(mesh, marker, signature_key, version,
                                 signature, force=force)
    if state:
        return {'changed': 0, 'skipped': state}
    if tgt.type != 'ARMATURE':
        return {'changed': 0, 'skipped': 'missing target armature'}
    groups = {group.name: group for group in mesh.vertex_groups}
    required = ('clavicle_left', 'clavicle_right', 'hand1l', 'hand1r',
                'hand2l', 'hand2r')
    if not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'skipped': 'missing shoulder bones'}
    if not all(name in groups for name in required):
        return {'changed': 0, 'skipped': 'missing shoulder groups'}

    mesh_world = mesh.matrix_world
    world = [mesh_world @ v.co for v in mesh.data.vertices]
    details = {}
    total_changed = 0
    _tip_amt = _goh_tip_tuck_amount(operation_scene)
    _tip_keep = _goh_tip_tuck_keep(operation_scene)
    _tip_h2 = _goh_tip_tuck_h2_share(operation_scene)
    lateral = Vector((1.0, 0.0, 0.0))
    ref_l = tgt.matrix_world @ tgt.data.bones['hand1l'].head_local
    ref_r = tgt.matrix_world @ tgt.data.bones['hand1r'].head_local
    _lat = ref_l - ref_r
    if _lat.length > 1e-7:
        lateral = _lat.normalized()
    torso_centre = (ref_l + ref_r) * 0.5
    half_span = max(1e-6, (ref_l - torso_centre).dot(lateral))
    for side in ('l', 'r'):
        clavicle = 'clavicle_' + ('left' if side == 'l' else 'right')
        hand1 = 'hand1' + side
        hand2 = 'hand2' + side
        clav_id = groups[clavicle].index
        h1_id = groups[hand1].index
        h2_id = groups[hand2].index
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2].head_local
        axis = elbow - shoulder
        seg = axis.length
        if seg <= 1e-6:
            details[side] = {'reason': 'zero upper arm'}
            continue
        axis = axis / seg
        side_changed = 0
        moved = 0.0
        for vi, point in enumerate(world):
            medial = abs((point - torso_centre).dot(lateral)) / half_span
            if (medial < SHOULDER_TIP_TUCK_MEDIAL_LO
                    or medial > SHOULDER_TIP_TUCK_MEDIAL_HI):
                continue
            offset = point - shoulder
            u = float(offset.dot(axis) / seg)
            if u < SHOULDER_TIP_TUCK_U_LO or u > SHOULDER_TIP_TUCK_U_HI:
                continue
            radial = (offset - axis * offset.dot(axis)).length
            if radial > SHOULDER_TIP_TUCK_RADIAL:
                continue
            # Continuous falloff at the region edges so the tuck blends in
            # instead of stepping.
            f_med = (_smoothstep01((medial - SHOULDER_TIP_TUCK_MEDIAL_LO) / 0.15)
                     * (1.0 - _smoothstep01(
                         (medial - (SHOULDER_TIP_TUCK_MEDIAL_HI - 0.15)) / 0.15)))
            f_u = (_smoothstep01((u - SHOULDER_TIP_TUCK_U_LO) / 0.15)
                   * (1.0 - _smoothstep01(
                       (u - (SHOULDER_TIP_TUCK_U_HI - 0.15)) / 0.15)))
            f_rad = 1.0 - _smoothstep01(
                (radial - (SHOULDER_TIP_TUCK_RADIAL - 0.30)) / 0.30)
            amount = _tip_amt * f_med * f_u * f_rad
            if amount <= 1e-4:
                continue
            cw = hw1 = hw2 = 0.0
            for a in mesh.data.vertices[vi].groups:
                if a.group == clav_id:
                    cw = float(a.weight)
                elif a.group == h1_id:
                    hw1 = float(a.weight)
                elif a.group == h2_id:
                    hw2 = float(a.weight)
            if cw <= 1e-4:
                continue
            # Move a fraction of clavicle to hand1 (down+in); keep a residue.
            take = (cw - _tip_keep) * amount
            if take <= 1e-5:
                continue
            to_h2 = take * _tip_h2
            to_h1 = take - to_h2
            groups[clavicle].add([vi], max(0.0, cw - take), 'REPLACE')
            groups[hand1].add([vi], hw1 + to_h1, 'REPLACE')
            groups[hand2].add([vi], hw2 + to_h2, 'REPLACE')
            moved += take
            side_changed += 1
            total_changed += 1
        details[side] = {'vertices': side_changed,
                         'weight_moved': round(float(moved), 4)}
    mesh[marker] = version
    mesh[signature_key] = signature
    mesh['mowas2_shoulder_tip_tuck_details'] = json.dumps(
        details, sort_keys=True)
    if total_changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[shoulder-tip-tuck] clavicle -> hand1 at apex: %d | %s'
          % (total_changed, details))
    return {'changed': total_changed, 'details': details}


def goh_round_shoulder_deltoid_weights(mesh, tgt, mirrored=False, force=False):
    """Round the outward deltoid silhouette (the "old round shoulder").

    The girdle smooth only relaxes the *seam* where no single bone owns the
    vertex, so a clavicle-dominant cap or a hand1-dominant shaft keeps its
    field and can still read flat/boxy in game.  This pass smooths the WHOLE
    {clavicle, hand1, hand2} cap field with a wide, cap-centred falloff and no
    seam mask, so the outward contour rounds off.  It runs after the blade
    guard and the tip tuck, so it rounds whatever those left behind.

    ik_updown/body stay out of the set on purpose (folding the chest in would
    spread hand1 back onto the blade).  No vertex moves; mass on the three
    bones is preserved per vertex, so nothing starts following a new bone.
    Strength 0 disables the pass.
    """
    version = SHOULDER_ROUND_VERSION
    marker = 'mowas2_shoulder_round_version'
    signature_key = 'mowas2_shoulder_round_signature'
    operation_scene = _scene_for_objects(mesh, tgt)
    signature = _shoulder_pass_signature('round', operation_scene)
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    state = _shoulder_pass_state(mesh, marker, signature_key, version,
                                 signature, force=force)
    if state:
        return {'changed': 0, 'skipped': state}
    if tgt.type != 'ARMATURE':
        return {'changed': 0, 'skipped': 'missing target armature'}
    _strength = _goh_shoulder_round_strength(operation_scene)
    _passes = _goh_shoulder_round_passes(operation_scene)
    if _strength <= 1e-4 or _passes <= 0:
        mesh[marker] = version
        mesh[signature_key] = signature
        return {'changed': 0, 'skipped': 'rounding off'}
    groups = {group.name: group for group in mesh.vertex_groups}
    required = ('clavicle_left', 'clavicle_right', 'hand1l', 'hand1r',
                'hand2l', 'hand2r')
    if not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'skipped': 'missing shoulder bones'}
    if not all(name in groups for name in required):
        return {'changed': 0, 'skipped': 'missing shoulder groups'}
    mesh_world = mesh.matrix_world
    world = [mesh_world @ v.co for v in mesh.data.vertices]
    neighbours = _mesh_vertex_neighbours(mesh)
    details = {}
    total_changed = 0
    for side in ('l', 'r'):
        clavicle = 'clavicle_' + ('left' if side == 'l' else 'right')
        hand1 = 'hand1' + side
        hand2 = 'hand2' + side
        names = [clavicle, hand1, hand2]
        ids = [groups[name].index for name in names]

        def weight_of(vertex_index, group_id):
            for assignment in mesh.data.vertices[vertex_index].groups:
                if assignment.group == group_id:
                    return float(assignment.weight)
            return 0.0
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2].head_local
        axis = elbow - shoulder
        seg = axis.length
        if seg <= 1e-6:
            details[side] = {'reason': 'zero upper arm'}
            continue
        axis = axis / seg
        radial_limit = max(1.5, min(3.2, seg * 0.75))
        ref_l = tgt.matrix_world @ tgt.data.bones['hand1l'].head_local
        ref_r = tgt.matrix_world @ tgt.data.bones['hand1r'].head_local
        lateral_axis = ref_l - ref_r
        if lateral_axis.length > 1e-7:
            lateral_axis = lateral_axis.normalized()
        else:
            lateral_axis = Vector((1.0, 0.0, 0.0))
        torso_centre = (ref_l + ref_r) * 0.5
        half_span = max(1e-6, (ref_l - torso_centre).dot(lateral_axis))
        region = []
        strength = {}
        for vi, point in enumerate(world):
            medial = abs((point - torso_centre).dot(lateral_axis)) / half_span
            if medial < 0.78:
                continue
            medial_fall = _smoothstep01((medial - 0.78) / 0.20)
            offset = point - shoulder
            u = float(offset.dot(axis) / seg)
            if u < -0.35 or u > 0.65:
                continue
            radial = (offset - axis * offset.dot(axis)).length
            if radial > radial_limit * 1.05:
                continue
            radial_fall = 1.0 - _smoothstep01(
                (radial - (radial_limit - 0.45)) / 0.45)
            # Wide cap-centred bump: strongest over the deltoid cap / apex,
            # fading down the shaft -- the outward silhouette reads there, so
            # that is where rounding matters most.  No seam mask on purpose:
            # this pass rounds even where one bone already dominates.
            cap = 1.0 - _smoothstep01((u - (-0.10)) / 0.60)
            u_lo_fall = _smoothstep01((u + 0.35) / 0.20)
            fade = cap * u_lo_fall * medial_fall * radial_fall * _strength
            if fade <= 1e-3:
                continue
            tri = (weight_of(vi, ids[0]) + weight_of(vi, ids[1])
                   + weight_of(vi, ids[2]))
            if tri <= 1e-6:
                continue
            region.append(vi)
            strength[vi] = fade
        if len(region) < 24:
            details[side] = {'reason': 'shoulder region too small',
                             'vertices': len(region)}
            continue
        in_region = set(region)
        current = {}
        for vi in region:
            row = {}
            for assignment in mesh.data.vertices[vi].groups:
                row[assignment.group] = float(assignment.weight)
            current[vi] = {gid: row.get(gid, 0.0) for gid in ids}
        for _pass in range(_passes):
            updated = {}
            for vi in region:
                row = current[vi]
                total_old = sum(row.values())
                blended = {}
                for gid in ids:
                    acc = row[gid]
                    count = 1
                    for nb in neighbours[vi]:
                        if nb in in_region:
                            acc += current[nb][gid]
                            count += 1
                    blended[gid] = acc / count
                total_new = sum(blended.values())
                if total_new <= 1e-9 or total_old <= 1e-9:
                    updated[vi] = row
                    continue
                scale = total_old / total_new
                fade = strength[vi]
                updated[vi] = {
                    gid: row[gid] + (blended[gid] * scale - row[gid]) * fade
                    for gid in ids}
            current = updated
        changed = 0
        for vi in region:
            row = current[vi]
            before = {}
            for assignment in mesh.data.vertices[vi].groups:
                before[assignment.group] = float(assignment.weight)
            moved = False
            for gid in ids:
                if abs(before.get(gid, 0.0) - row[gid]) > 1e-6:
                    moved = True
                    break
            if not moved:
                continue
            for name, gid in zip(names, ids):
                groups[name].add([vi], max(0.0, float(row[gid])), 'REPLACE')
            changed += 1
        details[side] = {'vertices': len(region), 'changed': changed}
        total_changed += changed
    mesh[marker] = version
    mesh[signature_key] = signature
    mesh['mowas2_shoulder_round_details'] = json.dumps(details, sort_keys=True)
    if total_changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[shoulder-round] deltoid silhouette rounded: %d | %s'
          % (total_changed, details))
    return {'changed': total_changed, 'details': details}


def goh_brace_elbow_crease_weights(mesh, tgt, mirrored=False, force=False):
    """Stop the elbow crease band from collapsing when the arm extends.

    A pure hand1/hand2 hinge has no thickness reserve at the joint: once the
    arm is straightened the triangular band on the bend side loses its width
    and the elbow reads as a notch.  Keep a minimum of the *other* bone inside
    a band centred on the GOH elbow, so both bones always hold the crease.
    The window opens and closes smoothly with the axial parameter, so the
    shafts are untouched and the band itself stays C1.
    """
    version = ELBOW_CREASE_BRACE_VERSION
    marker = 'mowas2_elbow_crease_brace_version'
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    if not force and int(mesh.get(marker, 0)) >= version:
        return {'changed': 0, 'skipped': 'already applied'}
    if tgt.type != 'ARMATURE':
        return {'changed': 0, 'skipped': 'missing target armature'}
    required = ('hand1l', 'hand1r', 'hand2l', 'hand2r')
    groups = {group.name: group for group in mesh.vertex_groups}
    if not all(name in tgt.data.bones for name in required):
        return {'changed': 0, 'skipped': 'missing hand1/hand2 bones'}
    if not groups:
        return {'changed': 0, 'skipped': 'no vertex groups'}
    mesh_world = mesh.matrix_world
    details = {}
    changed = 0
    for side in ('l', 'r'):
        hand1 = 'hand1' + side
        hand2 = 'hand2' + side
        if hand1 not in groups or hand2 not in groups:
            details[side] = {'reason': 'missing hand1/hand2 groups'}
            continue
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2].head_local
        axis = elbow - shoulder
        seg = axis.length
        if seg <= 1e-6:
            details[side] = {'reason': 'zero upper arm'}
            continue
        axis = axis / seg
        radial_limit = max(1.4, min(2.8, seg * 0.45))
        side_changed = 0
        for vertex in mesh.data.vertices:
            if _vertex_chest_blocked(vertex, groups):
                continue
            palm = (_group_weight_by_name(vertex, groups, 'palm1' + side)
                    + _group_weight_by_name(vertex, groups, 'palm2' + side)
                    + _group_weight_by_name(vertex, groups, 'palm3' + side))
            if palm >= 0.25:
                continue
            w1 = _group_weight_by_name(vertex, groups, hand1)
            w2 = _group_weight_by_name(vertex, groups, hand2)
            pair = w1 + w2
            if pair < 0.25:
                continue
            point = mesh_world @ vertex.co
            offset = point - shoulder
            u = float(offset.dot(axis) / seg)
            if not (0.55 <= u <= 1.35):
                continue
            radial = (offset - axis * offset.dot(axis)).length
            if radial > radial_limit:
                continue
            bump = 1.0 - _smoothstep01(
                abs(u - ELBOW_CREASE_BRACE_CENTER) / ELBOW_CREASE_BRACE_HALF)
            if bump <= 1e-3:
                continue
            floor_share = ELBOW_CREASE_BRACE_MIN * bump
            share = w2 / pair
            new_share = max(floor_share, min(1.0 - floor_share, share))
            if abs(new_share - share) <= 1e-6:
                continue
            new2 = pair * new_share
            new1 = pair - new2
            groups[hand1].add([vertex.index], new1, 'REPLACE')
            groups[hand2].add([vertex.index], new2, 'REPLACE')
            side_changed += 1
            changed += 1
        details[side] = side_changed
    mesh[marker] = version
    mesh['mowas2_elbow_crease_brace_details'] = json.dumps(details,
                                                            sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[elbow-brace] crease band share window: %d | %s'
          % (changed, details))
    return {'changed': changed, 'details': details}


def goh_straighten_upper_arm_geometry(mesh, src, tgt, mirrored=False,
                                      force=False):
    """Put a bowed upper-arm axis back on the straight GOH hand1->hand2 line.

    Narrow-shoulder work, crease retargeting and arm-thickness changes can
    leave the frozen upper arm bent: the cross-section centroids drift off the
    bone line and the arm reads as curved or as having an extra joint between
    the shoulder and the elbow.  Each cross-section ring is translated as a
    whole by its own smoothed deviation, so the cross-section, the surface
    detail and the modelled crease all survive; only the axis straightens.
    The correction fades to zero at both joints.
    """
    version = UPPER_ARM_STRAIGHTEN_VERSION
    marker = 'mowas2_upper_arm_straighten_version'
    if mesh is None or tgt is None or mesh.type != 'MESH':
        return {'changed': 0, 'skipped': 'missing mesh/target'}
    if not force and int(mesh.get(marker, 0)) >= version:
        return {'changed': 0, 'skipped': 'already applied'}
    if tgt.type != 'ARMATURE':
        return {'changed': 0, 'skipped': 'missing target armature'}
    # Reverted 2026-09-19: this pass distorted upper arms on real KK exports
    # and was not present in the user's pre-regression version. Keep it OFF
    # until re-tested in isolation (force=True can re-enable for experiments).
    if not force:
        return {'changed': 0, 'reason': 'disabled: reverted to pre-regression'}
    groups = {group.name: group for group in mesh.vertex_groups}
    mesh_world = mesh.matrix_world.copy()
    mesh_inv = mesh_world.inverted_safe()
    world = [mesh_world @ v.co for v in mesh.data.vertices]
    details = {}
    changed = 0
    for source_side in ('L', 'R'):
        target_side = (('r' if source_side == 'L' else 'l')
                       if mirrored else source_side.lower())
        hand1 = 'hand1' + target_side
        hand2 = 'hand2' + target_side
        if hand1 not in tgt.data.bones or hand2 not in tgt.data.bones:
            continue
        # Runs at [5.36], before bone_casting, so the vertex groups are still
        # the SOURCE names. See _source_arm_group_names: a real KK rig keeps
        # upper-arm weight on the ArmTwist1/2/3 chain, not on cf_j_arm / Arm.
        arm_group_names = list(_source_arm_group_names(source_side, 'upper'))
        arm_group_names.append(hand1)
        arm_ids = [groups[name].index for name in arm_group_names
                   if name in groups]
        if not arm_ids:
            details[target_side] = {'reason': 'no upper-arm group'}
            continue
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2].head_local
        axis = elbow - shoulder
        seg = axis.length
        if seg <= 1e-6:
            details[target_side] = {'reason': 'zero upper arm'}
            continue
        axis = axis / seg
        radial_limit = max(1.2, min(2.8, seg * 0.32))
        bins = {}
        for vi, point in enumerate(world):
            weight = 0.0
            for assignment in mesh.data.vertices[vi].groups:
                if assignment.group in arm_ids:
                    weight += float(assignment.weight)
            if weight < 0.25:
                continue
            offset = point - shoulder
            u = float(offset.dot(axis) / seg)
            if u < 0.10 or u > 0.90:
                continue
            radial = (offset - axis * offset.dot(axis)).length
            if radial > radial_limit:
                continue
            bins.setdefault(int(u * UPPER_ARM_STRAIGHTEN_BINS), []).append(vi)
        deviation = {}
        for key, verts in bins.items():
            if len(verts) < 8:
                continue
            centre = Vector((0.0, 0.0, 0.0))
            for vi in verts:
                centre += world[vi]
            centre /= float(len(verts))
            u = (key + 0.5) / float(UPPER_ARM_STRAIGHTEN_BINS)
            on_line = shoulder + axis * (u * seg)
            drift = centre - on_line
            drift = drift - axis * drift.dot(axis)
            deviation[key] = drift
        if len(deviation) < 4:
            details[target_side] = {'reason': 'not enough rings',
                                    'rings': len(deviation)}
            continue
        keys = sorted(deviation)
        smoothed = {}
        for i, key in enumerate(keys):
            acc = Vector((0.0, 0.0, 0.0))
            count = 0
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(keys):
                    acc += deviation[keys[j]]
                    count += 1
            smoothed[key] = acc / float(count)
        peak = max(item.length for item in smoothed.values())
        if peak < UPPER_ARM_STRAIGHTEN_MIN_BOW:
            details[target_side] = {'reason': 'axis already straight',
                                    'peak_bow': round(float(peak), 6)}
            continue
        side_changed = 0
        max_shift = 0.0
        for key, verts in bins.items():
            if key not in smoothed:
                continue
            u = (key + 0.5) / float(UPPER_ARM_STRAIGHTEN_BINS)
            fade = (_smoothstep01((u - 0.10) / 0.20)
                    * (1.0 - _smoothstep01((u - 0.70) / 0.20)))
            if fade <= 1e-4:
                continue
            shift = smoothed[key] * fade
            if shift.length > UPPER_ARM_STRAIGHTEN_MAX_SHIFT:
                shift = shift.normalized() * UPPER_ARM_STRAIGHTEN_MAX_SHIFT
            for vi in verts:
                new_point = world[vi] - shift
                mesh.data.vertices[vi].co = mesh_inv @ new_point
                side_changed += 1
                changed += 1
            max_shift = max(max_shift, shift.length)
        details[target_side] = {
            'rings': len(deviation),
            'peak_bow': round(float(peak), 6),
            'vertices': side_changed,
            'max_shift': round(float(max_shift), 6),
        }
    mesh[marker] = version
    mesh['mowas2_upper_arm_straighten_details'] = json.dumps(
        details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[upper-arm] axis straightened: %d | %s' % (changed, details))
    return {'changed': changed, 'details': details}


def goh_repair_arm_shoulder_deform_weights(mesh, src, tgt, mirrored=False,
                                           force=False):
    """Withdrawn. v1 peeled ik_updown onto the arm and rewrote the shaft mix.

    That pulled the chest with the arm and made the upper-arm bend worse.
    Production uses goh_reweight_standard_mmd_narrow_shoulder v18 instead.
    """
    _ = (mesh, src, tgt, mirrored, force)
    return {'changed': 0, 'reason': 'withdrawn; chest/arm regression'}
    version = MOWAS2_ARM_SHOULDER_DEFORM_VERSION
    marker = 'mowas2_arm_shoulder_deform_version'
    if mesh is None or mesh.type != 'MESH':
        return {'changed': 0, 'reason': 'missing mesh'}
    if not force and int(mesh.get(marker, 0)) >= version:
        return {'changed': 0, 'reason': 'already applied'}
    if tgt is None or tgt.type != 'ARMATURE':
        return {'changed': 0, 'reason': 'missing target'}
    required = (
        'clavicle_left', 'clavicle_right', 'hand1l', 'hand1r',
        'hand2l', 'hand2r', 'palm1l', 'palm1r', 'ik_updown',
    )
    groups = {group.name: group for group in mesh.vertex_groups}
    if (not all(name in tgt.data.bones for name in required)
            or not all(name in groups for name in required)):
        return {'changed': 0, 'reason': 'missing target bones/groups'}
    _ = (src, mirrored)

    def rest_world(name):
        return tgt.matrix_world @ tgt.data.bones[name].head_local

    def set_weight(name, index, value):
        groups[name].add([index], max(0.0, float(value)), 'REPLACE')

    torso_mid = (rest_world('hand1l') + rest_world('hand1r')) * 0.5
    lateral = rest_world('hand1l') - rest_world('hand1r')
    lateral.z = 0.0
    if lateral.length <= 1e-7:
        return {'changed': 0, 'reason': 'zero lateral axis'}
    lateral.normalize()
    details = {'version': version, 'sides': {}}
    changed = 0
    for side in ('l', 'r'):
        clav_n = 'clavicle_' + ('left' if side == 'l' else 'right')
        h1_n = 'hand1' + side
        h2_n = 'hand2' + side
        rot_n = 'hand_rot1' + side
        pal_n = 'palm1' + side
        p2_n = 'palm2' + side
        p3_n = 'palm3' + side
        ids = {name: groups[name].index for name in
               (clav_n, h1_n, h2_n, pal_n, 'ik_updown')}
        if 'body' in groups:
            ids['body'] = groups['body'].index
        if rot_n in groups:
            ids[rot_n] = groups[rot_n].index
        if p2_n in groups:
            ids[p2_n] = groups[p2_n].index
        if p3_n in groups:
            ids[p3_n] = groups[p3_n].index
        shoulder = rest_world(h1_n)
        elbow = rest_world(h2_n)
        wrist = (rest_world(rot_n) if rot_n in tgt.data.bones
                 else rest_world(pal_n))
        arm_vec = elbow - shoulder
        arm_len = arm_vec.length
        if arm_len <= 1e-7:
            details['sides'][side] = {'reason': 'zero upper-arm axis'}
            continue
        arm_dir = arm_vec / arm_len
        fore_vec = wrist - elbow
        fore_len = max(fore_vec.length, 1e-7)
        fore_dir = fore_vec / fore_len
        side_lat = lateral if side == 'l' else -lateral
        y_inner = abs((rest_world(clav_n) - torso_mid).dot(side_lat))
        y_outer = max(abs((shoulder - torso_mid).dot(side_lat)), y_inner + 0.8)
        y_span = max(0.6, y_outer - y_inner)
        z_lo = min(shoulder.z, rest_world(clav_n).z) - 1.6
        z_hi = max(shoulder.z, rest_world(clav_n).z) + 1.2
        palm_sum = 0.0
        rot_sum = 0.0
        for vertex in mesh.data.vertices:
            wmap = {item.group: float(item.weight) for item in vertex.groups}
            uf = ((mesh.matrix_world @ vertex.co) - elbow).dot(fore_dir) / fore_len
            if uf <= 0.90:
                continue
            palm_sum += wmap.get(ids[pal_n], 0.0)
            if p2_n in ids:
                palm_sum += wmap.get(ids[p2_n], 0.0)
            if rot_n in ids:
                rot_sum += wmap.get(ids[rot_n], 0.0)
        wrist_n = pal_n if palm_sum >= rot_sum else (
            rot_n if rot_n in ids else pal_n)
        n_shaft = n_clav = n_wrist = n_cap = 0
        for vertex in mesh.data.vertices:
            wmap = {item.group: float(item.weight) for item in vertex.groups}
            world = mesh.matrix_world @ vertex.co
            offset = world - shoulder
            along = offset.dot(arm_dir)
            u = along / arm_len
            radial = (offset - arm_dir * along).length
            h1 = wmap.get(ids[h1_n], 0.0)
            h2 = wmap.get(ids[h2_n], 0.0)
            cl = wmap.get(ids[clav_n], 0.0)
            ik = wmap.get(ids['ik_updown'], 0.0)
            wr = wmap.get(ids[wrist_n], 0.0)
            p2 = wmap.get(ids[p2_n], 0.0) if p2_n in ids else 0.0
            p3 = wmap.get(ids[p3_n], 0.0) if p3_n in ids else 0.0
            dirty = False

            pair = h1 + h2
            if pair > 0.12 and radial < 1.35 and 0.12 <= u <= 1.20:
                share = _smoothstep01((u - 0.82) / 0.34)
                new_h2 = pair * share
                new_h1 = pair - new_h2
                if abs(new_h1 - h1) > 1e-5:
                    set_weight(h1_n, vertex.index, new_h1)
                    set_weight(h2_n, vertex.index, new_h2)
                    h1, h2 = new_h1, new_h2
                    n_shaft += 1
                    dirty = True

            if cl > 0.02 and u > 0.28 and radial < 1.25:
                move = cl * _smoothstep01((u - 0.28) / 0.14)
                if move > 1e-5:
                    set_weight(clav_n, vertex.index, cl - move)
                    set_weight(h1_n, vertex.index, h1 + move)
                    h1 += move
                    cl -= move
                    n_clav += 1
                    dirty = True

            fore_off = world - elbow
            uf = fore_off.dot(fore_dir) / fore_len
            rad_f = (fore_off - fore_dir * fore_off.dot(fore_dir)).length
            if (0.74 <= uf <= 1.08 and rad_f < 1.55 and p2 + p3 < 0.05
                    and (h2 + wr) > 0.15 and h2 > wr):
                pair_w = h2 + wr
                wr_share = 0.88 * _smoothstep01((uf - 0.74) / 0.28)
                new_wr = max(wr, pair_w * wr_share)
                if new_wr - wr > 1e-5:
                    set_weight(h2_n, vertex.index, pair_w - new_wr)
                    set_weight(wrist_n, vertex.index, new_wr)
                    n_wrist += 1
                    dirty = True

            if ik > 0.10 and z_lo <= world.z <= z_hi:
                lat = ((world - torso_mid).dot(side_lat) - y_inner) / y_span
                if lat > 0.08:
                    lat = max(0.0, min(1.35, lat))
                    neck = _smoothstep01(
                        (world.z - (rest_world(clav_n).z + 0.15)) / 1.10)
                    chest = _smoothstep01(
                        (shoulder.z - 1.4 - world.z) / 1.2) * (
                            1.0 - _smoothstep01(lat))
                    cap = (_smoothstep01((lat - 0.10) / 0.55)
                           * (1.0 - 0.75 * neck) * (1.0 - chest))
                    if cap > 0.06:
                        peel = ik * min(0.78, cap)
                        if peel > 1e-4:
                            z_t = _smoothstep01(
                                (world.z - (shoulder.z - 0.35)) / 1.15)
                            to_cl = peel * (0.35 + 0.50 * z_t) * (
                                1.0 - 0.35 * _smoothstep01(lat))
                            set_weight('ik_updown', vertex.index, ik - peel)
                            set_weight(clav_n, vertex.index, cl + to_cl)
                            set_weight(h1_n, vertex.index, h1 + (peel - to_cl))
                            n_cap += 1
                            dirty = True
            if dirty:
                changed += 1
        details['sides'][side] = {
            'wrist_target': wrist_n,
            'shaft': n_shaft,
            'clavicle': n_clav,
            'wrist': n_wrist,
            'cap': n_cap,
            'palm_sum': round(palm_sum, 3),
            'rot_sum': round(rot_sum, 3),
        }
        print('[arm-deform] %s shaft=%d clav=%d wrist=%d(%s) cap=%d' % (
            side, n_shaft, n_clav, n_wrist, wrist_n, n_cap))

    mesh[marker] = version
    mesh['mowas2_arm_shoulder_deform_details'] = json.dumps(
        details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[arm-deform] changed=%d version=%d' % (changed, version))
    return {'changed': changed, 'details': details}


def goh_recenter_standard_mmd_elbow_weights(mesh, src, tgt,
                                              mirrored=False, force=False):
    """Center hand1/hand2 mix on the visual elbow crease when one exists.

    Long GOH rest keeps animation length, so the source crease often sits on
    the upper-arm bone rather than on hand2.  Shifting only the pair's
    internal ratio puts the fold on that crease without stretching geometry.
    If no clear waist is found, the mix still targets the GOH hand2 pivot.
    Vertex coordinates, rest matrices and non-pair weights stay untouched.
    """
    version = STANDARD_MMD_ELBOW_WEIGHT_VERSION
    marker = 'mowas2_standard_mmd_elbow_weight_version'
    if (mesh is None or mesh.type != 'MESH' or tgt is None
            or tgt.type != 'ARMATURE'):
        return {'changed': 0, 'reason': 'missing mesh/source/target'}
    if not force and int(mesh.get(marker, 0)) >= version:
        return {'changed': 0, 'reason': 'already applied'}
    if not force:
        if (src is None or src.type != 'ARMATURE'
                or not _has_standard_mmd_shoulder_chain(src)
                or str(mesh.get('mowas2_source_mode', '')) != 'mmd'):
            return {'changed': 0, 'reason': 'not standard four-stage MMD'}
    required = ('hand1l', 'hand2l', 'hand_rot1l',
                'hand1r', 'hand2r', 'hand_rot1r')
    groups = {group.name: group for group in mesh.vertex_groups}
    if (not all(name in tgt.data.bones for name in required)
            or not all(name in groups for name in required
                       if not name.startswith('hand_rot1'))):
        return {'changed': 0, 'reason': 'missing target arm bones/groups'}
    try:
        _assert_goh_source_target(src, tgt.get('gem2_mdl_path'))
    except (FileNotFoundError, ValueError):
        # CUSTOM long-arm templates share the GOH names; still recenter.
        pass

    def fit_logit(rows):
        fitted = [row for row in rows if 0.03 < row['share'] < 0.97]
        if len(fitted) < 8:
            return None
        weighted = []
        for row in fitted:
            share = row['share']
            weight = row['pair'] * max(0.05, 4.0 * share * (1.0 - share))
            value = math.log(share / (1.0 - share))
            weighted.append((row['axial'], value, weight))
        total = sum(item[2] for item in weighted)
        if total <= 1e-9:
            return None
        mean_x = sum(x * weight for x, _y, weight in weighted) / total
        mean_y = sum(y * weight for _x, y, weight in weighted) / total
        variance = sum(weight * (x - mean_x) ** 2
                       for x, _y, weight in weighted)
        if variance <= 1e-9:
            return None
        slope = sum(weight * (x - mean_x) * (y - mean_y)
                    for x, y, weight in weighted) / variance
        intercept = mean_y - slope * mean_x
        if slope <= 1e-7:
            return None
        return {'count': len(fitted), 'slope': slope,
                'intercept': intercept, 'center': -intercept / slope}

    mesh_world = mesh.matrix_world.copy()
    details = {}
    changed = 0
    for side in ('l', 'r'):
        hand1_name = 'hand1' + side
        hand2_name = 'hand2' + side
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1_name].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2_name].head_local
        segment = (elbow - shoulder).length
        if segment <= 1e-6:
            details[side] = {'reason': 'zero upper-arm length'}
            continue
        axis = (elbow - shoulder).normalized()
        # Locate the mesh waist on the upper arm (source elbow texture).
        buckets = {}
        for vertex in mesh.data.vertices:
            relative_s = mesh_world @ vertex.co - shoulder
            along = float(relative_s.dot(axis))
            if along < 0.28 * segment or along > 0.72 * segment:
                continue
            radial_s = float((relative_s - axis * along).length)
            if radial_s > 2.2:
                continue
            key = round(along / segment, 2)
            buckets.setdefault(key, []).append(radial_s)
        profile = []
        for key, radii in buckets.items():
            if len(radii) < 8:
                continue
            radii = sorted(radii)
            profile.append((key * segment, radii[len(radii) // 2]))
        target_center = 0.0
        crease = None
        if profile:
            radii = [item[1] for item in profile]
            radii.sort()
            median_r = radii[len(radii) // 2]
            crease_along, crease_r = min(profile, key=lambda item: item[1])
            if median_r > 1e-6 and crease_r <= 0.85 * median_r:
                crease = crease_along
                target_center = crease - segment
        if crease is None and force:
            crease = 0.52 * segment
            target_center = crease - segment
        fit_extent = max(0.8, min(3.2, abs(target_center) + segment * 0.18))
        outer_extent = max(1.1, min(3.6, abs(target_center) + segment * 0.22))
        core_extent = max(0.45, min(1.4, segment * 0.16))
        radial_limit = max(1.0, min(2.4, segment * 0.36))
        hand1_group = groups[hand1_name]
        hand2_group = groups[hand2_name]
        rows = []
        for vertex in mesh.data.vertices:
            hand1_weight = 0.0
            hand2_weight = 0.0
            for assignment in vertex.groups:
                if assignment.group == hand1_group.index:
                    hand1_weight = float(assignment.weight)
                elif assignment.group == hand2_group.index:
                    hand2_weight = float(assignment.weight)
            pair = hand1_weight + hand2_weight
            if pair < 0.20:
                continue
            relative = mesh_world @ vertex.co - elbow
            axial = float(relative.dot(axis))
            radial = float((relative - axis * axial).length)
            if abs(axial) > outer_extent or radial > radial_limit:
                continue
            rows.append({'vertex': vertex, 'pair': pair,
                         'share': hand2_weight / pair,
                         'axial': axial, 'radial': radial})
        fit_rows = [row for row in rows if abs(row['axial']) <= fit_extent]
        before = fit_logit(fit_rows)
        max_center = segment * 0.55
        desired = max(-max_center, min(0.0, float(target_center)))
        use_crease = crease is not None
        if (not use_crease
                and (before is None or before['slope'] * segment < 0.50)):
            details[side] = {'reason': 'insufficient monotonic elbow blend',
                             'candidates': len(rows)}
            continue
        logit_shift = 0.0
        if not use_crease:
            logit_shift = max(-4.5, min(4.5, before['slope'] * before['center']))
        side_changed = 0
        for row in rows:
            share = row['share']
            along = row['axial'] + segment
            if use_crease:
                # Spread the mix from the visual crease to GOH hand2 so the
                # posed fold is a cone, not a 15-30° knife-plane around the
                # offset pivot.
                span = max(1e-6, segment - crease)
                u = (along - crease) / span
                influence = 1.0 if -0.25 <= u <= 1.15 else 0.0
                if u < 0.0:
                    influence = _smoothstep01((u + 0.25) / 0.25)
                elif u > 1.0:
                    influence = _smoothstep01((1.15 - u) / 0.15)
                target_share = _smoothstep01(max(0.0, min(1.0, u)))
                new_share = share + (target_share - share) * influence
            else:
                if share <= 1e-4 or share >= 1.0 - 1e-4:
                    continue
                distance = abs(row['axial'])
                if distance <= core_extent:
                    influence = 1.0
                else:
                    fade_span = max(1e-6, outer_extent - core_extent)
                    influence = _smoothstep01(
                        (outer_extent - distance) / fade_span)
                if influence <= 1e-6:
                    continue
                logit = math.log(share / (1.0 - share))
                new_share = 1.0 / (1.0 + math.exp(
                    -(logit + logit_shift * influence)))
            new_share = min(max(new_share, 0.0), 1.0)
            new_hand2 = row['pair'] * new_share
            new_hand1 = row['pair'] - new_hand2
            if abs(new_hand2 - row['pair'] * share) <= 1e-7:
                continue
            hand1_group.add([row['vertex'].index], new_hand1, 'REPLACE')
            hand2_group.add([row['vertex'].index], new_hand2, 'REPLACE')
            row['share'] = new_share
            side_changed += 1
            changed += 1
        after = fit_logit(fit_rows)
        details[side] = {
            'vertices': side_changed,
            'segment': round(float(segment), 6),
            'center_before': (round(float(before['center']), 6)
                              if before is not None else None),
            'center_used': round(float(desired), 6),
            'center_after': (round(float(after['center']), 6)
                             if after is not None else None),
            'slope': (round(float(before['slope']), 6)
                      if before is not None else None),
            'logit_shift': round(float(logit_shift), 6),
            'fit_count': int(before['count']) if before is not None else 0,
            'crease': (round(float(crease), 6) if crease is not None else None),
            'target_center': round(float(desired), 6),
            'mode': 'crease_spread' if use_crease else 'hand2',
        }

    result = {'version': version, 'changed': changed, 'sides': details}
    mesh[marker] = version
    mesh['mowas2_standard_mmd_elbow_weight_details'] = json.dumps(
        result, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[elbow-mmd] centered hand1/hand2 weights: %d vertices | %s'
          % (changed, details))
    return {'changed': changed, 'details': result}


def goh_smooth_standard_mmd_upper_arm_waist(mesh, src, tgt,
                                            mirrored=False, force=False):
    """Compatibility no-op: inflating the mid-arm waist changed overall shape.

    The leftover MMD elbow constriction on a long GOH bone still needs a
    better fix than radial inflate. Keep the entry point so older callsites
    do not break.
    """
    return {'changed': 0, 'reason': 'waist inflate withdrawn; shape regression'}
    version = STANDARD_MMD_ARM_WAIST_VERSION
    marker = 'mowas2_standard_mmd_arm_waist_version'
    if (mesh is None or mesh.type != 'MESH' or tgt is None
            or tgt.type != 'ARMATURE'):
        return {'changed': 0, 'reason': 'missing mesh/target'}
    if not force and int(mesh.get(marker, 0)) >= version:
        return {'changed': 0, 'reason': 'already applied'}
    if not force:
        if (src is None or src.type != 'ARMATURE'
                or not _has_standard_mmd_shoulder_chain(src)
                or str(mesh.get('mowas2_source_mode', '')) != 'mmd'):
            return {'changed': 0, 'reason': 'not standard four-stage MMD'}
    groups = {group.name: group for group in mesh.vertex_groups}
    mesh_world = mesh.matrix_world.copy()
    mesh_inv = mesh_world.inverted_safe()
    details = {}
    changed = 0
    for side in ('l', 'r'):
        hand1_name = 'hand1' + side
        hand2_name = 'hand2' + side
        if (hand1_name not in tgt.data.bones or hand2_name not in tgt.data.bones
                or hand1_name not in groups or hand2_name not in groups):
            continue
        shoulder = tgt.matrix_world @ tgt.data.bones[hand1_name].head_local
        elbow = tgt.matrix_world @ tgt.data.bones[hand2_name].head_local
        segment = (elbow - shoulder).length
        if segment <= 1e-6:
            continue
        axis = (elbow - shoulder).normalized()
        g1 = groups[hand1_name]
        g2 = groups[hand2_name]
        samples = []
        rows = []
        for vertex in mesh.data.vertices:
            w1 = w2 = 0.0
            for assignment in vertex.groups:
                if assignment.group == g1.index:
                    w1 = float(assignment.weight)
                elif assignment.group == g2.index:
                    w2 = float(assignment.weight)
            pair = w1 + w2
            if pair < 0.18:
                continue
            position = mesh_world @ vertex.co
            relative = position - shoulder
            along = float(relative.dot(axis))
            radial = relative - axis * along
            radius = float(radial.length)
            if along < 0.18 * segment or along > 1.02 * segment or radius > 2.4:
                continue
            rows.append((vertex, along, radial, radius, pair))
            if 0.22 * segment <= along <= 0.98 * segment and radius < 2.0:
                samples.append((along / segment, radius))
        if len(samples) < 20 or len(rows) < 20:
            details[side] = {'reason': 'not enough upper-arm samples'}
            continue
        prox = [r for t, r in samples if 0.22 <= t <= 0.38]
        dist = [r for t, r in samples if 0.88 <= t <= 0.98]
        if len(prox) < 6:
            prox = [r for t, r in samples if t <= 0.45]
        if len(dist) < 4:
            dist = [r for t, r in samples if t >= 0.80]
        if not prox or not dist:
            details[side] = {'reason': 'missing taper samples'}
            continue
        prox.sort(); dist.sort()
        r0 = prox[len(prox) // 2]
        r1 = dist[len(dist) // 2]
        side_changed = 0
        max_scale = 1.0
        for vertex, along, radial, radius, pair in rows:
            if radius <= 1e-5:
                continue
            u = (along / segment - 0.22) / 0.76
            u = max(0.0, min(1.0, u))
            desired = r0 + (r1 - r0) * u
            if radius >= desired * 0.92:
                continue
            influence = pair
            if along < 0.28 * segment:
                influence *= _smoothstep01((along - 0.18 * segment)
                                           / (0.10 * segment))
            elif along > 0.92 * segment:
                influence *= _smoothstep01((1.02 * segment - along)
                                           / (0.10 * segment))
            if influence <= 1e-4:
                continue
            scale = 1.0 + (desired / radius - 1.0) * influence
            scale = min(scale, 2.4)
            mapped = shoulder + axis * along + radial * scale
            if (mapped - (mesh_world @ vertex.co)).length <= 1e-7:
                continue
            vertex.co = mesh_inv @ mapped
            side_changed += 1
            changed += 1
            max_scale = max(max_scale, scale)
        details[side] = {
            'vertices': side_changed,
            'r_prox': round(float(r0), 4),
            'r_dist': round(float(r1), 4),
            'max_scale': round(float(max_scale), 4),
        }
    mesh[marker] = version
    mesh['mowas2_standard_mmd_arm_waist_details'] = json.dumps(
        details, sort_keys=True)
    if changed:
        mesh.data.update()
        bpy.context.view_layer.update()
    print('[arm-mmd] upper-arm waist inflate: %d vertices | %s'
          % (changed, details))
    return {'changed': changed, 'details': details}


def goh_sync_standard_mmd_tight_clothing(mesh, src, tgt, force=False):
    """Compatibility no-op: special garment clipping requires manual cleanup.

    Automatic weight copying, covered-face deletion, and hem inset were unable
    to distinguish designed exposed skin from poke-through on irregular crop
    tops reliably.  Keep this entry point for external callers, but never alter
    weights or geometry.
    """
    return {'changed': 0, 'reason': 'manual clothing correction required'}


def goh_adjust_standard_mmd_garment_geometry(mesh, src, tgt, force=False):
    """Manual-only compatibility entry point for the withdrawn MG4 experiment.

    The MG4-specific knee bump failed full-crouch validation. No alignment or
    export path calls this entry point. Explicit per-mesh diagnostic opt-in is
    checked by the helper and cannot be bypassed with force=True.
    """
    mode = detect_source_mode(src=src, tgt=tgt)
    route = _goh_route_from_scene()
    from . import standard_mmd_garment_geometry as garment
    if not garment.enabled(mode, route, mesh=mesh):
        return {'changed': 0, 'reason': 'MG4 experiment opt-in required or incompatible route'}
    result = garment.apply(mesh, src=src, tgt=tgt, source_mode=mode,
                           route=route, force=force)
    if result.get('changed'):
        print('[garment-mmd] skirt=%d coat=%d knee=%d (geometry only)' % (
            result.get('skirt_vertices', 0), result.get('coat_vertices', 0),
            result.get('knee_vertices', 0)))
    return result


def goh_planC_hand_align(mesh, src, tgt, mirrored=False, force=False):
    """[DEPRECATED] 方案 C 手链后处理（已从流程移除，保留仅供诊断/回退）。

    2026-09-07 结论：方案 C 冻结时源手链已按窄骨架对齐，freeze 姿态本身就是
    完整的垂直线条（实测 Arm→Elbow→Wrist z/y 连续）。绑定回原骨架后，任何
    「拉回宽位」或「沿轴重排」的后处理都会破坏冻结手链的完整性（接缝/形变）。
    正确行为 = 冻结手链原样进入蒙皮（见 run_full 6.4 分支）。本函数保留定义
    以支持历史调用方，但不再被管线调用。

    返回移动顶点数（恒 0，除非显式 force 调试）。
    """
    if not force:
        return 0
    if mesh is None or src is None or tgt is None:
        return 0
    if mesh.type != 'MESH' or tgt.type != 'ARMATURE':
        return 0
    if not bool(mesh.get('gem2_narrow_shoulder_mesh')):
        return 0
    print('[planC-hand] deprecated handler invoked with force=True; '
          'frozen hand-chain left untouched')
    return 0


def goh_recover_wrist_anchor(mesh, src, tgt, mirrored=False, force=False):
    """Move an already-frozen hand back from a wrongly shoulder-scaled wrist.

    Older pipeline runs multiplied the world Y of Elbow/Wrist targets by the
    shoulder-width control. A value of 0.90 therefore pulled a wrist at Y=8.0
    inward by 0.8 units before the mesh was frozen. Move all target hand-chain
    vertices by the measured source-to-target wrist delta and fade that delta
    through the final forearm segment. Target rest bones and weights stay intact.
    """
    version = 1
    operation_scene = _scene_for_objects(mesh, src, tgt)
    if not force and int(mesh.get('mowas2_forearm_retarget_version', 0)) >= 1:
        return 0
    if not force and int(mesh.get('mowas2_wrist_geometry_version', 0)) >= version:
        return 0
    if not force and not _goh_wrist_stitch(operation_scene):
        return 0
    if (mesh.type != 'MESH' or src is None or src.type != 'ARMATURE'
            or tgt is None or tgt.type != 'ARMATURE'):
        return 0

    mesh_inv = mesh.matrix_world.inverted_safe()
    moved_vertices = set()
    per_side = {}
    deltas = {}
    for target_side in ('l', 'r'):
        source_side = ('R' if target_side == 'l' else 'L') if mirrored else target_side.upper()
        source_name = 'Wrist_' + source_side
        target_name = 'hand_rot1' + target_side
        forearm_name = 'hand2' + target_side
        if (source_name not in src.pose.bones or target_name not in tgt.data.bones
                or forearm_name not in tgt.data.bones):
            continue

        source_world = src.matrix_world @ src.pose.bones[source_name].head
        target_world = tgt.matrix_world @ tgt.data.bones[target_name].head_local
        delta_world = target_world - source_world
        delta_length = delta_world.length
        # Normal retarget residuals are sub-centimetric. The known shoulder-scale
        # regression is 0.6-0.9 units; reject gross unrelated misalignment.
        if delta_length <= 0.04 or delta_length > 1.5:
            deltas[target_side] = float(delta_length)
            continue

        source_local = mesh_inv @ source_world
        target_local = mesh_inv @ target_world
        forearm_local = mesh_inv @ (
            tgt.matrix_world @ tgt.data.bones[forearm_name].head_local)
        delta_local = target_local - source_local
        forearm_axis = source_local - forearm_local
        forearm_length = forearm_axis.length
        if delta_local.length < 1e-6 or forearm_length < 1e-6:
            continue
        forearm_axis.normalize()
        blend_length = max(0.9, min(1.8, forearm_length * 0.30))
        radial_inner = max(0.7, min(1.35, forearm_length * 0.24))
        radial_outer = radial_inner * 1.55

        hand_indices = set()
        for name in ('hand_rot1' + target_side, 'palm1' + target_side,
                     'palm2' + target_side, 'palm3' + target_side):
            group = mesh.vertex_groups.get(name)
            if group is not None:
                hand_indices.add(group.index)
        forearm_group = mesh.vertex_groups.get(forearm_name)
        if not hand_indices or forearm_group is None:
            continue

        side_count = 0
        for vertex in mesh.data.vertices:
            hand_weight = 0.0
            forearm_weight = 0.0
            for item in vertex.groups:
                if item.group in hand_indices:
                    hand_weight += item.weight
                elif item.group == forearm_group.index:
                    forearm_weight = item.weight
            hand_factor = max(0.0, min(1.0, hand_weight))
            transition = 0.0
            if forearm_weight > 0.05:
                offset = vertex.co - source_local
                along = offset.dot(forearm_axis)
                axial = max(0.0, min(1.0,
                                     (along + blend_length) / blend_length))
                axial = axial * axial * (3.0 - 2.0 * axial)
                radial = (offset - forearm_axis * along).length
                if radial < radial_outer:
                    radial_factor = (1.0 if radial <= radial_inner else
                                     (radial_outer - radial)
                                     / (radial_outer - radial_inner))
                    radial_factor = radial_factor * radial_factor * (
                        3.0 - 2.0 * radial_factor)
                    transition = axial * radial_factor
            factor = max(hand_factor, transition)
            if factor <= 1e-4:
                continue
            vertex.co += delta_local * factor
            moved_vertices.add(vertex.index)
            side_count += 1
        per_side[target_side] = side_count
        deltas[target_side] = [float(value) for value in delta_world]

    mesh['mowas2_wrist_geometry_version'] = version
    mesh['mowas2_wrist_geometry_count'] = len(moved_vertices)
    mesh['mowas2_wrist_geometry_delta'] = json.dumps(deltas)
    if moved_vertices:
        mesh.data.update()
        bpy.context.view_layer.update()
        print('[wrist-anchor] restored target wrist pivots:', per_side,
              '| unique verts', len(moved_vertices), '| delta', deltas)
    return len(moved_vertices)


def goh_stitch_wrist_to_handrot(mesh, tgt, force=False):
    """Migrate the invalid v1 palm1→hand_rot1 experiment back to GFA weights.

    Native long-arm GFA skins (including ``agf_nijita`` and ``agf_feitusa``)
    contain no hand_rot1-weighted vertices at all. The short-arm yelan sample has
    only 0.6%-4.4% hand_rot1 mixed with hand2, never palm1. Therefore fresh GOH
    transfers must keep the GFA Wrist→palm1 table unchanged. If a scene carries
    the v1 marker, move only palm1+hand_rot1 co-weights back to palm1; legitimate
    slot/short-arm hand2+hand_rot1 weights are left untouched.
    """
    version = 2
    operation_scene = _scene_for_objects(mesh, tgt)
    previous = int(mesh.get('mowas2_wrist_stitch_version', 0))
    if not force and previous >= version:
        return 0
    if not force and not _goh_wrist_stitch(operation_scene):
        return 0
    if mesh.type != 'MESH' or tgt is None or tgt.type != 'ARMATURE':
        return 0

    cleaned = 0
    if previous == 1:
        for side in ('l', 'r'):
            rot_group = mesh.vertex_groups.get('hand_rot1' + side)
            palm_group = mesh.vertex_groups.get('palm1' + side)
            if rot_group is None or palm_group is None:
                continue
            restore = []
            for vertex in mesh.data.vertices:
                rot_weight = 0.0
                palm_weight = 0.0
                for item in vertex.groups:
                    if item.group == rot_group.index:
                        rot_weight = item.weight
                    elif item.group == palm_group.index:
                        palm_weight = item.weight
                if rot_weight > 1e-6 and palm_weight > 1e-6:
                    restore.append((vertex.index, palm_weight + rot_weight))
            for vertex_index, palm_weight in restore:
                palm_group.add([vertex_index], palm_weight, 'REPLACE')
                rot_group.remove([vertex_index])
            cleaned += len(restore)

    mesh['mowas2_wrist_stitch_version'] = version
    mesh['mowas2_wrist_stitch_count'] = 0
    if cleaned:
        mesh.data.update()
        bpy.context.view_layer.update()
        print('[wrist-native] removed legacy hand_rot1 transfer:', cleaned)
    return cleaned


def _protected_region_verts(me, arm=None, protect_face=True,
                            protect_tight=True):
    """E6.19: 计算"完全不允许减面"的保护顶点集 (脸细节 + 紧身衣物壳)。

    me: 当前 Mesh (每次迭代传入"当前"网格, 因为 COLLAPSE 后会重排顶点索引,
        必须按当前索引重算保护集)。
    arm: 目标骨架 (几何头部兜底用), 可为 None。
    protect_face / protect_tight: 面板开关, False 时对应类别不保护 (回退旧行为)。
    返回 (protect_vids: set, info: dict)。
    物料来源:
      a. 材质名命中 FACE_DETAIL_KW → 整块脸部/五官面保护;
      b. 材质名命中 SKIN_TIGHT_KW → 紧身衣物壳保护 (修破皮);
      c. 兜底几何: 若 a/b 都没匹配到脸, 用 head 骨中心 + 半径圈选头部
         (覆盖头/ skull/脑壳高细节), 保证"脸上看不清减面"至少对脸有效。

    另将"脸部保护区"的 1 环邻接顶点一并保护 —— 否则 COLLAPSE 会在脸部
    边界外把长细三角拉进脸周 (旧版 "脸上减面痕迹" 根因)。
    """
    import bmesh as bm_mod
    low_names = [m.name.lower() if m else '' for m in me.materials]
    face_mats = set()
    tight_mats = set()
    if protect_face:
        face_mats = {i for i, n in enumerate(low_names)
                     if any(kw in n for kw in FACE_DETAIL_KW)}
    if protect_tight:
        tight_mats = {i for i, n in enumerate(low_names)
                      if any(kw in n for kw in SKIN_TIGHT_KW)}

    face_vids = set()
    tight_vids = set()
    face_face_count = 0
    tight_face_count = 0
    for p in me.polygons:
        if p.material_index in face_mats:
            face_face_count += 1
            face_vids.update(p.vertices)
        elif p.material_index in tight_mats:
            tight_face_count += 1
            tight_vids.update(p.vertices)

    # 兜底几何: 材质没匹配到脸时, 用 head 骨圈选整个头部按顶点保护。
    skull_vids = set()
    if protect_face and not face_vids and arm is not None and arm.data is not None:
        bone = arm.data.bones.get('head')
        if bone is not None:
            center = arm.matrix_world @ bone.head_local
            # 用当前网格算头部半径: 取离 head 骨中心最近的一簇高密度顶点
            # (头部网格顶点密度远高于四肢), 取中位距离×安全系数作半径。
            ds = sorted((arm.matrix_world @ v.co - center).length
                        for v in me.vertices)
            head_count = max(1, int(len(ds) * 0.02))
            radius = (ds[head_count - 1] if head_count <= len(ds)
                      else (ds[-1] if ds else 0.0)) * 1.6 + 0.02
            for v in me.vertices:
                if (arm.matrix_world @ v.co - center).length <= radius:
                    skull_vids.add(v.index)
            print('[decimate] geometric head fallback: radius %.3f, vids %d'
                  % (radius, len(skull_vids)))

    # 脸部保护区 1 环邻接 (仅对脸, 压掉脸周细长三角; 紧身衣物壳不需要)
    collar_vids = set()
    if face_vids:
        bm = bm_mod.new()
        bm.from_mesh(me)
        for f in bm.faces:
            vs = [v.index for v in f.verts]
            if any(i in face_vids for i in vs):
                collar_vids.update(vs)
        bm.free()
        # E6.28 修复 (千咲脸毁元凶): 环必须排除脸本体!
        # 旧 bug: 脸部材质三角的 3 个顶点全在 face_vids 中 → 上面的 any() 对
        # 每个脸部面都命中 → 脸本体全部混进 collar_vids (collar_vids ⊇ face_vids)。
        # 减面降级时 protect_vids -= collar_vids 把脸的保护一起删掉, 脸在降级后
        # 被当普通区域碾碎 (实测 face 10330→323 面, 用户: "脸减成几个面片")。
        collar_vids -= face_vids

    protect = set(face_vids) | set(tight_vids) | skull_vids | collar_vids
    info = {'face': len(face_vids), 'tight': len(tight_vids),
            'skull': len(skull_vids), 'collar_ring': len(collar_vids),
            'face_mats': len(face_mats), 'tight_mats': len(tight_mats),
            'face_faces': face_face_count, 'tight_faces': tight_face_count,
            'total': len(protect),
            # E6.24: 降级保护时需要的细分集合
            'collar_vids': collar_vids, 'tight_vids': tight_vids,
            'face_vids': face_vids}
    return protect, info


def _indexed_export_vertex_count(mesh_obj, arm_obj, skip_mats=None):
    """Return the exact final-record count used by the single-PLY writer.

    This is read-only: UV, normal and weight boundaries are represented by the
    serialized record key instead of destructive ``split_edges`` operations.
    """
    return _game_export_vertex_count(
        mesh_obj, arm_obj, skip_mats=skip_mats)


def depoke_tight_clothing(mesh, margin=None):
    """E6.28/E6.29: 减面后紧身衣物破皮修复 (双向)。

    破皮有两个方向, 单向修复不够 (千咲实测残留 1367 个 B 向穿透):
      方向A: 衣物顶点陷进皮肤 → 沿皮肤法线推出 (多遍迭代, 推量上限);
      方向B: 皮肤被减成粗网格后, 尖刺顶点从较细衣物面片之间顶出 ——
        B1 被衣物覆盖的皮肤顶点做 Laplacian 平滑收掉减面尖刺
           (覆盖区皮肤本就不可见, 平滑无视觉代价);
        B2 残余穿透: 把最近衣物面的顶点沿衣物法线外推盖住 (带距离过滤 +
           邻居判别, 防胯下/指缝等窄缝被误当尖刺粘连)。
    只位移顶点, 不动 UV/权重, 推/挪量毫米级, 视觉无形变。

    margin: 默认取皮肤包围盒高度 × 0.001 (≈1.6mm/1.6m 角色), 尺度无关。
    返回调整的顶点数。
    """
    from mathutils.bvhtree import BVHTree
    me = mesh.data
    Mw = mesh.matrix_world
    Minv3 = Mw.to_3x3().inverted()
    low = [m.name.lower() if m else '' for m in me.materials]
    tight_mats = {i for i, n in enumerate(low)
                  if any(kw in n for kw in SKIN_TIGHT_KW)}
    # 皮肤 = body/skin 材质, 但 'bodytights' 含 'body' → 必须排除紧身衣类
    skin_mats = {i for i, n in enumerate(low)
                 if ('body' in n or 'skin' in n)
                 and not any(kw in n for kw in SKIN_TIGHT_KW)}
    if not tight_mats or not skin_mats:
        return 0

    # ── 收集皮肤/衣物几何 (BVHTree.FromPolygons: 扁平顶点表+索引多边形) ──
    tight_vids = set()
    skin_vids = set()
    sv_co = []          # 皮肤顶点坐标 (世界空间, 去重)
    sv_map = {}
    sp_idx = []         # 皮肤多边形 (sv_co 下标序列)
    tv_co = []
    tv_map = {}
    tp_idx = []         # 衣物多边形 (tv_co 下标序列)
    tp_orig = []        # 衣物多边形对应的原始网格顶点索引 (B2 外推用)
    skin_adj = {}       # 皮肤顶点邻接 (平滑/邻居判别用)
    for p in me.polygons:
        mi = p.material_index
        if mi in tight_mats:
            tight_vids.update(p.vertices)
            idxs = []
            for i in p.vertices:
                j = tv_map.get(i)
                if j is None:
                    j = len(tv_co)
                    tv_map[i] = j
                    tv_co.append(Mw @ me.vertices[i].co)
                idxs.append(j)
            tp_idx.append(idxs)
            tp_orig.append(tuple(p.vertices))
        elif mi in skin_mats:
            skin_vids.update(p.vertices)
            idxs = []
            vs = list(p.vertices)
            for a in range(len(vs)):
                skin_adj.setdefault(vs[a], set()).add(vs[(a + 1) % len(vs)])
                skin_adj.setdefault(vs[(a + 1) % len(vs)], set()).add(vs[a])
            for i in p.vertices:
                j = sv_map.get(i)
                if j is None:
                    j = len(sv_co)
                    sv_map[i] = j
                    sv_co.append(Mw @ me.vertices[i].co)
                idxs.append(j)
            sp_idx.append(idxs)
    if not tight_vids or not sp_idx:
        return 0
    if margin is None:
        zs = [c.z for c in sv_co]
        h = (max(zs) - min(zs)) if zs else 1.0
        margin = max(h * 0.001, 1e-4)
    max_push = margin * 3.0   # 单次推/拉量上限: 防深陷/误配最近点把顶点拉飞

    def refresh_co(mp):
        inv = sorted(mp.items(), key=lambda kv: kv[1])
        return [Mw @ me.vertices[i].co for i, _j in inv]

    moved = 0
    tight_bvh = BVHTree.FromPolygons(tv_co, tp_idx) if tp_idx else None

    # ── 方向B1: 覆盖区皮肤 Laplacian 平滑 (收减面尖刺, 3 遍×0.5) ──
    if tight_bvh is not None:
        covered = set()
        for vi in skin_vids:
            wco = Mw @ me.vertices[vi].co
            loc, _n, _i, d = tight_bvh.find_nearest(wco)
            if loc is not None and d <= margin * 6:
                covered.add(vi)
        for _it in range(3):
            delta = {}
            for vi in covered:
                nb = skin_adj.get(vi)
                if not nb:
                    continue
                avg = Vector((0.0, 0.0, 0.0))
                for nj in nb:
                    avg += me.vertices[nj].co
                avg /= len(nb)
                delta[vi] = (avg - me.vertices[vi].co) * 0.5
            for vi, dco in delta.items():
                me.vertices[vi].co += dco
        if covered:
            me.update()
            moved += len(covered)

    # ── 方向B3: 残余真实穿透的皮肤顶点 → 沿衣物法线直接拉回衣物内侧 ──
    # 凹陷区(胯下等)不能用 Laplacian (局部质心在表面外侧, 越平滑越外鼓,
    # 实测 A/B 违规反而变多); 改为把"穿透衣物外侧 >0.5*margin"的皮肤顶点
    # 沿最近衣物点法线拉回到衣物内侧 0.25*margin —— 回拉方向远离缝隙,
    # 绝不粘连; 衣边(袜口/袖口)附近皮肤 signed<0 天然不会被误标。
    if tight_bvh is not None:
        n_b3 = 0
        for vi in skin_vids:
            wco = Mw @ me.vertices[vi].co
            loc, norm, _i, d = tight_bvh.find_nearest(wco)
            if loc is None or norm is None or d > margin * 6:
                continue
            signed = (wco - loc).dot(norm)
            if signed > margin * 0.5:
                step = min(signed + margin * 0.25, max_push)
                me.vertices[vi].co -= Minv3 @ (norm * step)
                n_b3 += 1
        if n_b3:
            me.update()
            moved += n_b3

    # ── 方向A: 衣物顶点陷进皮肤 → 沿皮肤法线推出 (多遍, 推量上限) ──
    skin_bvh = BVHTree.FromPolygons(refresh_co(sv_map), sp_idx)
    tv_sorted = sorted(tight_vids)
    for _pass in range(4):
        n_pass = 0
        for vi in tv_sorted:
            v = me.vertices[vi]
            wco = Mw @ v.co
            loc, norm, _idx, _dist = skin_bvh.find_nearest(wco)
            if loc is None or norm is None:
                continue
            signed = (wco - loc).dot(norm)
            if signed < margin:
                step = min(margin - signed, max_push)
                v.co += Minv3 @ (norm * step)
                n_pass += 1
        moved += n_pass
        if n_pass == 0:
            break

    # ── 方向B2: 残余皮肤顶点穿透衣物 → 外推最近衣物面盖住 ──
    if tp_idx:
        max_push_b = margin * 3.0
        push_budget = {}      # 衣物顶点累计推量上限 (防反复外推鼓包)
        sv_sorted = sorted(skin_vids)
        for _pass in range(3):
            tbvh = BVHTree.FromPolygons(refresh_co(tv_map), tp_idx)
            n_b = 0
            for vi in sv_sorted:
                wco = Mw @ me.vertices[vi].co
                loc, norm, pidx, dist = tbvh.find_nearest(wco)
                if loc is None or norm is None or dist > margin * 3:
                    continue
                signed = (wco - loc).dot(norm)
                need = signed + margin * 0.5   # 目标: 衣物盖住皮肤外 0.5*margin
                if need <= 0:
                    continue
                if dist > margin * 1.2:
                    # 远距离候选: 若多数皮肤邻居也在衣物外侧 → 是整个皮肤
                    # 面片朝向窄缝 (胯下/指缝), 不是尖刺 → 跳过防粘连
                    nb = skin_adj.get(vi)
                    if nb:
                        out_nb = 0
                        for nj in nb:
                            wnj = Mw @ me.vertices[nj].co
                            l2, n2, _i2, d2 = tbvh.find_nearest(wnj)
                            if (l2 is not None and d2 <= margin * 6
                                    and (wnj - l2).dot(n2) > -margin * 0.5):
                                out_nb += 1
                        if out_nb > len(nb) * 0.6:
                            continue
                step = min(need, max_push_b)
                dloc = Minv3 @ (norm * step)
                for ovi in tp_orig[pidx]:
                    used = push_budget.get(ovi, 0.0)
                    room = margin * 4.0 - used
                    if room <= 0:
                        continue
                    scale = min(1.0, room / step)
                    me.vertices[ovi].co += dloc * scale
                    push_budget[ovi] = used + step * scale
                    n_b += 1
            moved += n_b
            if n_b == 0:
                break
    if moved:
        me.update()
    return moved


def decimate_global(mesh, target_faces=None, arm=None,
                    protect_face=True, protect_tight=True, skip_mats=None):
    """E6.18+: 全局 COLLAPSE 减面 (skill v2 原方案) —— 替代分离-减面-合并。

    分离方案 (decimate_to_target, E6.11) 在 KK 类模型 (非流形边多/重复顶点多)
    上失效: 分离错乱 + COLLAPSE 卡在 ~3 万面 + 合并吸附拉飞顶点 → 网格破碎
    (千咲实测 24822 非流形边, 分离后模型碎片化)。

    本方案:
    1. 多用户 data 复制 (KK 幽灵共享引用) → 单用户, 否则 apply modifier 失败;
    2. remove_doubles(1e-6) 预清理 —— KK 有大量近距重复顶点 (千咲 93930→78843
       面), 重复顶点是 COLLAPSE 卡死的根因;
    3. 保护顶点 VG (E6.19: 脸细节 + 紧身衣物壳 + 几何头兜底 + 脸 1 环)
       —— COLLAPSE 不折叠/不位移这些顶点, 因此:
          * 脸/五官完全不变 (不再出现脸上减面三角);
          * 紧身衣物壳零位移 → 不再因减面位移戳进皮肤 (修破皮);
       arm 传入目标骨架用于几何头部兜底 (材质没匹配脸时)。
    4. 全局 COLLAPSE 迭代，直到面数目标和最终唯一属性记录 ≤65535 同时满足。

    返回最终面数。适用于所有模型 (老 MMD 模型同样有效)。
    """
    import bmesh as bm_mod
    # 1. 多用户 data → 单用户 (幽灵共享引用, users 计数不可靠)
    mesh.data = mesh.data.copy()
    me = mesh.data
    if target_faces is None:
        target_faces = len(me.polygons)
    target_faces = max(1, int(target_faces))

    # 2. 预清理: 重复顶点 (KK 模型大量 1e-6 近距对) + 删孤立/退化几何
    bm = bm_mod.new()
    bm.from_mesh(me)
    bm_mod.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.to_mesh(me)
    bm.free()
    me.update()
    me.validate(verbose=False)  # 删孤立顶点/退化几何 (KK 有大量悬浮碎片)
    n_clean = len(me.polygons)
    print('[decimate] after remove_doubles+validate:', n_clean, 'faces')

    vg_name = '_mow_deci_protect'

    def rebuild_vg(me_cur, use_collar=True, use_tight=True):
        """按"当前"网格重算保护顶点集并强制重建保护 VG。

        COLLAPSE 每次 apply 会重排顶点索引 → 必须每次迭代用当前 me 重算,
        否则保护集索引漂移去保护错误的顶点。
        use_collar=False: 放开脸周 1 环 (脸本体仍全保护);
        use_tight=False: 紧身衣物壳参与减面 (减面后自动做破皮修复)。
        """
        try:
            old = mesh.vertex_groups.get(vg_name)
            if old is not None:
                mesh.vertex_groups.remove(old)
        except Exception:
            pass
        protect_vids, pinfo = _protected_region_verts(me_cur, arm,
                                                      protect_face,
                                                      protect_tight)
        if not protect_vids:
            return None
        if not use_collar:
            protect_vids -= pinfo.get('collar_vids', set())
        if not use_tight:
            protect_vids -= pinfo.get('tight_vids', set())
        if not protect_vids:
            return None
        vg = mesh.vertex_groups.new(name=vg_name)
        vids = sorted(vi for vi in protect_vids
                      if 0 <= vi < len(me_cur.vertices))
        for i in range(0, len(vids), 2000):
            vg.add(vids[i:i + 2000], 1.0, 'REPLACE')
        return vg

    # 3. 全局 COLLAPSE 迭代 (data 已单用户, 不再复制)
    #    硬约束 = 面数 ≤ target 且最终 40-byte 属性记录 ≤ 65535
    #    (u16 索引上限)。收敛检测: 连续 2 轮面数不再下降 → 保护集逐级降级
    #    (脸周 1 环 → 紧身衣物壳), 尽量达成目标。
    UV_LIMIT = 65535
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    f = len(me.polygons)
    _p0, _pin0 = _protected_region_verts(me, arm, protect_face, protect_tight)
    # 打印时剥离顶点集合字段 (避免把几万个顶点索引刷进控制台)
    _pin0_print = {k: v for k, v in _pin0.items()
                   if k not in ('collar_vids', 'tight_vids', 'face_vids')}
    print('[decimate] protected region:', _pin0_print)
    # E6.28 预算预检: 保护面数 ≥ 目标时"全保护"永远无法收敛 (保护地板 > 目标),
    # 旧逻辑白跑多轮再逐级降级, 且紧身衣 (千咲 29639 面) 独占预算把脸/头发/
    # 身体全挤没 —— 直接按预算选起始保护组合:
    #   脸+紧身 ≤ 目标 90% → 全保护 (小模型: 紧身衣零位移, 绝不破皮);
    #   超出               → 紧身衣参与减面 (减面后 depoke 修破皮), 脸始终全保护。
    face_f = _pin0.get('face_faces', 0)
    tight_f = _pin0.get('tight_faces', 0)
    use_collar = True
    use_tight = bool(protect_tight and tight_f > 0)
    if use_tight and face_f + tight_f > target_faces * 0.9:
        use_tight = False
        print('[decimate] 预算预检: 脸 %d + 紧身衣 %d 面 > 目标 %d 的 90%%, '
              '紧身衣壳改为参与减面 (减面后自动破皮修复)'
              % (face_f, tight_f, target_faces))
    if face_f > target_faces * 0.9:
        use_collar = False
        print('[decimate] 警告: 脸部 %d 面已达目标 %d 的 90%%, 放开脸周 1 环 '
              '(脸本体仍全保护)' % (face_f, target_faces))
    tight_was_decimated = (not use_tight) and tight_f > 0
    guard = 0
    stall = 0
    while guard < 20:
        if f <= target_faces:
            est = _indexed_export_vertex_count(mesh, arm, skip_mats=skip_mats)
            print('[decimate] faces %d <= target %d | indexed records %d (limit %d)'
                  % (f, target_faces, est, UV_LIMIT))
            if est <= UV_LIMIT:
                break
            # 面数达标但最终属性记录仍超限：按实际超限比例做最小减面，
            # 额外留 0.5% 缓冲，避免固定 5% 对临界模型过度处理。
            ratio = max(0.5, min(0.995, (UV_LIMIT / est) * 0.995))
        else:
            ratio = max(0.3, (target_faces / max(1, f)) ** 0.5)
        bpy.ops.object.modifier_add(type='DECIMATE')
        mod = mesh.modifiers[-1]
        mod.decimate_type = 'COLLAPSE'
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        vg = rebuild_vg(me, use_collar, use_tight)
        if vg:
            mod.vertex_group = vg.name
            mod.invert_vertex_group = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
        me = mesh.data  # 防御: apply 后 data 可能已换新数据块
        new_f = len(me.polygons)
        print('[decimate] global ratio %.3f -> %d faces (target %d)'
              % (ratio, new_f, target_faces))
        if new_f >= f * 0.99:
            # 收敛: 减不动了
            stall += 1
            if stall >= 2:
                if use_collar:
                    use_collar = False
                    stall = 0
                    print('[decimate] 减面收敛于 %d 面 → 降级保护: 放开脸部 1 环邻接 '
                          '(脸本体仍全保护)' % new_f)
                elif use_tight:
                    use_tight = False
                    tight_was_decimated = True
                    stall = 0
                    print('[decimate] 仍收敛于 %d 面 → 降级保护: 紧身衣物壳参与减面, '
                          '减面后自动破皮修复 (脸部保护不动)' % new_f)
                else:
                    print('[decimate] 保护降级后仍无法继续减面, 停止于 %d 面' % new_f)
                    break
        else:
            stall = 0
        f = new_f
        guard += 1
    # 清理保护 VG (用名字索引删除, 避免引用损坏)
    try:
        if vg_name in mesh.vertex_groups:
            mesh.vertex_groups.remove(mesh.vertex_groups[vg_name])
    except Exception:
        pass
    # E6.28/29: 破皮修复 —— 紧身衣物被减面(衣物陷进皮肤)或皮肤被减面(尖刺
    # 顶出衣物)都会破皮, 两个方向都在 depoke 内处理; 即使紧身衣全程受保护,
    # 皮肤减面尖刺仍会顶穿衣物 → 无条件执行。
    try:
        n_poke = depoke_tight_clothing(mesh)
        print('[decimate] 破皮修复: 调整 %d 个顶点 (皮肤尖刺平滑+衣物推出)'
              % n_poke)
    except Exception as _e:
        print('[decimate] 破皮修复跳过 (%r)' % _e)
    est_final = _indexed_export_vertex_count(mesh, arm, skip_mats=skip_mats)
    print('[decimate] final: %d faces, indexed records %d (limit %d)'
          % (f, est_final, UV_LIMIT))
    return f


def decimate_to_target(mesh, target_faces=21845, hand_ratio=0.7,
                       collar_ratio=0.5, snap_dist=0.8):
    """E6.11 减面 v3 (脸部 + 领圈 + 手部 + 手铐保护):

    - 脸部材质面: 完全排除减面 (隔离不减) —— 保持 8516 面完整;
    - 脸部领圈 (collar): 与脸部边界共享顶点的拓扑 1 环 —— 单独减面到
      collar_ratio (保结构, 消除脸部周围撕裂细长三角; 实测旧版 0.35 邻域
      内 114 个长宽比>8 的三角 = 用户看到的"脸上减面痕迹";
      距离选法面数爆炸 (0.15=7259 面), 1 环精确且小);
    - 手部 (palm*/hand_rot1* 顶点组的面, 含手指): 单独减面到 hand_ratio
      —— 实测旧版手部 3920→943 面 (76% 被削) = 手指被削/手掌塌陷根因;
    - 手铐 (acs_m_hand_cuffs): 小配件, 完全保护;
    - 主体: COLLAPSE 减面到 target 余量；单块 VERT/INDX 仍按最终唯一
      位置/权重/法线/UV 记录检查 u16 上限 65535；
    - 合并 + 边界吸附 (snap_dist) + remove_doubles(1e-7)。

    分离顺序 (关键): separate(type='SELECTED') 会把全部选中面放进同一个
    新对象 (不按岛拆分!) —— 必须 脸部/手铐/手部/领圈 分 4 次 separate,
    否则误分类 (v2 实测: 脸部被当手部以 0.7 减面 → 脸损)。
    """
    FACE_KW = ('face', 'mayuge', 'tooth', 'eyeline', 'sirome', 'hitomi', 'tang')
    PROTECT_KW = FACE_KW + ('hand_cuffs',)
    HAND_SINGLE = {'palm1l', 'palm1r', 'palm2l', 'palm2r', 'palm3l', 'palm3r',
                   'hand_rot1l', 'hand_rot1r'}
    me = mesh.data
    # 主流程必须先由 freeze_mesh 烘焙 evaluated 形态；禁止在此静默丢弃
    # Shape Key。这样旧脚本误把未冻结网格直接送来时会明确失败。
    if me.shape_keys:
        if not mesh.get('mowas2_frozen'):
            raise RuntimeError(
                'decimate_to_target requires freeze_mesh before Shape Keys')
        mesh.shape_key_clear()
        print('[decimate] stale shape keys cleared after evaluated freeze')
    face_mats = {i for i, m in enumerate(me.materials)
                 if m and any(kw in m.name.lower() for kw in FACE_KW)}
    cuff_mats = {i for i, m in enumerate(me.materials)
                 if m and 'hand_cuffs' in m.name.lower()}
    hand_vg_idx = {vg.index for vg in mesh.vertex_groups if vg.name in HAND_SINGLE}
    import bmesh as bm_mod
    import mathutils

    def vtop(vi):
        best, bw = None, 0.0
        for g in me.vertices[vi].groups:
            if g.weight > bw:
                best, bw = g.group, g.weight
        return best

    # 保护面统计
    n_face = n_cuff = n_hand = 0
    for f in me.polygons:
        if f.material_index in face_mats:
            n_face += 1
        elif f.material_index in cuff_mats:
            n_cuff += 1
        else:
            tops = {vtop(i) for i in f.vertices}
            if tops and all(t is None or t in hand_vg_idx for t in tops):
                n_hand += 1

    known = {mesh.name}
    isolated = []  # (label, [objects])

    def _separate(pred, label):
        """把满足 pred(bm_face) 的面分离成新对象 (不按岛, 全部进一个新对象)。
        若没有面满足 (如新模型无 cuff 材质) → 跳过分离, 避免 separate 空选择崩溃。"""
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        mesh.select_set(True)
        bpy.context.view_layer.objects.active = mesh
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')
        bm = bm_mod.from_edit_mesh(me)
        nsel = 0
        for f in bm.faces:
            f.select = pred(f, bm)
            if f.select:
                nsel += 1
        bm_mod.update_edit_mesh(me)
        if nsel == 0:
            bpy.ops.object.mode_set(mode='OBJECT')
            isolated.append((label, []))
            print('[decimate] separated %s: 0 faces (skip, no such material)' % label)
            return []
        bpy.ops.mesh.separate(type='SELECTED')
        bpy.ops.object.mode_set(mode='OBJECT')
        new = [o for o in bpy.context.selected_objects
               if o.name not in known and o.type == 'MESH']
        known.update(o.name for o in new)
        isolated.append((label, new))
        n = sum(len(o.data.polygons) for o in new)
        print('[decimate] separated %s: %d objects, %d faces' % (label, len(new), n))
        return new

    # 1) 脸部材质
    def _p_face(f, bm):
        return f.material_index in face_mats
    _separate(_p_face, 'face')

    # 2) 领圈 (拓扑 1 环): face 分离后主体洞边界顶点的邻接面。
    #    不能用距离法: freeze(蒙皮变形) 后头部皮肤相对颈部有 ~0.5 结构性间隙
    #    (head 骨与躯干骨 pose 相对关系 vs 源 rest 不同) → 0.05 距离判 96 面
    #    (实际 1 环 600+), 0.5 距离又太贵 (全分辨率 12611 面)。拓扑 1 环
    #    精确覆盖"会被 snap 拉拽产生细长三角"的区域 (细长三角 = 用户看到的
    #    "脸上减面痕迹"根源)。
    face_objs = [o for _, objs in isolated for o in objs if _ == 'face']
    bnd = set()
    _bm = bm_mod.new()
    _bm.from_mesh(me)
    for _e in _bm.edges:
        if len(_e.link_faces) == 1:
            bnd.update(_v.index for _v in _e.verts)
    _bm.free()
    collar_set = {fi for fi, f in enumerate(me.polygons)
                  if any(i in bnd for i in f.vertices)}
    print('[decimate] collar_set=%d (bnd_verts=%d)' % (len(collar_set), len(bnd)))

    def _p_collar(f, bm):
        return f.index in collar_set
    _separate(_p_collar, 'collar')

    # 3) 手铐 (材质)
    def _p_cuff(f, bm):
        return f.material_index in cuff_mats
    _separate(_p_cuff, 'cuff')

    # 4) 手部 (全顶点 top 在手骨集) — 顶点索引经 v.index 对照当前 me
    def _p_hand(f, bm):
        tops = {vtop(v.index) for v in f.verts}
        return bool(tops) and all(t is None or t in hand_vg_idx for t in tops)
    _separate(_p_hand, 'hand')

    # 分类汇总
    face_objs = [o for _, objs in isolated for o in objs if _ == 'face']
    cuff_objs = [o for _, objs in isolated for o in objs if _ == 'cuff']
    hand_objs = [o for _, objs in isolated for o in objs if _ == 'hand']
    collar_objs = [o for _, objs in isolated for o in objs if _ == 'collar']

    # 2) 对象级 COLLAPSE 减面
    def _apply(obj, ratio, delim=True):
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        # 多用户 data 无法 apply modifier (KK 模型有 100+ 幽灵共享引用,
        # users 计数不可靠) → 无条件复制为单用户 data, 否则 DECIMATE 异常
        obj.data = obj.data.copy()
        bpy.ops.object.modifier_add(type='DECIMATE')
        mod = obj.modifiers[-1]
        mod.decimate_type = 'COLLAPSE'
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        if delim:
            try:
                mod.delimit = {'NORMAL'}
            except TypeError:
                pass
        bpy.ops.object.modifier_apply(modifier=mod.name)
        return len(obj.data.polygons)

    n_hand_kept = 0
    for o in hand_objs:
        n_hand_kept += _apply(o, hand_ratio)
    n_collar_kept = 0
    for o in collar_objs:
        n_collar_kept += _apply(o, collar_ratio)
    n_face_kept = sum(len(o.data.polygons) for o in face_objs)
    n_cuff_kept = sum(len(o.data.polygons) for o in cuff_objs)

    body_target = max(2000, target_faces - n_face_kept - n_cuff_kept
                      - n_hand_kept - n_collar_kept)
    print('[decimate] body_target:', body_target, '| body pre:', len(me.polygons))
    f = _apply(mesh, 0.35)
    print('[decimate] body after 0.35:', f)
    guard = 0
    while f > body_target and guard < 4:
        r = max(0.4, (body_target / max(1, f)) ** 0.5)
        prev = f
        f = _apply(mesh, r)
        # delimit NORMAL 在硬边密集模型 (KK 类) 上会卡死 (每次只减几面)
        # → 卡住时 fallback 无 delimit 强制减 (E6.18: 千咲 body 30635 卡住)
        if f >= prev * 0.98:
            f = _apply(mesh, r, delim=False)
            print('[decimate] body fallback (no delimit) ratio %.3f: %d' % (r, f))
        else:
            print('[decimate] body after ratio %.3f: %d (target %d)' % (r, f, body_target))
        guard += 1
    # E6.18: KK 类模型非流形边多 (千咲 24822 条) → COLLAPSE 有减面极限 (~3万面),
    #     即使达不到 target_faces 也接受 (最终属性记录的 u16 硬限随后检查)。
    print('[decimate] body final:', f, '(target', body_target, ', KK limit ~30k)')

    # 3) 合并 + 边界吸附去重
    all_others = [o for _, objs in isolated for o in objs]
    if all_others:
        def boundary_coords(obj):
            bm = bm_mod.new()
            bm.from_mesh(obj.data)
            out = {}
            for e in bm.edges:
                if len(e.link_faces) == 1:
                    for v in e.verts:
                        out[v.index] = v.co.copy()
            bm.free()
            return out
        bv = {}
        for o in all_others:
            bv.update(boundary_coords(o))
        if bv:
            kd = mathutils.kdtree.KDTree(len(bv))
            for vi, co in bv.items():
                kd.insert(co, vi)
            kd.balance()
            bm = bm_mod.new()
            bm.from_mesh(me)
            moved = 0
            for e in bm.edges:
                if len(e.link_faces) == 1:
                    for v in e.verts:
                        co, idx, dist = kd.find(v.co)
                        if co and dist < snap_dist:
                            v.co = co
                            moved += 1
            bm.to_mesh(me)
            bm.free()
            me.update()
        for o in all_others:
            o.select_set(True)
        bpy.context.view_layer.objects.active = mesh
        bpy.ops.object.join()
        bm = bm_mod.new()
        bm.from_mesh(me)
        # dist 必须极小: 网格内有大量 1e-6~0.001 的近距顶点对 (睫毛薄条等),
        # 0.001 会把它们合并成退化面删掉 (实测 eyeline_down 572→197) → 只用 1e-7
        bm_mod.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
        bm.to_mesh(me)
        bm.free()
        me.update()
    stats = {'face': n_face, 'cuff': n_cuff, 'hand': n_hand,
             'hand_kept': n_hand_kept, 'collar_kept': n_collar_kept,
             'face_kept': n_face_kept, 'body_final': f, 'total': len(me.polygons)}
    try:
        mesh['decimate_stats'] = stats
    except Exception:
        pass
    print('[decimate] stats:', stats)
    return len(me.polygons)


# ═══════════════════════════════════════════════════════════════
#  主入口
# ═══════════════════════════════════════════════════════════════
def _align_options_changed(mesh, src):
    """检测冻结几何选项是否变化；变化时必须从 PMX 干净重导。"""
    from .goh_hand_profile import needs_rebuild as hand_needs_rebuild
    operation_scene = _scene_for_objects(mesh, src)
    if hand_needs_rebuild(mesh, _goh_hand_profile(operation_scene)):
        return True
    if _goh_lower_body_needs_rebuild(mesh, operation_scene):
        return True
    if (_goh_shoulder_mode(operation_scene) == 'SKELETON'
            and int(mesh.get('mowas2_kk_collar_soften_version', 0)) > 0):
        return True
    from .source_attachment_weights import needs_source_attachment_rebuild
    if needs_source_attachment_rebuild(mesh, src):
        return True
    if src is not None and detect_source_mode(src=src) == 'kk':
        from . import goh_clothing_geometry
        if (goh_clothing_geometry.enabled(
                'kk', _goh_route_from_scene(scene=operation_scene))
                and int(mesh.get('mowas2_body_curve_version', 0))
                    < goh_clothing_geometry.BODY_CURVE_VERSION):
            return True
        shoulder_weights = int(mesh.get('mowas2_standard_mmd_anim_weight_version', 0))
        if (int(mesh.get('mowas2_kk_arm_deform_version', 0)) < KK_ARM_DEFORM_VERSION
                or int(mesh.get('mowas2_kk_arm_pivot_bridge_version', 0)) > 0
                or (0 < shoulder_weights < STANDARD_MMD_SHOULDER_ANIM_WEIGHT_VERSION)):
            return True
        if ('mowas2_kk_shoulder_tune_version' in mesh
                and mesh.get('mowas2_kk_shoulder_tune_signature')
                    != _shoulder_pass_signature('kk_line', operation_scene)):
            return True
    if src is not None and detect_source_mode(src=src) == 'mmd':
        shoulder_weights = int(mesh.get('mowas2_standard_mmd_anim_weight_version', 0))
        if 0 < shoulder_weights < STANDARD_MMD_SHOULDER_SUPPORT_VERSION:
            return True
        if mesh.get('mowas2_neck_profile_settings') != _standard_mmd_neck_profile_signature():
            return True
        if mesh.get('mowas2_standard_torso_pose_settings') != _standard_mmd_torso_pose_signature(
                operation_scene):
            return True
        if abs(float(mesh.get('mowas2_standard_source_shoulder_width', -1.0))
               - _standard_mmd_source_shoulder_width(operation_scene)) > 1e-4:
            return True
        if abs(float(mesh.get('mowas2_animation_shoulder_width', -1.0))
               - _goh_animation_shoulder_width(operation_scene)) > 1e-4:
            return True
        if int(mesh.get('mowas2_standard_mmd_deform_segments_version', 0)) \
                != STANDARD_MMD_DEFORM_SEGMENTS_VERSION:
            return True
        if abs(float(mesh.get('mowas2_shoulder_narrow_ratio', -1.0))
               - _goh_shoulder_narrow_ratio(operation_scene)) > 1e-4:
            return True

    # These passes mutate bound weights and cannot be safely replayed on top of
    # an existing result.  Their saved signatures therefore force a clean PMX
    # rebuild when a slider changed, including after Blender was restarted.
    if str(mesh.get('mowas2_source_mode', '')) not in {'mmd', 'kk'}:
        for marker, signature_key, pass_name in (
                ('mowas2_shoulder_blade_guard_version',
                 'mowas2_shoulder_blade_guard_signature', 'blade_guard'),
                ('mowas2_shoulder_girdle_smooth_version',
                 'mowas2_shoulder_girdle_smooth_signature', 'girdle_smooth'),
                ('mowas2_shoulder_tip_tuck_version',
                 'mowas2_shoulder_tip_tuck_signature', 'tip_tuck'),
                ('mowas2_shoulder_round_version',
                 'mowas2_shoulder_round_signature', 'round')):
            if marker in mesh and mesh.get(signature_key) != \
                    _shoulder_pass_signature(pass_name, operation_scene):
                return True
    try:
        stored = mesh.get('mowas2_foot_scale')
        if stored is not None and abs(float(stored) - _goh_foot_scale(
                operation_scene)) > 1e-4:
            return True
    except Exception:
        pass

    # Foot normalization v2 removes the weighted ground-lift squeeze from
    # older frozen snapshots.  Rebuild once from the clean PMX when the marker
    # is absent or still carries the pre-v2 behavior.
    try:
        if (mesh.get('mowas2_foot_normalized')
                and int(mesh.get('mowas2_foot_normalization_version', 0))
                < FOOT_NORMALIZATION_VERSION):
            return True
    except Exception:
        pass

    try:
        body_version = int(mesh.get('mowas2_shoulder_geometry_version', 0))
        # v1/v2 moved shoulder geometry and v3 widened only the central torso.
        # Rebuild once from PMX so v4 starts from the untouched body silhouette.
        if body_version < 4:
            return True
        if bool(mesh.get('mowas2_ik_updown_enabled', False)) != _goh_ik_updown_enabled(
                operation_scene):
            return True
        if abs(float(mesh.get('mowas2_ik_updown_multiplier', 1.0))
               - _goh_ik_updown_multiplier(operation_scene)) > 1e-4:
            return True
    except Exception:
        pass

    enabled = _goh_enlarge_head(operation_scene)
    factor = _goh_head_scale(operation_scene)
    follow = _goh_head_neck_follow(operation_scene)
    try:
        stored_enabled = mesh.get('mowas2_head_enlarge_enabled')
        if stored_enabled is None:
            # 旧快照没有可靠的 Head pose 烘焙记录。当前开启时重导；关闭
            # 时保持兼容，不无故重跑已经验证的旧导出。
            if enabled:
                return True
        else:
            if bool(stored_enabled) != enabled:
                return True
            if enabled and abs(float(mesh.get('mowas2_head_scale', factor))
                               - factor) > 1e-4:
                return True
            if enabled and abs(float(mesh.get('mowas2_head_neck_follow', follow))
                               - follow) > 1e-4:
                return True
            if (enabled and follow > 1e-4
                    and int(mesh.get('mowas2_neck_follow_version', 0)) < 2):
                return True
    except Exception:
        pass

    # KK/KKS 肩根拔到 GOH 锁骨高度；旧冻结快照需重导一次。
    try:
        names = [bone.name.casefold() for bone in src.data.bones] if src else []
        cf = sum(1 for name in names if name.startswith('cf_'))
        cfs = sum(1 for name in names if name.startswith('cf_s_'))
        if cf >= 6 or cfs >= 3:
            if int(mesh.get('mowas2_kk_shoulder_tune_version', 0)) < \
                    KK_SHOULDER_TUNE_VERSION:
                return True
    except Exception:
        pass

    # Shoulder skin corrections require original source weights/coordinates.
    # Rebuild through step 3, never silently change an already frozen export.
    try:
        if detect_source_mode(src=src) == 'mmd':
            from .standard_arm_skinning import ARM_SKIN_VERSION
            if int(mesh.get('mowas2_continuous_arm_version', 0)) < ARM_SKIN_VERSION:
                return True
            if int(mesh.get('mowas2_standard_mmd_arm_alignment_version', 0)) < \
                    STANDARD_MMD_ARM_ALIGNMENT_VERSION:
                return True
    except Exception:
        pass

    # 标准四级 MMD 的肩宽/肩根微调已烘焙进冻结几何；旧快照需重导一次。
    try:
        if _has_standard_mmd_shoulder_chain(src):
            # Older snapshots used a full lateral snap and widened the MMD
            # body with the 1.06/1.04/1.03 defaults.  Force one clean PMX
            # rebuild so the narrowed skeleton and neutral defaults are baked
            # exactly once.
            if (not mesh.get('mowas2_standard_mmd_leg_anchor')
                    or abs(float(mesh.get(
                        'mowas2_standard_mmd_leg_lateral_factor', 1.0))
                           - STANDARD_MMD_LEG_LATERAL_REANCHOR) > 1e-4):
                return True
            if int(mesh.get('mowas2_standard_mmd_shoulder_tune_version', 0)) < \
                    STANDARD_MMD_SHOULDER_TUNE_VERSION:
                return True
            if mesh.get('mowas2_standard_mmd_scale_policy') != \
                    STANDARD_MMD_SHOULDER_SCALE_POLICY:
                return True
            if int(mesh.get('mowas2_wrist_scale_version', 0)) < \
                    STANDARD_MMD_WRIST_SCALE_VERSION:
                return True
            if int(mesh.get('mowas2_twist_neutralized_version', 0)) < \
                    TWIST_NEUTRALIZE_VERSION:
                return True
            if abs(float(mesh.get('mowas2_standard_mmd_shoulder_width_factor', 1.0))
                   - STANDARD_MMD_SHOULDER_WIDTH_FACTOR) > 1e-4:
                return True
            # Unbound aligned snapshots can receive the current shoulder pass.
            # Old bound weights already contain the broad clavicle field and
            # must be rebuilt instead of stacking the narrower pass over it.
            anim_weight_version = int(mesh.get(
                'mowas2_standard_mmd_anim_weight_version', 0))
            if (0 < anim_weight_version
                    < STANDARD_MMD_SHOULDER_SUPPORT_VERSION):
                return True
            # v1 arm/shoulder deform rewrite peeled ik_updown onto the arm
            # and damaged chest/upper-arm weights. Rebuild from PMX.
            if int(mesh.get('mowas2_arm_shoulder_deform_version', 0)) >= 1:
                return True
            # A plan-C mesh that received the withdrawn pivot fit, or the
            # reverted symmetric hand1 snap, has damaged shoulder weights and a
            # mis-placed frozen cap. Rebuild once from PMX.
            if (bool(mesh.get('gem2_narrow_shoulder_mesh'))
                    and int(mesh.get('mowas2_narrow_pivot_fit_version', 0)) >= 1):
                return True
            # Experimental clothing-sync v1-v5 changed weights/geometry.
            # Rebuild once from PMX; the retired compatibility entry point no
            # longer stamps this property, so the clean snapshot stays clean.
            if int(mesh.get(
                    'mowas2_standard_mmd_clothing_sync_version', 0)) > 0:
                return True
            if (STANDARD_MMD_ARM_SEGMENT_ENABLED
                    and int(mesh.get(
                        'mowas2_standard_mmd_arm_segment_version', 0))
                    < STANDARD_MMD_ARM_SEGMENT_VERSION):
                return True
            # v2 auto-apply was reverted; rebuild those frozen meshes out.
            if int(mesh.get(
                    'mowas2_standard_mmd_arm_segment_version', 0)) >= 2:
                return True
            if int(mesh.get('mowas2_upper_arm_straighten_version', 0)) >= 1:
                return True
            if int(mesh.get('mowas2_elbow_share_version', 0)) >= 1:
                return True
    except Exception:
        pass

    # 方案 C 旧快照把窄肩 rest 写进了动画骨架；重导一次，绑回原 rest，
    # 避免动画肩宽被撑得比原 GOH 更大。
    try:
        if int(mesh.get('gem2_narrow_target_commit_version', 0)) > 0:
            return True
    except Exception:
        pass

    # 方案 B/C 肩宽模式变化：冻结几何已固化，模式/系数改动必须重导对齐。
    try:
        if str(mesh.get('mowas2_shoulder_mode', '')) != _goh_shoulder_mode(
                operation_scene):
            return True
        if str(mesh.get('mowas2_shoulder_attach', 'blend')) != \
                _goh_shoulder_attach(operation_scene):
            return True
        # attach='blend' v2 pins the elbow/wrist/hand chain to the reference
        # rest. A snapshot frozen by v1 still carries the stretched forearm
        # (+6.3%) and the broken clavicle gradient, so rebuild it once.
        if (str(mesh.get('mowas2_shoulder_attach', 'blend')) == 'blend'
                and int(mesh.get('mowas2_shoulder_attach_version', 0))
                < NARROW_BLEND_ATTACH_VERSION):
            return True
        # v1 skipped local-Y hand-chain scale (no twist) but also left the
        # palm off the GOH rest. v2 world-space hard-aligns it; rebuild once.
        if int(mesh.get('mowas2_mmd_hand_chain_version', 0)) \
                < MMD_HAND_CHAIN_UNSCALED_VERSION:
            return True
        if int(mesh.get('mowas2_arm_bone_ends_version', 0)) \
                < GOH_ARM_BONE_ENDS_VERSION:
            return True
        if (not mesh.get('mowas2_continuous_arm_version')
                and (STANDARD_MMD_ARM_SHOULDER_ENABLED
                     or (src is not None and detect_source_mode(src=src) != 'mmd'))
                and int(mesh.get('mowas2_forearm_retarget_version', 0))
                < MMD_FOREARM_RETARGET_VERSION):
            return True
    except Exception:
        pass

    # v2 在网格属性中保存对齐基准，可在视口里反复增减间距。v1 没有
    # 基准，必须重导；若预览回调未能在当前场景运行，设置差异也会重导。
    try:
        pupil_version = int(mesh.get('mowas2_pupil_depth_version', 0))
        if pupil_version in (1, 2):
            return True
        if pupil_version > 0:
            if bool(mesh.get('mowas2_pupil_depth_enabled', True)) != _goh_fix_pupil_depth(
                    operation_scene):
                return True
            if abs(float(mesh.get(
                    'mowas2_pupil_clearance',
                    _goh_pupil_clearance(operation_scene)))
                   - _goh_pupil_clearance(operation_scene)) > 1e-5:
                return True
    except Exception:
        pass
    return False


def _source_owned_objects(src, mesh, root, keep_tgt=None, scene=None):
    """Collect only removable objects owned by this source in this scene.

    A generic parent empty is not proof of model ownership. MMD ROOT trees
    may include their physics/accessory objects, but foreign rigs, converted
    humans, shared scene objects and external consumers keep their ancestors.
    This collector never changes Blender data.
    """
    scene = scene or bpy.context.scene
    all_objects = set(bpy.data.objects)
    scene_objects = set(scene.objects)
    owned = set()

    def collect(obj):
        if obj is None or obj not in all_objects or obj in owned:
            return
        owned.add(obj)
        for child in obj.children:
            collect(child)

    is_mmd_root = (root is not None and root is not src
                   and (getattr(root, 'mmd_type', '') == 'ROOT'
                        or root.get('mmd_type', '') == 'ROOT'))
    if is_mmd_root:
        collect(root)
    collect(src)
    collect(mesh)
    protected = set()

    def protect_tree(obj):
        if obj in protected:
            return
        protected.add(obj)
        for child in obj.children:
            if child in owned:
                protect_tree(child)

    for obj in owned:
        if (obj is keep_tgt or obj not in scene_objects
                or any(user_scene is not scene for user_scene in obj.users_scene)
                or obj.library is not None
                or obj.type not in {'ARMATURE', 'MESH', 'EMPTY'}
                or (obj.type == 'ARMATURE' and obj is not src)
                or _human_rest_conversion_marked(obj)):
            protect_tree(obj)
            continue
        allowed_rigs = {src, keep_tgt} if obj is mesh else {src}
        if any(mod.type == 'ARMATURE' and mod.object is not None
               and mod.object not in allowed_rigs for mod in obj.modifiers):
            protect_tree(obj)

    # A retained mesh/controller may still use the source rig, including
    # protected foreign rigs parented under the old model's MMD ROOT.
    for obj in (all_objects - owned) | protected:
        for mod in obj.modifiers:
            if mod.type == 'ARMATURE' and mod.object in owned:
                protected.add(mod.object)
        constraints = list(obj.constraints)
        if obj.type == 'ARMATURE' and obj.pose is not None:
            constraints.extend(constraint for bone in obj.pose.bones
                               for constraint in bone.constraints)
        for constraint in constraints:
            for attribute in ('target', 'pole_target'):
                target = getattr(constraint, attribute, None)
                if target in owned:
                    protected.add(target)
            for entry in getattr(constraint, 'targets', ()):
                target = getattr(entry, 'target', None)
                if target in owned:
                    protected.add(target)
    for obj in tuple(protected):
        parent = obj.parent
        while parent in owned:
            protected.add(parent)
            parent = parent.parent

    def depth(obj):
        result = 0
        parent = obj.parent
        while parent in owned:
            result += 1
            parent = parent.parent
        return result

    return tuple(sorted(owned - protected,
                        key=lambda obj: (depth(obj), obj.name), reverse=True))


def _remove_reimport_objects(objects):
    """Remove an explicit object list and only its now-unused mesh/rig data."""
    for obj in objects:
        try:
            data = obj.data
            object_type = obj.type
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0:
                if object_type == 'MESH':
                    bpy.data.meshes.remove(data)
                elif object_type == 'ARMATURE':
                    bpy.data.armatures.remove(data)
        except (ReferenceError, RuntimeError) as exc:
            print('[reimport] scoped cleanup skipped:', exc)


def _reimport_source(pmx_path, keep_tgt, src=None, mesh=None, root=None):
    """Import a clean PMX before replacing only this source's owned objects.

    Never clear every mesh/armature in the .blend. Failed or half-completed
    imports leave the original source and target available for recovery.
    """
    pmx_path = _normalized_pmx_path(pmx_path)
    if not pmx_path or not os.path.isfile(pmx_path):
        raise FileNotFoundError('Source PMX not found: ' + str(pmx_path))
    if src is None or mesh is None:
        resolved_src, _resolved_tgt, resolved_mesh, resolved_root = resolve_scene()
        src = src if src is not None else resolved_src
        mesh = mesh if mesh is not None else resolved_mesh
        root = root if root is not None else resolved_root
    if src is keep_tgt or not _pmx_belongs_to_source(pmx_path, src, mesh, root):
        raise RuntimeError('Source PMX does not belong to the current source')
    scene = _scene_for_objects(src, mesh, keep_tgt)
    if scene is None:
        raise RuntimeError('Source objects are not linked to a Blender scene')
    if scene is not bpy.context.scene:
        raise RuntimeError(
            'PMX reimport requires the source scene to be the active Blender scene')
    owned = _source_owned_objects(src, mesh, root, keep_tgt, scene)
    before = set(bpy.data.objects)
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    snapshot = _effective_mmd_import_snapshot(scene)
    try:
        new_src, new_mesh = import_pmx(
            pmx_path,
            preset_name=snapshot['preset'],
            preset_settings=snapshot['settings'],
            preset_path=snapshot['preset_path'],
            preset_sha256=snapshot['preset_sha256'],
            require_new_objects=True)
        if (new_src in before or new_mesh in before
                or new_src not in set(scene.objects)
                or new_mesh not in set(scene.objects)
                or not len(new_src.data.bones)
                or not len(new_mesh.data.polygons)):
            raise RuntimeError('PMX reimport did not create a complete new source')
        new_root = new_src.parent if new_src.parent else new_src
        if new_root in before:
            raise RuntimeError('PMX reimport reused the existing source root')
    except Exception:
        created = [obj for obj in bpy.data.objects if obj not in before]
        _remove_reimport_objects(reversed(created))
        _human_rest_restore_selection(scene, selected, active)
        raise
    _remove_reimport_objects(owned)
    print('[reimport] replaced %d source-owned objects; unrelated/shared data kept'
          % len(owned))
    return new_src, new_mesh, new_root


def _maybe_reimport_source(pmx_path, tgt, src, mesh, root):
    """Reimport only when the PMX is the current source. Never swap models."""
    pmx_path = _normalized_pmx_path(pmx_path)
    if not pmx_path or not os.path.isfile(pmx_path):
        print('[reimport] skip: no PMX for', getattr(src, 'name', '?'))
        return src, mesh, root, False
    if not _pmx_belongs_to_source(pmx_path, src, mesh, root):
        print('[reimport] refuse replacing %s with %s'
              % (getattr(src, 'name', '?'), os.path.basename(pmx_path)))
        return src, mesh, root, False
    src, mesh, root = _reimport_source(pmx_path, tgt, src, mesh, root)
    return src, mesh, root, True


def _is_hs2_pipeline_object(obj):
    # Adopted scene sources are borrowed, not owned/deletable. Their dedicated
    # source collection identifies them without adding tags to user objects.
    return bool(obj.get('gem2_hs2_owner') or any(
        col.get('gem2_hs2_owner') and col.get('source_kind') == 'SCENE'
        for col in obj.users_collection))


def resolve_scene(scene=None):
    """Resolve source, destination and mesh within one Blender scene.

    ``scene`` remains optional for existing UI callers, but explicit callers
    can now resolve a non-active scene without borrowing its source/target
    from the active view layer.
    """
    scene = scene or bpy.context.scene
    # HS2 has its own explicit pointers and solver scene. Its retained native
    # rig is usually larger than a PMX rig; never let it steal PMX UI actions.
    scene_objects = [obj for obj in scene.objects if not _is_hs2_pipeline_object(obj)]
    arms = sorted([obj for obj in scene_objects if obj.type == 'ARMATURE'],
                  key=lambda arm: len(arm.data.bones))
    if not arms:
        raise RuntimeError(_("mowas2.err.scene_no_armature"))
    tagged_targets = [arm for arm in arms if arm.get('gem2_world_mats')]
    props = getattr(scene, 'mowas2_props', None)
    requested_path = _human_rest_path(getattr(props, 'mdl_path', ''))
    path_targets = [arm for arm in tagged_targets
                    if requested_path and _human_rest_armature_path(arm) == requested_path]
    named_target = next((obj for obj in scene_objects
                         if obj.name == 'skin_Armature'), None)
    tgt = (path_targets[0] if path_targets else
           (named_target if named_target in tagged_targets else
            (tagged_targets[0] if tagged_targets else None)))

    converted = [obj for obj in scene_objects
                 if obj.type == 'MESH'
                 and _human_rest_conversion_marked(obj)]
    active = (bpy.context.view_layer.objects.active
              if scene is bpy.context.scene else None)
    mesh = active if active in converted else None
    if mesh is None and converted:
        selected = [obj for obj in converted
                    if _object_selected_in_scene(obj, scene)]
        if len(selected) == 1:
            mesh = selected[0]
        elif len(converted) == 1:
            mesh = converted[0]
    src = None
    if mesh is not None:
        metadata = _human_rest_conversion_metadata(mesh)
        target_name = metadata.get('destination_armature', '')
        source_name = metadata.get('source_armature', '')
        target_by_meta = next((obj for obj in scene_objects
                               if obj.name == target_name
                               and obj.type == 'ARMATURE'), None)
        source_by_meta = next((obj for obj in scene_objects
                               if obj.name == source_name
                               and obj.type == 'ARMATURE'), None)
        if target_by_meta is not None:
            tgt = target_by_meta
        if source_by_meta is not None:
            src = source_by_meta

    # Human conversion keeps a converted duplicate in the same scene for
    # comparison. PMX commands should prefer the untouched source mesh when it
    # is available; otherwise the explicit guard below rejects the converted
    # result instead of mutating its normalized destination rest.
    if mesh is not None and mesh in converted:
        untouched = [obj for obj in scene_objects
                     if obj.type == 'MESH'
                     and not _human_rest_conversion_marked(obj)]
        bound_untouched = [obj for obj in untouched
                           if src is not None and any(
                               mod.type == 'ARMATURE' and mod.object is src
                               for mod in obj.modifiers)]
        selected_untouched = [obj for obj in untouched if obj.select_get()]
        mesh = (active if active in untouched else
                (max(bound_untouched, key=lambda obj: len(obj.data.vertices))
                 if bound_untouched else
                 (max(selected_untouched, key=lambda obj: len(obj.data.vertices))
                  if selected_untouched else None)))

    if src is None and len(arms) >= 2:
        tgt = tgt if tgt else arms[0]
        candidates = [arm for arm in arms if arm is not tgt]
        src = max(candidates, key=lambda arm: len(arm.data.bones))
    elif src is None and len(arms) == 1:
        if tgt is None:
            raise RuntimeError(_("mowas2.err.scene_no_target"))
        src = arms[0]

    if mesh is None and src is not None:
        bound = [obj for obj in scene_objects if obj.type == 'MESH'
                 and not _human_rest_conversion_marked(obj)
                 and any(mod.type == 'ARMATURE' and mod.object is src
                         for mod in obj.modifiers)]
        if bound:
            mesh = max(bound, key=lambda obj: len(obj.data.vertices))
    if mesh is None:
        # 已冻结/已绑定到目标的网格：找当前场景中最大的未转换 MESH。
        big = [obj for obj in scene_objects if obj.type == 'MESH'
               and not _human_rest_conversion_marked(obj)
               and len(obj.data.vertices) > 500]
        if big:
            mesh = max(big, key=lambda obj: len(obj.data.vertices))
    if mesh is None and converted:
        # Leave the converted result visible to the explicit guard in the PMX
        # entry points when no untouched comparison mesh exists.
        mesh = max(converted, key=lambda obj: len(obj.data.vertices))
    if mesh is None:
        raise RuntimeError(_("mowas2.err.scene_no_mesh"))
    root = src.parent if src and src.parent else src
    return src, tgt, mesh, root


def _object_selected_in_scene(obj, scene):
    """Read selection from *scene*'s view layer, never the active UI layer.

    ``Object.select_get()`` without a ``view_layer`` argument consults the
    current UI view layer.  That is harmless for the ordinary active-scene
    path, but it made ``resolve_scene(explicit_scene)`` choose a mesh selected
    in a different scene whenever the same object was linked to both.  An
    explicit scene must use one of its own view layers or report no selection.
    """
    if obj is None or scene is None:
        return False
    active_scene = getattr(getattr(bpy, 'context', None), 'scene', None)
    if scene is active_scene:
        try:
            return bool(obj.select_get())
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return False
    try:
        layers = list(scene.view_layers)
        if not layers:
            return False
        return bool(obj.select_get(view_layer=layers[0]))
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return False


_MMD_PIPELINE_PRESET = '__PIPELINE__'
_MMD_RECOMMENDED_PRESET = 'gem2_goh_mowas2_lossless'
_MMD_SCENE_PRESET_KEY = 'gem2_mmd_import_preset'
_MMD_SCENE_SETTINGS_KEY = 'gem2_mmd_import_settings_json'
_MMD_SCENE_PATH_KEY = 'gem2_mmd_import_preset_path'
_MMD_SCENE_SHA256_KEY = 'gem2_mmd_import_preset_sha256'
_MMD_IMPORT_FIELDS = {
    'types', 'scale', 'clean_model', 'remove_doubles',
    'import_adduv2_as_vertex_colors', 'fix_bone_order', 'fix_ik_links',
    'ik_loop_factor', 'apply_bone_fixed_axis', 'rename_bones',
    'use_underscore', 'dictionary', 'bone_disp_mode', 'use_mipmap',
    'sph_blend_factor', 'spa_blend_factor', 'log_level', 'save_log',
}
_MMD_IMPORT_DEFAULTS = {
    # Match the shared operator preset. Source seam vertices and custom normals
    # stay intact; the GEM2 exporter performs exact final-record deduplication.
    'types': ['ARMATURE', 'MESH'],
    'scale': 1.0,
    'clean_model': True,
    'remove_doubles': False,
    'import_adduv2_as_vertex_colors': False,
    'fix_bone_order': True,
    'fix_ik_links': True,
    'ik_loop_factor': 5,
    'apply_bone_fixed_axis': False,
    'rename_bones': True,
    'use_underscore': True,
    'dictionary': 'INTERNAL',
    'bone_disp_mode': 'OCTAHEDRAL',
    'use_mipmap': True,
    'sph_blend_factor': 1.0,
    'spa_blend_factor': 1.0,
    'log_level': 'INFO',
    'save_log': False,
}
_mmd_preset_item_cache = []


def _mmd_preset_directories():
    directories = []
    try:
        directories.extend(bpy.utils.preset_paths(
            os.path.join('operator', 'mmd_tools.import_model')))
    except Exception:
        pass
    scripts_dir = bpy.utils.user_resource('SCRIPTS')
    config_dir = bpy.utils.user_resource('CONFIG')
    for root in (scripts_dir, config_dir):
        if root:
            directories.append(os.path.join(
                root, 'presets', 'operator', 'mmd_tools.import_model'))
    output = []
    for value in directories:
        path = os.path.abspath(value)
        if path not in output and os.path.isdir(path):
            output.append(path)
    return output


def list_mmd_import_presets():
    output = {}
    for directory in _mmd_preset_directories():
        try:
            names = sorted(os.listdir(directory), key=str.casefold)
        except OSError:
            continue
        for filename in names:
            if filename.endswith('.py'):
                output.setdefault(filename[:-3], os.path.join(directory, filename))
    return output


_mmd_preset_numbers = globals().get('_mmd_preset_numbers', {
    _MMD_PIPELINE_PRESET: 0, _MMD_RECOMMENDED_PRESET: 1,
})


def _stable_preset_number(identity, registry, occupied):
    if identity not in registry:
        number = int.from_bytes(hashlib.sha256(identity.encode('utf-8')).digest()[:4], 'big') & 0x7fffffff
        while number in occupied:
            number = (number + 1) & 0x7fffffff
        registry[identity] = number
        occupied.add(number)
    return registry[identity]


def _mmd_import_preset_items(props, context):
    global _mmd_preset_item_cache
    paths = list_mmd_import_presets()
    ordered = []
    recommended_path = paths.get(_MMD_RECOMMENDED_PRESET)
    if recommended_path:
        ordered.append((_MMD_RECOMMENDED_PRESET,
                        _('ui.preset.lossless'), recommended_path))
    ordered.append((_MMD_PIPELINE_PRESET, _('ui.preset.defaults'),
                    _('ui.preset.defaults_desc')))
    for name, path in sorted(paths.items(), key=lambda item: item[0].casefold()):
        if name != _MMD_RECOMMENDED_PRESET:
            ordered.append((name, name, path))
    scene = _scene_for_props(props, fallback=getattr(context, 'scene', None))
    captured_name = str(scene.get(_MMD_SCENE_PRESET_KEY, '') if scene else '')
    known = {item[0] for item in ordered}
    if captured_name == 'Pipeline defaults':
        captured_name = _MMD_PIPELINE_PRESET
    if captured_name and captured_name not in known:
        ordered.append((captured_name, captured_name,
                        _('ui.preset.captured_desc')))
    occupied = set(_mmd_preset_numbers.values())
    _mmd_preset_item_cache = [
        (name, label, description, _stable_preset_number(name, _mmd_preset_numbers, occupied))
        for name, label, description in ordered]
    return _mmd_preset_item_cache


def _validate_mmd_import_settings(values):
    if not isinstance(values, dict):
        raise ValueError('MMD import settings must be a mapping')
    unknown = sorted(set(values) - _MMD_IMPORT_FIELDS)
    if unknown:
        raise ValueError('Unsupported MMD import settings: ' + ', '.join(unknown))
    settings = dict(_MMD_IMPORT_DEFAULTS)
    settings.update(values)
    types = settings.get('types')
    allowed_types = {'MESH', 'ARMATURE', 'PHYSICS', 'DISPLAY', 'MORPHS'}
    if not isinstance(types, (list, tuple, set)) or not types:
        raise ValueError('MMD import types must be a nonempty collection')
    types = sorted(set(types))
    if any(not isinstance(value, str) or value not in allowed_types
           for value in types):
        raise ValueError('MMD import types contain an unsupported value')
    settings['types'] = types
    bool_fields = {
        'clean_model', 'remove_doubles', 'import_adduv2_as_vertex_colors',
        'fix_bone_order', 'fix_ik_links', 'apply_bone_fixed_axis',
        'rename_bones', 'use_underscore', 'use_mipmap', 'save_log',
    }
    for field in bool_fields:
        if type(settings[field]) is not bool:
            raise ValueError(field + ' must be true or false')
    for field, minimum, maximum in (
            ('scale', 0.0001, 100.0),
            ('sph_blend_factor', -100.0, 100.0),
            ('spa_blend_factor', -100.0, 100.0)):
        value = settings[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) \
                or not minimum <= float(value) <= maximum:
            raise ValueError(field + ' is outside its supported range')
        settings[field] = float(value)
    loop_factor = settings['ik_loop_factor']
    if isinstance(loop_factor, bool) or not isinstance(loop_factor, int) \
            or not 1 <= loop_factor <= 100:
        raise ValueError('ik_loop_factor must be an integer from 1 to 100')
    for field in ('dictionary', 'bone_disp_mode', 'log_level'):
        value = settings[field]
        if not isinstance(value, str) or not value:
            raise ValueError(field + ' must be a nonempty identifier')
    if settings['log_level'] not in {'DEBUG', 'INFO', 'WARNING', 'ERROR'}:
        raise ValueError('Unsupported MMD import log level')
    if settings['bone_disp_mode'] not in {
            'OCTAHEDRAL', 'STICK', 'BBONE', 'ENVELOPE', 'WIRE'}:
        raise ValueError('Unsupported MMD bone display mode')
    return settings


def _validate_pipeline_mmd_invariants(settings):
    """Reject presets that irreversibly damage the GEM2 source contract."""
    problems = []
    required_types = {'MESH', 'ARMATURE'}
    if not required_types.issubset(set(settings['types'])):
        problems.append('types must include MESH and ARMATURE')
    if not settings['clean_model']:
        problems.append('clean_model must be enabled')
    if settings['remove_doubles']:
        problems.append('remove_doubles must be disabled (preserve UV/normal seams)')
    if not settings['fix_bone_order']:
        problems.append('fix_bone_order must be enabled')
    if not settings['fix_ik_links']:
        problems.append('fix_ik_links must be enabled')
    if settings['apply_bone_fixed_axis']:
        problems.append('apply_bone_fixed_axis must be disabled')
    if not settings['rename_bones']:
        problems.append('rename_bones must be enabled')
    if not settings['use_underscore']:
        problems.append('use_underscore must be enabled (Arm_L/Leg_L contract)')
    if settings['dictionary'] != 'INTERNAL':
        problems.append("dictionary must be 'INTERNAL'")
    if problems:
        raise ValueError(
            'Selected MMD preset is incompatible with the GEM2 pipeline: '
            + '; '.join(problems)
            + '. Select GEM2 GOH + MOWAS2 Lossless.')
    return settings


def _parse_mmd_import_preset(path):
    with open(path, 'rb') as handle:
        raw = handle.read(64 * 1024 + 1)
    if len(raw) > 64 * 1024:
        raise ValueError('MMD import preset is unexpectedly large')
    try:
        tree = ast.parse(raw.decode('utf-8-sig'), filename=path, mode='exec')
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise ValueError('Invalid MMD import preset: ' + path) from exc
    if sum(1 for _ in ast.walk(tree)) > 500:
        raise ValueError('MMD import preset is too complex')
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not (isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == 'op'):
            continue
        if target.attr not in _MMD_IMPORT_FIELDS:
            raise ValueError('Unsupported MMD preset property: ' + target.attr)
        try:
            values[target.attr] = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError) as exc:
            raise ValueError('MMD preset property is not a literal: '
                             + target.attr) from exc
    if not values:
        raise ValueError('MMD import preset has no supported settings')
    return _validate_mmd_import_settings(values), raw


def mmd_import_preset_snapshot(preset_name):
    preset_name = str(preset_name or _MMD_PIPELINE_PRESET)
    if preset_name in (_MMD_PIPELINE_PRESET, 'Pipeline defaults'):
        settings = _validate_mmd_import_settings(_MMD_IMPORT_DEFAULTS)
        return {
            'preset': 'Pipeline defaults', 'preset_path': '',
            'preset_sha256': '', 'settings': settings,
        }
    path = list_mmd_import_presets().get(preset_name)
    if not path:
        raise FileNotFoundError('MMD import preset not found: ' + preset_name)
    settings, raw = _parse_mmd_import_preset(path)
    return {
        'preset': preset_name, 'preset_path': path,
        'preset_sha256': hashlib.sha256(raw).hexdigest(),
        'settings': settings,
    }


def _normalized_mmd_preset_name(value):
    value = str(value or _MMD_PIPELINE_PRESET)
    return 'Pipeline defaults' if value == _MMD_PIPELINE_PRESET else value


def _validated_mmd_import_snapshot(value):
    if not isinstance(value, dict):
        raise ValueError('MMD import snapshot must be a mapping')
    preset = _normalized_mmd_preset_name(value.get('preset'))
    preset_path = str(value.get('preset_path') or '')
    preset_sha256 = str(value.get('preset_sha256') or '')
    if preset_sha256 and (len(preset_sha256) != 64
                          or any(ch not in '0123456789abcdefABCDEF'
                                 for ch in preset_sha256)):
        raise ValueError('MMD import preset SHA-256 is invalid')
    return {
        'preset': preset,
        'preset_path': preset_path,
        'preset_sha256': preset_sha256.casefold(),
        'settings': _validate_mmd_import_settings(value.get('settings')),
    }


def _store_mmd_import_snapshot(scene, snapshot):
    snapshot = _validated_mmd_import_snapshot(snapshot)
    scene[_MMD_SCENE_PRESET_KEY] = snapshot['preset']
    scene[_MMD_SCENE_PATH_KEY] = snapshot['preset_path']
    scene[_MMD_SCENE_SHA256_KEY] = snapshot['preset_sha256']
    scene[_MMD_SCENE_SETTINGS_KEY] = json.dumps(
        snapshot['settings'], ensure_ascii=False, sort_keys=True)
    return snapshot


def _stored_mmd_import_snapshot(scene):
    stored = scene.get(_MMD_SCENE_SETTINGS_KEY, '')
    if not stored:
        return None
    try:
        settings = json.loads(stored)
        return _validated_mmd_import_snapshot({
            'preset': scene.get(_MMD_SCENE_PRESET_KEY, 'Pipeline defaults'),
            'preset_path': scene.get(_MMD_SCENE_PATH_KEY, ''),
            'preset_sha256': scene.get(_MMD_SCENE_SHA256_KEY, ''),
            'settings': settings,
        })
    except (TypeError, ValueError):
        return None


def _effective_mmd_import_snapshot(scene, props=None, *, preset_name=None,
                                   refresh=False, readonly=False):
    global _mowas2_settings_restore_depth
    props = props or getattr(scene, 'mowas2_props', None)
    selected = _normalized_mmd_preset_name(
        preset_name if preset_name is not None else
        getattr(props, 'mmd_import_preset', _MMD_PIPELINE_PRESET))
    stored = _stored_mmd_import_snapshot(scene)
    if stored is not None:
        try:
            _validate_pipeline_mmd_invariants(stored['settings'])
        except ValueError:
            stored = None
    snapshot = stored
    warning = ''
    if refresh or stored is None or stored['preset'] != selected:
        try:
            candidate = mmd_import_preset_snapshot(selected)
            _validate_pipeline_mmd_invariants(candidate['settings'])
            snapshot = candidate
        except (OSError, TypeError, ValueError) as exc:
            snapshot = stored or mmd_import_preset_snapshot(_MMD_PIPELINE_PRESET)
            warning = _('ui.preset.fallback', name=selected,
                        active=snapshot['preset'], error=str(exc))
    if readonly:
        return snapshot
    if snapshot is not stored:
        _store_mmd_import_snapshot(scene, snapshot)
    if warning or refresh or preset_name is not None or snapshot is not stored:
        if props is not None:
            identifier = (_MMD_PIPELINE_PRESET if snapshot['preset'] == 'Pipeline defaults'
                          else snapshot['preset'])
            _mowas2_settings_restore_depth += 1
            try:
                if props.mmd_import_preset != identifier:
                    props.mmd_import_preset = identifier
                props.mmd_preset_warning = warning
            finally:
                _mowas2_settings_restore_depth -= 1
        if warning:
            print('[MOWAS2] WARNING:', warning)
    return snapshot


def _normalized_pmx_path(value):
    """Return an absolute PMX path that works for Blender ``//`` paths."""
    if not value:
        return ''
    try:
        raw = os.path.expandvars(os.path.expanduser(str(value).strip()))
        if not raw:
            return ''
        return os.path.abspath(bpy.path.abspath(raw))
    except (AttributeError, OSError, TypeError, ValueError):
        return ''


def _pmx_belongs_to_source(pmx_path, src=None, mesh=None, root=None):
    """True when this PMX is the current source, not a leftover panel file."""
    path = _normalized_pmx_path(pmx_path)
    if not path:
        return False
    path_key = os.path.normcase(path)
    stem = os.path.splitext(os.path.basename(path))[0].casefold()
    for obj in (src, mesh, root):
        if obj is None:
            continue
        for key in ('gem2_pmx_path', 'mowas2_pmx_path'):
            try:
                stored = _normalized_pmx_path(obj.get(key))
            except (AttributeError, ReferenceError, RuntimeError):
                stored = ''
            if stored and os.path.normcase(stored) == path_key:
                return True
        name = str(getattr(obj, 'name', '') or '').casefold()
        if stem and name and (stem in name or name in stem):
            return True
    return False


def _resolve_source_pmx_path(mesh=None, src=None, explicit=None):
    """Resolve the PMX that belongs to the current scene source.

    The panel path is often a remembered setting from a previous model.
    Never return that leftover file just because it still exists on disk.
    """
    scene_paths = []
    seen = set()
    for obj in (src, mesh):
        if obj is None:
            continue
        for key in ('gem2_pmx_path', 'mowas2_pmx_path'):
            try:
                path = _normalized_pmx_path(obj.get(key))
            except (AttributeError, ReferenceError, RuntimeError):
                path = ''
            if not path or not os.path.isfile(path):
                continue
            mark = os.path.normcase(path)
            if mark in seen:
                continue
            seen.add(mark)
            scene_paths.append(path)
    explicit_path = _normalized_pmx_path(explicit)
    for path in scene_paths:
        if _pmx_belongs_to_source(path, src, mesh):
            if (explicit_path and os.path.isfile(explicit_path)
                    and os.path.normcase(explicit_path)
                    != os.path.normcase(path)):
                print('[pmx] ignore stale panel path %s; keep scene source %s'
                      % (os.path.basename(explicit_path),
                         os.path.basename(path)))
            return path
    if (explicit_path and os.path.isfile(explicit_path)
            and _pmx_belongs_to_source(explicit_path, src, mesh)):
        return explicit_path
    if scene_paths:
        return scene_paths[0]
    if explicit_path and os.path.isfile(explicit_path) and src is None and mesh is None:
        return explicit_path
    if explicit_path and os.path.isfile(explicit_path):
        print('[pmx] refuse panel path %s for source %s'
              % (os.path.basename(explicit_path),
                 getattr(src, 'name', None) or getattr(mesh, 'name', '?')))
    return ''


def import_pmx(filepath, types=None, preset_name=None, preset_settings=None,
               preset_path='', preset_sha256='', require_new_objects=False):
    """步骤1：按已验证的 MMD Tools 预设导入 PMX。返回 (arm_obj, mesh_obj)。"""
    scene = bpy.context.scene
    if preset_settings is None:
        snapshot = _effective_mmd_import_snapshot(scene, preset_name=preset_name)
    else:
        snapshot = _validated_mmd_import_snapshot({
            'preset': preset_name or 'Captured settings',
            'preset_path': preset_path,
            'preset_sha256': preset_sha256,
            'settings': preset_settings,
        })
    settings = dict(snapshot['settings'])
    if types is not None:
        settings['types'] = sorted(set(types))
    snapshot['settings'] = _validate_pipeline_mmd_invariants(
        _validate_mmd_import_settings(settings))
    snapshot = _store_mmd_import_snapshot(scene, snapshot)
    settings = snapshot['settings']
    operator_settings = dict(settings)
    operator_settings['types'] = set(operator_settings['types'])
    operator_settings['filepath'] = filepath
    before = set(bpy.data.objects)
    bpy.ops.mmd_tools.import_model(**operator_settings)
    new_objects = [obj for obj in bpy.data.objects
                   if obj not in before and _scene_contains(scene, obj)]
    arms = [obj for obj in new_objects if obj.type == 'ARMATURE']
    if not arms and not require_new_objects:
        arms = [obj for obj in scene.objects if obj.type == 'ARMATURE']
    arm = max(arms, key=lambda a: len(a.data.bones)) if arms else None
    meshes = [obj for obj in new_objects if obj.type == 'MESH'
              and len(obj.data.vertices) > 500]
    if not meshes and not require_new_objects:
        meshes = [obj for obj in scene.objects if obj.type == 'MESH'
                  and len(obj.data.vertices) > 500]
    mesh = max(meshes, key=lambda o: len(o.data.vertices)) if meshes else None
    if arm is None or mesh is None:
        raise RuntimeError(_("mowas2.err.pmx_objects_missing",
                             file=os.path.basename(filepath)))
    if require_new_objects:
        # MMD Tools can report FINISHED after catching an import exception.
        # A reimport must not mistake existing objects or a half-imported rig
        # for a successful replacement, or change their PMX provenance.
        existing_data = {obj.data for obj in before if obj.data is not None}
        if (not len(arm.data.bones) or not len(mesh.data.polygons)
                or arm.data in existing_data or mesh.data in existing_data):
            raise RuntimeError('PMX reimport did not create a complete new source')
    from .source_attachment_weights import normalize_kk_bone_identities
    normalize_kk_bone_identities(
        arm, [obj for obj in new_objects if obj.type == 'MESH'])
    resolved_path = _normalized_pmx_path(filepath)
    if resolved_path:
        # Keep a scene-local fallback for full export/re-alignment after a
        # remembered panel setting or relative path has become stale.
        arm['gem2_pmx_path'] = resolved_path
        mesh['gem2_pmx_path'] = resolved_path
        try:
            from .source_materials import capture_blender_provenance
            provenance = capture_blender_provenance(mesh, arm, resolved_path)
            if provenance.get('captured'):
                print('[pmx-materials] captured exact source indices:',
                      provenance['captured'])
            else:
                print('[pmx-materials] provenance disabled:',
                      provenance.get('reason', 'unknown mismatch'))
        except (OSError, ValueError) as exc:
            # Provenance is auxiliary. A valid MMD Tools import must remain
            # usable when an unusual PMX layout cannot be verified exactly.
            print('[pmx-materials] provenance unavailable:', exc)
        # Workbench's external normals and opt-in colour preview are separate
        # from the lossless geometry preset. Both require finalized provenance;
        # ordinary PMX imports and existing scenes are not retrofitted.
        try:
            from .kkwb_normals import process_workbench_materials
            process_workbench_materials(mesh, arm, resolved_path, scene=scene)
        except Exception as exc:
            # Optional sidecar assets must never invalidate a valid PMX import.
            print('[kkwb-materials] auxiliary material import unavailable:', exc)
    return arm, mesh


def _legacy_pose_is_identity(tgt):
    identity = Matrix.Identity(4)
    for pose_bone in tgt.pose.bones:
        delta = max(abs(float(pose_bone.matrix_basis[row][column]
                          - identity[row][column]))
                    for row in range(4) for column in range(4))
        if delta > 1.0e-5:
            raise RuntimeError(
                'Cannot rebuild PMX rest while target is posed: ' + tgt.name)


def _legacy_rest_from_raw_metadata(tgt):
    """Restore the historical PMX display rest from retained MDL data.

    Some files were opened with the short-lived normalized human display
    implementation. Their raw matrices are still intact, so reconstruct the
    exact old ``mdl_io`` edit-bone state before applying the legacy Y mirror.
    """
    raw_value = tgt.get('gem2_world_mats')
    parent_value = tgt.get('gem2_parents')
    if not raw_value or not parent_value:
        raise RuntimeError(
            'Cannot restore legacy PMX rest without raw MDL metadata: '
            + tgt.name)
    try:
        decoded_matrices = json.loads(raw_value)
        parents = json.loads(parent_value)
        if not isinstance(decoded_matrices, dict) or not isinstance(parents, dict):
            raise TypeError('raw MDL metadata is not a bone mapping')
        raw_matrices = {name: Matrix(value)
                        for name, value in decoded_matrices.items()}
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            'Invalid raw MDL metadata on target: ' + tgt.name) from exc

    edit_names = {bone.name for bone in tgt.data.bones}
    raw_names = set(raw_matrices)
    if edit_names != raw_names:
        missing = sorted(raw_names - edit_names)
        extra = sorted(edit_names - raw_names)
        raise RuntimeError(
            'Target bones do not match retained MDL metadata (%s; %s): %s'
            % ('missing=' + ','.join(missing) if missing else 'no missing',
               'extra=' + ','.join(extra) if extra else 'no extra', tgt.name))
    unknown_parent_keys = set(parents) - raw_names
    missing_parent_keys = raw_names - set(parents)
    if unknown_parent_keys or missing_parent_keys:
        details = []
        if missing_parent_keys:
            details.append('missing=' + ','.join(sorted(missing_parent_keys)))
        if unknown_parent_keys:
            details.append('unknown=' + ','.join(sorted(unknown_parent_keys)))
        raise RuntimeError(
            'Raw MDL parent map does not cover target bones (%s): %s'
            % (';'.join(details), tgt.name))
    for name, parent_name in parents.items():
        if parent_name and parent_name not in raw_names:
            raise RuntimeError(
                'Raw MDL parent is missing for %s: %s' % (name, parent_name))

    if getattr(tgt, 'mode', 'OBJECT') != 'OBJECT':
        raise RuntimeError(
            'Cannot rebuild PMX rest outside Object mode: ' + tgt.name)
    _legacy_pose_is_identity(tgt)
    previous_active = bpy.context.view_layer.objects.active
    previous_selected = list(bpy.context.selected_objects)
    rest_module = _human_rest_module()
    try:
        for obj in previous_selected:
            obj.select_set(False)
        tgt.select_set(True)
        bpy.context.view_layer.objects.active = tgt
        rest_module._mode_set_for_armature(tgt, 'EDIT')
        try:
            edit_bones = tgt.data.edit_bones
            for edit_bone in edit_bones:
                edit_bone.use_connect = False
                edit_bone.parent = None
            for name, matrix in raw_matrices.items():
                edit_bones[name].matrix = matrix
            for name, parent_name in parents.items():
                if parent_name and parent_name != name:
                    edit_bones[name].parent = edit_bones[parent_name]
                    edit_bones[name].use_connect = False
            # Match mdl_io.build_armature(preserve_rest_matrix=False) exactly.
            for edit_bone in edit_bones:
                if edit_bone.children:
                    edit_bone.tail = list(edit_bone.children)[0].head.copy()
                else:
                    x_axis = edit_bone.matrix.col[0].xyz
                    if x_axis.length < 0.001:
                        x_axis = Vector((1.0, 0.0, 0.0))
                    edit_bone.tail = (edit_bone.head
                                      + x_axis.normalized() * 0.2)
            mirror = Matrix.Diagonal((1.0, -1.0, 1.0, 1.0))
            for edit_bone in edit_bones:
                edit_bone.matrix = mirror @ edit_bone.matrix
        finally:
            rest_module._mode_set_for_armature(tgt, 'OBJECT')
        bpy.context.view_layer.update()
    finally:
        try:
            if tgt.mode != 'OBJECT':
                rest_module._mode_set_for_armature(tgt, 'OBJECT')
        except (AttributeError, RuntimeError):
            pass
        for obj in list(bpy.context.selected_objects):
            try:
                obj.select_set(False)
            except (ReferenceError, RuntimeError):
                pass
        for obj in previous_selected:
            try:
                if bpy.context.scene.objects.get(obj.name) is not None:
                    obj.select_set(True)
            except (AttributeError, ReferenceError, RuntimeError):
                pass
        try:
            bpy.context.view_layer.objects.active = (
                previous_active if previous_active is not None
                and bpy.context.scene.objects.get(previous_active.name) is not None
                else None)
        except (AttributeError, ReferenceError, RuntimeError):
            bpy.context.view_layer.objects.active = None


def _legacy_mirror_current_rest(tgt):
    """Apply the original uniform Y mirror to a fresh target."""
    if getattr(tgt, 'mode', 'OBJECT') != 'OBJECT':
        raise RuntimeError(
            'Cannot rebuild PMX rest outside Object mode: ' + tgt.name)
    _legacy_pose_is_identity(tgt)
    previous_active = bpy.context.view_layer.objects.active
    previous_selected = list(bpy.context.selected_objects)
    rest_module = _human_rest_module()
    mirror = Matrix.Diagonal((1.0, -1.0, 1.0, 1.0))
    try:
        for obj in previous_selected:
            obj.select_set(False)
        tgt.select_set(True)
        bpy.context.view_layer.objects.active = tgt
        rest_module._mode_set_for_armature(tgt, 'EDIT')
        try:
            for edit_bone in tgt.data.edit_bones:
                edit_bone.matrix = mirror @ edit_bone.matrix
        finally:
            rest_module._mode_set_for_armature(tgt, 'OBJECT')
        bpy.context.view_layer.update()
    finally:
        try:
            if tgt.mode != 'OBJECT':
                rest_module._mode_set_for_armature(tgt, 'OBJECT')
        except (AttributeError, RuntimeError):
            pass
        for obj in list(bpy.context.selected_objects):
            try:
                obj.select_set(False)
            except (ReferenceError, RuntimeError):
                pass
        for obj in previous_selected:
            try:
                if bpy.context.scene.objects.get(obj.name) is not None:
                    obj.select_set(True)
            except (AttributeError, ReferenceError, RuntimeError):
                pass
        try:
            bpy.context.view_layer.objects.active = (
                previous_active if previous_active is not None
                and bpy.context.scene.objects.get(previous_active.name) is not None
                else None)
        except (AttributeError, ReferenceError, RuntimeError):
            bpy.context.view_layer.objects.active = None


def rebuild_frame0_rest(tgt):
    """Restore the historical PMX/GFA frame-0 rest convention.

    This is deliberately the legacy path: ``mdl_io`` creates raw MDL bones,
    tails are aimed at their first child, and one uniform Y mirror is applied.
    Human rest conversion uses ``rebuild_human_display_rest`` instead; the two
    display conventions are not interchangeable for PMX alignment/GFA. A
    human-only target marker is rejected here rather than silently remirrored.
    """
    # Only a target carrying both the human marker and the legacy marker is
    # treated as a transiently polluted PMX target. A human-only marker is an
    # intentional normalized display contract and must never be remirrored.
    if (not tgt.get('gem2_human_rest_display_rest')
            and tgt.get('gem2_frame0_rest_mode') == 'human_normalized'):
        raise RuntimeError(
            'Target has an unstable human rest mode marker without the stable '
            'display marker; refusing to mirror it: ' + tgt.name)
    if tgt.get('gem2_human_rest_display_rest'):
        if not tgt.get('mowas2_frame0_rest'):
            raise RuntimeError(
                'Target is an intentional human normalized-rest rig; refusing '
                'to replace it with the legacy PMX display: ' + tgt.name)
        _legacy_rest_from_raw_metadata(tgt)
        for key in ('gem2_human_rest_display_rest',
                    'gem2_human_rest_display_version',
                    'gem2_human_rest_raw_rest',
                    'gem2_frame0_rest_mode'):
            try:
                del tgt[key]
            except KeyError:
                pass
    elif tgt.get('mowas2_frame0_rest'):
        return {'legacy': True, 'reused': True, 'bones': len(tgt.data.bones)}
    elif tgt.get('gem2_frame0_rest_mode'):
        raise RuntimeError(
            'Target has an unstable rest mode marker without a stable display '
            'marker; refusing to mirror it: ' + tgt.name)
    else:
        _legacy_mirror_current_rest(tgt)
    tgt['mowas2_frame0_rest'] = True
    print('[frame0] target rest rebuilt (legacy Y-mirror):', tgt.name)
    return {'legacy': True, 'reused': False, 'bones': len(tgt.data.bones)}


def rebuild_human_display_rest(tgt, mark_raw=False):
    """Opt-in normalized display rest for the dedicated human converter."""
    rest = _human_rest_module()
    graph = rest.graph_from_armature(tgt)
    report = rest.apply_human_display_rest(tgt, graph, mark_raw=mark_raw)
    print('[human] target rest rebuilt from normalized MDL:',
          tgt.name, 'max_delta=', report.get('max_delta', 0.0))
    return report


def _ensure_legacy_frame0_rest(tgt):
    """Make a PMX pipeline target use the historical display convention."""
    if tgt is None:
        return None
    if (tgt.get('gem2_human_rest_display_rest')
            or tgt.get('gem2_frame0_rest_mode')
            or not tgt.get('mowas2_frame0_rest')):
        return rebuild_frame0_rest(tgt)
    return {'legacy': True, 'reused': True, 'bones': len(tgt.data.bones)}


def build_target_from_mdl(mdl_path, name='skin_Armature',
                          preserve_rest_matrix=False, rebuild_display=False):
    """Build a target with an explicit legacy or human display convention.

    ``rebuild_display=False`` is the PMX/GFA-compatible default and applies
    the historical uniform Y mirror.  Human rest conversion passes
    ``preserve_rest_matrix=True, rebuild_display=True`` to opt into normalized
    Blender display frames while raw MDL metadata remains authoritative.
    """
    from . import mdl_io
    from .mdl_resources import read_resource_text
    content = read_resource_text(mdl_path)
    root_bones, mesh_parent_name = mdl_io.parse_mdl(content)
    tgt = mdl_io.build_armature(
        'skin', root_bones, mesh_parent_name, mdl_path,
        preserve_rest_matrix=preserve_rest_matrix)
    tgt.name = name
    if rebuild_display:
        rebuild_human_display_rest(tgt, mark_raw=True)
    else:
        rebuild_frame0_rest(tgt)
    tgt.select_set(True)
    bpy.context.view_layer.objects.active = tgt
    return tgt


def _human_rest_module():
    from . import human_rest_convert
    return human_rest_convert


def _human_rest_same_object(left, right):
    if left is right:
        return True
    if left is None or right is None:
        return False
    try:
        return int(left.as_pointer()) == int(right.as_pointer())
    except (AttributeError, TypeError, ValueError, ReferenceError):
        return False


def _human_rest_conversion_marked(obj):
    """Treat even an empty/corrupt conversion record as a guarded result."""
    try:
        return obj is not None and obj.get('gem2_human_rest_conversion') is not None
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _human_rest_path(value):
    if not value:
        return ''
    return os.path.normcase(os.path.abspath(bpy.path.abspath(str(value))))


def _human_rest_armature_path(armature):
    return _human_rest_path(armature.get('gem2_mdl_path') if armature else '')


def _human_rest_unique_name(base):
    if bpy.data.objects.get(base) is None:
        return base
    index = 1
    while bpy.data.objects.get('%s.%03d' % (base, index)) is not None:
        index += 1
    return '%s.%03d' % (base, index)


def _human_rest_mesh_candidates(scene, source_armature=None):
    candidates = []
    for obj in scene.objects:
        if obj.type != 'MESH' or not obj.vertex_groups:
            continue
        arm_mods = [modifier for modifier in obj.modifiers
                    if modifier.type == 'ARMATURE' and modifier.object]
        if source_armature is not None:
            if any(_human_rest_same_object(modifier.object, source_armature)
                   for modifier in arm_mods):
                candidates.append(obj)
        elif arm_mods:
            candidates.append(obj)
    return sorted(candidates, key=lambda obj: (-len(obj.data.vertices), obj.name.casefold()))


def _human_rest_convert_available(context):
    try:
        scene = context.scene
        props = getattr(scene, 'mowas2_props', None)
        path = _human_rest_path(getattr(props, 'mdl_path', ''))
        if not path or not os.path.isfile(path):
            return False
        active = getattr(context.view_layer.objects, 'active', None)
        mesh_hint = active if active is not None and active.type == 'MESH' else None
        if mesh_hint is not None:
            armature_modifiers = [modifier for modifier in mesh_hint.modifiers
                                  if modifier.type == 'ARMATURE'
                                  and modifier.object]
            if len(armature_modifiers) != 1:
                return False
        source = _human_rest_find_source(scene, mesh_hint)
        human_rest = _human_rest_module()
        if (source.mode != 'OBJECT'
                or not human_rest._pose_is_identity(source)):
            return False
        meshes = _human_rest_find_meshes(scene, source, active=active)
        if any(mesh.mode != 'OBJECT' or mesh.data.users > 1
               or sum(1 for modifier in mesh.modifiers
                      if modifier.type == 'ARMATURE') != 1
               for mesh in meshes):
            return False
        return True
    except Exception:
        # Blender calls poll while contexts and partially-registered scene
        # properties are changing; an unavailable button is safer than a UI
        # exception or an implicit all-mesh conversion.
        return False


def _human_rest_export_available(context):
    try:
        mesh = _human_rest_converted_mesh(context.scene)
        _human_rest_target_for_mesh(context.scene, mesh)
        return True
    except Exception:
        return False


def _human_rest_find_source(scene, mesh=None, explicit_name=''):
    if explicit_name:
        source = next((obj for obj in scene.objects
                       if obj.name == explicit_name), None)
        if source is None or source.type != 'ARMATURE':
            raise RuntimeError('Human rest source armature not found: ' + explicit_name)
        return source
    if mesh is not None:
        targets = [modifier.object for modifier in mesh.modifiers
                   if modifier.type == 'ARMATURE' and modifier.object
                   and modifier.object.type == 'ARMATURE']
        unique = []
        for target in targets:
            if not any(_human_rest_same_object(target, item)
                       for item in unique):
                unique.append(target)
        if len(unique) == 1:
            return unique[0]
        metadata = _human_rest_conversion_metadata(mesh)
        previous_destination = metadata.get('destination_armature', '')
        if previous_destination:
            tagged = next((obj for obj in scene.objects
                           if obj.name == previous_destination
                           and obj.type == 'ARMATURE'
                           and obj.get('gem2_world_mats')), None)
            if tagged is not None and not unique:
                return tagged
            if tagged is not None and any(
                    _human_rest_same_object(tagged, item) for item in unique):
                return tagged
        if len(unique) > 1:
            tagged = [arm for arm in unique if arm.get('gem2_world_mats')]
            if len(tagged) == 1:
                return tagged[0]
            raise RuntimeError('Mesh has multiple possible source armatures')
    selected = [obj for obj in scene.objects
                if obj.type == 'ARMATURE' and obj.select_get()]
    tagged = [obj for obj in selected if obj.get('gem2_world_mats')]
    if len(tagged) == 1:
        return tagged[0]
    tagged = [obj for obj in scene.objects
              if obj.type == 'ARMATURE' and obj.get('gem2_world_mats')]
    if len(tagged) == 1:
        return tagged[0]
    raise RuntimeError('Select a GEM2 human mesh or source armature')


def _human_rest_mesh_bound_to(mesh, armature):
    return any(modifier.type == 'ARMATURE'
               and _human_rest_same_object(modifier.object, armature)
               for modifier in mesh.modifiers)


def _human_rest_find_meshes(scene, source_armature, explicit_name='', active=None):
    if explicit_name:
        mesh = next((obj for obj in scene.objects
                     if obj.name == explicit_name), None)
        if mesh is None or mesh.type != 'MESH':
            raise RuntimeError('Human rest mesh not found: ' + explicit_name)
        if not _human_rest_mesh_bound_to(mesh, source_armature):
            raise RuntimeError(
                'Human rest mesh is not bound to the selected source armature: '
                + explicit_name)
        return [mesh]
    if active is not None and active.type == 'MESH':
        if _human_rest_mesh_bound_to(active, source_armature):
            return [active]
    selected = [obj for obj in scene.objects
                if obj.type == 'MESH' and obj.select_get()
                and _human_rest_mesh_bound_to(obj, source_armature)]
    if selected:
        return sorted(selected, key=lambda obj: obj.name.casefold())
    meshes = _human_rest_mesh_candidates(scene, source_armature)
    if not meshes:
        raise RuntimeError('No mesh bound to the selected source armature')
    if len(meshes) > 1:
        raise RuntimeError(
            'Select one or more human meshes bound to the source armature')
    return meshes


def _human_rest_target_usable(armature):
    """Accept raw rigs and repairable native legacy human targets."""
    if armature is None or armature.type != 'ARMATURE':
        return False
    # A legacy marker without raw MDL data is a pure PMX display rig and cannot
    # be repaired safely. Native human .blend files may retain the marker while
    # keeping the complete raw contract; the conversion path rebuilds them.
    if (armature.get('mowas2_frame0_rest')
            and not armature.get('gem2_human_rest_display_rest')):
        from . import human_rest_convert
        return human_rest_convert.has_raw_mdl_contract(armature)
    return True


def _human_rest_find_target(scene, mdl_path, source_armature):
    expected = _human_rest_path(mdl_path)
    candidates = [obj for obj in scene.objects
                  if obj.type == 'ARMATURE'
                  and not _human_rest_same_object(obj, source_armature)
                  and obj.get('gem2_world_mats')
                  and _human_rest_target_usable(obj)
                  and _human_rest_armature_path(obj) == expected]
    if not candidates:
        return None
    selected = [obj for obj in candidates if obj.select_get()]
    return (selected[0] if selected else
            sorted(candidates, key=lambda obj: obj.name.casefold())[0])


def _human_rest_duplicate_mesh(mesh, scene):
    data = mesh.data.copy()
    duplicate = mesh.copy()
    duplicate.data = data
    duplicate.name = _human_rest_unique_name(mesh.name + '_converted')
    scene.collection.objects.link(duplicate)
    duplicate.matrix_world = mesh.matrix_world.copy()
    duplicate.select_set(False)
    return duplicate


def _human_rest_restore_selection(scene, selected, active):
    try:
        for obj in scene.objects:
            obj.select_set(False)
        for obj in selected:
            if scene.objects.get(obj.name) is not None:
                obj.select_set(True)
        if active is not None and scene.objects.get(active.name) is not None:
            bpy.context.view_layer.objects.active = active
        else:
            bpy.context.view_layer.objects.active = None
    except (AttributeError, ReferenceError, RuntimeError):
        pass


def convert_human_rest_scene(scene, mdl_path, mesh_name='',
                             source_armature_name='', target_armature_name='',
                             duplicate_mesh=False, exact_reverse=True):
    """Convert imported GEM2 human meshes without invoking the PMX pipeline."""
    # This path creates armatures through Blender's edit-mode operators and
    # updates the active view layer while transferring the mesh.  Accepting a
    # non-active Scene here is unsafe: ``build_target_from_mdl`` would link the
    # new armature to the active collection, while selection/mode operations
    # would still address the active scene.  Refuse that ambiguous call early
    # instead of silently mixing two scenes.
    if scene is None or scene is not bpy.context.scene:
        raise RuntimeError(
            _("mowas2.err.active_scene_required"))
    if not mdl_path or not os.path.isfile(bpy.path.abspath(str(mdl_path))):
        raise RuntimeError('Destination human MDL not found: ' + str(mdl_path))
    original_active = bpy.context.view_layer.objects.active
    original_selected = [obj for obj in scene.objects if obj.select_get()]
    active = original_active
    mesh_hint = (next((obj for obj in scene.objects if obj.name == mesh_name), None)
                 if mesh_name else
                 (active if active and active.type == 'MESH'
                  and scene.objects.get(active.name) is not None else None))
    source = _human_rest_find_source(scene, mesh_hint, source_armature_name)
    meshes = _human_rest_find_meshes(scene, source, mesh_name, active=active)
    destination_path = _human_rest_path(mdl_path)
    source_path = _human_rest_armature_path(source)
    if source_path and destination_path == source_path:
        raise RuntimeError(
            'Mesh is already bound to the destination armature: ' + source.name)
    for mesh in meshes:
        metadata = _human_rest_conversion_metadata(mesh)
        if (_human_rest_path(metadata.get('destination_mdl', ''))
                == destination_path
                and metadata.get('destination_armature') == source.name):
            raise RuntimeError(
                'Mesh is already in the destination rest space: ' + mesh.name)
    module = _human_rest_module()
    # A legacy PMX target is a different display contract. Do not silently
    # rewrite it when a user invokes the human converter on the wrong scene.
    module._assert_human_display_source(source, 'Source armature')
    # Imported PLY coordinates are already in normalized model space. Repair
    # raw source bones from metadata before any mesh math so Pose Mode and the
    # affine transfer use the same rest frame.
    source_graph = module.graph_from_armature(source)
    target = None
    created_target = False
    if target_armature_name:
        target = next((obj for obj in scene.objects
                       if obj.name == target_armature_name), None)
        if target is None or target.type != 'ARMATURE':
            raise RuntimeError('Human rest target armature not found: ' + target_armature_name)
        if _human_rest_same_object(target, source):
            raise RuntimeError('Human rest source and target armatures must differ')
        if not _human_rest_target_usable(target):
            raise RuntimeError(
                'Target armature uses a frame-0 display rest; build a raw-rest target')
        target_path = _human_rest_armature_path(target)
        if target_path != _human_rest_path(mdl_path):
            raise RuntimeError(
                'Target armature MDL does not match destination: ' + target.name)
    else:
        target = _human_rest_find_target(scene, mdl_path, source)
    if target is None:
        target = build_target_from_mdl(
            bpy.path.abspath(str(mdl_path)),
            name=_human_rest_unique_name('skin_Armature'),
            preserve_rest_matrix=True,
            rebuild_display=True)
        target['gem2_human_rest_raw_rest'] = True
        created_target = True

    # Existing targets may have been built by the old project-then-mirror
    # implementation.  Rebuild from raw MDL data every time; the helper is
    # idempotent and never overwrites gem2_world_mats.
    target_graph = module.graph_from_armature(target)
    source_display_report = module.apply_human_display_rest(
        source, source_graph)
    target_display_report = module.apply_human_display_rest(
        target, target_graph, mark_raw=True)
    target['gem2_human_rest_raw_rest'] = True

    converted_meshes = []
    originals = []
    try:
        for mesh in meshes:
            if duplicate_mesh:
                duplicate = _human_rest_duplicate_mesh(mesh, scene)
                converted_meshes.append(duplicate)
                originals.append(duplicate)
            else:
                converted_meshes.append(mesh)
        route = _infer_export_route(str(mdl_path))
        preferred_order = (module.skin_order_for_route(route)
                           if route in {'GOH', 'MOWAS2'} else None)
        report = module.convert_meshes(
            converted_meshes, source, target,
            source_graph=source_graph,
            destination_graph=target_graph,
            preferred_skin_order=preferred_order,
            exact_reverse=exact_reverse,
            _prepare_display=False)
        report.update({
            'source_display_max_delta': source_display_report.get('max_delta', 0.0),
            'destination_display_max_delta': target_display_report.get('max_delta', 0.0),
        })
    except Exception:
        if created_target and target is not None:
            try:
                data = target.data
                bpy.data.objects.remove(target, do_unlink=True)
                if data.users == 0:
                    bpy.data.armatures.remove(data)
            except (ReferenceError, RuntimeError):
                pass
        for duplicate in originals:
            try:
                data = duplicate.data
                bpy.data.objects.remove(duplicate, do_unlink=True)
                if data.users == 0:
                    bpy.data.meshes.remove(data)
            except (ReferenceError, RuntimeError):
                pass
        _human_rest_restore_selection(scene, original_selected, original_active)
        raise

    for obj in scene.objects:
        obj.select_set(False)
    for mesh in converted_meshes:
        mesh.select_set(True)
    bpy.context.view_layer.objects.active = converted_meshes[0]
    try:
        scene.mowas2_props.mdl_path = bpy.path.abspath(str(mdl_path))
        inferred = _infer_export_route(mdl_path)
        if inferred != 'CUSTOM':
            scene.mowas2_props.export_route = inferred
    except (AttributeError, RuntimeError):
        pass
    report.update({
        'source_armature': source.name,
        'destination_armature': target.name,
        'mesh_names': [mesh.name for mesh in converted_meshes],
        'duplicated': bool(duplicate_mesh),
    })
    return report


def _ensure_bundled_target_variant(src, tgt, mesh, root, pmx_path=None,
                                    force_short=False, force_long=False,
                                    allow_frozen_rebuild=True):
    """Optional helper to swap the two bundled GOH rests.

    Custom targets are kept verbatim. Export callers disable frozen rebuilds;
    only an explicit alignment request may replace a frozen source.

    Older scenes often keep ``samples/goh_skin.mdl`` even after the long-arm
    option was enabled. That short template shares the same torso and shoulder
    with GFA but ends hand_rot1 about 2.6 units inward (agf_nijita ground truth),
    so fitting to it visibly recesses the hand into the forearm. Only replace
    the two known bundled templates; an explicitly selected custom MDL is never
    changed. Frozen meshes must be rebuilt from their PMX rather than stretched.
    Route callers use ``force_short`` for legacy/KK targets and ``force_long``
    for four-stage standard-MMD sources whose GOH animations use the GFA lengths.
    """
    if force_short and force_long:
        raise ValueError('Target variant cannot be both short and long')
    operation_scene = _scene_for_objects(src, mesh, tgt)
    # ``build_target_from_mdl`` and the PMX reimport fallback use the active
    # Blender collection/view layer.  Do not let an explicit object from an
    # inactive scene cause a replacement to be created in the wrong scene.
    if operation_scene is None or operation_scene is not bpy.context.scene:
        raise RuntimeError(
            _("mowas2.err.active_scene_required"))
    short_path = GOH_SHORT_ARM_MDL
    long_path = GOH_DEFAULT_MDL
    desired = (long_path if force_long else
               (short_path if force_short else
                (long_path if _goh_gfa_longarm(operation_scene)
                 else short_path)))
    current = tgt.get('gem2_mdl_path') if tgt else None
    if not current:
        return src, tgt, mesh, root, False

    norm = lambda path: os.path.normcase(os.path.abspath(path))
    known = {norm(short_path), norm(long_path)}
    if norm(current) not in known or norm(current) == norm(desired):
        return src, tgt, mesh, root, False

    frozen = bool(mesh.get('mowas2_frozen')) or (
        not any(mod.type == 'ARMATURE' for mod in mesh.modifiers)
        and mesh.parent == tgt)
    if frozen and not allow_frozen_rebuild:
        print('[target] frozen export: keep the current rest and geometry; '
              'run alignment explicitly to change the bundled template')
        return src, tgt, mesh, root, False
    pmx_path = _resolve_source_pmx_path(mesh, src, pmx_path)
    if frozen and not pmx_path:
        raise RuntimeError(_("mowas2.err.longarm_requires_pmx"))
    if frozen and not _pmx_belongs_to_source(pmx_path, src, mesh, root):
        raise RuntimeError('Source PMX does not match the frozen model')

    owned = set(_source_owned_objects(src, mesh, root, keep_tgt=tgt,
                                      scene=operation_scene))
    if tgt.library or len(tgt.users_scene) > 1:
        raise RuntimeError('Cannot replace a shared or linked animation target')
    for obj in bpy.data.objects:
        if obj is tgt or obj in owned:
            continue
        constraints = list(obj.constraints)
        if obj.type == 'ARMATURE' and obj.pose is not None:
            constraints.extend(constraint for bone in obj.pose.bones
                               for constraint in bone.constraints)
        constrained = any(
            getattr(constraint, attribute, None) is tgt
            for constraint in constraints for attribute in ('target', 'pole_target'))
        constrained = constrained or any(
            getattr(entry, 'target', None) is tgt
            for constraint in constraints
            for entry in getattr(constraint, 'targets', ()))
        if (obj.parent is tgt or any(
                mod.type == 'ARMATURE' and mod.object is tgt
                for mod in obj.modifiers) or constrained):
            raise RuntimeError('Animation target is used by another object: ' + obj.name)

    old_name = tgt.name
    old_data = tgt.data
    objects_before = set(bpy.data.objects)
    selected_before = list(bpy.context.selected_objects)
    active_before = bpy.context.view_layer.objects.active
    try:
        replacement = build_target_from_mdl(desired, name=old_name + '_replacement')
        if frozen:
            src, mesh, root, ok = _maybe_reimport_source(
                pmx_path, replacement, src, mesh, root)
            if not ok:
                raise RuntimeError('Frozen source could not be rebuilt for the new target')
    except Exception:
        # A bad MDL or failed PMX import must leave the original target intact.
        for created in set(bpy.data.objects) - objects_before:
            data = created.data
            bpy.data.objects.remove(created, do_unlink=True)
            if data is not None and data.users == 0:
                if isinstance(data, bpy.types.Armature):
                    bpy.data.armatures.remove(data)
                elif isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
        _human_rest_restore_selection(operation_scene, selected_before, active_before)
        raise
    bpy.data.objects.remove(tgt, do_unlink=True)
    if old_data.users == 0:
        bpy.data.armatures.remove(old_data)
    tgt = replacement
    tgt.name = old_name
    try:
        operation_scene.mowas2_props.mdl_path = desired
    except Exception:
        pass
    print('[target] bundled template switched:', os.path.basename(current),
          '->', os.path.basename(desired))

    if frozen:
        print('[target] frozen mesh reimported from PMX')
    return src, tgt, mesh, root, True


def _assert_legacy_pmx_scene(mesh, target=None):
    """Keep PMX alignment from mutating a human-conversion scene."""
    if _human_rest_conversion_marked(mesh):
        raise RuntimeError(
            'This mesh is a human-rest conversion result; use the dedicated '
            'human export operator instead of PMX alignment')
    if (target is not None
            and target.get('gem2_human_rest_display_rest')
            and not target.get('mowas2_frame0_rest')):
        raise RuntimeError(
            'The selected target uses the human normalized rest; use the '
            'human conversion/export path instead of PMX alignment')
    if target is None:
        return
    scene = _scene_for_objects(mesh, target)
    for candidate in scene.objects:
        if candidate.type != 'MESH' \
                or not _human_rest_conversion_marked(candidate):
            continue
        references_target = any(
            modifier.type == 'ARMATURE'
            and _human_rest_same_object(modifier.object, target)
            for modifier in candidate.modifiers)
        if references_target:
            raise RuntimeError(
                'The selected target armature is used by a human-rest '
                'conversion result; export that result separately before '
                'running PMX alignment')


def _cleanup_source_physics(src, mesh, root, tgt):
    """Remove only this MMD ROOT's disposable rigid/joint object trees."""
    if (root is None or root is src
            or not (getattr(root, 'mmd_type', '') == 'ROOT'
                    or root.get('mmd_type', '') == 'ROOT')):
        return 0
    def is_physics_group(obj):
        if obj.type != 'EMPTY':
            return False
        if (getattr(obj, 'mmd_type', '') in {'RIGID_GRP_OBJ', 'JOINT_GRP_OBJ'}
                or obj.get('mmd_type', '') in {'RIGID_GRP_OBJ', 'JOINT_GRP_OBJ'}):
            return True
        base, separator, suffix = obj.name.rpartition('.')
        name = base if separator and suffix.isdigit() else obj.name
        return name in {'rigidbodies', 'joints'}

    groups = {obj for obj in root.children if is_physics_group(obj)}

    def in_physics_tree(obj):
        parent = obj
        while parent is not None and parent is not root:
            if parent in groups:
                return True
            parent = parent.parent
        return False

    disposable = [obj for obj in _source_owned_objects(src, mesh, root, tgt)
                  if obj not in {src, mesh, root, tgt} and in_physics_tree(obj)]
    names = {obj.name for obj in disposable}
    _remove_reimport_objects(disposable)
    return len(names - {obj.name for obj in bpy.data.objects})


def _isolate_source_mesh_data(mesh):
    """Freeze must not rewrite retained external instances or their Shape Keys."""
    if mesh.data.users > 1:
        mesh.data = mesh.data.copy()
        print('[1.5] mesh data made single-user; external instances kept')


def _cleanup_source_mesh_instances(src, mesh, root, tgt):
    """Prune same-data duplicates only inside this removable source tree."""
    duplicates = [obj for obj in _source_owned_objects(src, mesh, root, tgt)
                  if obj is not mesh and obj.type == 'MESH'
                  and obj.data is mesh.data]
    _remove_reimport_objects(duplicates)
    _isolate_source_mesh_data(mesh)
    print('[1.5] mesh data users after scoped cleanup:', mesh.data.users)


def _align_source_pre_freeze(src, tgt, mesh, root, ground_z):
    """Shared source-pose alignment; callers own freeze and geometry order.

    Return the possibly temporary narrow target and the source/mirror policy.
    Do not bind back, freeze vertices, save a .blend, or run body/head sliders
    here: align-only and export retain their existing downstream contracts.
    """
    from .source_attachment_weights import normalize_kk_bone_identities
    normalize_kk_bone_identities(src, [mesh])
    operation_scene = _scene_for_objects(src, tgt, mesh)
    mode = detect_source_mode(tgt=tgt, src=src)
    if mode == 'mmd':
        # Standard MMD import orientation is not KK's left/right convention.
        mirrored = False
        print('[2] MMD 源 (%s): 跳过镜像判定, mirrored=False' % src.name)
    else:
        mirrored = is_source_mirrored(src, tgt)
        print('[2] mirrored:', mirrored)

    from .source_attachment_weights import prepare_source_attachment_weights
    prepare_source_attachment_weights(mesh, src)
    align_rigid(src, tgt, mesh, root, mirrored, ground_z)
    _capture_standard_mmd_shoulder_shape(src)
    print('[3] rigid fit done')

    mesh['gem2_bind_target_name'] = tgt.name
    if (_goh_shoulder_mode(operation_scene) == 'SKELETON'
            and not mesh.get('mowas2_frozen')):
        src_span = goh_measure_source_shoulder(src, operation_scene)
        nc = goh_build_narrow_target_from_mdl(
            tgt, src_span, ratio=_goh_shoulder_narrow_ratio(operation_scene),
            attach=_goh_shoulder_attach(operation_scene),
            center_on_reference=(mode == 'mmd'))
        if nc.get('target') is not None:
            tgt = nc['target']
            mesh['mowas2_narrow_translate_l'] = float(nc.get('translate_l') or 0.0)
            mesh['mowas2_narrow_translate_r'] = float(nc.get('translate_r') or 0.0)
            print('[3.2] plan-C narrow target active:',
                  tgt.name, '| bind-back:', mesh['gem2_bind_target_name'])
        else:
            print('[3.2] plan-C narrow target unavailable:',
                  nc.get('reason', 'unknown'))

    if _goh_hand_split(operation_scene):
        n_gfa = goh_gfa_bone_align(src, tgt, mesh, source_mode=mode)
        print('[3.25] GFA bone align moved:', n_gfa)
    pose, ang = align_arms_auto(src, tgt, mirrored, source_mode=mode)
    print('[4] arms posed (pose=%s, %.1f°)' % (pose, ang))
    print('[4.5] hands posed')

    if mode == 'mmd':
        leg_anchor = goh_anchor_standard_mmd_leg_joints(src, tgt, mirrored=mirrored)
        mesh['mowas2_standard_mmd_leg_anchor'] = bool(leg_anchor.get('changed'))
        mesh['mowas2_standard_mmd_leg_lateral_factor'] = float(
            leg_anchor.get('lateral_factor', STANDARD_MMD_LEG_LATERAL_REANCHOR))
        print('[4.6] standard-MMD leg anchors:', leg_anchor)
    return tgt, mode, mirrored


@_transactional_pipeline_entry
def align_only(output_dir=None, ground_z=GROUND_Z, pmx_path=None):
    """仅对齐：把源模型整体刚性拟合到目标骨架（头/身/腿摆好、贴地、手臂垂落）。
    不绑骨、不减面、不导出 —— 供面板【步骤3 摆好头身腿】使用。
    若网格已冻结（跑过本步骤/完整管线），直接返回已保存快照，避免重复变换；
    但冻结后修改脚部、肩宽、头颈或已应用的瞳孔间距时，会自动重新导入源
    模型重新对齐（否则新值不生效或无法恢复旧几何）。"""
    if not output_dir:
        output_dir = OUT_DEFAULT
    src, tgt, mesh, root = resolve_scene()
    operation_scene = _scene_for_objects(src, tgt, mesh)
    _assert_legacy_pmx_scene(mesh, tgt)
    pmx_path = _resolve_source_pmx_path(mesh, src, pmx_path)
    props = getattr(operation_scene, 'mowas2_props', None)
    route = str(getattr(props, 'export_route', '') or
                _infer_export_route(tgt.get('gem2_mdl_path') if tgt else ''))
    if route == 'GOH':
        # Same contract as run_full: a four-stage standard MMD source belongs
        # on the animation-matching long-arm rest. Keeping align-only on the
        # short rest would freeze geometry that the later export then has to
        # rebuild anyway.
        if _standard_mmd_route_source(src) is not None:
            try:
                src, tgt, mesh, root, swapped = (
                    _ensure_bundled_target_variant(
                        src, tgt, mesh, root, pmx_path=pmx_path,
                        force_long=True))
                if swapped:
                    print('[0.5] standard-MMD source: switched to the '
                          'long-arm GOH rest (animation-matching)')
            except RuntimeError as exc:
                print('[0.5] long-arm rest swap skipped:', exc)
        _assert_goh_source_target(src, tgt.get('gem2_mdl_path'))
    goh_restore_original_target_rest(tgt)
    # GOH keeps the user-selected skeleton. CUSTOM/MOWAS2 already own theirs.
    # 旧场景兼容：PMX 管线始终使用历史 frame-0 显示约定；若场景曾被
    # 临时 human-normalized 版本污染，从保留的 raw MDL 元数据恢复。
    if tgt is not None:
        _ensure_legacy_frame0_rest(tgt)
    if mesh.get('mowas2_frozen'):
        if _align_options_changed(mesh, src):
            if not pmx_path:
                raise RuntimeError(_("mowas2.err.align_changed_requires_pmx"))
            print('[reimport] 冻结几何选项已修改, 重新导入并重新对齐')
            # A committed plan-C target is the previous narrow result. Restore
            # its original wide MDL rest before rebuilding a new ratio, so
            # shoulder narrowing never compounds across UI changes.
            goh_restore_original_target_rest(tgt)
            src, mesh, root, ok = _maybe_reimport_source(
                pmx_path, tgt, src, mesh, root)
            if not ok:
                print('[align] 已冻结，PMX 与当前源不一致，跳过重导')
                return os.path.join(output_dir, 'mowas2', 'mowas2_aligned.blend')
        else:
            print('[align] 已冻结，跳过（直接执行步骤4 完整导出即可）')
            return os.path.join(output_dir, 'mowas2', 'mowas2_aligned.blend')
    print('=' * 60)
    print('GOH align-only (head/body/legs)')
    print('  src:', src.name, '| tgt:', tgt.name, '| mesh:', mesh.name)

    print('[1] rigids removed:', _cleanup_source_physics(src, mesh, root, tgt))
    _isolate_source_mesh_data(mesh)
    tgt, mode, mirrored = _align_source_pre_freeze(src, tgt, mesh, root, ground_z)

    # 5. freeze：把对齐后的网格固化（世界坐标写回），并打上「已对齐」标记。
    #    冻结后 mesh 脱离源骨架，后续 run_full 检测到 mowas2_frozen 会跳过对齐阶段，
    #    直接从绑定开始 —— 避免重复刚性拟合导致双重变换。
    freeze_aligned_mesh(mesh, src, tgt, mirrored, mode)
    _goh_stamp_lower_body_policy(mesh, operation_scene)
    goh_shape_standard_mmd_neck_profile(mesh, src, tgt)
    if mode != 'kk':
        neck_result = goh_scale_neck_follow_geometry(mesh, src)
        if neck_result.get('changed'):
            print('[5.06] neck/accessory follow:', neck_result['changed'])
    pupil_result = goh_fix_pupil_depth_geometry(mesh, src)
    if pupil_result.get('changed'):
        print('[5.07] pupil depth geometry:', pupil_result['changed'])
    forearm_result = goh_retarget_mmd_forearm_geometry(
        mesh, src, tgt, mirrored=mirrored, source_mode=mode)
    if forearm_result.get('changed'):
        print('[5.1] MMD forearm/wrist geometry:', forearm_result['changed'])
    elbow_share = goh_share_elbow_stretch_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if elbow_share.get('changed'):
        print('[5.12] elbow share toward GOH hand2:', elbow_share['changed'])
    upper_arm_result = goh_retarget_standard_mmd_upper_arm_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if upper_arm_result.get('changed'):
        print('[5.15] standard-MMD upper-arm crease:',
              upper_arm_result['changed'])
    # GFA 后任一源分支都可能改变脚底；归一化只读取源 ankle 权重，
    # 不改变 KK/MMD 的骨骼对齐分支。
    normalize_foot_geometry(mesh, src, tgt, ground_z)
    body_result = goh_adjust_body_curve_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if body_result.get('changed'):
        print('[5.2] body curve / foot1 spacing:', body_result['changed'])
    upper_xy_result = goh_adjust_upper_body_xy_thickness(
        mesh, src, tgt, mirrored=mirrored)
    if upper_xy_result.get('changed'):
        print('[5.21] upper-body XY thickness:',
              upper_xy_result['changed'])
    ankle_result = goh_smooth_ankle_junction(mesh, tgt, force=True)
    if ankle_result.get('changed'):
        print('[5.25] ankle junction:', ankle_result['changed'])
    arm_inset_result = goh_adjust_arm_inset_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if arm_inset_result.get('changed'):
        print('[5.3] rigid whole-arm inset:', arm_inset_result['changed'])
    if detect_source_mode(src=src, tgt=tgt) == 'kk':
        # After body sliders, before arm baseline: keep collar overlap stable
        # on both align-only and full export, including later bound previews.
        goh_scale_neck_follow_geometry(mesh, src)
    arm_thick_result = goh_adjust_arm_thickness_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if arm_thick_result.get('changed'):
        print('[5.35] arm thickness:', arm_thick_result['changed'])
    arm_straight = goh_straighten_upper_arm_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if arm_straight.get('changed'):
        print('[5.36] upper-arm axis straightened:', arm_straight['changed'])
    shoulder_inset_result = goh_adjust_shoulder_inset_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if shoulder_inset_result.get('changed'):
        print('[5.4] clavicle/shoulder inset:',
              shoulder_inset_result['changed'])
    shoulder_height_result = goh_adjust_shoulder_height_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if shoulder_height_result.get('changed'):
        print('[5.41] shoulder height to KK pad:',
              shoulder_height_result['changed'])
    mesh['mowas2_frozen'] = True
    mesh['mowas2_mirrored'] = mirrored   # 复用首次判定的镜像方向，供绑定阶段换名
    mesh['mowas2_source_mode'] = mode
    mesh['mowas2_shoulder_mode'] = _goh_shoulder_mode(operation_scene)
    mesh['mowas2_shoulder_narrow_ratio'] = float(
        _goh_shoulder_narrow_ratio(operation_scene))
    mesh['mowas2_shoulder_attach'] = str(_goh_shoulder_attach(operation_scene))
    mesh['mowas2_shoulder_attach_version'] = NARROW_BLEND_ATTACH_VERSION
    mesh['mowas2_mmd_hand_chain_version'] = MMD_HAND_CHAIN_UNSCALED_VERSION
    mesh['mowas2_arm_bone_ends_version'] = GOH_ARM_BONE_ENDS_VERSION
    mesh['gem2_narrow_shoulder_mesh'] = bool(
        _goh_shoulder_mode(operation_scene) == 'SKELETON')
    print('[5] frozen (aligned state saved)')

    # 5.05 方案 C (align_only): 快照必须落回原动画骨架。标准 PMX 与 KK
    #     一样只绑回、不提交窄肩 rest，预览肩宽才能和动画 rest 一致。
    tgt = _plan_c_bind_back_to_original(mesh, tgt)

    # 保存对齐后快照（供用户检查效果）
    snap_dir = os.path.join(output_dir, 'mowas2')
    os.makedirs(snap_dir, exist_ok=True)
    snap = os.path.join(snap_dir, 'mowas2_aligned.blend')
    try:
        bpy.ops.wm.save_as_mainfile(filepath=snap, copy=True)
    except Exception as e:
        print('[snap] save skipped:', e)
    print('=' * 60)
    return snap


def _route_target_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _assert_goh_source_target(src, target_mdl):
    """GOH keeps the user-selected skeleton; only require a readable MDL."""
    del src
    if not target_mdl or not os.path.isfile(target_mdl):
        raise FileNotFoundError('GOH target MDL not found: ' + str(target_mdl))
    return os.path.abspath(target_mdl)


def _validate_export_route_target(export_route, target_mdl):
    route = str(export_route or 'CUSTOM')
    if route not in {'GOH', 'MOWAS2', 'CUSTOM'}:
        raise ValueError('Unsupported export route: ' + route)
    if route == 'CUSTOM':
        return route
    if not target_mdl or not os.path.isfile(target_mdl):
        raise FileNotFoundError('Route target MDL not found: ' + str(target_mdl))
    if route == 'GOH':
        return route
    expected = MOWAS2_ROUTE_MDL
    if not os.path.isfile(expected):
        raise FileNotFoundError('Bundled route reference not found: ' + expected)
    target_norm = os.path.normcase(os.path.abspath(target_mdl))
    if target_norm == os.path.normcase(os.path.abspath(expected)):
        return route
    if _route_target_sha256(target_mdl) == _route_target_sha256(expected):
        return route
    raise ValueError('%s route target does not match its reference skeleton' % route)


def _replace_direct_bone_volume_view(content, bone_name, ply_filename):
    """Replace the direct VolumeView on one named bone, ignoring descendants."""
    from .mdl_io import direct_volume_view_spans
    _bone_start, _bone_end, direct_matches = direct_volume_view_spans(content, bone_name)

    if not direct_matches:
        raise RuntimeError(
            'Expected a direct VolumeView on MDL bone %r, found none'
            % bone_name)
    # The first direct view is the mesh parent's primary payload. Preserve any
    # additional user-authored views; exact exporter-owned splitNN views are
    # reconciled separately by entity basename before this replacement.
    start, end = direct_matches[0]['filename_span']
    return content[:start] + str(ply_filename) + content[end:]


def _append_direct_bone_volume_view(content, bone_name, ply_filename):
    """Append one direct VolumeView to an existing animation bone."""
    from .mdl_io import find_named_bone_span, match_direct_volume_view
    from .engine_text import code_mask

    filename = str(ply_filename)
    if not filename or any(char in filename for char in ('"', '\r', '\n')):
        raise ValueError('Invalid split VolumeView filename: ' + filename)
    bone_start, bone_end = find_named_bone_span(
        content, bone_name, label='MDL split bone')

    direct_views = 0
    first_direct_child = None
    child_pattern = re.compile(
        r'\{\s*bone(?:\s+[A-Za-z_][A-Za-z0-9_]*)*\s+"',
        re.IGNORECASE)
    depth = 0
    mask = code_mask(content)
    index = bone_start
    while index <= bone_end:
        if not mask[index]:
            index += 1
            continue
        char = content[index]
        if char == '{':
            if depth == 1:
                match = match_direct_volume_view(content, index, bone_end)
                if match is not None:
                    direct_views += 1
                    index = match[1] + 1
                    continue
                if (first_direct_child is None
                        and child_pattern.match(content, index) is not None):
                    first_direct_child = index
            depth += 1
        elif char == '}':
            depth -= 1
        index += 1
    if direct_views:
        raise RuntimeError(
            'Auto-split bone %r already owns %d direct VolumeView(s)'
            % (bone_name, direct_views))

    anchor = first_direct_child if first_direct_child is not None else bone_end
    line_start = content.rfind('\n', 0, anchor) + 1
    anchor_indent = content[line_start:anchor]
    if anchor_indent.strip():
        raise RuntimeError('Cannot determine MDL indentation for split bone: '
                           + str(bone_name))
    newline = '\r\n' if '\r\n' in content else '\n'
    child_indent = (anchor_indent if first_direct_child is not None
                    else anchor_indent + '\t')
    insertion = (child_indent + '{VolumeView "' + filename + '"}'
                 + newline)
    return content[:line_start] + insertion + content[line_start:]


def _direct_volume_view_matches(content, bone_name):
    """Use the same lossless render spans as the generic/native exporter."""
    from .mdl_io import direct_volume_view_spans
    return direct_volume_view_spans(content, bone_name)


def _append_additional_direct_volume_view(content, bone_name, ply_filename):
    """Append another skinned PLY view to the existing mesh-parent bone."""
    from .mdl_io import append_direct_volume_view
    return append_direct_volume_view(content, bone_name, ply_filename)


def _append_skinned_split_carrier(content, mesh_parent_name, carrier_name,
                                   ply_filename):
    """Clone the main mesh-parent bone as a sibling skinned PLY carrier."""
    from .core import find_matching_brace
    from .engine_text import live_matches, live_search

    source_name = str(mesh_parent_name)
    carrier_name = str(carrier_name)
    filename = str(ply_filename)
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', carrier_name):
        raise ValueError('Invalid split carrier bone name: ' + carrier_name)
    if not filename or any(char in filename for char in ('"', '\r', '\n')):
        raise ValueError('Invalid split VolumeView filename: ' + filename)

    def bone_header(name):
        return re.compile(
            r'\{\s*bone(?:\s+[A-Za-z_][A-Za-z0-9_]*)*\s+"(?P<name>'
            + re.escape(name) + r')"', re.IGNORECASE)

    source_matches = live_matches(bone_header(source_name), content)
    if len(source_matches) != 1:
        raise RuntimeError(
            'Expected exactly one MDL mesh-parent bone %r, found %d'
            % (source_name, len(source_matches)))
    if live_search(bone_header(carrier_name), content) is not None:
        raise RuntimeError('MDL split carrier already exists: ' + carrier_name)

    source_match = source_matches[0]
    source_start = source_match.start()
    source_end = find_matching_brace(content, source_start)
    if source_end < 0:
        raise RuntimeError('Unbalanced MDL mesh-parent block: ' + source_name)
    source_block = content[source_start:source_end + 1]
    relative_header_end = source_match.end() - source_start
    if live_search(
            r'\{\s*bone(?:\s+[A-Za-z_][A-Za-z0-9_]*)*\s+"',
            source_block[relative_header_end:], re.IGNORECASE):
        raise RuntimeError(
            'Cannot clone a mesh-parent carrier with child bones: '
            + source_name)

    name_start, name_end = source_match.span('name')
    name_start -= source_start
    name_end -= source_start
    carrier_block = (source_block[:name_start] + carrier_name
                     + source_block[name_end:])
    carrier_block = _replace_direct_bone_volume_view(
        carrier_block, carrier_name, filename)

    line_start = content.rfind('\n', 0, source_start) + 1
    indent = content[line_start:source_start]
    if indent.strip():
        raise RuntimeError(
            'Cannot determine MDL mesh-parent indentation: ' + source_name)
    newline = '\r\n' if '\r\n' in content else '\n'
    insertion = newline + indent + carrier_block
    return content[:source_end + 1] + insertion + content[source_end + 1:]


def _strip_generated_split_carrier(content, mesh_parent_name):
    """Remove an exact carrier clone made by the auto-split exporter."""
    from .core import find_matching_brace
    from .engine_text import live_matches, live_search
    from .mdl_io import direct_volume_view_spans

    source_name = str(mesh_parent_name)
    carrier_name = source_name + '_split01'

    def bone_header(name):
        return re.compile(
            r'\{\s*bone(?:\s+[A-Za-z_][A-Za-z0-9_]*)*\s+"(?P<name>'
            + re.escape(name) + r')"', re.IGNORECASE)

    carrier_matches = live_matches(bone_header(carrier_name), content)
    if not carrier_matches:
        return content
    if len(carrier_matches) != 1:
        raise RuntimeError(
            'Expected at most one generated split carrier %r, found %d'
            % (carrier_name, len(carrier_matches)))
    source_matches = live_matches(bone_header(source_name), content)
    if len(source_matches) != 1:
        raise RuntimeError(
            'Cannot verify split carrier without one mesh-parent bone %r'
            % source_name)

    def bone_block(match):
        start = match.start()
        end = find_matching_brace(content, start)
        if end < 0:
            raise RuntimeError('Unbalanced MDL bone block: ' + match.group('name'))
        return start, end, content[start:end + 1]

    source_start, source_end, source_block = bone_block(source_matches[0])
    carrier_start, carrier_end, carrier_block = bone_block(carrier_matches[0])
    between = content[source_end + 1:carrier_start]
    if (source_start == carrier_start or source_end >= carrier_start
            or between.strip()):
        raise RuntimeError('Generated split carrier is not adjacent to the mesh parent')
    nested_bone = re.compile(
        r'\{\s*bone(?:\s+[A-Za-z_][A-Za-z0-9_]*)*\s+"',
        re.IGNORECASE)
    if (live_search(nested_bone, source_block[source_matches[0].end() - source_start:])
            or live_search(nested_bone,
                carrier_block[carrier_matches[0].end() - carrier_start:])):
        raise RuntimeError('Generated split carrier verification requires leaf bones')

    def normalize(block, name):
        headers = live_matches(bone_header(name), block)
        _start, _end, views = direct_volume_view_spans(block, name)
        if len(headers) != 1 or len(views) != 1:
            raise RuntimeError(
                'Generated split carrier verification requires one direct view')
        edits = [(headers[0].start(), headers[0].end(), '{bone "__carrier__"'),
                 (*views[0]['filename_span'], '__view__.ply')]
        normalized = block
        for start, end, replacement in sorted(edits, reverse=True):
            normalized = normalized[:start] + replacement + normalized[end:]
        return normalized

    if normalize(source_block, source_name) != normalize(carrier_block, carrier_name):
        raise RuntimeError(
            'MDL bone %r exists but is not an exact generated carrier clone'
            % carrier_name)

    line_start = content.rfind('\n', 0, carrier_start) + 1
    if content[line_start:carrier_start].strip():
        raise RuntimeError(
            'Cannot determine generated split carrier indentation')
    remove_end = carrier_end + 1
    if content.startswith('\r\n', remove_end):
        remove_end += 2
    elif content.startswith('\n', remove_end):
        remove_end += 1
    return content[:line_start] + content[remove_end:]


def _strip_generated_direct_split_volume_view(
        content, mesh_parent_name, entity_name=None):
    """Remove generated splits of the output and replaced primary payload."""
    if not entity_name:
        return content
    _bone_start, _bone_end, direct_views = _direct_volume_view_matches(
        content, mesh_parent_name)
    families = {str(entity_name)}
    if direct_views and direct_views[0]['filename'].lower().endswith('.ply'):
        # A previously exported human may provide this export's target rig.
        # Its primary PLY is replaced below, so its matching generated splitNN
        # siblings must leave with it even when the new entity has another name.
        # Other direct attachments, LODs and child-bone views remain untouched.
        families.add(direct_views[0]['filename'][:-4])
    split_pattern = re.compile(
        '(?:' + '|'.join(re.escape(name) for name in sorted(families))
        + r')_split\d+\.ply', re.IGNORECASE)
    generated = [
        match for match in direct_views[1:]
        if split_pattern.fullmatch(match['filename'])
    ]
    for match in reversed(generated):
        line_start = content.rfind('\n', 0, match['start']) + 1
        if content[line_start:match['start']].strip():
            raise RuntimeError(
                'Cannot determine generated direct split view indentation')
        remove_end = match['end']
        if content.startswith('\r\n', remove_end):
            remove_end += 2
        elif content.startswith('\n', remove_end):
            remove_end += 1
        content = content[:line_start] + content[remove_end:]
    return content


def _strip_generated_auto_split_attachments(
        content, mesh_parent_name, entity_name=None):
    """Remove only attachments that can be proven to be plug-in generated."""
    try:
        content = _strip_generated_split_carrier(content, mesh_parent_name)
    except RuntimeError as exc:
        # A similarly named user bone is not exporter-owned. Preserve it instead
        # of making an unrelated single-file export impossible.
        print('[auto-split] preserving unverified legacy carrier:', exc)
    return _strip_generated_direct_split_volume_view(
        content, mesh_parent_name, entity_name=entity_name)


_ACTIVE_ENTITY_EXPORTS = set()


def _missing_export_artifact_in_exception(exc, out_sub):
    """Return the missing generated path when an exception chain contains one."""
    output_key = os.path.normcase(os.path.abspath(out_sub))
    current = exc
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, FileNotFoundError) and current.filename:
            missing_path = os.path.abspath(str(current.filename))
            try:
                inside_output = os.path.commonpath(
                    (output_key, os.path.normcase(missing_path))) == output_key
            except ValueError:
                inside_output = False
            if inside_output:
                return missing_path
        current = current.__cause__ or current.__context__
    return None


def _assert_standard_mmd_geometry_current(mesh, src=None, scene=None):
    """Do not silently export a frozen pre-fix shoulder as a new result."""
    scene = scene or _scene_for_objects(mesh, src)
    _assert_goh_lower_body_current(mesh, scene)
    if (_goh_shoulder_mode(scene) == 'SKELETON'
            and int(mesh.get('mowas2_kk_collar_soften_version', 0)) > 0):
        raise RuntimeError(
            '当前窄肩模型仍含旧版 KK 领口软化权重，可能造成胸肩分界。'
            '请从该模型自己的原 PMX 执行步骤3重新对齐。')
    if not mesh.get('mowas2_frozen'):
        return
    mode = (detect_source_mode(src=src) if src is not None
            else str(mesh.get('mowas2_source_mode', '')))
    if mode == 'kk':
        from .source_attachment_weights import kk_bone_identity_changes
        if src is not None and kk_bone_identity_changes(src):
            raise RuntimeError(
                '当前冻结 KK 模型存在身体骨与配件骨重名，旧权重可能已合并错误。'
                '请先保存手工修改，再执行步骤3，从原 PMX 重新对齐后导出。')
        from . import goh_clothing_geometry
        if (goh_clothing_geometry.enabled('kk', _goh_route_from_scene())
                and int(mesh.get('mowas2_body_curve_version', 0))
                    < goh_clothing_geometry.BODY_CURVE_VERSION):
            raise RuntimeError(
                '当前 KK 模型仍含旧版紧身衣下半身变形。'
                '请从该模型的原 PMX 执行步骤3重新对齐，再完整导出。')
        shoulder_weights = int(mesh.get('mowas2_standard_mmd_anim_weight_version', 0))
        if (int(mesh.get('mowas2_kk_arm_deform_version', 0)) < KK_ARM_DEFORM_VERSION
                or int(mesh.get('mowas2_kk_arm_pivot_bridge_version', 0)) > 0
                or (0 < shoulder_weights < STANDARD_MMD_SHOULDER_ANIM_WEIGHT_VERSION)):
            raise RuntimeError(
                '当前 KK 模型仍使用旧版手臂/肩根处理。'
                '请先保存手工修改，再从原 PMX 执行步骤3重新对齐，然后完整导出。')
    if mode == 'mmd':
        from .source_attachment_weights import needs_source_attachment_rebuild
        source = src if src is not None else _standard_mmd_route_source()
        if needs_source_attachment_rebuild(mesh, source):
            raise RuntimeError(
                '当前冻结模型使用旧版护膝/衣摆权重，辅助骨信息已被合并。'
                '请先另存手工修改，再执行步骤3，从原 PMX 重新对齐后导出。')
    stale = (int(mesh.get('mowas2_standard_mmd_deform_segments_version', 0))
             != STANDARD_MMD_DEFORM_SEGMENTS_VERSION)
    if mesh.get('mowas2_shoulder_mode') is not None:
        stale = stale or (
             str(mesh.get('mowas2_shoulder_mode')) != _goh_shoulder_mode(scene)
             or str(mesh.get('mowas2_shoulder_attach', '')) != _goh_shoulder_attach(scene)
            or abs(float(mesh.get('mowas2_shoulder_narrow_ratio', -1.0))
                   - _goh_shoulder_narrow_ratio(scene)) > 1e-4)
    if mode == 'mmd':
        stale = stale or abs(float(mesh.get('mowas2_standard_source_shoulder_width', -1.0))
                            - _standard_mmd_source_shoulder_width(scene)) > 1e-4
        stale = stale or abs(float(mesh.get('mowas2_animation_shoulder_width', -1.0))
                            - _goh_animation_shoulder_width(scene)) > 1e-4
    if mode == 'mmd':
        stale = stale or mesh.get('mowas2_standard_torso_pose_settings') != _standard_mmd_torso_pose_signature(scene)
    if mode == 'mmd':
        stale = stale or mesh.get('mowas2_neck_profile_settings') != _standard_mmd_neck_profile_signature()
    if mode == 'mmd':
        shoulder_weights = int(mesh.get('mowas2_standard_mmd_anim_weight_version', 0))
        stale = stale or 0 < shoulder_weights < STANDARD_MMD_SHOULDER_SUPPORT_VERSION
    if mode == 'mmd' and stale:
        raise RuntimeError(
            '标准 PMX 肩部/躯干的几何版本或参数与冻结结果不一致，已停止导出。'
            '请先执行步骤3「摆好头身腿」，从原 PMX 重新对齐，再完整导出。'
            '如有手工编辑，请先另存当前 blend。')


def _export_all_once(mesh, tgt, output_dir=None, skin_name='skin',
                     texture_format='TGA', nvtt_path=None, toon_shader=True,
                     export_route=None, auto_split_over_limit=False,
                     split_record_limit=GAME_VERTEX_LIMIT,
                     split_plan_hint=None):
    """导出 PLY/MDL/MTL，并按用户选择生成 TGA 或 DDS 贴图。

    skin_name: 游戏 Entity 资源名；输出 <name>/<name>.def/.mdl/.ply。
    auto_split_over_limit: GOH/MOWAS2/CUSTOM 按记录上限将冻结数据无损分区到多个蒙皮 PLY。
    split_record_limit: 每个 PLY 的用户自定义最终记录上限，硬上限为 65535。
    split_plan_hint: run_full 在同一调用中生成的冻结规划，避免重复遍历大网格。

    E6.29 抽为独立函数 —— 网格已完成绑定/可选减面后, 可不重跑全流程
    单独重做导出 (bind_and_transfer 不幂等: 重复调用会叠第二个 Armature
    修改器且按 PMX 组名读不到权重 → 已处理网格上严禁重跑 run_full)。
    """
    if not output_dir:
        output_dir = OUT_DEFAULT
    operation_scene = _scene_for_objects(mesh, tgt)
    _assert_standard_mmd_geometry_current(mesh, scene=operation_scene)
    split_record_limit = int(split_record_limit)
    if split_record_limit < 3 or split_record_limit > GAME_VERTEX_LIMIT:
        raise ValueError('Split record limit must be between 3 and 65535')
    skin_name = _validate_entity_name(skin_name)
    texture_format = str(texture_format or 'TGA').upper()
    if texture_format not in {'TGA', 'DDS'}:
        raise ValueError(_("mowas2.err.texture_format_unsupported",
                           format=texture_format))
    target_mdl = str(tgt.get('gem2_mdl_path') or '')
    route = export_route or _infer_export_route(target_mdl)
    route = _validate_export_route_target(route, target_mdl)
    if route == 'MOWAS2' and toon_shader:
        print('[route:MOWAS2] ToonShader forced off')
        toon_shader = False
    multipart_enabled = bool(
        auto_split_over_limit and route in {'GOH', 'MOWAS2', 'CUSTOM'})
    if texture_format == 'DDS':
        _tool_kind, nvtt_path = _find_nvtt_tool(nvtt_path)
        print('[8.5] DDS tool:', _tool_kind, nvtt_path)
    if toon_shader:
        toon_root = _find_toon_shader_root()
        if toon_root is None:
            raise RuntimeError(_(
                "mowas2.err.toon_dependency_missing",
                workshop=_TOON_SHADER_WORKSHOP_ID))
        print('[toon] dependency root:', toon_root)
    # 保留清洗前的语义名：Unicode/符号可能正是 hitomi/sirome/Eyes+ 的
    # 分类依据，文件名清洗后不能再恢复。
    original_material_names = {}
    for mat in mesh.data.materials:
        if not mat:
            continue
        semantic = mat.get('mowas2_material_semantic_name')
        if not semantic:
            semantic = mat.name
            mat['mowas2_material_semantic_name'] = semantic
        original_material_names[mat.as_pointer()] = str(semantic)
    sanitize_materials(mesh.data.materials)
    material_semantics = {
        mat.name: original_material_names.get(mat.as_pointer(), mat.name)
        for mat in mesh.data.materials if mat
    }
    hidden_mats = set()
    hidden_alpha = {}
    for mat in mesh.data.materials:
        alpha = _material_static_alpha(mat)
        if mat and alpha is not None and alpha <= 1e-4:
            hidden_mats.add(mat.name)
            hidden_alpha[mat.name] = alpha
    if hidden_mats:
        print('[materials] skip static alpha=0:', sorted(hidden_alpha.items()))
    # Preserve PMX double-sided intent. Closed eye/sclera layers retain their
    # dedicated single-sided contract unless the user explicitly overrides it.
    two_sided_mats = {
        mat.name for mat in mesh.data.materials
        if mat and _material_export_two_sided(
            mat, material_semantics.get(mat.name, mat.name))
    }
    if two_sided_mats:
        print('[materials] two-sided:', sorted(two_sided_mats))
    out_sub = _entity_output_dir(output_dir, skin_name)
    _assert_output_does_not_delete_source_textures(out_sub, mesh)
    os.makedirs(out_sub, exist_ok=True)
    # 材质/贴图沿用旧清理流程；旧 split PLY 延迟到新 PLY+MDL 全部验证并
    # 写成后再删，避免中途失败让旧 MDL 指向已被提前删除的拆件。
    stale_split_paths = []
    for _f in os.listdir(out_sub):
        stale_split_ply = re.fullmatch(
            re.escape(skin_name) + r'_split\d+\.ply', _f,
            re.IGNORECASE)
        cleanup_path = os.path.join(out_sub, _f)
        if stale_split_ply:
            stale_split_paths.append(cleanup_path)
            continue
        if _f.lower().endswith(('.mtl', '.tga', '.dds', '.png', '.bmp',
                                '.jpg', '.jpeg', '.tif', '.tiff', '.webp',
                                '.gif')):
            try:
                os.remove(cleanup_path)
            except OSError as exc:
                raise RuntimeError(_(
                    "mowas2.err.cleanup_failed", path=cleanup_path,
                    error=exc)) from exc
    # PLY 在贴图处理后写入：TGA/DDS 共用的材质级 plan 决定每个 MESH 的
    # MESH_FLAG_ALPHA。Eyes+/eyeblend 保留软 alpha；MMD 常量 alpha=0 的
    # EyeShadow 等默认隐藏层不写 MTL、MESH 或三角形。

    mdl_src = tgt.get('gem2_mdl_path')
    if not mdl_src or not os.path.isfile(mdl_src):
        # GOH 版: 兜底用插件 samples 内的 GFA 长臂模板 (goh_skin_gfa.mdl,
        # 前臂/手与 GOH 动画一致); 若连它都没有则明确报错。
        mdl_src = GOH_DEFAULT_MDL
        if not mdl_src or not os.path.isfile(mdl_src):
            raise RuntimeError(_("mowas2.err.target_mdl_missing"))
    from .mdl_resources import read_resource_document
    mdl_content, mdl_encoding = read_resource_document(mdl_src)
    # Preserve the target MDL verbatim except for the exact mesh-parent view.
    # A global first-match regex can replace a rigid accessory or nested LODView
    # that happens to appear before the skinned human mesh.
    mesh_parent_name = str(tgt.get('gem2_mesh_parent') or '')
    if not mesh_parent_name:
        raise RuntimeError(_("mowas2.err.mesh_parent_matrix_missing"))
    mdl_content = _strip_generated_auto_split_attachments(
        mdl_content, mesh_parent_name, entity_name=skin_name)
    mdl_content = _replace_direct_bone_volume_view(
        mdl_content, mesh_parent_name, skin_name + '.ply')
    with open(os.path.join(out_sub, skin_name + '.def'), 'w', encoding='utf-8') as f:
        f.write('{game_entity\n\t{Extension "%s.mdl"}\n}\n' % skin_name)

    # 材质循环: 写初始 mtl (blend none 占位, [8.5] 按 plan 重写) + 拷贴图。
    # MMD 节点树常同时包含 diffuse/toon/sphere；必须选 Base Color 语义图，
    # 不能依赖 TEX_IMAGE 的迭代顺序。
    mat_diffuse = {}   # 材质名 -> diffuse 贴图名(去扩展名), 供 ply alpha_mats
    mat_bump = {}
    generated_bumps = {}
    mat_specular = {}
    normal_encodings_by_stem = {}
    material_names_by_diffuse = {}
    hs2_cutout_stems = set()
    source_opacity_by_stem = {}
    source_opacity_materials = set()
    texture_stager = TextureStager(out_sub)
    missing_diffuse_fallbacks = []
    bump_mats = _collect_pipeline_bump_materials(
        mesh.data, hidden_mats, material_semantics, toon_shader=toon_shader)
    if bump_mats and not _mesh_can_write_tangents(mesh.data):
        bump_mats = set()
    from .source_materials import prepare_source_normals
    source_props = getattr(operation_scene, 'mowas2_props', None)
    prepare_source_normals(
        mesh, getattr(source_props, 'source_normal_encoding', 'auto'),
        eligible_materials=bump_mats)
    if bump_mats:
        print('[bump] one-click branch:', sorted(bump_mats))
    for mat in mesh.data.materials:
        if not mat or mat.name in hidden_mats:
            continue
        try:
            if mesh.get('mowas2_source_mode') == 'hs2':
                texture_ref, missing_diffuse = _stage_pipeline_diffuse(
                    texture_stager, mat, source_alpha=True)
            else:
                texture_ref, missing_diffuse = _stage_pipeline_diffuse(
                    texture_stager, mat)
        except Exception as exc:
            raise RuntimeError(
                'Failed to stage diffuse texture for %s: %s' %
                (mat.name, exc)) from exc
        if missing_diffuse is not None:
            missing_diffuse_fallbacks.append(missing_diffuse)
        diffuse = (texture_ref['stem']
                   if texture_ref is not None else mat.name)
        semantic_name = material_semantics.get(mat.name, mat.name)
        mat_diffuse[mat.name] = diffuse
        if texture_ref and texture_ref.get('_gem2_source_opacity'):
            source_opacity_by_stem[diffuse]=texture_ref['_gem2_source_opacity']
            source_opacity_materials.add(mat.name)
        if (mesh.get('mowas2_source_mode') == 'hs2'
                and mat.get('gem2_hs2_alpha_coverage') == 'cutout'):
            hs2_cutout_stems.add(diffuse)
        bucket = material_names_by_diffuse.setdefault(diffuse, [])
        bucket.append(semantic_name)
        if mat.get('hs2_shadow_overlay') and mat.get('gem2_blend_mode') == 'blend':
            bucket.append('eye_shadow')
        wants_bump = mat.name in bump_mats
        if wants_bump:
            bump_ref = _stage_pipeline_role(
                texture_stager, mat, 'bump', required=True)
            spec_ref = _stage_pipeline_role(
                texture_stager, mat, 'specular', required=False)
            if bump_ref is not None:
                mat_bump[mat.name] = bump_ref['stem']
                if bump_ref.get('normal_confidence') == 'generated-placeholder':
                    generated_bumps[mat.name] = bump_ref['stem']
                roles = {str(value).casefold()
                         for value in bump_ref.get('_gem2_roles', ())}
                encoding = str(
                    bump_ref.get('source_normal_encoding') or '').casefold()
                if encoding == 'rgb-opengl' and roles == {'bump'}:
                    normal_encodings_by_stem[bump_ref['stem']] = encoding
                    normal_encodings_by_stem[
                        bump_ref['stem'].casefold()] = encoding
            if spec_ref is not None:
                mat_specular[mat.name] = spec_ref['stem']
        with open(os.path.join(out_sub, mat.name + '.mtl'), 'w', encoding='utf-8') as f:
            f.write(_format_pipeline_mtl(
                diffuse, 'none',
                bump=mat_bump.get(mat.name) if wants_bump else None,
                specular=mat_specular.get(mat.name) if wants_bump else None))

    if missing_diffuse_fallbacks:
        print('[tex] legacy fallback for unavailable diffuse images:',
              missing_diffuse_fallbacks)
    # Toon appearance conversion cannot promote native Simple geometry.
    # Companion is a separate, explicitly selected post-processing stage.
    print('[8] exported ->', out_sub)

    # 8.5 用户可选内置 TGA 或外部 NVTT DDS；两者复用完全相同的 alpha
    # 分类、黑底填充、MTL 重写和 PLY flag 判定。
    texture_alpha = {}
    try:
        mode = mesh.get('mowas2_source_mode') or detect_source_mode(tgt=tgt)
        if texture_format == 'DDS':
            plan = convert_textures_to_dds(
                out_sub, mode=mode, nvtt_path=nvtt_path,
                toon_shader=toon_shader,
                material_names_by_diffuse=material_names_by_diffuse,
                alpha_by_diffuse=texture_alpha,
                normal_encodings_by_stem=normal_encodings_by_stem,
                hs2_cutout_stems=hs2_cutout_stems,
                source_opacity_by_stem=source_opacity_by_stem,
                scene=operation_scene)
        else:
            plan = convert_textures_to_tga(
                out_sub, mode=mode, toon_shader=toon_shader,
                material_names_by_diffuse=material_names_by_diffuse,
                alpha_by_diffuse=texture_alpha,
                normal_encodings_by_stem=normal_encodings_by_stem,
                hs2_cutout_stems=hs2_cutout_stems,
                source_opacity_by_stem=source_opacity_by_stem,
                scene=operation_scene)
        print('[8.5] textures ->', texture_format, 'OK, plan:', len(plan),
              '| mode:', mode,
              '| alpha:', 'test' if _goh_alpha_test_mode(operation_scene)
              else 'blend-aware')
    except Exception as exc:
        # The operator boundary prints the final traceback once. Keeping this
        # layer quiet also prevents a recovered export retry from looking fatal.
        raise RuntimeError(_(
            "mowas2.err.texture_export_failed", format=texture_format,
            error=exc)) from exc

    # Native specular RGBA is data, never diffuse coverage. Add it after
    # generic color/coverage conversion so alpha cleanup cannot erase gloss.
    native_hs2_specular=set()
    if mode == 'hs2':
        from .hs2_native_surface import stage as stage_hs2_surface
        for mat in mesh.data.materials:
            if mat and mat.name in mat_bump:
                try:
                    if mat.get('gem2_nz_surface') == 'nz-ue3-pbr-1':
                        from .nz_materials import stage_specular
                        native_spec=stage_specular(texture_stager,mat,texture_format=texture_format)
                    else:
                        native_spec=stage_hs2_surface(texture_stager,mat,texture_format=texture_format)
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    print('[hs2-surface] native diffuse/normal retained; optional gloss skipped:', mat.name, exc)
                    continue
                if native_spec is not None:
                    mat_specular[mat.name]=native_spec['stem']
                    native_hs2_specular.add(mat.name)

    # 贴图按所有可见 consumer 的最强 alpha 需求编码，再按材质细分 render
    # mode。默认隐藏材质已从 consumer 集合移除，因此 Eyes+/eyeblend 可以
    # 独立得到 DXT5 + pupil=blend。
    plan_folded = {key.casefold(): value for key, value in plan.items()}
    material_plan = {}
    for material_name, diffuse in mat_diffuse.items():
        texture_mode = plan.get(diffuse,
                                plan_folded.get(diffuse.casefold(), 'none'))
        semantic_name = material_semantics.get(material_name, material_name)
        has_alpha = bool(texture_alpha.get(
            diffuse, texture_alpha.get(diffuse.casefold(), False)))
        blend = _material_alpha_mode(semantic_name, diffuse, texture_mode,
                                     has_alpha=has_alpha,
                                     scene=operation_scene)
        # HS2's proven shader coverage supersedes the legacy opaque-skin name
        # rule. Its portable RGBA stores the real clothing-state body mask.
        if mode == 'hs2':
            hs2_mat = bpy.data.materials.get(material_name)
            if hs2_mat and hs2_mat.get('gem2_hs2_alpha_coverage') == 'cutout':
                blend = 'test'
            elif material_name in source_opacity_materials:
                blend = texture_mode
        material_plan[material_name] = blend
        path = os.path.join(out_sub, material_name + '.mtl')
        content = _format_pipeline_mtl(
            diffuse, blend,
            bump=mat_bump.get(material_name) if material_name in bump_mats else None,
            specular=mat_specular.get(material_name) if material_name in bump_mats else None)
        if material_name in native_hs2_specular:
            content=content.replace('{material bump\n','{material bump\n\t{full_specular}\n',1)
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(content)
    print('[8.55] material alpha plan:', sorted(material_plan.items()))

    if toon_shader:
        apply_toon_shader_conversion(
            out_sub, material_semantics=material_semantics,
            allowed_bump_materials=bump_mats,
            preserved_alpha_materials=source_opacity_materials)
    else:
        print('[toon] disabled: keep material simple')
    _validate_eye_material_contract(
        out_sub, material_semantics, mat_diffuse, material_plan,
        two_sided_mats, hidden_mats)

    from .source_materials import write_export_metadata
    source_metadata = write_export_metadata(out_sub, mesh, mat_diffuse, generated_bumps)
    if source_metadata:
        print('[pmx-materials] wrote:', source_metadata)

    # PLY 写入: MESH_FLAG_ALPHA 与 mtl blend 同源 (plan)。
    # 2026-08-17 晚 (GOH 对照): 0x0002 只给 blend 半透明材质; test 镂空材质
    # 不带 (GOH 304 例 test 全为 0x0C15 无 0x0002)。
    # 同一贴图可被眼白/瞳孔等不同材质共享；PLY flag 必须用材质级 plan。
    alpha_mats = {name for name, blend in material_plan.items()
                  if blend == 'blend'}
    if plan:
        print('[8.6] alpha MESH (MESH_FLAG_ALPHA):', sorted(alpha_mats))
    split_plan = {
        'required': False, 'available': False, 'total_records': None,
    }
    prepared_parts = None
    part_filenames = [skin_name + '.ply']
    if multipart_enabled:
        mesh_data = mesh.data
        try:
            mesh_data_key = mesh_data.as_pointer()
        except (AttributeError, RuntimeError, ReferenceError):
            mesh_data_key = id(mesh_data)

        def _same_mesh_data(value):
            try:
                return value.as_pointer() == mesh_data_key
            except (AttributeError, RuntimeError, ReferenceError):
                return value is mesh_data

        from .sphere_uv import sphere_uv_layer
        want_stride = ((GAME_SKIN_BUMP_STRIDE if bump_mats else GAME_SKIN_STRIDE)
                       + (8 if sphere_uv_layer(mesh.data) is not None else 0))
        hint_stride = None
        if split_plan_hint and split_plan_hint.get('parts'):
            hint_stride = split_plan_hint['parts'][0].get('stride')
        reusable_hint = bool(
            split_plan_hint and split_plan_hint.get('available')
            and split_plan_hint.get('record_limit') == split_record_limit
            and split_plan_hint.get('attachment_bone') == mesh_parent_name
            and hint_stride == want_stride
            and all(_same_mesh_data(part.get('mesh'))
                    for part in split_plan_hint.get('parts', ())))
        if (split_plan_hint and split_plan_hint.get('available')
                and hint_stride != want_stride):
            print('[auto-split] drop frozen plan: stride', hint_stride,
                  '!=', want_stride)
        if reusable_hint:
            split_plan = split_plan_hint
            print('[auto-split] reusing frozen run_full plan:',
                  len(split_plan['parts']), 'parts')
        else:
            split_plan = _plan_game_auto_split(
                mesh, tgt, skip_mats=hidden_mats, log=True,
                mdl_content=mdl_content, entity_name=skin_name,
                record_limit=split_record_limit, toon_shader=toon_shader,
                bump_mats=bump_mats)
        if split_plan['required'] and not split_plan['available']:
            raise RuntimeError(_(
                "mowas2.err.auto_split_unavailable",
                vertices=split_plan['total_records']))
        if split_plan['available']:
            prepared_parts = split_plan['parts']
            part_filenames.extend(
                '%s_split%02d.ply' % (skin_name, index)
                for index in range(1, len(prepared_parts)))
            for split_filename in part_filenames[1:]:
                mdl_content = _append_additional_direct_volume_view(
                    mdl_content, mesh_parent_name, split_filename)

    written_parts = []
    payloads = (prepared_parts if prepared_parts is not None else [None])
    for part_index, (part_filename, payload) in enumerate(
            zip(part_filenames, payloads)):
        part_path = os.path.join(out_sub, part_filename)
        if payload is None:
            written = export_ply_game(
                part_path, mesh, tgt,
                alpha_mats=alpha_mats,
                two_sided_mats=two_sided_mats,
                skip_mats=hidden_mats,
                bump_mats=bump_mats)
        else:
            written = export_ply_game(
                part_path, mesh, tgt,
                alpha_mats=alpha_mats,
                two_sided_mats=two_sided_mats,
                prepared_data=payload,
                bump_mats=bump_mats)
        _validate_exported_ply_contract(
            part_path, out_sub, hidden_mats, alpha_mats, two_sided_mats,
            material_semantics, mat_diffuse, written)
        written_parts.append(written)
        if payload is not None:
            summary = split_plan['part_summaries'][part_index]
            if (written['vertices'] != summary['records']
                    or written['triangles'] != summary['triangles']):
                raise RuntimeError(
                    'Auto-split payload changed between planning and writing')

    if prepared_parts is not None:
        if sum(part['triangles'] for part in written_parts) != \
                split_plan['total_triangles']:
            raise RuntimeError(
                'Auto-split triangle total changed between planning and writing')
        print('[auto-split] wrote:', [
            '%s (%dv/%dt)' % (filename, result['vertices'],
                              result['triangles'])
            for filename, result in zip(part_filenames, written_parts)
        ])

    with open(os.path.join(out_sub, skin_name + '.mdl'), 'wb') as handle:
        handle.write(mdl_content.encode(mdl_encoding))

    kept_split_paths = {
        os.path.normcase(os.path.abspath(os.path.join(out_sub, filename)))
        for filename in part_filenames[1:]
    }
    for stale_path in stale_split_paths:
        if os.path.normcase(os.path.abspath(stale_path)) in kept_split_paths:
            continue
        try:
            os.remove(stale_path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(_(
                "mowas2.err.cleanup_failed", path=stale_path,
                error=exc)) from exc

    if mesh.get('mowas2_source_mode') == 'hs2':
        from .hs2_surface_preview import write as write_hs2_surface
        try:
            write_hs2_surface(out_sub, mesh, packed_normals={
                name: stem for name, stem in mat_bump.items()
                if normal_encodings_by_stem.get(stem) == 'rgb-opengl'})
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print('[hs2-surface] native export retained; optional Blender surface skipped:', exc)
    print('=' * 60)
    return out_sub


from .support_diagnostics import trace_operation as _trace_operation


@_trace_operation('gem2.pmx_export_all')
@_readable_mesh_export
def export_all(mesh, tgt, output_dir=None, skin_name='skin',
               texture_format='TGA', nvtt_path=None, toon_shader=True,
               export_route=None, auto_split_over_limit=False,
               split_record_limit=GAME_VERTEX_LIMIT,
               split_plan_hint=None, _summary=None):
    """Stage one complete entity, then use the shared owned-asset transaction.

    The historical pipeline manifest remains an audit, not deletion authority.
    ``_summary`` optionally exposes retained-file warnings without changing the
    public directory-string result or relying on active-scene/global state.
    """
    if _summary is not None and not isinstance(_summary, dict):
        raise TypeError('Export summary must be a dictionary')
    root = os.path.abspath(output_dir or OUT_DEFAULT)
    validated_name = _validate_entity_name(skin_name)
    out_sub = _entity_output_dir(root, validated_name)
    # The manifest audit is written after the staged export has completed.
    # Resolve settings from the mesh/target owners here instead of relying on
    # the active UI scene (which may be a different Blender scene in batch or
    # multi-scene workflows).
    operation_scene = _scene_for_objects(mesh, tgt)
    export_key = os.path.normcase(os.path.abspath(out_sub))
    if export_key in _ACTIVE_ENTITY_EXPORTS:
        raise RuntimeError(
            'Another export is already writing this entity directory: '
            + out_sub)
    _assert_output_does_not_delete_source_textures(out_sub, mesh)
    from .export_orientation import inspect_orientation, messages, oriented_object
    orientation = inspect_orientation(mesh, mesh.data)
    orientation_rows = orientation.rows(mesh.name)
    for message in messages(orientation_rows):
        print('[export]', message)
    if orientation.flipped or orientation.normals:
        split_plan_hint = None
    os.makedirs(os.path.dirname(root), exist_ok=True)
    _ACTIVE_ENTITY_EXPORTS.add(export_key)
    try:
        for attempt in range(2):
            stage_root = tempfile.mkdtemp(
                prefix='.%s_pipeline_stage_' % validated_name,
                dir=os.path.dirname(root))
            stage_sub = _entity_output_dir(stage_root, validated_name)
            try:
                with oriented_object(mesh, orientation) as export_mesh, _preserve_export_material_state(export_mesh):
                    _export_all_once(
                        export_mesh, tgt, output_dir=stage_root,
                        skin_name=validated_name,
                        texture_format=texture_format, nvtt_path=nvtt_path,
                        toon_shader=toon_shader, export_route=export_route,
                        auto_split_over_limit=auto_split_over_limit,
                        split_record_limit=split_record_limit,
                        split_plan_hint=split_plan_hint)

                manifest_name = '.gem2_export_manifest.json'
                from .multipart_export import (
                    _commit_staged_files, _relative_files)
                generated_files = _relative_files(stage_sub)
                audit = None
                if str(mesh.get('mowas2_source_mode', '')) == 'mmd':
                    audit = {
                        'source_pmx': _resolve_source_pmx_path(mesh),
                        'pipeline_file': os.path.abspath(__file__),
                        'pipeline_sha256': _route_target_sha256(__file__),
                        'deform_segments_version': int(mesh.get(
                            'mowas2_standard_mmd_deform_segments_version', 0)),
                        'target_mdl': str(tgt.get('gem2_mdl_path', '')),
                        'shoulder_mode': mesh.get('mowas2_shoulder_mode'),
                        'shoulder_ratio': mesh.get('mowas2_shoulder_narrow_ratio'),
                        'source_shoulder_width': mesh.get('mowas2_standard_source_shoulder_width'),
                        'shoulder_policy': 'source_arm_mass_with_same_side_shoulder_clavicle',
                        'shoulder_weight_version': int(mesh.get('mowas2_standard_mmd_anim_weight_version', 0)),
                        'standard_torso_settings': _standard_mmd_torso_settings(
                            operation_scene),
                        'neck_profile_settings': _standard_mmd_neck_profile_settings(),
                        'neck_profile_result': str(mesh.get('mowas2_neck_profile_details', '')),
                        'artifact_sha256': {
                            name: _route_target_sha256(os.path.join(stage_sub, name))
                            for name in generated_files
                            if name.lower().endswith(('.ply', '.mdl', '.def'))},
                    }
                from . import goh_hand_profile as hand_policy
                hand_props = getattr(operation_scene, 'mowas2_props', None)
                hand_effective = _goh_hand_profile(operation_scene)
                hand_audit = {
                    'route': str(export_route or getattr(hand_props, 'export_route', '')),
                    'requested': str(getattr(hand_props, 'goh_hand_profile', 'LEGACY')),
                    'effective': hand_effective,
                    'frozen_profile': str(mesh.get(hand_policy.PROPERTY, '')),
                    'matches_frozen': not hand_policy.needs_rebuild(mesh, hand_effective),
                    'legacy_curl_enabled': _goh_finger_curl(operation_scene),
                    'policy_version': hand_policy.VERSION,
                }
                with open(os.path.join(stage_sub, manifest_name), 'w',
                          encoding='utf-8') as handle:
                    json.dump({'version': 1, 'files': generated_files,
                               'hand_profile_audit': hand_audit,
                               'standard_mmd_audit': audit}, handle,
                              ensure_ascii=True, indent=2)
                    handle.write('\n')

                # Share ownership with ordinary/native export. Legacy
                # filename-only records and matching split names cannot prove
                # an old file is generated, unchanged or no longer referenced.
                # Include the audit in the new hash record, preserving its
                # existing fields and allowing safe cross-entry handoff.
                from . import sidecar_files
                from .export_files import path_identity
                sidecar_files.write_metadata(stage_sub)
                cleanup = sidecar_files.prepare_asset_commit(out_sub, stage_sub)
                stale_owned = {path_identity(name) for name in cleanup['stale']}
                _commit_staged_files(stage_sub, out_sub,
                    lambda relative: path_identity(relative) in stale_owned)
                if _summary is not None:
                    if orientation_rows:
                        _summary.setdefault('export_recovery', []).extend(orientation_rows)
                    _summary.update(output_dir=out_sub,
                                    generated_files=generated_files,
                                    retained_output_files=cleanup['retained'])
                if cleanup['retained']:
                    print('[pmx-export] ' + _(
                        'export_assets.retained_output_files',
                        files=', '.join(cleanup['retained']))[:1024])
                return out_sub
            except Exception as exc:
                missing_path = _missing_export_artifact_in_exception(
                    exc, stage_sub)
                if attempt or not missing_path:
                    raise
                print('[export-retry] generated artifact disappeared during '
                      'export:', missing_path)
                print('[export-retry] rebuilding the complete entity once from '
                      'the original Blender texture sources')
            finally:
                shutil.rmtree(stage_root, ignore_errors=True)
    finally:
        _ACTIVE_ENTITY_EXPORTS.discard(export_key)


def _close_fit_options(props):
    from .close_fit import settings_from_props
    return settings_from_props(props)


@_transactional_pipeline_entry
def _run_full_legacy(output_dir=None, ground_z=GROUND_Z, protect_face=True,
             protect_tight=True, enable_decimate=False, skin_name='skin',
             pmx_path=None, texture_format='TGA', nvtt_path=None,
             toon_shader=True, export_route=None,
             auto_split_over_limit=False,
             split_record_limit=GAME_VERTEX_LIMIT,
             close_fit=None, _summary=None):
    """完整移植 (对齐/绑定/减面可选/导出)。

    2026-08-17 晚: enable_decimate 默认 False —— 用户流程默认不减面
    (KK/pmx 顶点数通常 <65535, 直接导出; 减面是可选优化, 需手动开启)。
    skin_name: GOH Entity 资源名，输出 <name>/<name>.def/.mdl/.ply。
    auto_split_over_limit: GOH/MOWAS2/CUSTOM 将最终记录无损分区到多个 PLY，优先于减面。
    split_record_limit: 每个 PLY 的自定义最终记录上限，范围 3..65535。
    """
    global _mowas2_settings_restore_depth
    if not output_dir:
        output_dir = OUT_DEFAULT
    split_record_limit = int(split_record_limit)
    if split_record_limit < 3 or split_record_limit > GAME_VERTEX_LIMIT:
        raise ValueError('Split record limit must be between 3 and 65535')
    skin_name = _validate_entity_name(skin_name)
    os.makedirs(output_dir, exist_ok=True)
    src, tgt, mesh, root = resolve_scene()
    operation_scene = _scene_for_objects(src, tgt, mesh)
    _assert_legacy_pmx_scene(mesh, tgt)
    pmx_path = _resolve_source_pmx_path(mesh, src, pmx_path)
    props = getattr(operation_scene, 'mowas2_props', None)
    target_mdl = str(tgt.get('gem2_mdl_path') or '')
    _assert_standard_mmd_geometry_current(mesh, src, scene=operation_scene)
    effective_route = export_route or _infer_export_route(target_mdl)
    if effective_route == 'GOH':
        # A four-stage standard MMD source must land on the animation-matching
        # long-arm rest. GOH .anm reproduces the forearm exactly on the long
        # template (fore_ratio 1.0000) but stretches it 8-9% on the short one
        # (1.0803 / 1.0914), which pushes the elbow off the modelled crease and
        # reads as a bent upper arm with crushed ends. The helper only ever
        # swaps the two BUNDLED rests; a custom MDL is left untouched.
        if _standard_mmd_route_source(src) is not None:
            try:
                src, tgt, mesh, root, swapped = (
                    _ensure_bundled_target_variant(
                        src, tgt, mesh, root, pmx_path=pmx_path,
                        force_long=True, allow_frozen_rebuild=False))
                if swapped:
                    target_mdl = str(tgt.get('gem2_mdl_path') or '')
                    print('[0.5] standard-MMD source: switched to the '
                          'long-arm GOH rest (animation-matching)')
            except RuntimeError as exc:
                # Frozen snapshot without a readable PMX cannot be rebuilt.
                print('[0.5] long-arm rest swap skipped:', exc)
        _assert_goh_source_target(src, tgt.get('gem2_mdl_path'))
    # CUSTOM likewise preserves the explicitly selected target verbatim.
    target_mdl = str(tgt.get('gem2_mdl_path') or '')
    effective_route = _validate_export_route_target(effective_route, target_mdl)
    multipart_enabled = bool(
        auto_split_over_limit
        and effective_route in {'GOH', 'MOWAS2', 'CUSTOM'})
    if effective_route == 'MOWAS2':
        toon_shader = False
    goh_restore_original_target_rest(tgt)
    # 旧场景兼容：PMX 管线始终使用历史 frame-0 显示约定；若场景曾被
    # 临时 human-normalized 版本污染，从保留的 raw MDL 元数据恢复。
    if tgt is not None:
        _ensure_legacy_frame0_rest(tgt)
    print('=' * 60)
    print('GOH PMX→GEM2 pipeline v2 (compact PLY, optional safe split)')
    print('  src:', src.name, '| tgt:', tgt.name, '| mesh:', mesh.name)
    print('  pmx:', pmx_path or '(none)')

    # 状态检测: mesh 是否已冻结 (freeze_mesh 后无 ARMATURE modifier / 已绑到 tgt)
    already_frozen = mesh.get('mowas2_frozen') or (
        not any(m.type == 'ARMATURE' for m in mesh.modifiers)
        and mesh.parent == tgt)
    # 冻结后修改脚部、肩宽、头颈或瞳孔选项，原本会在这里回 PMX 重新导入并重
    # 对齐（即"导出自动替换"：覆盖手工调好的模型，并重跑所有手臂通道导致
    # 手套脱节/手臂扭曲）。2026-09-19 起导出不再自动重导——当前场景的冻结
    # 网格原样导出；若确实改了几何选项，请先手动跑对齐算子再导出。
    if already_frozen and _align_options_changed(mesh, src):
        print('[export] 选项标记与冻结网格不一致，但导出不再自动重导；'
              '当前冻结网格原样导出（如需应用改动请先手动对齐）')
    print('[pre] already_frozen:', already_frozen)

    if not already_frozen:
        # 0. snapshot: the entry-point transaction already captured the
        # pre-route scene.  Do not overwrite it here after target-variant
        # selection has had a chance to replace the animation rest.
        snap = _pipeline_snapshot_path(output_dir, '_run_full_legacy')
        print('[0] snapshot:', snap)

        print('[1] rigids removed:', _cleanup_source_physics(src, mesh, root, tgt))
        # Same-data duplicate cleanup must not affect other models/scenes.
        # Preserve evaluated expressions until freeze_mesh consumes them.
        _cleanup_source_mesh_instances(src, mesh, root, tgt)
        tgt, mode, mirrored = _align_source_pre_freeze(
            src, tgt, mesh, root, ground_z)

        # 5. freeze
        freeze_aligned_mesh(mesh, src, tgt, mirrored, mode)
        _goh_stamp_lower_body_policy(mesh, operation_scene)
        goh_shape_standard_mmd_neck_profile(mesh, src, tgt)
        forearm_result = goh_retarget_mmd_forearm_geometry(
            mesh, src, tgt, mirrored=mirrored, source_mode=mode)
        if forearm_result.get('changed'):
            print('[5.1] MMD forearm/wrist geometry:', forearm_result['changed'])
        elbow_share = goh_share_elbow_stretch_geometry(
            mesh, src, tgt, mirrored=mirrored)
        if elbow_share.get('changed'):
            print('[5.12] elbow share toward GOH hand2:', elbow_share['changed'])
        upper_arm_result = goh_retarget_standard_mmd_upper_arm_geometry(
            mesh, src, tgt, mirrored=mirrored)
        if upper_arm_result.get('changed'):
            print('[5.15] standard-MMD upper-arm crease:',
                  upper_arm_result['changed'])
        # GFA 后任一源分支都可能改变脚底；归一化只读取源 ankle 权重，
        # 不改变 KK/MMD 的骨骼对齐分支。
        normalize_foot_geometry(mesh, src, tgt, ground_z)
        mesh['mowas2_frozen'] = True
        mesh['mowas2_mirrored'] = mirrored
        mesh['mowas2_source_mode'] = mode
        mesh['mowas2_shoulder_mode'] = _goh_shoulder_mode(operation_scene)
        mesh['mowas2_shoulder_narrow_ratio'] = float(
            _goh_shoulder_narrow_ratio(operation_scene))
        mesh['mowas2_shoulder_attach'] = str(
            _goh_shoulder_attach(operation_scene))
        mesh['mowas2_shoulder_attach_version'] = NARROW_BLEND_ATTACH_VERSION
        mesh['mowas2_mmd_hand_chain_version'] = MMD_HAND_CHAIN_UNSCALED_VERSION
        mesh['mowas2_arm_bone_ends_version'] = GOH_ARM_BONE_ENDS_VERSION
        mesh['gem2_narrow_shoulder_mesh'] = bool(
            _goh_shoulder_mode(operation_scene) == 'SKELETON')
        print('[5] frozen')

        # 5.05 方案 C: 冻结网格已固化窄肩形状，换回原动画骨架供绑定/导出。
        #     rest 与动画匹配骨架逐骨一致 → 预览肩宽 = 动画肩宽。
        tgt = _plan_c_bind_back_to_original(mesh, tgt)

    else:
        # 复用首次对齐判定的镜像方向（冻结时已写入 mesh 属性）
        mirrored = bool(mesh.get('mowas2_mirrored'))
        print('[skip] align already done, mirrored:', mirrored)

    # 冻结几何修正放在分支外：v133 对齐快照可即时重算身形、头颈和瞳孔。
    # 旧 v132 身形必须由 _align_options_changed 从 PMX 干净重建。
    body_result = goh_adjust_body_curve_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if body_result.get('changed'):
        print('[5.2] body curve / foot1 spacing:', body_result['changed'])
    upper_xy_result = goh_adjust_upper_body_xy_thickness(
        mesh, src, tgt, mirrored=mirrored)
    if upper_xy_result.get('changed'):
        print('[5.21] upper-body XY thickness:',
              upper_xy_result['changed'])
    ankle_result = goh_smooth_ankle_junction(mesh, tgt, force=True)
    if ankle_result.get('changed'):
        print('[5.25] ankle junction:', ankle_result['changed'])
    arm_inset_result = goh_adjust_arm_inset_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if arm_inset_result.get('changed'):
        print('[5.3] rigid whole-arm inset:', arm_inset_result['changed'])
    elbow_share = goh_share_elbow_stretch_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if elbow_share.get('changed'):
        print('[5.12] elbow share toward GOH hand2:', elbow_share['changed'])
    if detect_source_mode(src=src, tgt=tgt) == 'kk':
        # After body sliders, before arm baseline: keep collar overlap stable
        # on both align-only and full export, including later bound previews.
        goh_scale_neck_follow_geometry(mesh, src)
    arm_thick_result = goh_adjust_arm_thickness_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if arm_thick_result.get('changed'):
        print('[5.35] arm thickness:', arm_thick_result['changed'])
    arm_straight = goh_straighten_upper_arm_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if arm_straight.get('changed'):
        print('[5.36] upper-arm axis straightened:', arm_straight['changed'])
    shoulder_inset_result = goh_adjust_shoulder_inset_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if shoulder_inset_result.get('changed'):
        print('[5.4] clavicle/shoulder inset:',
              shoulder_inset_result['changed'])
    shoulder_height_result = goh_adjust_shoulder_height_geometry(
        mesh, src, tgt, mirrored=mirrored)
    if shoulder_height_result.get('changed'):
        print('[5.41] shoulder height to KK pad:',
              shoulder_height_result['changed'])
    neck_result = goh_scale_neck_follow_geometry(mesh, src)
    if neck_result.get('changed'):
        print('[5.06] neck/accessory follow:', neck_result['changed'])
    pupil_result = goh_fix_pupil_depth_geometry(mesh, src)
    if pupil_result.get('changed'):
        print('[5.07] pupil depth geometry:', pupil_result['changed'])

    # 6. casting + bind + transfer
    # run_full 可在 align_only 或上一次完整导出后再次执行；绑定完成后
    # 权重组已是目标名，重复 casting/transfer 会叠加 Armature modifier。
    vg_names = [vg.name for vg in mesh.vertex_groups]
    target_mods = [m for m in mesh.modifiers
                   if m.type == 'ARMATURE' and m.object == tgt]
    already_bound = (mesh.parent is tgt
                     and vg_names == TGT_VG_ORDER
                     and len(vg_names) == len(TGT_VG_ORDER)
                     and bool(target_mods))
    if already_bound:
        for extra in target_mods[1:]:
            mesh.modifiers.remove(extra)
        merged = 0
        print('[6] already bound: skip casting/transfer')
    else:
        merged = bone_casting(mesh, src)
        for key in ('mowas2_wrist_geometry_version',
                    'mowas2_wrist_geometry_count',
                    'mowas2_wrist_geometry_delta',
                    'mowas2_wrist_stitch_version',
                    'mowas2_wrist_stitch_count',
                    'mowas2_arm_shoulder_deform_version',
                    'mowas2_arm_shoulder_deform_details',
                    'mowas2_narrow_pivot_fit_version',
                    'mowas2_narrow_pivot_fit_details',
                    'mowas2_shoulder_girdle_smooth_version',
                     'mowas2_shoulder_girdle_smooth_signature',
                    'mowas2_shoulder_girdle_smooth_details',
                    'mowas2_shoulder_blade_guard_version',
                     'mowas2_shoulder_blade_guard_signature',
                    'mowas2_shoulder_blade_guard_details',
                     'mowas2_shoulder_tip_tuck_version',
                     'mowas2_shoulder_tip_tuck_signature',
                     'mowas2_shoulder_tip_tuck_details',
                     'mowas2_shoulder_round_version',
                     'mowas2_shoulder_round_signature',
                     'mowas2_shoulder_round_details',
                    'mowas2_elbow_crease_brace_version',
                    'mowas2_elbow_crease_brace_details'):
            if key in mesh:
                del mesh[key]
        bind_and_transfer(mesh, tgt, mirrored)
        print('[6] casting', merged, '| bound & transferred')

    anim_shoulder_result = goh_reweight_standard_mmd_narrow_shoulder(
        mesh, src, tgt, mirrored=mirrored)
    if anim_shoulder_result.get('changed'):
        print('[6.1] PMX animated shoulder:',
              anim_shoulder_result['changed'])
    # [6.12] chest/arm weight peel DISABLED 2026-09-19: CONFIRMED CULPRIT for the
    # shoulder/blade/back motion (user isolation test). My addition, not in the
    # old workshop version. Left disabled.
    chest_peel = {'changed': 0, 'skipped': 'disabled 2026-09-19'}
    if chest_peel.get('changed'):
        print('[6.12] chest/arm weight peel:', chest_peel['changed'])
    # [6.122] shoulder-blade guard -- RE-ENABLED 2026-09-19 for final
    # confirmation (chest peel confirmed culprit; now verifying blade guard is
    # clean). The v23 influence gate that regressed width is gone (old KK branch
    # restored), so no width regression from this path.
    standard_mmd = str(mesh.get('mowas2_source_mode', '')) == 'mmd'
    continuous_arms = str(mesh.get('mowas2_source_mode', '')) in {'mmd', 'kk'}
    # Both routes keep source arm response after continuous segment freezing.
    # Legacy cap/elbow rewrites must not overwrite the shared shoulder pass.
    blade = ({'changed': 0} if continuous_arms else
             goh_protect_shoulder_blade_weights(mesh, tgt, mirrored=mirrored))
    if blade.get('changed'):
        print('[6.122] shoulder-blade guard:', blade['changed'])
    # [6.13] elbow hand1/hand2 blend -- RE-ENABLED 2026-09-19 per user: elbow
    # is separate from shoulder/blade drag, user wants the elbow mix kept.
    elbow_w = ({'changed': 0} if continuous_arms else
               goh_blend_elbow_joint_weights(mesh, tgt, mirrored=mirrored))
    if elbow_w.get('changed'):
        print('[6.13] elbow hand1/hand2 blend:', elbow_w['changed'])
    # [6.135] elbow crease brace -- RE-ENABLED 2026-09-19 per user: elbow
    # crease fix, does not affect shoulder/blade drag; user will redo shoulder
    # later so leaving this elbow fix in place.
    elbow_brace = ({'changed': 0} if continuous_arms else
                   goh_brace_elbow_crease_weights(mesh, tgt, mirrored=mirrored))
    if elbow_brace.get('changed'):
        print('[6.135] elbow crease brace:', elbow_brace['changed'])
    # [6.14] shoulder girdle weight smooth -- RE-ENABLED 2026-09-19 per user
    # (final shoulder-function check; user expects it clean). My addition, not
    # in old workshop version; round-2 flagged it may spread hand1 toward the
    # blade, so watch the shoulder/blade/back motion in-game.
    # [6.14] DISABLED: 任何权重平滑都会带来贴图问题 → girdle 拉普拉斯平滑关闭。
    # 函数体保留供诊断；打上 marker 防止 _align_options_changed 反复重建。
    mesh['mowas2_shoulder_girdle_smooth_version'] = SHOULDER_GIRDLE_SMOOTH_VERSION
    mesh['mowas2_shoulder_girdle_smooth_signature'] = _shoulder_pass_signature(
        'girdle_smooth', operation_scene)
    print('[6.14] shoulder girdle weight smooth: DISABLED (smoothing -> texture '
          'artefacts)')
    # [6.145] shoulder-tip tuck -- pull the deltoid apex inward + slightly down
    # by shifting a tunable fraction of clavicle weight onto hand1 (upper arm,
    # inferior-medial to the acromion).  My addition, not in the old workshop
    # version; preserves {clavicle, hand1, hand2} mass per vertex, keeps a
    # clavicle residue, so the shoulder line still reads and the tip still
    # follows the arm.  Watch the apex in-game: if it dips too low, lower
    # SHOULDER_TIP_TUCK_AMOUNT / H2_SHARE; if not enough, raise AMOUNT.
    tip_tuck = ({'changed': 0} if continuous_arms else
                goh_tuck_shoulder_tip_inward_down(mesh, tgt, mirrored=mirrored))
    if tip_tuck.get('changed'):
        print('[6.145] shoulder-tip tuck inward/down:', tip_tuck['changed'])
    # [6.146] shoulder deltoid round -- the girdle only relaxes the seam, so a
    # clavicle-dominant cap / hand1-dominant shaft can still read flat/boxy.
    # Smooth the whole triad cap field with a wide, cap-centred falloff (no
    # seam mask) to round the outward silhouette -- the "old round shoulder".
    # Runs last so it rounds whatever blade guard / tip tuck left behind.
    # Mass on {clavicle, hand1, hand2} preserved; ik_updown/body untouched;
    # no vertex moves.  Strength / passes are panel-tunable (0 = off).
    round_res = ({'changed': 0} if continuous_arms else
                 goh_round_shoulder_deltoid_weights(mesh, tgt, mirrored=mirrored))
    if continuous_arms:
        print('[6.12-6.146] retain source shoulder/elbow weights; '
              'legacy arm post-processing skipped')
    if round_res.get('changed'):
        print('[6.146] shoulder deltoid round:', round_res['changed'])
    if standard_mmd:
        goh_bridge_standard_mmd_neck_weights(mesh, src, tgt)
    # 6.15 plan-C pivot fit is WITHDRAWN: it fitted the skin to the frozen
    # joint, which BVH ray tests show sits OUTSIDE the shoulder-cap shell
    # (signed normal +0.218 left), so the cap rotated about a point outside the
    # body. The vanilla hand1 rest is the one inside the shell (-0.098 left).
    print('[6.15] plan-C shoulder pivot fit: skipped (withdrawn)')
    # 6.2 deform-weight rewrite (v1) is withdrawn: peeling ik_updown onto
    # clavicle/hand1 pulled chest with the arm, and rewriting the hand1/hand2
    # mix along the GOH shaft made the upper-arm bend worse. Keep the helper
    # for diagnostics only.
    print('[6.2] arm/shoulder deform weights: skipped (v1 withdrawn)')
    if (_goh_kk_collar_soften_enabled(operation_scene)
            and (str(mesh.get('mowas2_source_mode', '')) == 'kk' or (
                src is not None and src.type == 'ARMATURE' and (
                    sum(1 for bone in src.data.bones
                        if bone.name.casefold().startswith('cf_')) >= 6)))):
        collar_result = goh_soften_kk_collar_weights(mesh, src, tgt)
        if collar_result.get('changed'):
            print('[6.25] KK collar soften:', collar_result['changed'])
    elif (str(mesh.get('mowas2_source_mode', '')) == 'kk'
          and not _goh_kk_collar_soften_enabled(operation_scene)):
        print('[6.25] KK collar soften: DISABLED for narrow SKELETON')
    # 6.4 方案 C 专用：**冻结手链保持原样**（freeze 时源手链已按窄骨架对齐、
    #     本身就是完整垂直线条）。recover_wrist_anchor 会把整个手链按
    #     「源腕→目标腕」统一 delta 拉回原骨架宽位，破坏窄肩连贯并形成
    #     前臂/腕掌接缝（用户实测「被吸附到原骨骼位置」）；因此方案 C
    #     下完全跳过它的几何移动，手链顶点以 freeze 姿态直接进入蒙皮。
    #     非方案 C 维持原通用复位流程。goh_stitch_wrist_to_handrot 只做
    #     权重迁移（不动几何），两模式都保留。
    if bool(mesh.get('gem2_narrow_shoulder_mesh')):
        print('[6.4] plan-C: frozen hand-chain kept as-is (no wrist pull-back)')
    else:
        wrist_recovered = goh_recover_wrist_anchor(
            mesh, src, tgt, mirrored=mirrored)
        if wrist_recovered:
            print('[6.4] wrist anchor geometry restored:', wrist_recovered)
    wrist_weights_cleaned = goh_stitch_wrist_to_handrot(mesh, tgt)
    if wrist_weights_cleaned:
        print('[6.5] legacy wrist weights restored:', wrist_weights_cleaned)
    if close_fit and close_fit.get('enabled'):
        from .close_fit import apply as apply_close_fit
        close_fit_report = apply_close_fit(mesh, close_fit)
        print('[6.6] close-fit overlay:', close_fit_report)

    # 7. 自动拆分优先于减面。规划器冻结最终记录后只重映射各 PLY 的
    # 局部 u16 索引；GOH/MOWAS2/CUSTOM 均保留多骨、双权重与跨文件材质。
    preview_hidden_mats = set()
    for material in mesh.data.materials:
        if not material:
            continue
        alpha = _material_static_alpha(material)
        if alpha is not None and alpha <= 1e-4:
            preview_hidden_mats.add(material.name)
    split_preview = None
    if multipart_enabled:
        split_preview = _plan_game_auto_split(
            mesh, tgt, skip_mats=preview_hidden_mats, log=True,
            entity_name=skin_name, record_limit=split_record_limit,
            toon_shader=toon_shader)
    split_will_handle_limit = bool(
        split_preview and split_preview['required']
        and split_preview['available'])
    if split_will_handle_limit:
        nf = len(mesh.data.polygons)
        nv = split_preview['total_records']
        print('[7] decimation bypassed: auto-split will preserve all', nf,
              'faces | records:', nv)
    elif enable_decimate:
        # Reduce only as far as the real compact-record u16 limit requires.
        nf = decimate_global(
            mesh, target_faces=len(mesh.data.polygons), arm=tgt,
            protect_face=protect_face, protect_tight=protect_tight,
            skip_mats=preview_hidden_mats)
        nv = _indexed_export_vertex_count(
            mesh, tgt, skip_mats=preview_hidden_mats)
        print('[7] decimated:', nf, 'faces | indexed records:', nv,
              '(limit %d)' % GAME_VERTEX_LIMIT)
        if nv > GAME_VERTEX_LIMIT:
            raise RuntimeError(_(
                "mowas2.err.decimated_vertex_limit", vertices=nv))
    else:
        nf = len(mesh.data.polygons)
        if split_preview is not None:
            nv = split_preview['total_records']
            print('[7] decimation skipped:', nf,
                  'faces | indexed records:', nv,
                  '| exporter limit:', GAME_VERTEX_LIMIT)
        else:
            nv = len(mesh.data.vertices)
            print('[7] decimation skipped:', nf, 'faces | raw verts:', nv,
                  '| indexed exporter will enforce the',
                  GAME_VERTEX_LIMIT, 'record limit')

    if _summary is not None:
        _summary['arm_skinning'] = json.loads(mesh.get('mowas2_continuous_arm_report', '{}'))
        _summary['arm_thickness'] = json.loads(mesh.get('mowas2_arm_thickness_details', '{}'))
    # 8.5 export (E6.29 抽为 export_all, 便于不重跑绑定/减面单独重做导出)
    return export_all(
        mesh, tgt, output_dir, skin_name=skin_name,
        texture_format=texture_format, nvtt_path=nvtt_path,
        toon_shader=toon_shader, export_route=effective_route,
        auto_split_over_limit=auto_split_over_limit,
        split_record_limit=split_record_limit,
        split_plan_hint=(split_preview if split_will_handle_limit else None),
        _summary=_summary)


def _goh_route_from_scene(export_route=None, scene=None):
    """Resolve only the route selector needed by the GOH boundary.

    The MOWAS2 implementation remains the source of truth for all scene
    resolution and binding details.  This small helper merely decides whether
    the dedicated GOH adapter should be entered.
    """
    explicit = normalize_export_route(export_route)
    if explicit:
        return explicit
    active = current_export_route()
    if active:
        return active
    try:
        scene = scene or bpy.context.scene
        targets = [obj for obj in scene.objects
                   if obj.type == 'ARMATURE' and obj.get('gem2_world_mats')
                   and not obj.get('gem2_narrow_shoulder')]
        if len(targets) == 1:
            return _infer_export_route(targets[0].get('gem2_mdl_path'))
    except (AttributeError, RuntimeError, TypeError):
        pass
    return ''


def run_full(output_dir=None, ground_z=GROUND_Z, protect_face=True,
             protect_tight=True, enable_decimate=False, skin_name='skin',
             pmx_path=None, texture_format='TGA', nvtt_path=None,
             toon_shader=True, export_route=None,
             auto_split_over_limit=False,
             split_record_limit=GAME_VERTEX_LIMIT,
             close_fit=None, _summary=None):
    """Dispatch GOH through its isolated boundary; preserve MOWAS2 behavior.

    The legacy runner is intentionally injected into ``goh_pipeline``.  GOH
    metadata preparation therefore has no import-time or business-logic
    dependency on the MOWAS2 module, while the existing implementation remains
    available as the compatibility backend until the new GOH assets arrive.
    """
    route = _goh_route_from_scene(export_route)
    runner_kwargs = {
        'output_dir': output_dir,
        'ground_z': ground_z,
        'protect_face': protect_face,
        'protect_tight': protect_tight,
        'enable_decimate': enable_decimate,
        'skin_name': skin_name,
        'pmx_path': pmx_path,
        'texture_format': texture_format,
        'nvtt_path': nvtt_path,
        'toon_shader': toon_shader,
        'export_route': route or export_route,
        'auto_split_over_limit': auto_split_over_limit,
        'split_record_limit': split_record_limit,
        'close_fit': close_fit,
    }
    if _summary is not None:
        runner_kwargs['_summary'] = _summary
    # All nested geometry/weight getters see the same effective route, even
    # when a script exports MOWAS2 while the panel is still set to GOH.
    with export_route_scope(route):
        if route != 'GOH':
            return _run_full_legacy(**runner_kwargs)

        from .goh_pipeline import dispatch_legacy_compat
        scene = getattr(bpy.context, 'scene', None)
        props = getattr(scene, 'mowas2_props', None) if scene is not None else None
        target_mdl = getattr(props, 'mdl_path', None) if props is not None else None
        future_skeleton = None
        future_animations = ()
        try:
            future_skeleton = scene.get('gem2_goh_future_skeleton', '')
            future_animations = scene.get('gem2_goh_future_animations', ())
        except (AttributeError, TypeError, RuntimeError):
            pass
        return dispatch_legacy_compat(
            _run_full_legacy,
            runner_kwargs=runner_kwargs,
            scene=scene,
            source_pmx=pmx_path,
            target_mdl=target_mdl,
            future_skeleton=future_skeleton,
            future_animations=future_animations,
        )


def _pipeline_kwargs_from_props(props):
    """One parameter contract for both current and historical operators."""
    if props is None:
        return {}
    return {
        'output_dir': props.output_dir,
        'ground_z': props.ground_z,
        'protect_face': props.protect_face,
        'protect_tight': props.protect_tight,
        'enable_decimate': props.enable_decimate,
        'skin_name': props.skin_name or 'skin',
        'pmx_path': props.pmx_path,
        'texture_format': props.texture_format,
        'nvtt_path': props.nvtt_path or None,
        'toon_shader': bool(props.toon_shader and props.export_route != 'MOWAS2'),
        'export_route': props.export_route,
        'auto_split_over_limit': props.auto_split_over_limit,
        'split_record_limit': props.split_record_limit,
        'close_fit': _close_fit_options(props),
    }


def _invoke_pipeline_operator(operator, context):
    _restore_mowas2_settings(context.scene, force=False)
    _apply_export_route(context.scene.mowas2_props, src=_resolved_route_source())
    return context.window_manager.invoke_props_dialog(operator, width=760)


def _report_arm_skinning_warnings(operator, report, props=None, *, thickness=None):
    messages = list(dict.fromkeys(
        list(report.get('warnings') or []) + list((thickness or {}).get('warnings') or [])))
    for message in messages:
        operator.report({'WARNING'}, message)
    if messages and props is not None:
        props.report += '\nWARNING: ' + '\n'.join(messages)


def _execute_pipeline_operator(operator, context, success_key, failure_key):
    try:
        _restore_mowas2_settings(context.scene, force=False)
        props = getattr(context.scene, 'mowas2_props', None)
        if props is not None:
            _apply_export_route(props, src=_resolved_route_source())
        summary = {}
        out = run_full(**_pipeline_kwargs_from_props(props), _summary=summary)
        message = _(success_key, dir=out)
        if props is not None:
            props.report = message
        operator.report({'INFO'}, message)
        if props is not None and props.mmd_preset_warning:
            operator.report({'WARNING'}, props.mmd_preset_warning)
        from .export_options import report_asset_summary
        report_asset_summary(operator, summary)
        _report_arm_skinning_warnings(operator, summary.get('arm_skinning') or {}, props,
                                      thickness=summary.get('arm_thickness'))
        return {'FINISHED'}
    except Exception as exc:
        import traceback
        traceback.print_exc()
        operator.report({'ERROR'}, _(failure_key, error=exc))
        return {'CANCELLED'}


class MOWAS2_OT_AutoPipeline(bpy.types.Operator):
    bl_idname = "gem2.mowas2_auto_pipeline"
    bl_label = _("mowas2.op.pipeline.label")
    bl_description = _("mowas2.op.pipeline.desc")
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        return _invoke_pipeline_operator(self, context)

    def draw(self, context):
        _draw_pipeline_confirmation(self.layout, context.scene.mowas2_props)

    def execute(self, context):
        return _execute_pipeline_operator(
            self, context, 'mowas2.info.pipeline_done', 'mowas2.err.pipeline_failed')


# ═══════════════════════════════════════════════════════════════
#  MOWAS2 自动移植面板（面向普通用户：点几下按钮完成导模）
# ═══════════════════════════════════════════════════════════════

_MOWAS2_SETTINGS_ID = 'mowas2'
_MOWAS2_PERSISTED_PROPS = (
    'pmx_path', 'mdl_path', 'output_dir', 'export_route', 'auto_fix_textures',
    'mmd_import_preset', 'texture_format', 'nvtt_path', 'source_normal_encoding',
    'toon_shader', 'ground_z', 'protect_face', 'protect_tight',
    'enable_decimate', 'auto_split_over_limit', 'split_record_limit', 'export_highest_lod_only',
    'export_fix_headgear_root', 'native_export_target',
    'goh_tip_tuck_amount', 'goh_tip_tuck_keep', 'goh_tip_tuck_h2_share', 'goh_blade_guard_deep_medial', 'goh_girdle_smooth_band', 'goh_kk_shoulder_pad_fraction', 'goh_kk_chest_lift_scale', 'goh_kk_shoulder_min_above_arm', 'goh_shoulder_round_strength', 'goh_shoulder_round_passes',
    'skin_name',
    'goh_hand_split', 'goh_gfa_longarm',
    'goh_enlarge_head', 'goh_head_scale', 'goh_head_neck_follow',
    'goh_alpha_test', 'goh_face_decal_cutout',
    'goh_fix_pupil_depth', 'goh_pupil_clearance',
    'close_fit_enable', 'close_fit_sheer', 'close_fit_copy_weights',
    'close_fit_hide_inner', 'close_fit_reorder', 'close_fit_inflate',
    'close_fit_inflate_distance', 'close_fit_inner_gap',
    'close_fit_contain', 'close_fit_contain_clearance',
    'goh_ik_updown_scale', 'goh_ik_updown_multiplier', 'goh_foot_scale',
    'goh_foot1_spacing', 'goh_thigh_width', 'goh_calf_width',
    'goh_hip_thickness', 'goh_thigh_thickness', 'goh_calf_thickness',
    'goh_arm_span_scale', 'goh_arm_thickness', 'goh_hand_thickness', 'goh_upper_arm_thickness',
    'goh_arm_thickness_include_hands',
    'goh_animation_shoulder_width',
    'goh_shoulder_scale',
    'goh_shoulder_inset', 'goh_shoulder_mode', 'goh_shoulder_narrow_ratio',
    'goh_standard_source_shoulder_width',
    'goh_standard_torso_mode', 'goh_standard_torso_bulk',
    'goh_standard_torso_lift', 'goh_standard_torso_lift_strength',
    'goh_shoulder_attach',
    'goh_torso_ik_merge',
    'goh_iklr_keep',
    'goh_hand_clamp', 'goh_wrist_stitch', 'goh_finger_curl', 'goh_hand_profile',
    'named_export_preset',
    'human_rest_duplicate_mesh', 'human_rest_exact_reverse',
)
_MOWAS2_PRESET_PROPS = tuple(
    name for name in _MOWAS2_PERSISTED_PROPS
    if name not in {
        'pmx_path', 'output_dir', 'skin_name', 'named_export_preset', 'native_export_target',
        'human_rest_duplicate_mesh', 'human_rest_exact_reverse', 'auto_fix_textures',
    }
)

# Named export presets are also used as live viewport profiles.  Property
# update callbacks are deliberately muted while the operator copies a preset,
# so keep the preview dependencies explicit and replay them once afterwards.
# These are the controls whose geometry functions are reversible on an already
# aligned mesh.  Bone/rest controls (head scale, foot scale, shoulder skeleton
# width, and pose-lift settings) still require running the alignment step.
_PRESET_BODY_PREVIEW_FIELDS = frozenset((
    'goh_standard_torso_mode', 'goh_standard_torso_bulk',
    'goh_ik_updown_scale', 'goh_ik_updown_multiplier',
    'goh_foot1_spacing', 'goh_thigh_width', 'goh_calf_width',
    'goh_hip_thickness', 'goh_thigh_thickness', 'goh_calf_thickness',
))
_PRESET_ARM_PREVIEW_FIELDS = frozenset(('goh_arm_span_scale',))
_PRESET_ARM_THICKNESS_FIELDS = frozenset((
    'goh_arm_thickness', 'goh_hand_thickness', 'goh_upper_arm_thickness',
    'goh_arm_thickness_include_hands',
))
_PRESET_SHOULDER_PREVIEW_FIELDS = frozenset((
    'goh_shoulder_mode', 'goh_shoulder_inset',
    'goh_shoulder_narrow_ratio', 'goh_shoulder_attach',
))
_PRESET_NECK_PREVIEW_FIELDS = frozenset(('goh_head_neck_follow',))
_PRESET_PUPIL_PREVIEW_FIELDS = frozenset((
    'goh_fix_pupil_depth', 'goh_pupil_clearance',
))
_mowas2_settings_restore_depth = 0
_named_preset_item_cache = []


def _migrate_hand_thickness_settings(values):
    """Materialize the legacy linked-hand policy in saved settings/presets."""
    values = dict(values)
    if 'goh_hand_thickness' not in values and 'goh_arm_thickness' in values:
        try:
            arm = float(values['goh_arm_thickness'])
            if not math.isfinite(arm):
                return values
        except (TypeError, ValueError):
            return values
        route = values.get('export_route') or _infer_export_route(values.get('mdl_path'))
        # The old checkbox was only effective for GOH. Other routes always
        # scaled hands with the arm, even when its saved value was False.
        linked = route != 'GOH' or bool(values.get('goh_arm_thickness_include_hands', True))
        values['goh_hand_thickness'] = max(0.20, min(5.0, arm)) if linked else 1.0
    return values


def _migrate_scene_hand_thickness(props):
    if props.is_property_set('goh_hand_thickness'):
        return
    legacy = {field: getattr(props, field) for field in (
        'goh_arm_thickness', 'goh_arm_thickness_include_hands')
        if props.is_property_set(field)}
    legacy['export_route'] = props.export_route
    values = _migrate_hand_thickness_settings(legacy)
    props.goh_hand_thickness = values.get('goh_hand_thickness', 1.0)


def _infer_export_route(mdl_path):
    if not mdl_path:
        return 'CUSTOM'
    current = os.path.normcase(os.path.abspath(str(mdl_path)))
    if current == os.path.normcase(os.path.abspath(MOWAS2_ROUTE_MDL)):
        return 'MOWAS2'
    # Both bundled GOH rests count as the GOH route. GOH_ROUTE_MDL now aliases
    # the long-arm default, so the short template must be listed explicitly or
    # an explicitly selected short-arm skin would fall through to CUSTOM.
    # UMA templates are GOH skeletons too. Falling back to CUSTOM hides the
    # GOH hand-profile UI and silently leaves the legacy finger curl active.
    samples_dir = os.path.join(os.path.dirname(__file__), 'samples')
    goh_targets = (
        GOH_ROUTE_MDL, GOH_DEFAULT_MDL, GOH_SHORT_ARM_MDL,
        os.path.join(samples_dir, 'uma_gan_v2.mdl'),
        os.path.join(samples_dir, 'uma_gan_average_v1.mdl'),
    )
    if any(current == os.path.normcase(os.path.abspath(path))
           for path in goh_targets):
        return 'GOH'
    return 'CUSTOM'


def _standard_mmd_route_source(src=None):
    """Return the four-stage MMD source that needs GOH's long-arm rest.

    When no resolved source is supplied, search for the shoulder-chain contract
    itself instead of testing the scene's largest armature. This prevents a
    larger helper/rigify armature from hiding the actual four-stage PMX source.
    """
    if src is not None:
        return src if _has_standard_mmd_shoulder_chain(src) else None
    candidates = [obj for obj in bpy.context.scene.objects
                  if obj.type == 'ARMATURE'
                  and not obj.get('gem2_world_mats')
                  and _has_standard_mmd_shoulder_chain(obj)]
    return max(candidates, key=lambda obj: len(obj.data.bones), default=None)


def _resolved_route_source():
    """Best-effort source resolution for UI entry points before execution."""
    try:
        src, _tgt, _mesh, _root = resolve_scene()
        return src
    except Exception:
        return _standard_mmd_route_source()


def _apply_export_route(props, src=None):
    global _mowas2_settings_restore_depth
    del src
    route = str(getattr(props, 'export_route', 'CUSTOM'))
    _mowas2_settings_restore_depth += 1
    try:
        if route == 'MOWAS2':
            props.mdl_path = MOWAS2_ROUTE_MDL
            # goh_gfa_longarm is intentionally left alone; the route check in
            # _goh_gfa_longarm() already forces the short contract for MOWAS2
            # without destroying the user's GOH preference.
            # Toon is disabled by the effective export policy, not by erasing
            # the user's preference when switching to/from this route.
        elif route == 'GOH':
            current = bpy.path.abspath(str(getattr(props, 'mdl_path', '') or ''))
            mowas2_locked = bool(
                current and os.path.isfile(MOWAS2_ROUTE_MDL)
                and os.path.normcase(os.path.abspath(current))
                == os.path.normcase(os.path.abspath(MOWAS2_ROUTE_MDL)))
            if not current or not os.path.isfile(current) or mowas2_locked:
                props.mdl_path = GOH_ROUTE_MDL
    finally:
        _mowas2_settings_restore_depth -= 1


def _mowas2_route_updated(props, context):
    _apply_export_route(props, src=_resolved_route_source())
    _persist_mowas2_settings(props)


def _mowas2_toon_updated(props, context):
    _persist_mowas2_settings(props)


_named_preset_numbers = globals().get('_named_preset_numbers', {})


def _named_export_preset_items(_self, _context):
    global _named_preset_item_cache
    from .core import get_export_presets
    values = get_export_presets()
    # Blender stores an EnumProperty's NUMBER, not its displayed identifier.
    # Implicit list positions silently selected a different preset whenever
    # another scene added/deleted an alphabetically earlier item. Keep numbers
    # stable, including tombstones for deleted items in this runtime.
    items = [('__NONE__', _('ui.preset.select'), '', 0)]
    occupied = set(_named_preset_numbers.values()) | {0}
    emitted = set()
    for name in sorted(values, key=str.casefold):
        identity = name.casefold()
        if identity == '__none__' or identity in emitted:
            continue
        emitted.add(identity)
        items.append((name, name, '', _stable_preset_number(identity, _named_preset_numbers, occupied)))
    _named_preset_item_cache = items
    return _named_preset_item_cache


def _capture_named_export_preset(props):
    values = {name: getattr(props, name) for name in _MOWAS2_PRESET_PROPS}
    scene = getattr(props, 'id_data', bpy.context.scene)
    snapshot = _effective_mmd_import_snapshot(scene, props)
    values['mmd_import_settings'] = snapshot['settings']
    values['mmd_import_preset_path'] = snapshot['preset_path']
    values['mmd_import_preset_sha256'] = snapshot['preset_sha256']
    values['saved_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return values


def _validate_named_export_preset(props, values):
    """Reject an invalid known control before changing any RNA or geometry.

    Old subset presets and unknown/retired metadata remain compatible. Unlike
    RNA assignment, this preflight does not silently clamp numeric values or
    accept Boolean numbers. The MMD selector is validated by its snapshot and
    may refer to a captured preset no longer installed on this workstation.
    """
    for field in _MOWAS2_PRESET_PROPS:
        if field not in values:
            continue
        value = values[field]
        prop = props.bl_rna.properties.get(field)
        if prop is None:
            continue
        valid = True
        if prop.type == 'BOOLEAN':
            valid = type(value) is bool
        elif prop.type == 'INT':
            valid = (type(value) is int and prop.hard_min <= value <= prop.hard_max)
        elif prop.type == 'FLOAT':
            try:
                valid = (type(value) in (int, float) and math.isfinite(value)
                         and prop.hard_min <= value <= prop.hard_max)
            except OverflowError:
                valid = False
        elif prop.type == 'STRING':
            valid = isinstance(value, str)
        elif prop.type == 'ENUM':
            valid = isinstance(value, str) and bool(value)
            if valid and field != 'mmd_import_preset':
                valid = value in {item.identifier for item in prop.enum_items}
        if not valid:
            raise ValueError('Invalid export preset setting: %s=%r' % (field, value))
    return values


_MOWAS2_CONFIRM_FIELDS = (
    ('Remember settings', 'remember_settings'),
    ('Route', 'export_route'), ('MMD preset', 'mmd_import_preset'),
    ('Texture format', 'texture_format'), ('NVTT path', 'nvtt_path'),
    ('Source normal encoding', 'source_normal_encoding'),
    ('ToonShader', 'toon_shader'),
    ('Ground Z', 'ground_z'), ('Decimate', 'enable_decimate'),
    ('Auto split records', 'auto_split_over_limit'),
    ('Records per PLY', 'split_record_limit'),
    ('Protect face', 'protect_face'), ('Protect tight areas', 'protect_tight'),
    ('GFA alignment + split hands', 'goh_hand_split'),
    ('GOH GFA long arm', 'goh_gfa_longarm'),
    ('Enlarge head', 'goh_enlarge_head'), ('Head scale', 'goh_head_scale'),
    ('Head/neck follow', 'goh_head_neck_follow'),
    ('Alpha test', 'goh_alpha_test'),
    ('Face decal cutout', 'goh_face_decal_cutout'),
    ('Fix pupil depth', 'goh_fix_pupil_depth'),
    ('Pupil clearance', 'goh_pupil_clearance'),
    ('Standard torso mode', 'goh_standard_torso_mode'),
    ('Standard torso bulk', 'goh_standard_torso_bulk'),
    ('Shoulder-linked torso lift', 'goh_standard_torso_lift'),
    ('Torso lift strength', 'goh_standard_torso_lift_strength'),
    ('IK up/down scale', 'goh_ik_updown_scale'),
    ('IK up/down multiplier', 'goh_ik_updown_multiplier'),
    ('Foot scale', 'goh_foot_scale'),
    ('Hip outward', 'goh_foot1_spacing'),
    ('Thigh outward', 'goh_thigh_width'),
    ('Calf outward', 'goh_calf_width'),
    ('Hip thickness', 'goh_hip_thickness'),
    ('Thigh thickness', 'goh_thigh_thickness'),
    ('Calf thickness', 'goh_calf_thickness'),
    ('Arm span scale', 'goh_arm_span_scale'),
    ('Arm thickness', 'goh_arm_thickness'),
    ('Hand thickness', 'goh_hand_thickness'),
    ('Upper arm thickness', 'goh_upper_arm_thickness'),
    ('Shoulder mode', 'goh_shoulder_mode'),
    ('Shoulder narrow ratio', 'goh_shoulder_narrow_ratio'),
    ('Shoulder attach', 'goh_shoulder_attach'),
    ('Shoulder inset', 'goh_shoulder_inset'),
    ('Source shoulder width', 'goh_standard_source_shoulder_width'),
    ('Animation shoulder width', 'goh_animation_shoulder_width'),
    ('KK shoulder padding', 'goh_kk_shoulder_pad_fraction'),
    ('KK chest lift', 'goh_kk_chest_lift_scale'),
    ('KK shoulder minimum', 'goh_kk_shoulder_min_above_arm'),
    ('Torso IK merge', 'goh_torso_ik_merge'),
    ('IK L/R keep', 'goh_iklr_keep'),
    ('Hand clamp', 'goh_hand_clamp'),
    ('Wrist stitch', 'goh_wrist_stitch'),
    ('Finger curl', 'goh_finger_curl'),
    ('GOH hand profile', 'goh_hand_profile'),
    ('Auto close-fit', 'close_fit_enable'),
    ('Sheer overlay', 'close_fit_sheer'),
    ('Copy overlay weights', 'close_fit_copy_weights'),
    ('Reorder overlays', 'close_fit_reorder'),
    ('Contain inner surface', 'close_fit_contain'),
    ('Contain clearance', 'close_fit_contain_clearance'),
    ('Inflate overlay', 'close_fit_inflate'),
    ('Inflation distance', 'close_fit_inflate_distance'),
)


def _pipeline_confirmation_values(props):
    """Report effective policy, not disabled preferences or retired controls."""
    from .goh_hand_profile import effective_profile
    from .goh_pipeline import GOH_NARROW_LOWER_BODY_POLICY, lower_body_shape_policy
    scene = _scene_for_props(props)
    route = current_export_route() or props.export_route
    mode, target = '', None
    try:
        src, target, mesh, _root = resolve_scene(scene)
        mode = str(mesh.get('mowas2_source_mode') or detect_source_mode(src=src))
    except (RuntimeError, ValueError, AttributeError, ReferenceError):
        pass
    values = {field: getattr(props, field) for _label, field in _MOWAS2_CONFIRM_FIELDS}
    values['export_route'] = route
    values['toon_shader'] = bool(props.toon_shader and route != 'MOWAS2')
    values['goh_gfa_longarm'] = (route != 'MOWAS2' and (
        bool(props.goh_gfa_longarm) or mode == 'kk'
        or (target is not None and _target_is_long_arm_rest(target))))
    values['goh_hand_profile'] = effective_profile(
        route, props.goh_hand_split, props.goh_hand_profile)
    lower_fields = {
        'goh_foot1_spacing', 'goh_thigh_width', 'goh_calf_width',
        'goh_hip_thickness',
    }
    if lower_body_shape_policy(route, props.goh_shoulder_mode) == GOH_NARROW_LOWER_BODY_POLICY:
        values.update({field: 1.0 for field in lower_fields})
    ignored = set()
    if props.texture_format != 'DDS':
        ignored.add('nvtt_path')
    if not props.enable_decimate:
        ignored.update(('protect_face', 'protect_tight'))
    if not props.goh_enlarge_head:
        ignored.update(('goh_head_scale', 'goh_head_neck_follow'))
    if not props.goh_fix_pupil_depth:
        ignored.add('goh_pupil_clearance')
    if not props.close_fit_enable:
        ignored.update(field for field in values if field.startswith('close_fit_')
                       and field not in {'close_fit_enable', 'close_fit_sheer'})
    else:
        if not props.close_fit_contain:
            ignored.add('close_fit_contain_clearance')
        if not props.close_fit_inflate:
            ignored.add('close_fit_inflate_distance')
    if props.goh_shoulder_mode != 'SKELETON':
        ignored.update(('goh_shoulder_narrow_ratio', 'goh_shoulder_attach'))
    else:
        ignored.add('goh_shoulder_inset')
    if mode and mode != 'mmd':
        ignored.update(field for field in values if field.startswith('goh_standard_'))
        ignored.update(('goh_animation_shoulder_width', 'goh_finger_curl'))
    if mode and mode != 'kk':
        ignored.update(field for field in values if field.startswith('goh_kk_'))
        ignored.add('goh_hand_clamp')
    if mode in {'mmd', 'kk'}:
        ignored.add('goh_wrist_stitch')
    if values['goh_hand_profile'] != 'LEGACY':
        ignored.add('goh_finger_curl')
    if route != 'GOH':
        ignored.add('goh_hand_profile')
    return [(label, field, values[field]) for label, field in _MOWAS2_CONFIRM_FIELDS
            if field not in ignored]


def _setting_summary_value(value):
    if type(value) is bool:
        return '✓' if value else '✗'
    if isinstance(value, float):
        return '%.6g' % value
    return str(value)


def _draw_pipeline_confirmation(layout, props):
    layout.label(text=_('ui.confirm.title'),
                 icon='QUESTION')
    paths = layout.box()
    paths.label(text='PMX: ' + str(props.pmx_path or _('ui.confirm.scene')))
    paths.label(text=_('ui.confirm.target', value=str(props.mdl_path)))
    paths.label(text=_('ui.confirm.entity', value=str(props.skin_name or 'skin')))
    paths.label(text=_('ui.confirm.output', value=str(props.output_dir)))
    flow = layout.column_flow(columns=2, align=True)
    for label, field, value in _pipeline_confirmation_values(props):
        icon = 'CHECKMARK' if value is True else ('X' if value is False else 'DOT')
        prop = props.bl_rna.properties.get(field)
        label = prop.name if prop else label
        if field in {'goh_arm_thickness', 'goh_hand_thickness', 'goh_upper_arm_thickness'}:
            label = _('mowas2.prop.' + field)
        if prop and prop.type == 'ENUM':
            item = prop.enum_items.get(str(value))
            if item is not None:
                value = item.name
        flow.label(text='%s: %s' % (label, _setting_summary_value(value)),
                   icon=icon)
    try:
        scene = _scene_for_props(props)
        snapshot = _effective_mmd_import_snapshot(scene, props, readonly=True)
        mmd_settings = snapshot['settings']
        mmd_box = layout.box()
        mmd_box.label(text=_('ui.confirm.snapshot'), icon='IMPORT')
        mmd_box.label(text=_('ui.confirm.preset', value=snapshot['preset']))
        mmd_box.label(text=_('ui.confirm.source', value=snapshot['preset_path'] or _('ui.confirm.builtin_captured')))
        mmd_box.label(text='SHA-256: ' + (snapshot['preset_sha256'] or _('ui.confirm.builtin')))
        mmd_flow = mmd_box.column_flow(columns=2, align=True)
        for field in sorted(mmd_settings, key=str.casefold):
            value = mmd_settings[field]
            icon = 'CHECKMARK' if value is True else ('X' if value is False else 'DOT')
            mmd_flow.label(
                text='%s: %s' % (field, _setting_summary_value(value)), icon=icon)
    except Exception as exc:
        layout.label(text=_('ui.confirm.unavailable', error=str(exc)), icon='ERROR')
    if props.export_route == 'MOWAS2':
        layout.label(text=_('ui.confirm.mow'), icon='LOCKED')


def _persist_mowas2_settings(props):
    if _mowas2_settings_restore_depth:
        return
    from .core import set_export_dir, set_panel_settings
    remember = bool(getattr(props, 'remember_settings', True))
    values = {'remember_settings': remember}
    if remember:
        for name in _MOWAS2_PERSISTED_PROPS:
            values[name] = getattr(props, name)
        scene = getattr(props, 'id_data', None)
        stored = _stored_mmd_import_snapshot(scene) if scene is not None else None
        if stored:
            values['mmd_import_preset_path'] = stored['preset_path']
            values['mmd_import_preset_sha256'] = stored['preset_sha256']
            values['mmd_import_settings_json'] = json.dumps(
                stored['settings'], ensure_ascii=False, sort_keys=True)
    # Defer the write: set_panel_settings atomically persists panel + path once.
    set_export_dir(values.get('output_dir') or '', save=False)
    set_panel_settings(_MOWAS2_SETTINGS_ID, values)


def _mowas2_setting_updated(props, context):
    _persist_mowas2_settings(props)


def _mowas2_shoulder_tune_updated(props, context):
    # The pass versions are algorithm versions, not process counters.  The
    # current slider values are persisted in per-mesh signatures and stale
    # mutated weights are sent through a clean PMX rebuild.
    _persist_mowas2_settings(props)


def _mowas2_kk_shoulder_line_updated(props, context):
    # These are skeleton-level inputs.  Their saved signature forces a clean
    # alignment after a change; a module-global counter would reset on restart.
    if _mowas2_settings_restore_depth:
        return
    _persist_mowas2_settings(props)


def _mowas2_mmd_preset_updated(props, context):
    if not _mowas2_settings_restore_depth and context is not None:
        scene = _scene_for_props(props, fallback=getattr(context, 'scene', None))
        _effective_mmd_import_snapshot(scene, props, refresh=True)
    _persist_mowas2_settings(props)


_LIVE_PREVIEW_BASE = 'gem2_live_preview_base'
_LIVE_PREVIEW_BASELINES = (
    # Later passes are restored first.  Their snapshots contain the earlier
    # pass, so this unwinds a mesh that was already previewed before this
    # shared baseline was introduced.
    'gem2_pupil_depth_base', 'gem2_neck_follow_base',
    'gem2_shoulder_inset_base', 'gem2_arm_thickness_base',
    'gem2_arm_inset_base', 'gem2_ankle_smooth_base',
    'gem2_upper_xy_thick_base', 'gem2_foot1_spacing_base',
    'gem2_ik_updown_width_base',
)
_LIVE_PREVIEW_MARKERS = (
    'mowas2_pupil_depth_version', 'mowas2_neck_follow_version',
    'mowas2_shoulder_inset_version', 'mowas2_arm_thickness_version',
    'mowas2_arm_inset_version', 'mowas2_ankle_smooth_version',
    'mowas2_upper_xy_thick_version', 'mowas2_body_curve_version',
)


def _remove_mesh_attribute(mesh, name):
    attribute = mesh.data.attributes.get(name)
    if attribute is not None:
        mesh.data.attributes.remove(attribute)


def _restore_live_preview_baselines(mesh):
    """Unwind pre-shared per-pass snapshots to the aligned neutral mesh."""
    restored = 0
    for name in _LIVE_PREVIEW_BASELINES:
        attribute = mesh.data.attributes.get(name)
        if attribute is None or len(attribute.data) != len(mesh.data.vertices):
            continue
        restored += _restore_point_vectors(
            mesh, attribute, range(len(mesh.data.vertices)))
    return restored


def _prepare_live_preview_replay(mesh):
    """Return a common aligned baseline and clear per-pass preview state."""
    base = mesh.data.attributes.get(_LIVE_PREVIEW_BASE)
    if base is None or (base.domain != 'POINT'
                        or base.data_type != 'FLOAT_VECTOR'
                        or len(base.data) != len(mesh.data.vertices)):
        # Existing 1.3.67 meshes have individual pass snapshots but no shared
        # one.  Unwind those snapshots once before capturing the common base;
        # a newly aligned mesh simply has no snapshots and is copied as-is.
        _restore_live_preview_baselines(mesh)
        for name in _LIVE_PREVIEW_BASELINES:
            _remove_mesh_attribute(mesh, name)
        base = _ensure_point_vector_attribute(mesh, _LIVE_PREVIEW_BASE)
    else:
        _restore_point_vectors(mesh, base, range(len(mesh.data.vertices)))
        for name in _LIVE_PREVIEW_BASELINES:
            _remove_mesh_attribute(mesh, name)
    for name in _LIVE_PREVIEW_MARKERS:
        if name in mesh:
            del mesh[name]
    return base


def _apply_aligned_preview_geometry(mesh, src, tgt, mirrored, kind):
    if kind == 'pupil':
        return goh_fix_pupil_depth_geometry(mesh, src, force=True)
    if kind == 'shoulder':
        return goh_adjust_body_curve_geometry(
            mesh, src, tgt, mirrored=mirrored, force=True)
    if kind == 'shoulder_inset':
        return goh_adjust_shoulder_inset_geometry(
            mesh, src, tgt, mirrored=mirrored, force=True)
    if kind == 'arm':
        return goh_adjust_arm_inset_geometry(
            mesh, src, tgt, mirrored=mirrored, force=True)
    if kind == 'arm_thickness':
        return goh_adjust_arm_thickness_geometry(
            mesh, src, tgt, mirrored=mirrored, force=True)
    return goh_scale_neck_follow_geometry(mesh, src, force=True)


@_readable_mesh_export
def _replay_live_geometry_controls(props, context, requested_kinds=None):
    """Rebuild all reversible previews from one neutral aligned snapshot.

    Arm span and arm/hand thickness used to own separate baselines. Changing
    them in the opposite order could restore one pass over the other and leave
    a stale deformation behind. Replaying the complete active set makes slider
    order, preset loading, and reset-to-neutral deterministic.
    """
    _persist_mowas2_settings(props)
    if _mowas2_settings_restore_depth or context is None:
        return False
    try:
        # Update callbacks can be invoked for a Scene datablock that is not
        # the active UI scene (for example, preset migration or scripted batch
        # edits).  Resolving through bpy.context.scene here would then replay
        # the other scene's geometry while persisting the requested scene's
        # settings.  The PropertyGroup owner is the authoritative scene.
        operation_scene = _scene_for_props(
            props, fallback=getattr(context, 'scene', None))
        src, tgt, mesh, _root = resolve_scene(operation_scene)
        if not bool(mesh.get('mowas2_frozen')):
            return False
        continuous_arm_preview = (
            mesh.get('mowas2_continuous_arm_version', 0) >= 1
            and mesh.data.attributes.get('gem2_arm_thickness_weights') is not None)
        if mesh.parent is tgt:
            # A bound mesh has no neutral unbound snapshot for most geometry
            # passes.  Preserve the established continuous arm-thickness cache
            # and let the normal per-kind guard decide which bound-safe preview
            # (thickness, pupil, or shoulder inset) may run.
            kinds = tuple(requested_kinds or ('arm_thickness',))
            if not continuous_arm_preview and kinds == ('arm_thickness',):
                print('[preview:all] skipped: reopen the aligned snapshot before binding')
                return False
            for kind in kinds:
                _preview_aligned_geometry(props, context, kind,
                                           scene=operation_scene)
            return bool(kinds)
        _prepare_live_preview_replay(mesh)
        mirrored = bool(mesh.get('mowas2_mirrored'))
        def apply(kind):
            try:
                return _apply_aligned_preview_geometry(
                    mesh, src, tgt, mirrored, kind)
            except Exception as exc:
                # A legacy fixture may lack the lower-body policy needed by
                # the body pass while its arm cache is still fully valid.
                # Keep replaying independent passes instead of discarding the
                # requested arm/hand preview because one optional pass failed.
                print('[preview:%s] skipped: %s' % (kind, exc))
                return None
        apply('shoulder')
        # Body preview also owns the upper-body XY and ankle continuity passes.
        try:
            goh_adjust_upper_body_xy_thickness(
                mesh, src, tgt, mirrored=mirrored, force=True)
        except Exception as exc:
            print('[preview:upper-xy] skipped:', exc)
        try:
            goh_smooth_ankle_junction(mesh, tgt, force=True)
        except Exception as exc:
            print('[preview:ankle] skipped:', exc)
        apply('arm')
        apply('arm_thickness')
        apply('shoulder_inset')
        apply('neck')
        apply('pupil')
        return True
    except Exception as exc:
        print('[preview:all] skipped:', exc)
        return False


def _preview_aligned_geometry(props, context, kind, scene=None):
    _persist_mowas2_settings(props)
    if _mowas2_settings_restore_depth or context is None:
        return
    try:
        operation_scene = _scene_for_props(
            props, fallback=scene or getattr(context, 'scene', None))
        src, tgt, mesh, _root = resolve_scene(operation_scene)
        if not bool(mesh.get('mowas2_frozen')):
            return
        continuous_arm_preview = (
            kind == 'arm_thickness'
            and mesh.get('mowas2_continuous_arm_version', 0) >= 1
            and mesh.data.attributes.get('gem2_arm_thickness_weights') is not None)
        if (kind in {'shoulder', 'arm', 'arm_thickness', 'neck'} and mesh.parent is tgt
                and not continuous_arm_preview
                and not (kind == 'shoulder' and mesh.get('mowas2_source_mode') == 'mmd')):
            print('[preview:%s] skipped: reopen the aligned snapshot before binding'
                  % kind)
            return
        result = _apply_aligned_preview_geometry(
            mesh, src, tgt, bool(mesh.get('mowas2_mirrored')), kind)
        print('[preview:%s] %s' % (kind, result))
    except Exception as exc:
        # Property updates also occur in unrelated/imported PLY scenes. Those do
        # not have the PMX source rig needed for alignment preview.
        print('[preview:%s] skipped: %s' % (kind, exc))


def _mowas2_pupil_preview_updated(props, context):
    _replay_live_geometry_controls(props, context, ('pupil',))


def _mowas2_neck_preview_updated(props, context):
    _replay_live_geometry_controls(props, context, ('neck',))


def _mowas2_body_preview_updated(props, context):
    _replay_live_geometry_controls(props, context, ('shoulder',))


def _mowas2_arm_preview_updated(props, context):
    _replay_live_geometry_controls(props, context, ('arm',))


def _mowas2_arm_thickness_preview_updated(props, context):
    # Explicit neutral default for newly configured scenes. Migration only
    # happens while restoring legacy settings, never while dragging a slider.
    if not _mowas2_settings_restore_depth and not props.is_property_set('goh_hand_thickness'):
        props['goh_hand_thickness'] = 1.0
    _replay_live_geometry_controls(props, context, ('arm_thickness',))


def _mowas2_shoulder_inset_preview_updated(props, context):
    _persist_mowas2_settings(props)
    if _mowas2_settings_restore_depth or context is None:
        return
    try:
        operation_scene = _scene_for_props(
            props, fallback=getattr(context, 'scene', None))
        src, _tgt, _mesh, _root = resolve_scene(operation_scene)
        if detect_source_mode(src=src) == 'mmd' and props.goh_shoulder_mode == 'SKELETON':
            print('[shoulder-mmd] 窄肩系数已保存；重新运行步骤3生效，前臂和手掌保持固定。')
            return
    except Exception:
        pass
    _replay_live_geometry_controls(props, context, ('shoulder_inset',))


def _mowas2_shoulder_preview_updated(props, context):
    # Legacy hidden property: retain persistence without reapplying v3 geometry.
    _persist_mowas2_settings(props)


def _refresh_geometry_after_preset(props, context, previous):
    """Replay live geometry passes after a named preset is copied.

    Preset loading suppresses RNA update callbacks so that one load does not
    run a half-applied sequence.  Previously only arm thickness was refreshed,
    which left arm span, torso and shoulder controls changed in the panel but
    unchanged in the aligned mesh until the user ran the pipeline again.
    Keep the same order as the alignment pipeline and let each pass restore its
    own baseline before applying the new value.
    """
    changed = {
        name for name in _MOWAS2_PRESET_PROPS
        if name in previous and previous[name] != getattr(props, name)
    }
    if not changed:
        _persist_mowas2_settings(props)
        return set()

    if (changed & (_PRESET_BODY_PREVIEW_FIELDS
                   | _PRESET_ARM_PREVIEW_FIELDS
                   | _PRESET_ARM_THICKNESS_FIELDS
                   | _PRESET_SHOULDER_PREVIEW_FIELDS
                   | _PRESET_NECK_PREVIEW_FIELDS
                   | _PRESET_PUPIL_PREVIEW_FIELDS)):
        _replay_live_geometry_controls(props, context)
    _persist_mowas2_settings(props)
    return changed


def _mowas2_settings_ready(props):
    return props.settings_initialized and props.is_property_set('goh_hand_thickness')


def _defer_mowas2_settings_restore(props):
    # Blender forbids writes to Scene data during Panel.draw. Coalesce requests
    # from the panels and restore on the main thread once drawing has finished.
    if (not _mowas2_settings_ready(props)
            and not bpy.app.timers.is_registered(_restore_all_mowas2_settings)):
        bpy.app.timers.register(_restore_all_mowas2_settings)


def _restore_mowas2_settings(scene, force=False):
    global _mowas2_settings_restore_depth
    props = getattr(scene, 'mowas2_props', None)
    if props is None:
        return
    if not force and _mowas2_settings_ready(props):
        return
    from .core import get_panel_settings, get_paths
    saved = _migrate_hand_thickness_settings(get_panel_settings(_MOWAS2_SETTINGS_ID))
    saved_remember = saved.get('remember_settings', True)
    remember = saved_remember if isinstance(saved_remember, bool) else True
    _mowas2_settings_restore_depth += 1
    try:
        _migrate_scene_hand_thickness(props)
        props.remember_settings = remember
        props.mmd_preset_warning = ''
        selected = None
        snapshot_error = None
        if remember:
            selected = saved.get('mmd_import_preset', props.mmd_import_preset)
            for name in _MOWAS2_PERSISTED_PROPS:
                if name == 'mmd_import_preset' or name not in saved:
                    continue
                try:
                    setattr(props, name, saved[name])
                except (AttributeError, TypeError, ValueError):
                    print('[MOWAS2] WARNING: ignored invalid saved setting %s=%r'
                          % (name, saved[name]))
            if not props.is_property_set('output_dir'):
                previous_export = get_paths().get('export') or ''
                if previous_export:
                    props.output_dir = previous_export
            if 'export_route' not in saved:
                props.export_route = _infer_export_route(props.mdl_path)
            _apply_export_route(props, src=_resolved_route_source())
            settings_json = saved.get('mmd_import_settings_json')
            if settings_json:
                try:
                    captured = _validated_mmd_import_snapshot({
                        'preset': selected,
                        'preset_path': saved.get('mmd_import_preset_path', ''),
                        'preset_sha256': saved.get('mmd_import_preset_sha256', ''),
                        'settings': json.loads(settings_json),
                    })
                    _validate_pipeline_mmd_invariants(captured['settings'])
                except (TypeError, ValueError) as exc:
                    snapshot_error = exc
                else:
                    _store_mmd_import_snapshot(scene, captured)
        snapshot = _effective_mmd_import_snapshot(scene, props, preset_name=selected)
        if snapshot_error and not props.mmd_preset_warning:
            props.mmd_preset_warning = _('ui.preset.fallback',
                name=_normalized_mmd_preset_name(selected), active=snapshot['preset'],
                error=str(snapshot_error))
            print('[MOWAS2] WARNING:', props.mmd_preset_warning)
        props.settings_initialized = True
    finally:
        _mowas2_settings_restore_depth -= 1


def _restore_all_mowas2_settings(force=False):
    for scene in bpy.data.scenes:
        _restore_mowas2_settings(scene, force=force)


@persistent
def _mowas2_load_post(_dummy):
    _restore_all_mowas2_settings(force=True)


@persistent
def _mowas2_blend_import_post(_context):
    _restore_all_mowas2_settings(force=False)


def _remove_mowas2_settings_handlers():
    if bpy.app.timers.is_registered(_restore_all_mowas2_settings):
        bpy.app.timers.unregister(_restore_all_mowas2_settings)
    for handlers, function_name in (
            (bpy.app.handlers.load_post, '_mowas2_load_post'),
            (bpy.app.handlers.blend_import_post, '_mowas2_blend_import_post')):
        for callback in list(handlers):
            if (getattr(callback, '__module__', None) == __name__ and
                    getattr(callback, '__name__', None) == function_name):
                handlers.remove(callback)


def _register_mowas2_settings_handlers():
    _remove_mowas2_settings_handlers()
    bpy.app.handlers.load_post.append(_mowas2_load_post)
    bpy.app.handlers.blend_import_post.append(_mowas2_blend_import_post)


class MOWAS2_SceneProps(bpy.types.PropertyGroup):
    settings_initialized: bpy.props.BoolProperty(
        default=False, options={'HIDDEN', 'SKIP_SAVE'})
    mmd_preset_warning: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    remember_settings: bpy.props.BoolProperty(
        name=_("mowas2.prop.remember_settings"),
        description=_("mowas2.prop.remember_settings.desc"),
        default=True, update=_mowas2_setting_updated)
    auto_fix_textures: bpy.props.BoolProperty(
        name=_("mowas2.prop.auto_fix_textures"),
        description=_("mowas2.prop.auto_fix_textures.desc"),
        default=True, update=_mowas2_setting_updated)
    export_route: bpy.props.EnumProperty(
        name=_("ui.route.name"),
        description=_("ui.route.desc"),
        items=(
            ('GOH', 'GOH', _("ui.route.goh_desc")),
            ('MOWAS2', 'MOWAS2', _("ui.route.mow_desc")),
            ('CUSTOM', _("ui.route.custom"), _("ui.route.custom_desc")),
        ),
        default='GOH', update=_mowas2_route_updated)
    mmd_import_preset: bpy.props.EnumProperty(
        name=_("ui.preset.mmd"),
        description=_("ui.preset.mmd_desc"),
        items=_mmd_import_preset_items,
        default=1 if _MMD_RECOMMENDED_PRESET in list_mmd_import_presets() else 0,
        update=_mowas2_mmd_preset_updated)
    named_export_preset: bpy.props.EnumProperty(
        name=_("ui.preset.named"),
        description=_("ui.preset.named_desc"),
        items=_named_export_preset_items,
        options={'SKIP_SAVE'})
    pmx_path: bpy.props.StringProperty(
        name=_("mowas2.prop.pmx"), subtype='FILE_PATH',
        description=_("mowas2.prop.pmx.desc"),
        default="", update=_mowas2_setting_updated)
    mdl_path: bpy.props.StringProperty(
        name=_("mowas2.prop.mdl"), subtype='FILE_PATH',
        description=_("mowas2.prop.mdl.desc"),
        # GOH keeps the user-selected human MDL (short, long, or custom).
        # MOWAS2 owns the bundled reference; Custom keeps any explicit MDL.
        default=GOH_ROUTE_MDL,
        update=_mowas2_setting_updated)
    output_dir: bpy.props.StringProperty(
        name=_("mowas2.prop.output_dir"), subtype='DIR_PATH',
        description=_("mowas2.prop.output_dir.desc"),
        default=OUT_DEFAULT, update=_mowas2_setting_updated)
    texture_format: bpy.props.EnumProperty(
        name=_("mowas2.prop.texture_format"),
        description=_("mowas2.prop.texture_format.desc"),
        items=(
            ('TGA', _("mowas2.prop.texture_format.tga"),
             _("mowas2.prop.texture_format.tga.desc")),
            ('DDS', _("mowas2.prop.texture_format.dds"),
             _("mowas2.prop.texture_format.dds.desc")),
        ),
        default='TGA', update=_mowas2_setting_updated)
    source_normal_encoding: bpy.props.EnumProperty(
        name=_("source.normal.encoding"),
        description=_("source.normal.desc"),
        items=(('auto', _("source.normal.auto"), _("source.normal.skip")),
               ('rgb-opengl', 'OpenGL RGB', _("source.normal.unknown")),
               ('rgb-directx', 'DirectX RGB', _("source.normal.unknown")),
               ('unity-ag', 'Unity AG', _("source.normal.unknown")),
               ('goh-ag', 'GOH AG', _("source.normal.unknown"))),
        default='auto', update=_mowas2_setting_updated)
    nvtt_path: bpy.props.StringProperty(
        name=_("mowas2.prop.nvtt_path"),
        subtype='FILE_PATH',
        description=_("mowas2.prop.nvtt_path.desc"),
        default='', update=_mowas2_setting_updated)
    toon_shader: bpy.props.BoolProperty(
        name=_("mowas2.prop.toon_shader"),
        description=_("mowas2.prop.toon_shader.desc"),
        default=True, update=_mowas2_toon_updated)
    ground_z: bpy.props.FloatProperty(
        name=_("mowas2.prop.ground_z"), default=GROUND_Z,
        description=_("mowas2.prop.ground_z.desc"),
        update=_mowas2_setting_updated)
    # E6.19: 减面保护开关 (仅当减面开启时生效)。
    protect_face: bpy.props.BoolProperty(
        name=_("mowas2.prop.protect_face"), default=True,
        description=_("mowas2.prop.protect_face.desc"),
        update=_mowas2_setting_updated)
    protect_tight: bpy.props.BoolProperty(
        name=_("mowas2.prop.protect_tight"), default=True,
        description=_("mowas2.prop.protect_tight.desc"),
        update=_mowas2_setting_updated)
    # 2026-08-17 晚: 减面默认关闭 (用户流程: 导入->对齐->一键 默认不减面;
    # 面数无上限, 只须顶点 ≤65535 —— KK 系 5 万出头顶点直接可导)。
    # 需要减面时手动勾选。
    enable_decimate: bpy.props.BoolProperty(
        name=_("mowas2.prop.enable_decimate"), default=False,
        description=_("mowas2.prop.enable_decimate.desc"),
        update=_mowas2_setting_updated)
    auto_split_over_limit: bpy.props.BoolProperty(
        name=_("mowas2.prop.auto_split_over_limit"), default=False,
        description=_("mowas2.prop.auto_split_over_limit.desc"),
        update=_mowas2_setting_updated)
    split_record_limit: bpy.props.IntProperty(
        name=_("mowas2.prop.split_record_limit"),
        description=_("mowas2.prop.split_record_limit.desc"),
        default=GAME_VERTEX_LIMIT, min=3, max=GAME_VERTEX_LIMIT,
        update=_mowas2_setting_updated)
    # Backward-compatible property name; exposed as the game's Entity resource id.
    skin_name: bpy.props.StringProperty(
        name=_("mowas2.prop.skin_name"),
        description=_("mowas2.prop.skin_name.desc"),
        default='skin', maxlen=64, update=_mowas2_setting_updated)
    # GOH 版 (2026-08-18): 手部权重模式。True=GFA 分指 (palm1/palm2/palm3,
    # 匹配 GOH 原版皮肤 agit_yelan, 手部 IK/FK 对得上); False=MOWAS2 单骨。
    goh_hand_split: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_hand_split"),
        description=_("mowas2.prop.goh_hand_split.desc"),
        default=GOH_HAND_SPLIT, update=_mowas2_setting_updated)
    # v10 (2026-08-18): 长臂模板 + 源骨骼分段长度缩放。
    goh_gfa_longarm: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_gfa_longarm"),
        description=_("mowas2.prop.goh_gfa_longarm.desc"),
        default=GOH_GFA_LONGARM, update=_mowas2_setting_updated)
    # 可选的头部比例修正：默认关闭，避免改变已验证的旧导出结果。
    goh_enlarge_head: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_enlarge_head"),
        description=_("mowas2.prop.goh_enlarge_head.desc"),
        default=False, update=_mowas2_setting_updated)
    goh_head_scale: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_head_scale"),
        description=_("mowas2.prop.goh_head_scale.desc"),
        default=1.06, min=0.9, max=1.5, soft_min=1.0, soft_max=1.3,
        update=_mowas2_setting_updated)
    goh_head_neck_follow: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_head_neck_follow"),
        description=_("mowas2.prop.goh_head_neck_follow.desc"),
        default=0.0, min=0.0, max=1.0, soft_min=0.0, soft_max=1.0,
        subtype='FACTOR', update=_mowas2_neck_preview_updated)
    # GOH 原生透明材质默认 alpharef 127 + blend test；关闭后恢复
    # 旧版 blend 分类，便于用户在同一模型上做 A/B 对照。
    goh_alpha_test: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_alpha_test"),
        description=_("mowas2.prop.goh_alpha_test.desc"),
        default=GOH_ALPHA_TEST_TRANSPARENT,
        update=_mowas2_setting_updated)
    goh_face_decal_cutout: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_face_decal_cutout"),
        description=_("mowas2.prop.goh_face_decal_cutout.desc"),
        default=False, update=_mowas2_setting_updated)
    goh_fix_pupil_depth: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_fix_pupil_depth"),
        description=_("mowas2.prop.goh_fix_pupil_depth.desc"),
        default=True, update=_mowas2_pupil_preview_updated)
    goh_pupil_clearance: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_pupil_clearance"),
        description=_("mowas2.prop.goh_pupil_clearance.desc"),
        default=0.006, min=0.0, max=0.1, soft_min=0.002,
        soft_max=0.05, precision=4, update=_mowas2_pupil_preview_updated)
    close_fit_enable: bpy.props.BoolProperty(
        name=_("mowas2.close_fit.enable"),
        description=_("mowas2.close_fit.enable.desc"),
        default=False, update=_mowas2_setting_updated)
    close_fit_sheer: bpy.props.BoolProperty(
        name=_("mowas2.close_fit.sheer"),
        description=_("mowas2.close_fit.sheer.desc"),
        default=False, update=_mowas2_setting_updated)
    close_fit_copy_weights: bpy.props.BoolProperty(
        name=_("mowas2.close_fit.copy_weights"),
        description=_("mowas2.close_fit.copy_weights.desc"),
        default=True, update=_mowas2_setting_updated)
    close_fit_hide_inner: bpy.props.BoolProperty(
        name=_("mowas2.close_fit.hide_inner"),
        description=_("mowas2.close_fit.hide_inner.desc"),
        default=False, update=_mowas2_setting_updated)
    close_fit_reorder: bpy.props.BoolProperty(
        name=_("mowas2.close_fit.reorder"),
        description=_("mowas2.close_fit.reorder.desc"),
        default=True, update=_mowas2_setting_updated)
    close_fit_inflate: bpy.props.BoolProperty(
        name=_("mowas2.close_fit.inflate"),
        description=_("mowas2.close_fit.inflate.desc"),
        default=False, update=_mowas2_setting_updated)
    close_fit_inflate_distance: bpy.props.FloatProperty(
        name=_("mowas2.close_fit.inflate_distance"),
        description=_("mowas2.close_fit.inflate_distance.desc"),
        default=0.025, min=0.0, max=0.2, soft_min=0.005,
        soft_max=0.08, precision=4, update=_mowas2_setting_updated)
    close_fit_inner_gap: bpy.props.FloatProperty(
        name=_("mowas2.close_fit.inner_gap"),
        description=_("mowas2.close_fit.inner_gap.desc"),
        default=0.05, min=0.0, max=0.5, soft_min=0.01,
        soft_max=0.15, precision=4, update=_mowas2_setting_updated)
    close_fit_contain: bpy.props.BoolProperty(
        name=_("mowas2.close_fit.contain"),
        description=_("mowas2.close_fit.contain.desc"),
        default=True, update=_mowas2_setting_updated)
    close_fit_contain_clearance: bpy.props.FloatProperty(
        name=_("mowas2.close_fit.contain_clearance"),
        description=_("mowas2.close_fit.contain_clearance.desc"),
        default=0.012, min=0.0, max=0.08, soft_min=0.004,
        soft_max=0.03, precision=4, update=_mowas2_setting_updated)
    # UpperBody2 的权重映射到目标 ik_updown；启用后按 GFA 自动基准
    # WidthExtraScaling_PerStep**0.5 再乘下面的可调倍率。
    goh_standard_torso_mode: bpy.props.EnumProperty(
        name=_("ui.torso.mode"),
        items=(('OFF', _("ui.torso.off"), _("ui.torso.off_desc")),
               ('AUTO', _("ui.torso.auto"), _("ui.torso.auto_desc")),
               ('MANUAL', _("ui.torso.manual"), _("ui.torso.manual_desc"))),
        default='AUTO', update=_mowas2_body_preview_updated)
    goh_standard_torso_bulk: bpy.props.FloatProperty(
        name=_("ui.torso.bulk"), default=1.0, min=0.8, max=1.5,
        description=_("ui.torso.bulk_desc"),
        precision=3, update=_mowas2_body_preview_updated)
    goh_standard_torso_lift: bpy.props.BoolProperty(
        name=_("ui.torso.lift"), default=True,
        description=_("ui.torso.lift_desc"),
        update=_mowas2_setting_updated)
    goh_standard_torso_lift_strength: bpy.props.FloatProperty(
        name=_("ui.torso.strength"), default=1.0, min=0.0, max=2.0,
        description=_("ui.torso.strength_desc"),
        precision=3, update=_mowas2_setting_updated)
    goh_ik_updown_scale: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_ik_updown_scale"),
        description=_("mowas2.prop.goh_ik_updown_scale.desc"),
        default=GOH_IK_UPDOWN_SCALE, update=_mowas2_body_preview_updated)
    goh_ik_updown_multiplier: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_ik_updown_multiplier"),
        description=_("mowas2.prop.goh_ik_updown_multiplier.desc"),
        default=GOH_IK_UPDOWN_MULTIPLIER,
        min=0.8, max=1.3, soft_min=0.95, soft_max=1.15,
        precision=3, update=_mowas2_body_preview_updated)
    # 脚部尺寸倍率：脚/鞋在贴地归一化时按目标 ankle 锚点缩放，
    # 脚底始终钳在地面，不会陷地。1.0 只接地，不压缩脚掌。
    goh_foot_scale: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_foot_scale"),
        description=_("mowas2.prop.goh_foot_scale.desc"),
        default=1.0, min=0.7, max=2.0, soft_min=0.8, soft_max=1.6,
        update=_mowas2_setting_updated)
    # foot1 腿根间距：以目标 foot1 中点为基准外移上腿根几何，并在到达
    # foot2 前渐隐；目标骨架和膝/踝枢轴保持不变。
    goh_foot1_spacing: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_foot1_spacing"),
        description=_("mowas2.prop.goh_foot1_spacing.desc"),
        default=1.06, min=0.7, max=2.0, soft_min=0.9, soft_max=1.4,
        precision=3, update=_mowas2_body_preview_updated)
    goh_thigh_width: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_thigh_width"),
        description=_("mowas2.prop.goh_thigh_width.desc"),
        default=1.04, min=0.7, max=2.0, soft_min=0.9, soft_max=1.4,
        precision=3, update=_mowas2_body_preview_updated)
    goh_calf_width: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_calf_width"),
        description=_("mowas2.prop.goh_calf_width.desc"),
        default=1.03, min=0.2, max=5.0, soft_min=0.7, soft_max=2.0,
        precision=3, update=_mowas2_body_preview_updated)
    goh_hip_thickness: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_hip_thickness"),
        description=_("mowas2.prop.goh_hip_thickness.desc"),
        default=1.0, min=0.2, max=5.0, soft_min=0.7, soft_max=2.0,
        precision=3, update=_mowas2_body_preview_updated)
    goh_thigh_thickness: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_thigh_thickness"),
        description=_("mowas2.prop.goh_thigh_thickness.desc"),
        default=1.0, min=0.2, max=5.0, soft_min=0.7, soft_max=2.0,
        precision=3, update=_mowas2_body_preview_updated)
    goh_calf_thickness: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_calf_thickness"),
        description=_("mowas2.prop.goh_calf_thickness.desc"),
        default=1.0, min=0.2, max=5.0, soft_min=0.7, soft_max=2.0,
        precision=3, update=_mowas2_body_preview_updated)
    goh_arm_span_scale: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_arm_span_scale"),
        description=_("mowas2.prop.goh_arm_span_scale.desc"),
        default=1.0, min=0.75, max=1.1, soft_min=0.9, soft_max=1.05,
        precision=3, update=_mowas2_arm_preview_updated)
    goh_arm_thickness: bpy.props.FloatProperty(
        name=_rna("mowas2.prop.goh_arm_thickness"),
        description=_rna("mowas2.prop.goh_arm_thickness.desc"),
        default=1.0, min=0.2, max=5.0, soft_min=0.7, soft_max=2.0,
        precision=3, update=_mowas2_arm_thickness_preview_updated)
    goh_hand_thickness: bpy.props.FloatProperty(
        name=_rna("mowas2.prop.goh_hand_thickness"),
        description=_rna("mowas2.prop.goh_hand_thickness.desc"),
        default=1.0, min=0.2, max=5.0, soft_min=0.7, soft_max=2.0,
        precision=3, update=_mowas2_arm_thickness_preview_updated)
    goh_arm_thickness_include_hands: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_arm_thickness_include_hands"),
        description=_("mowas2.prop.goh_arm_thickness_include_hands.desc"),
        default=True, options={'HIDDEN'}, update=_mowas2_setting_updated)
    goh_upper_arm_thickness: bpy.props.FloatProperty(
        name=_rna("mowas2.prop.goh_upper_arm_thickness"),
        description=_rna("mowas2.prop.goh_upper_arm_thickness.desc"),
        default=1.0, min=0.2, max=5.0, soft_min=0.7, soft_max=2.0,
        precision=3, update=_mowas2_arm_thickness_preview_updated)
    # 锁骨/肩带区横向缩窄（二次元窄肩，方案 B）：<1 肩点内收，只改冻结
    # 几何，目标骨架 rest 与动画枢轴零改动；1.0 关闭。
    goh_shoulder_inset: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_shoulder_inset"),
        description=_("mowas2.prop.goh_shoulder_inset.desc"),
        default=1.0, min=0.5, max=1.2, soft_min=0.85, soft_max=1.05,
        precision=3, update=_mowas2_shoulder_inset_preview_updated)
    # 肩宽控制模式：OFF=原样；GEOMETRY=冻结几何内收（方案B）；SKELETON=
    # 窄肩对齐骨架（方案C，按源骨骼肩宽生成窄肩目标，动画 rest 不变）。
    goh_shoulder_mode: bpy.props.EnumProperty(
        name=_("mowas2.prop.goh_shoulder_mode"),
        description=_("mowas2.prop.goh_shoulder_mode.desc"),
        items=(
            ('OFF', _("mowas2.prop.goh_shoulder_mode.off"),
             _("mowas2.prop.goh_shoulder_mode.off.desc")),
            ('GEOMETRY', _("mowas2.prop.goh_shoulder_mode.geometry"),
             _("mowas2.prop.goh_shoulder_mode.geometry.desc")),
            ('SKELETON', _("mowas2.prop.goh_shoulder_mode.skeleton"),
             _("mowas2.prop.goh_shoulder_mode.skeleton.desc")),
        ),
        default='SKELETON', update=_mowas2_setting_updated)
    # 方案 C 窄肩系数：1.0 = 源骨骼实测肩宽；<1 更窄、>1 更宽。
    goh_animation_shoulder_width: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_animation_shoulder_width"),
        description=_("mowas2.prop.goh_animation_shoulder_width.desc"),
        default=STANDARD_MMD_ANIMATION_SHOULDER_WIDTH_DEFAULT,
        min=0.70, max=1.10, soft_min=0.80, soft_max=1.0,
        precision=3, update=_mowas2_setting_updated)
    goh_standard_source_shoulder_width: bpy.props.FloatProperty(
        name=_("ui.shoulder.width"),
        description=_("ui.shoulder.width_desc"),
        default=1.0, min=0.7, max=1.3, precision=3,
        update=_mowas2_setting_updated)
    goh_shoulder_narrow_ratio: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_shoulder_narrow_ratio"),
        description=_("mowas2.prop.goh_shoulder_narrow_ratio.desc"),
        default=0.70, min=0.5, max=1.5, soft_min=0.55, soft_max=1.1,
        precision=3, update=_mowas2_shoulder_inset_preview_updated)
    # 肩头收拢（往内+略微向下）：把 deltoid 尖区 clavicle 权重转给 hand1。
    goh_tip_tuck_amount: bpy.props.FloatProperty(
        name=_("ui.shoulder.tuck"),
        description=_("ui.shoulder.tuck_desc"),
        default=0.35, min=0.0, max=1.0, soft_min=0.1, soft_max=0.6,
        precision=3, update=_mowas2_shoulder_tune_updated)
    goh_tip_tuck_keep: bpy.props.FloatProperty(
        name=_("ui.shoulder.keep"),
        description=_("ui.shoulder.keep_desc"),
        default=0.45, min=0.0, max=0.95, soft_min=0.2, soft_max=0.7,
        precision=3, update=_mowas2_shoulder_tune_updated)
    goh_tip_tuck_h2_share: bpy.props.FloatProperty(
        name=_("ui.shoulder.down"),
        description=_("ui.shoulder.down_desc"),
        default=0.30, min=0.0, max=1.0, soft_min=0.0, soft_max=0.6,
        precision=3, update=_mowas2_shoulder_tune_updated)
    # 肩背守卫：把肩背壳改投胸廓骨（而非更靠外的锁骨）的横向阈值。
    # 越大越多肩背/三角肌根部改投胸廓骨，肩宽外扩越小（动作修复保留）。
    goh_blade_guard_deep_medial: bpy.props.FloatProperty(
        name=_("ui.shoulder.guard"),
        description=_("ui.shoulder.guard_desc"),
        default=0.75, min=0.30, max=0.90, soft_min=0.45, soft_max=0.85,
        precision=3, update=_mowas2_shoulder_tune_updated)
    # 肩带平滑缝宽：越大平滑覆盖越宽（cap 缝与 deltoid->shaft 缝都覆盖）。
    goh_girdle_smooth_band: bpy.props.FloatProperty(
        name=_("ui.shoulder.band"),
        description=_("ui.shoulder.band_desc"),
        default=0.28, min=0.05, max=0.60, soft_min=0.15, soft_max=0.45,
        precision=3, update=_mowas2_shoulder_tune_updated)
    # KK 肩颈骨线（骨架层）：源 cf_d_shoulder 抬向目标锁骨线的比例 + 胸骨补高。
    # 改这三个会抬高 KK_SHOULDER_TUNE_VERSION → 下次对齐整体重导重烤才生效。
    goh_kk_shoulder_pad_fraction: bpy.props.FloatProperty(
        name=_("ui.shoulder.pad"),
        description=_("ui.shoulder.pad_desc"),
        default=0.32, min=0.0, max=1.0, soft_min=0.15, soft_max=0.60,
        precision=3, update=_mowas2_kk_shoulder_line_updated)
    goh_kk_chest_lift_scale: bpy.props.FloatProperty(
        name=_("ui.shoulder.chest"),
        description=_("ui.shoulder.chest_desc"),
        default=0.60, min=0.0, max=1.0, soft_min=0.35, soft_max=0.90,
        precision=3, update=_mowas2_kk_shoulder_line_updated)
    goh_kk_shoulder_min_above_arm: bpy.props.FloatProperty(
        name=_("ui.shoulder.min"),
        description=_("ui.shoulder.min_desc"),
        default=0.06, min=0.0, max=0.40, soft_min=0.0, soft_max=0.20,
        precision=3, update=_mowas2_kk_shoulder_line_updated)
    # 肩周圆润：对肩盖三角肌 {clavicle,hand1,hand2} 做宽域平滑，圆化外形轮廓。
    # 与 girdle 的区别：girdle 只平滑"无主导骨"的缝，此通道连主导区一起平滑。
    goh_shoulder_round_strength: bpy.props.FloatProperty(
        name=_("ui.shoulder.round"),
        description=_("ui.shoulder.round_desc"),
        default=0.0, min=0.0, max=1.0, soft_min=0.0, soft_max=0.85,
        precision=3, update=_mowas2_shoulder_tune_updated)
    goh_shoulder_round_passes: bpy.props.IntProperty(
        name=_("ui.shoulder.passes"),
        description=_("ui.shoulder.passes_desc"),
        default=3, min=0, max=8, soft_min=1, soft_max=5,
        update=_mowas2_shoulder_tune_updated)
    # 方案 C 手链衔接：full=整链平移；blend=肩宽不动+前臂/手原GOH+上臂共线。
    goh_shoulder_attach: bpy.props.EnumProperty(
        name=_("mowas2.prop.goh_shoulder_attach"),
        description=_("mowas2.prop.goh_shoulder_attach.desc"),
        items=(
            ('full', _("mowas2.prop.goh_shoulder_attach.full"),
             _("mowas2.prop.goh_shoulder_attach.full.desc")),
            ('blend', _("mowas2.prop.goh_shoulder_attach.blend"),
             _("mowas2.prop.goh_shoulder_attach.blend.desc")),
        ),
        default='blend', update=_mowas2_setting_updated)
    # v132 兼容字段：v133 起不再应用中央躯干横向缩放。
    goh_shoulder_scale: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_shoulder_scale"),
        description=_("mowas2.prop.goh_shoulder_scale.desc"),
        default=1.0, min=0.5, max=1.3, soft_min=0.7, soft_max=1.1,
        options={'HIDDEN'}, update=_mowas2_shoulder_preview_updated)
    # 腰腹 IK 合并：ik_leftright 按保留比例并入 ik_updown，缓解大角度弯腰撕裂。
    goh_torso_ik_merge: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_torso_ik_merge"),
        description=_("mowas2.prop.goh_torso_ik_merge.desc"),
        default=False, update=_mowas2_setting_updated)
    goh_iklr_keep: bpy.props.FloatProperty(
        name=_("mowas2.prop.goh_iklr_keep"),
        description=_("mowas2.prop.goh_iklr_keep.desc"),
        default=0.5, min=0.05, max=1.0, soft_min=0.2, soft_max=1.0,
        update=_mowas2_setting_updated)
    # 手掌链钳制：部分模型手链过度拉伸导致腕掌断开；开启后按保守比值钳制。
    goh_hand_clamp: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_hand_clamp"),
        description=_("mowas2.prop.goh_hand_clamp.desc"),
        default=False, update=_mowas2_setting_updated)
    # GF2/MMD 腕锚修复：旧肩宽算法把肘/腕随世界 Y 一起缩短；原生 GFA
    # 长臂皮肤没有 hand_rot1 权重，因此只恢复真实腕枢轴/几何。
    goh_wrist_stitch: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_wrist_stitch"),
        description=_("mowas2.prop.goh_wrist_stitch.desc"),
        default=True, update=_mowas2_setting_updated)
    # 标准 MMD 源的手指内握卷曲：统一 40° 卷曲在一些模型上会外翻，
    # 默认关闭；需要内握的模型手动开启。KK/KKS 始终应用。
    goh_finger_curl: bpy.props.BoolProperty(
        name=_("mowas2.prop.goh_finger_curl"),
        description=_("mowas2.prop.goh_finger_curl.desc"),
        default=False, update=_mowas2_setting_updated)
    goh_hand_profile: bpy.props.EnumProperty(
        name=_('goh.hand_profile.name'),
        description=_('goh.hand_profile.desc'),
        items=[
            ('LEGACY', _('goh.hand_profile.legacy'), _('goh.hand_profile.legacy.desc')),
            ('SOURCE', _('goh.hand_profile.source'), _('goh.hand_profile.source.desc')),
            ('BALANCED', _('goh.hand_profile.balanced'), _('goh.hand_profile.balanced.desc')),
            ('ANATOMICAL', _('goh.hand_profile.anatomical'), _('goh.hand_profile.anatomical.desc')),
        ],
        default='LEGACY', update=_mowas2_setting_updated)
    human_rest_duplicate_mesh: bpy.props.BoolProperty(
        name=_('mowas2.human_rest.duplicate'),
        description=_('mowas2.human_rest.duplicate.desc'),
        default=False, update=_mowas2_setting_updated)
    human_rest_exact_reverse: bpy.props.BoolProperty(
        name=_('mowas2.human_rest.exact_reverse'),
        description=_('mowas2.human_rest.exact_reverse.desc'),
        default=True, update=_mowas2_setting_updated)
    report: bpy.props.StringProperty(name=_("mowas2.prop.report"), default="")


class MOWAS2_OT_RefreshMMDPresetSnapshot(bpy.types.Operator):
    bl_idname = 'gem2.mowas2_refresh_mmd_preset_snapshot'
    bl_label = _("ui.preset.refresh")
    bl_description = _("ui.preset.refresh_desc")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        props = scene.mowas2_props
        try:
            _restore_mowas2_settings(scene, force=False)
            snapshot = _effective_mmd_import_snapshot(scene, props, refresh=True)
            _persist_mowas2_settings(props)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if props.mmd_preset_warning:
            self.report({'WARNING'}, props.mmd_preset_warning)
            return {'FINISHED'}
        self.report(
            {'INFO'}, _('ui.preset.refreshed', name=snapshot['preset'],
                           hash=snapshot['preset_sha256'] or _('ui.confirm.builtin')))
        return {'FINISHED'}


class MOWAS2_OT_SaveExportPreset(bpy.types.Operator):
    bl_idname = 'gem2.mowas2_save_export_preset'
    bl_label = _("ui.preset.save")
    bl_description = _("ui.preset.save_desc")
    bl_options = {'REGISTER'}

    preset_name: bpy.props.StringProperty(name=_("ui.preset.name"), maxlen=64)

    def invoke(self, context, event):
        selected = getattr(context.scene.mowas2_props,
                           'named_export_preset', '__NONE__')
        if selected != '__NONE__':
            self.preset_name = selected
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from .core import save_export_preset
        name = str(self.preset_name or '').strip()
        try:
            values = _capture_named_export_preset(context.scene.mowas2_props)
            save_export_preset(name, values)
            context.scene.mowas2_props.named_export_preset = name
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, _('ui.preset.saved', name=name))
        return {'FINISHED'}


class MOWAS2_OT_LoadExportPreset(bpy.types.Operator):
    bl_idname = 'gem2.mowas2_load_export_preset'
    bl_label = _("ui.preset.load")
    bl_description = _("ui.preset.load_desc")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global _mowas2_settings_restore_depth
        from .core import get_export_preset
        props = context.scene.mowas2_props
        previous_geometry = {
            name: getattr(props, name)
            for name in _MOWAS2_PRESET_PROPS
            if hasattr(props, name)
        }
        name = str(props.named_export_preset)
        values = get_export_preset(name)
        if values is None:
            self.report({'ERROR'}, _("ui.preset.none"))
            return {'CANCELLED'}
        values = _migrate_hand_thickness_settings(values)
        migrated_mmd_snapshot = False
        try:
            if 'mmd_import_settings' in values:
                snapshot = _validated_mmd_import_snapshot({
                    'preset': values.get('mmd_import_preset'),
                    'preset_path': values.get('mmd_import_preset_path', ''),
                    'preset_sha256': values.get('mmd_import_preset_sha256', ''),
                    'settings': values['mmd_import_settings'],
                })
            else:
                snapshot = mmd_import_preset_snapshot(
                    values.get('mmd_import_preset', _MMD_PIPELINE_PRESET))
            try:
                _validate_pipeline_mmd_invariants(snapshot['settings'])
            except ValueError as unsafe_snapshot:
                snapshot = mmd_import_preset_snapshot(_MMD_RECOMMENDED_PRESET)
                migrated_mmd_snapshot = True
                print('[MOWAS2] named preset MMD snapshot migrated:', unsafe_snapshot)
            _validate_named_export_preset(props, values)
        except Exception as exc:
            self.report({'ERROR'}, _('ui.preset.invalid', error=str(exc)))
            return {'CANCELLED'}
        snapshot_keys = (_MMD_SCENE_PRESET_KEY, _MMD_SCENE_SETTINGS_KEY,
                         _MMD_SCENE_PATH_KEY, _MMD_SCENE_SHA256_KEY)
        previous_snapshot = {key: context.scene.get(key) for key in snapshot_keys}
        _mowas2_settings_restore_depth += 1
        try:
            _store_mmd_import_snapshot(context.scene, snapshot)
            for field in _MOWAS2_PRESET_PROPS:
                if field not in values:
                    continue
                value = values[field]
                if migrated_mmd_snapshot and field == 'mmd_import_preset':
                    value = _MMD_RECOMMENDED_PRESET
                setattr(props, field, value)
            _apply_export_route(props, src=_resolved_route_source())
        except Exception as exc:
            # No live geometry replay has run yet. A late RNA failure still
            # restores every control and the exact previous import snapshot.
            recovery_errors = []
            for field, value in previous_geometry.items():
                try:
                    setattr(props, field, value)
                except Exception as error:
                    recovery_errors.append(str(error))
            for key, value in previous_snapshot.items():
                try:
                    if value is None:
                        if key in context.scene:
                            del context.scene[key]
                    else:
                        context.scene[key] = value
                except Exception as error:
                    recovery_errors.append(str(error))
            message = str(exc)
            if recovery_errors:
                message += '; settings restoration incomplete: ' + '; '.join(recovery_errors)
            self.report({'ERROR'}, _('ui.preset.invalid', error=message))
            return {'CANCELLED'}
        finally:
            _mowas2_settings_restore_depth -= 1
        _refresh_geometry_after_preset(props, context, previous_geometry)
        self.report({'INFO'}, _('ui.preset.loaded', name=name))
        return {'FINISHED'}


class MOWAS2_OT_DeleteExportPreset(bpy.types.Operator):
    bl_idname = 'gem2.mowas2_delete_export_preset'
    bl_label = _("ui.preset.delete")
    bl_description = _("ui.preset.delete_desc")
    bl_options = {'REGISTER'}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        from .core import delete_export_preset
        props = context.scene.mowas2_props
        name = str(props.named_export_preset)
        try:
            deleted = name != '__NONE__' and delete_export_preset(name)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if not deleted:
            self.report({'ERROR'}, _("ui.preset.none"))
            return {'CANCELLED'}
        props.named_export_preset = '__NONE__'
        self.report({'INFO'}, _('ui.preset.deleted', name=name))
        return {'FINISHED'}


class MOWAS2_OT_FixTextures(bpy.types.Operator):
    """Repair broken texture references in the current Blender scene."""

    bl_idname = "gem2.mowas2_fix_textures"
    bl_label = _("mowas2.op.fix_textures.label")
    bl_description = _("mowas2.op.fix_textures.desc")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return True

    def execute(self, context):
        try:
            model_dir = scene_model_dir(context.scene)
            before = broken_texture_signature(unique=False, scene=context.scene)
            summary = fix_scene_textures(
                verbose=True, model_dir=model_dir, force=True,
                scene=context.scene)
            after = broken_texture_signature(unique=False, scene=context.scene)
            self.report(
                {'INFO'},
                _("mowas2.info.fix_textures_done",
                  detached=int(summary.get("detached", 0)),
                  removed=int(summary.get("removed_images", 0)),
                  resolved=len(summary.get("resolved", ()))
                  + len(summary.get("fallbacks", ())),
                  broken=len(before), remaining=len(after)))
            return {'FINISHED'}
        except Exception as error:  # noqa: BLE001 - report, never crash UI
            import traceback
            traceback.print_exc()
            self.report(
                {'ERROR'}, _("mowas2.err.fix_textures", error=error))
            return {'CANCELLED'}


class MOWAS2_OT_ImportPMX(bpy.types.Operator):
    """步骤1：导入 PMX 源模型（mmd_tools）"""
    bl_idname = "gem2.mowas2_import_pmx"
    bl_label = _("mowas2.op.import_pmx.label")
    bl_description = _("mowas2.op.import_pmx.desc")
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default="*.pmx", options={'HIDDEN'})

    def invoke(self, context, event):
        _restore_mowas2_settings(context.scene, force=False)
        props = context.scene.mowas2_props
        remembered = _normalized_pmx_path(props.pmx_path)
        if remembered and os.path.isfile(remembered):
            self.filepath = remembered
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            _restore_mowas2_settings(context.scene, force=False)
            if not self.filepath:
                self.report({'ERROR'}, _("mowas2.err.select_pmx"))
                return {'CANCELLED'}
            self.filepath = _normalized_pmx_path(self.filepath)
            if not self.filepath or not os.path.isfile(self.filepath):
                self.report({'ERROR'}, _("mowas2.err.select_pmx"))
                return {'CANCELLED'}
            props = context.scene.mowas2_props
            snapshot = _effective_mmd_import_snapshot(context.scene, props)
            arm, mesh = import_pmx(
                self.filepath,
                preset_name=snapshot['preset'],
                preset_settings=snapshot['settings'],
                preset_path=snapshot['preset_path'],
                preset_sha256=snapshot['preset_sha256'])
            props.pmx_path = self.filepath
            props.report = _("mowas2.info.pmx_imported",
                             file=os.path.basename(self.filepath),
                             arm=arm.name, mesh=mesh.name)
            self.report({'INFO'}, props.report)
            if props.mmd_preset_warning:
                self.report({'WARNING'}, props.mmd_preset_warning)
            return {'FINISHED'}
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, _("mowas2.err.pmx_failed", error=e))
            return {'CANCELLED'}


class MOWAS2_OT_HumanRestConvert(bpy.types.Operator):
    """Convert an existing GEM2 human mesh between MDL rest spaces."""
    bl_idname = 'gem2.mowas2_human_rest_convert'
    bl_label = _('mowas2.human_rest.convert.label')
    bl_description = _('mowas2.human_rest.convert.desc')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _human_rest_convert_available(context)

    mesh_name: bpy.props.StringProperty(name='Mesh', default='', options={'HIDDEN'})
    source_armature_name: bpy.props.StringProperty(
        name='Source Armature', default='', options={'HIDDEN'})
    target_armature_name: bpy.props.StringProperty(
        name='Target Armature', default='', options={'HIDDEN'})
    duplicate_mesh: bpy.props.BoolProperty(
        name=_('mowas2.human_rest.duplicate'),
        description=_('mowas2.human_rest.duplicate.desc'),
        default=False)
    exact_reverse: bpy.props.BoolProperty(
        name=_('mowas2.human_rest.exact_reverse'),
        description=_('mowas2.human_rest.exact_reverse.desc'),
        default=True)

    def invoke(self, context, event):
        _restore_mowas2_settings(context.scene, force=False)
        props = context.scene.mowas2_props
        self.duplicate_mesh = bool(props.human_rest_duplicate_mesh)
        self.exact_reverse = bool(props.human_rest_exact_reverse)
        return context.window_manager.invoke_props_dialog(self, width=520)

    def draw(self, context):
        layout = self.layout
        props = context.scene.mowas2_props
        layout.label(text=_('mowas2.human_rest.desc'), icon='ARMATURE_DATA')
        destination_name = os.path.basename(str(props.mdl_path))
        if not destination_name:
            destination_name = _('mowas2.human_rest.destination_missing')
        layout.label(text=_('mowas2.human_rest.convert.destination',
                            name=destination_name),
                     icon='FILE_TICK' if os.path.isfile(
                         bpy.path.abspath(str(props.mdl_path))) else 'ERROR')
        layout.prop(self, 'duplicate_mesh')
        layout.prop(self, 'exact_reverse')

    def execute(self, context):
        try:
            _restore_mowas2_settings(context.scene, force=False)
            props = context.scene.mowas2_props
            _apply_export_route(props, src=_resolved_route_source())
            props.human_rest_duplicate_mesh = bool(self.duplicate_mesh)
            props.human_rest_exact_reverse = bool(self.exact_reverse)
            report = convert_human_rest_scene(
                context.scene, props.mdl_path,
                mesh_name=self.mesh_name,
                source_armature_name=self.source_armature_name,
                target_armature_name=self.target_armature_name,
                duplicate_mesh=self.duplicate_mesh,
                exact_reverse=self.exact_reverse)
            props.report = _human_rest_module().conversion_summary(report)
            self.report({'INFO'}, props.report)
            return {'FINISHED'}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, _(
                'mowas2.human_rest.err.convert_failed', error=str(exc)))
            return {'CANCELLED'}


def _human_rest_conversion_metadata(mesh):
    value = _human_rest_module().conversion_metadata(mesh)
    return value if isinstance(value, dict) else {}


def _human_rest_converted_mesh(scene):
    active = bpy.context.view_layer.objects.active
    all_candidates = [obj for obj in scene.objects
                      if obj.type == 'MESH'
                      and _human_rest_conversion_marked(obj)]
    if not all_candidates:
        raise RuntimeError('No converted GEM2 human mesh found')
    if any(_human_rest_same_object(active, candidate)
           for candidate in all_candidates):
        return active
    selected = [obj for obj in all_candidates if obj.select_get()]
    if len(selected) == 1:
        return selected[0]
    expected = _human_rest_path(
        getattr(getattr(scene, 'mowas2_props', None), 'mdl_path', ''))
    matching = [obj for obj in all_candidates
                if _human_rest_path(
                    _human_rest_conversion_metadata(obj).get('destination_mdl', ''))
                == expected]
    if len(matching) == 1:
        return matching[0]
    if len(selected) > 1:
        raise RuntimeError('Select exactly one converted human mesh to export')
    if len(matching) > 1:
        raise RuntimeError('Multiple converted meshes match the destination MDL')
    if len(all_candidates) == 1:
        return all_candidates[0]
    raise RuntimeError('Select exactly one converted human mesh to export')


def _human_rest_target_for_mesh(scene, mesh):
    metadata = _human_rest_conversion_metadata(mesh)
    target_name = metadata.get('destination_armature', '')
    target = next((obj for obj in scene.objects if obj.name == target_name), None)
    if target is not None and target.type == 'ARMATURE':
        if not _human_rest_target_usable(target):
            raise RuntimeError(
                'Converted mesh requires a raw-rest destination armature')
        expected = _human_rest_path(metadata.get('destination_mdl', ''))
        actual = _human_rest_armature_path(target)
        if expected and actual and expected != actual:
            raise RuntimeError('Converted mesh metadata targets a different armature MDL')
        return target
    target_mods = []
    for modifier in mesh.modifiers:
        target = modifier.object
        if (modifier.type == 'ARMATURE' and target
                and target.type == 'ARMATURE'
                and not any(_human_rest_same_object(target, item)
                            for item in target_mods)):
            target_mods.append(target)
    target_mods = [target for target in target_mods
                   if scene.objects.get(target.name) is not None]
    if len(target_mods) == 1:
        if not _human_rest_target_usable(target_mods[0]):
            raise RuntimeError(
                'Converted mesh requires a raw-rest destination armature')
        return target_mods[0]
    raise RuntimeError('Converted human mesh has no unique destination armature')


class MOWAS2_OT_HumanRestExport(bpy.types.Operator):
    """Export a mesh already converted by the human rest operator."""
    bl_idname = 'gem2.mowas2_human_rest_export'
    bl_label = _('mowas2.human_rest.converted_export.label')
    bl_description = _('mowas2.human_rest.converted_export.desc')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _human_rest_export_available(context)

    def execute(self, context):
        try:
            _restore_mowas2_settings(context.scene, force=False)
            props = context.scene.mowas2_props
            mesh = _human_rest_converted_mesh(context.scene)
            target = _human_rest_target_for_mesh(context.scene, mesh)
            destination = str(target.get('gem2_mdl_path') or '')
            if not destination:
                raise RuntimeError('Destination armature lacks gem2_mdl_path')
            route = _infer_export_route(destination)
            summary = {}
            out = export_all(
                mesh, target, props.output_dir,
                skin_name=props.skin_name or 'skin',
                texture_format=props.texture_format,
                nvtt_path=props.nvtt_path or None,
                toon_shader=props.toon_shader,
                export_route=route,
                auto_split_over_limit=props.auto_split_over_limit,
                split_record_limit=props.split_record_limit,
                _summary=summary)
            props.report = _('mowas2.info.export_done', dir=out)
            self.report({'INFO'}, props.report)
            from .export_options import report_asset_summary
            report_asset_summary(self, summary)
            return {'FINISHED'}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, _(
                'mowas2.human_rest.err.export_failed', error=str(exc)))
            return {'CANCELLED'}


class MOWAS2_OT_BuildTarget(bpy.types.Operator):
    """步骤2：从原版 .mdl 构建 GEM2 目标骨架"""
    bl_idname = "gem2.mowas2_build_target"
    bl_label = _("mowas2.op.build_target.label")
    bl_description = _("mowas2.op.build_target.desc")
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default="*.mdl", options={'HIDDEN'})

    def invoke(self, context, event):
        _restore_mowas2_settings(context.scene, force=False)
        props = context.scene.mowas2_props
        _apply_export_route(props, src=_resolved_route_source())
        if props.mdl_path and os.path.isfile(props.mdl_path):
            self.filepath = props.mdl_path
        if props.export_route == 'MOWAS2':
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            _restore_mowas2_settings(context.scene, force=False)
            if not self.filepath or not os.path.isfile(self.filepath):
                self.report({'ERROR'}, _("mowas2.err.select_mdl"))
                return {'CANCELLED'}
            props = context.scene.mowas2_props
            if props.export_route != 'GOH':
                props.export_route = _infer_export_route(self.filepath)
            props.mdl_path = self.filepath
            _apply_export_route(props, src=_resolved_route_source())
            tgt = build_target_from_mdl(props.mdl_path)
            props.report = _("mowas2.info.target_built",
                             name=tgt.name, bones=len(tgt.data.bones))
            self.report({'INFO'}, props.report)
            return {'FINISHED'}
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, _("mowas2.err.target_failed", error=e))
            return {'CANCELLED'}


class MOWAS2_OT_AlignOnly(bpy.types.Operator):
    """步骤3：只对齐摆好头/身/腿（不绑骨不减面）"""
    bl_idname = "gem2.mowas2_align_only"
    bl_label = _("mowas2.op.align.label")
    bl_description = _("mowas2.op.align.desc")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            _restore_mowas2_settings(context.scene, force=False)
            props = context.scene.mowas2_props
            snap = align_only(props.output_dir, props.ground_z,
                              pmx_path=props.pmx_path)
            props.report = _("mowas2.info.align_done", snap=snap)
            self.report({'INFO'}, props.report)
            mesh = resolve_scene()[2]
            _report_arm_skinning_warnings(self, json.loads(
                mesh.get('mowas2_continuous_arm_report', '{}')), props,
                thickness=json.loads(mesh.get('mowas2_arm_thickness_details', '{}')))
            return {'FINISHED'}
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, _("mowas2.err.align_failed", error=e))
            return {'CANCELLED'}


class MOWAS2_OT_FullPipeline(bpy.types.Operator):
    """步骤4：完整管线（对齐+绑骨+权重+减面+导出）"""
    bl_idname = "gem2.mowas2_full_pipeline"
    bl_label = _("mowas2.op.full_pipeline.label")
    bl_description = _("mowas2.op.full_pipeline.desc")
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        return _invoke_pipeline_operator(self, context)

    def draw(self, context):
        _draw_pipeline_confirmation(self.layout, context.scene.mowas2_props)

    def execute(self, context):
        return _execute_pipeline_operator(
            self, context, 'mowas2.info.export_done', 'mowas2.err.pipeline_failed')


def _automation_panel_state(context):
    """Show the objects the runner resolves, without failing an incomplete UI."""
    src = tgt = mesh = None
    error = ''
    try:
        src, tgt, mesh, _root = resolve_scene()
    except Exception as exc:
        error = str(exc)
        arms = [obj for obj in context.scene.objects
                if obj.type == 'ARMATURE' and not _is_hs2_pipeline_object(obj)]
        sources = [obj for obj in arms if not obj.get('gem2_world_mats')]
        targets = [obj for obj in arms if obj.get('gem2_world_mats')
                   and not obj.get('gem2_narrow_shoulder')]
        # A source-only import is a normal intermediate stage. Do not invent
        # an object choice when several unrelated rigs are present.
        src = sources[0] if len(sources) == 1 else None
        tgt = targets[0] if len(targets) == 1 else None
    if src is tgt:
        src = None
    mode = str(mesh.get('mowas2_source_mode', '') or '') if mesh is not None else ''
    if mode not in {'mmd', 'kk'} and src is not None:
        # Match detect_source_mode's source-only namespace test without
        # emitting its diagnostic log on every panel redraw.
        names = [bone.name.casefold() for bone in src.data.bones]
        mode = ('kk' if (sum(name.startswith('cf_') for name in names) >= 6
                         or sum(name.startswith('cf_s_') for name in names) >= 3)
                else 'mmd')
    return src, tgt, mesh, mode, error


class MOWAS2_PT_Panel(bpy.types.Panel):
    bl_label = _("mowas2.panel.label")
    bl_idname = "MOWAS2_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "GOH"
    bl_order = 10
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return True

    def draw(self, context):
        layout = self.layout
        props = context.scene.mowas2_props
        _defer_mowas2_settings_restore(props)

        box = layout.box()
        box.label(text=_("mowas2.panel.intro"), icon='MOD_ARMATURE')
        box.label(text=_("mowas2.panel.summary1"), icon='DOT')
        box.label(text=_("mowas2.panel.summary2"), icon='DOT')
        box.prop(props, "remember_settings", icon='PREFERENCES')
        box.prop(props, "named_export_preset")
        row = box.row(align=True)
        row.operator('gem2.mowas2_load_export_preset', text=_("ui.preset.load_button"), icon='IMPORT')
        row.operator('gem2.mowas2_save_export_preset', text=_("ui.preset.save_button"), icon='ADD')
        delete_row = row.row(align=True)
        delete_row.enabled = props.named_export_preset != '__NONE__'
        delete_row.operator('gem2.mowas2_delete_export_preset', text='', icon='TRASH')

        # 场景状态
        src, tgt, _mesh, _mode, state_error = _automation_panel_state(context)
        status = _("mowas2.scene.status",
                    src=src.name if src else _("mowas2.scene.not_imported"),
                    tgt=tgt.name if tgt else _("mowas2.scene.not_built"))
        box = layout.box()
        box.label(text=_("mowas2.scene.label"), icon='SCENE_DATA')
        box.label(text=status, icon='INFO')
        if state_error:
            box.label(text=_('mowas2.panel.state_unresolved',
                             error=state_error), icon='INFO')

        # 1. 导入 PMX
        box = layout.box()
        box.label(text=_("mowas2.step1.label"), icon='IMPORT')
        preset_row = box.row(align=True)
        preset_row.prop(props, "mmd_import_preset")
        preset_row.operator(
            'gem2.mowas2_refresh_mmd_preset_snapshot', text='', icon='FILE_REFRESH')
        if props.mmd_preset_warning:
            box.label(text=props.mmd_preset_warning, icon='INFO')
        box.prop(props, "pmx_path", text="")
        box.operator("gem2.mowas2_import_pmx", text=_("mowas2.step1.import"),
                     icon='FILE_TICK')

        # 2. 构建目标骨架
        box = layout.box()
        box.label(text=_("mowas2.step2.label"), icon='ARMATURE_DATA')
        box.prop(props, "export_route", expand=True)
        target_row = box.row()
        target_row.enabled = props.export_route != 'MOWAS2'
        target_row.prop(props, "mdl_path", text="")
        if props.export_route == 'MOWAS2':
            box.label(text=os.path.basename(props.mdl_path), icon='LOCKED')
        else:
            box.label(text=os.path.basename(props.mdl_path or ''), icon='FILE_TICK')
        row = box.row()
        row.operator("gem2.mowas2_build_target", text=_("mowas2.step2.build"),
                     icon='BONE_DATA')
        if tgt:
            box.label(text=_("mowas2.step2.ready", name=tgt.name, bones=len(tgt.data.bones)),
                      icon='CHECKMARK')

        # 3. 仅对齐
        box = layout.box()
        box.label(text=_("mowas2.step3.label"), icon='SNAP_ON')
        box.operator("gem2.mowas2_align_only", text=_("mowas2.step3.align"),
                     icon='RESTRICT_VIEW_OFF')

        # 4. 完整导出 (保持原布局, E6.19 保护开关移到高级区)
        box = layout.box()
        box.label(text=_("mowas2.step4.label"), icon='EXPORT')
        box.prop(props, "skin_name")
        entity_valid = True
        try:
            entity_name = _validate_entity_name(props.skin_name)
            box.label(text=_("mowas2.status.entity_output",
                             name=entity_name), icon='FILE_TICK')
        except ValueError:
            entity_valid = False
            box.label(text=_("mowas2.status.entity_invalid"), icon='ERROR')
        box.prop(props, "output_dir", text=_("mowas2.step4.output_dir"))
        box.prop(props, "texture_format", expand=True)
        box.prop(props, "source_normal_encoding")
        box.operator("gem2.bind_source_pmx", icon='FILE_REFRESH')
        if props.texture_format == 'DDS':
            box.prop(props, "nvtt_path", text="NVTT")
            try:
                _tool_kind, _tool_path = _find_nvtt_tool(props.nvtt_path or None)
                box.label(text=os.path.basename(_tool_path), icon='CHECKMARK')
            except RuntimeError:
                box.label(text=_("mowas2.status.nvtt_not_found"), icon='ERROR')
        toon_row = box.row()
        toon_row.enabled = props.export_route != 'MOWAS2'
        toon_row.prop(props, "toon_shader")
        if props.export_route == 'MOWAS2':
            box.label(text=_("ui.confirm.mow"), icon='LOCKED')
        if props.toon_shader and props.export_route != 'MOWAS2':
            toon_root = _find_toon_shader_root()
            if toon_root:
                box.label(text=_("mowas2.status.toon_found",
                                 workshop=_TOON_SHADER_WORKSHOP_ID),
                          icon='CHECKMARK')
            else:
                box.label(text=_("mowas2.status.toon_required",
                                 workshop=_TOON_SHADER_WORKSHOP_ID),
                          icon='ERROR')
        run_row = box.row()
        run_row.enabled = entity_valid
        run_row.operator("gem2.mowas2_full_pipeline",
                         text=_("mowas2.step4.run"), icon='PLAY')

        if props.report:
            box = layout.box()
            box.label(text=_("mowas2.recent.label"), icon='INFO')
            for line in props.report.split('\n'):
                box.label(text=line, icon='DOT')


class MOWAS2_PT_Advanced(bpy.types.Panel):
    bl_label = _("mowas2.advanced.label")
    bl_idname = "MOWAS2_PT_advanced"
    bl_parent_id = "MOWAS2_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "GOH"
    bl_order = 10
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        props = context.scene.mowas2_props
        _defer_mowas2_settings_restore(props)
        _src, tgt, mesh, source_mode, _error = _automation_panel_state(context)
        from .goh_hand_profile import effective_profile
        hand_profile = effective_profile(
            props.export_route, props.goh_hand_split, props.goh_hand_profile)

        # 高级
        box = layout.box()
        box.label(text=_('mowas2.panel.align_settings_hint'), icon='INFO')
        box.prop(props, "ground_z")
        # GOH 版: 手部分指开关 (GFA 分指默认; 可切回 MOWAS2 单骨)
        box.prop(props, "goh_hand_split")
        # v10: 长臂模板 + 源骨骼分段缩放 (默认 True)
        longarm_row = box.row()
        target_lengths_required = (source_mode == 'kk'
                                   or _target_is_long_arm_rest(tgt))
        longarm_row.enabled = (props.export_route != 'MOWAS2'
                               and not target_lengths_required)
        longarm_row.prop(props, "goh_gfa_longarm")
        if target_lengths_required:
            box.label(text=_('mowas2.panel.target_lengths_hint'), icon='LOCKED')
        elif props.export_route == 'MOWAS2':
            box.label(text=_('mowas2.panel.mowas2_lengths_hint'), icon='LOCKED')
        # 可选头部比例修正（默认关闭；倍率可按模型微调）
        box.prop(props, "goh_enlarge_head")
        row = box.row()
        row.enabled = bool(props.goh_enlarge_head)
        row.prop(props, "goh_head_scale")
        row = box.row()
        row.enabled = bool(props.goh_enlarge_head)
        row.prop(props, "goh_head_neck_follow", slider=True)
        # GOH 原生透明材质对照开关；GFA Eyes+/eyeblend 独立遵循 opaque 契约。
        box.prop(props, "goh_alpha_test")
        box.prop(props, "goh_face_decal_cutout")
        close = box.box()
        close.label(text=_("mowas2.close_fit.label"), icon='MOD_SOLIDIFY')
        close.prop(props, "close_fit_enable")
        close.prop(props, "close_fit_sheer")
        close.label(text=_('mowas2.panel.close_fit_manual_hint'), icon='INFO')
        sub = close.column()
        sub.prop(props, "close_fit_copy_weights")
        sub.prop(props, "close_fit_reorder")
        sub.prop(props, "close_fit_contain")
        contain_row = sub.row()
        contain_row.enabled = bool(props.close_fit_contain)
        contain_row.prop(props, "close_fit_contain_clearance")
        sub.prop(props, "close_fit_inflate")
        dist_row = sub.row()
        dist_row.enabled = bool(props.close_fit_inflate)
        dist_row.prop(props, "close_fit_inflate_distance")
        close.operator("gem2.mowas2_close_fit",
                       text=_("mowas2.close_fit.op.label"), icon='MODIFIER_ON')
        box.prop(props, "goh_fix_pupil_depth")
        row = box.row()
        row.enabled = bool(props.goh_fix_pupil_depth)
        row.prop(props, "goh_pupil_clearance")
        # UpperBody2 权重最终进入目标 ik_updown；倍率改动会在再次对齐时
        # 从原 PMX 重建，避免在冻结网格上累计缩放。
        if source_mode == 'mmd':
            torso = box.box()
            torso.label(text=_("ui.panel.torso"))
            torso.prop(props, "goh_standard_torso_mode")
            sub = torso.column()
            sub.enabled = props.goh_standard_torso_mode != 'OFF'
            sub.prop(props, "goh_standard_torso_bulk", slider=True)
            torso.prop(props, "goh_standard_torso_lift")
            row = torso.row()
            row.enabled = props.goh_standard_torso_lift
            row.prop(props, "goh_standard_torso_lift_strength", slider=True)
            torso.label(text=_("ui.panel.torso_hint"))
        box.prop(props, "goh_ik_updown_scale")
        row = box.row()
        row.enabled = bool(props.goh_ik_updown_scale)
        row.prop(props, "goh_ik_updown_multiplier")
        # foot1 上腿根间距与整臂间距支持冻结后即时、可逆预览。
        from .goh_pipeline import lower_body_shape_policy, GOH_NARROW_LOWER_BODY_POLICY
        preserve_lower = (lower_body_shape_policy(
            props.export_route, props.goh_shoulder_mode) == GOH_NARROW_LOWER_BODY_POLICY)
        if preserve_lower:
            box.label(text=_("ui.panel.narrow_lower_preserve"), icon='LOCKED')
        legs = box.column()
        outward = legs.column()
        outward.enabled = not preserve_lower
        outward.label(text=_("mowas2.prop.leg_outward_label"))
        outward.prop(props, "goh_foot1_spacing")
        outward.prop(props, "goh_thigh_width")
        outward.prop(props, "goh_calf_width")
        legs.label(text=_("mowas2.prop.leg_thickness_label"))
        hip = legs.row()
        hip.enabled = not preserve_lower
        hip.prop(props, "goh_hip_thickness")
        legs.prop(props, "goh_thigh_thickness")
        legs.prop(props, "goh_calf_thickness")
        if preserve_lower:
            legs.label(text=_("ui.panel.safe_leg_radius_hint"), icon='INFO')
        box.prop(props, "goh_arm_span_scale", slider=True)
        box.prop(props, "goh_arm_thickness")
        box.prop(props, "goh_hand_thickness")
        box.prop(props, "goh_upper_arm_thickness")
        # 肩宽：默认方案 C。方案 B 的几何内收只在 GEOMETRY 下出现，避免叠两次。
        if source_mode == 'mmd':
            box.prop(props, "goh_standard_source_shoulder_width", slider=True)
            box.prop(props, "goh_animation_shoulder_width", slider=True)
        box.prop(props, "goh_shoulder_mode")
        row = box.row()
        row.enabled = (props.goh_shoulder_mode == 'SKELETON')
        row.prop(props, "goh_shoulder_narrow_ratio", slider=True)
        box.label(text=_("ui.panel.shoulder_hint"))
        row2 = box.row()
        row2.enabled = (props.goh_shoulder_mode == 'SKELETON')
        row2.prop(props, "goh_shoulder_attach", expand=True)
        inset_row = box.row()
        inset_row.enabled = (props.goh_shoulder_mode == 'GEOMETRY')
        inset_row.prop(props, "goh_shoulder_inset", slider=True)
        # Source shoulder weights now replace the legacy weight-tuning controls.
        # KK 肩颈骨线抬升（骨架层）：改后需下次对齐整体重导重烤才生效。
        if source_mode == 'kk':
            line = box.box()
            line.label(text=_("ui.panel.line"), icon='BONE_DATA')
            line.prop(props, "goh_kk_shoulder_pad_fraction", slider=True)
            line.prop(props, "goh_kk_chest_lift_scale", slider=True)
            line.prop(props, "goh_kk_shoulder_min_above_arm", slider=True)
        # 脚部尺寸可调：>1 放大脚/鞋（贴地不陷），<1 收窄。
        box.prop(props, "goh_foot_scale")
        # 腰腹 IK 合并：缓解大角度弯腰时腰腹被 ik_leftright/ik_updown 拉开。
        box.prop(props, "goh_torso_ik_merge")
        row = box.row()
        row.enabled = bool(props.goh_torso_ik_merge)
        row.prop(props, "goh_iklr_keep")
        # 手掌链钳制与 GF2 腕锚几何复位。
        if source_mode == 'kk':
            box.prop(props, "goh_hand_clamp")
        legacy_wrist = (mesh is not None and (
            int(mesh.get('mowas2_wrist_stitch_version', 0)) == 1
            or (bool(mesh.get('mowas2_frozen'))
                and not mesh.get('gem2_narrow_shoulder_mesh')
                and int(mesh.get('mowas2_forearm_retarget_version', 0)) < 1)))
        if legacy_wrist:
            box.prop(props, "goh_wrist_stitch")
        # MMD 手指内握：默认关闭（部分模型 40° 卷曲会外翻）。
        if source_mode == 'mmd':
            hand_row = box.row()
            hand_row.enabled = bool(props.goh_hand_split and hand_profile == 'LEGACY')
            hand_row.prop(props, "goh_finger_curl")
        if props.export_route == 'GOH':
            hand_row = box.row()
            hand_row.enabled = bool(props.goh_hand_split)
            hand_row.prop(props, "goh_hand_profile")
            if hand_profile != 'LEGACY':
                box.label(text=_('goh.hand_profile.rebuild'), icon='INFO')
        # E6.19: 减面保护开关 (默认开启)
        sub = box.box()
        sub.label(text=_("mowas2.advanced.protection"), icon='MOD_DECIM')
        split_row = sub.row()
        split_row.enabled = (
            props.export_route in {'GOH', 'MOWAS2', 'CUSTOM'})
        split_row.prop(props, "auto_split_over_limit")
        limit_row = sub.row()
        # This one field also configures the independent generic exporter.
        limit_row.prop(props, "split_record_limit")
        sub.label(text=_('mowas2.panel.record_limit_shared'), icon='INFO')
        sub.prop(props, "enable_decimate")
        protections = sub.column()
        protections.enabled = bool(props.enable_decimate)
        protections.prop(props, "protect_face")
        protections.prop(props, "protect_tight")


class MOWAS2_PT_HumanRest(bpy.types.Panel):
    bl_label = _('mowas2.human_rest.label')
    bl_idname = "MOWAS2_PT_human_rest"
    bl_parent_id = "MOWAS2_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "GOH"
    bl_order = 20
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.label(text=_('mowas2.human_rest.desc'), icon='LOCKED')
        layout.operator('gem2.mowas2_human_rest_convert',
                        text=_('mowas2.human_rest.convert.label'), icon='BONE_DATA')
        layout.operator('gem2.mowas2_human_rest_export',
                        text=_('mowas2.human_rest.converted_export.label'),
                        icon='EXPORT')


class MOWAS2_PT_GenericExport(bpy.types.Panel):
    bl_label = _("mowas2.generic_export.label")
    bl_idname = "MOWAS2_PT_generic_export"
    bl_parent_id = "MOWAS2_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "GOH"
    bl_order = 30
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        props = context.scene.mowas2_props
        _defer_mowas2_settings_restore(props)
        layout = self.layout
        label = props.bl_rna.properties['split_record_limit'].name
        layout.label(text='%s: %d' % (label, props.split_record_limit), icon='INFO')
        layout.label(text=_('mowas2.panel.record_limit_shared'), icon='SETTINGS')
        from .export_options import copy_scene_options, draw_source_info, draw_target_options
        layout.prop(props, 'export_highest_lod_only', text=_('export_assets.highest_only'))
        draw_target_options(layout, props, target_property='native_export_target')
        layout.label(text=_('export_assets.complete_references'), icon='LINKED')
        draw_source_info(layout, context, props)
        generic_row = layout.row(align=True)
        preflight = generic_row.operator(
            "gem2.multipart_preflight",
            text=_("mowas2.generic_export.preflight"), icon='VIEWZOOM')
        preflight.record_limit = props.split_record_limit
        preflight.export_object_type = props.export_object_type
        generic_export = generic_row.operator(
            "export_scene.gem2_multipart",
            text=_("mowas2.generic_export.run"), icon='EXPORT')
        generic_export.record_limit = props.split_record_limit
        copy_scene_options(props, generic_export)


class MOWAS2_PT_TextureTools(bpy.types.Panel):
    bl_label = _('mowas2.texturefix.label')
    bl_idname = "MOWAS2_PT_texture_tools"
    bl_parent_id = "MOWAS2_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "GOH"
    bl_order = 40
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        self.layout.prop(context.scene.mowas2_props, 'auto_fix_textures')
        self.layout.operator('gem2.mowas2_fix_textures',
                             text=_('mowas2.op.fix_textures.label'),
                             icon='FILE_REFRESH')


class MOWAS2_PT_Vehicles(bpy.types.Panel):
    bl_label = _("mowas2.vehicle.label")
    bl_idname = "MOWAS2_PT_vehicles"
    bl_parent_id = "MOWAS2_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "GOH"
    bl_order = 50
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        props = context.scene.mowas2_props
        from .export_options import copy_scene_options, draw_source_info, draw_target_options
        layout.prop(props, 'export_highest_lod_only', text=_('export_assets.highest_only'))
        draw_target_options(layout, props, target_property='native_export_target')
        layout.label(text=_('export_assets.vehicle_edits'), icon='INFO')
        layout.label(text=_('export_assets.vehicle_limits'), icon='DOT')
        draw_source_info(layout, context, props, folder=True)

        # 载具 (vehicle)
        box = layout.column()
        box.label(text=_("mowas2.vehicle.desc"), icon='DOT')
        box.operator("gem2.mowas2_import_vehicle_folder",
                     text=_("mowas2.vehicle.import"), icon='FILE_FOLDER')
        for identifier, key in (("gem2.mowas2_export_vehicle_folder", "mowas2.vehicle.export"),
                                ("gem2.export_vehicle_to_mowas2", "mowas2.vehicle.export_mowas2"),
                                ("gem2.export_vehicle_to_goh", "mowas2.vehicle.export_goh")):
            export = box.operator(identifier, text=_(key), icon='EXPORT')
            copy_scene_options(props, export)

        box.operator('gem2.export_vehicle_only_mdl', text=_('mdl_only.export'), icon='EXPORT')


class MOWAS2_PT_AnimationAssets(bpy.types.Panel):
    bl_label = _("anm.extract_goh.label")
    bl_idname = "MOWAS2_PT_animation_assets"
    bl_parent_id = "MOWAS2_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "GOH"
    bl_order = 60
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        # GOH 动画 (2026-08-18): 从 properties.pak 提取 .anm 测试模型
        self.layout.operator("gem2.extract_goh_anm",
                             text=_("anm.extract_goh.label"), icon='FILE_ARCHIVE')


from .export_options import export_properties as _asset_export_properties
MOWAS2_SceneProps.__annotations__.update(_asset_export_properties(
    update=_mowas2_setting_updated, target_property='native_export_target'))
from .close_fit import CLASSES as _CLOSE_FIT_CLASSES

CLASSES = (MOWAS2_OT_AutoPipeline,
           MOWAS2_OT_RefreshMMDPresetSnapshot,
           MOWAS2_OT_SaveExportPreset,
           MOWAS2_OT_LoadExportPreset,
           MOWAS2_OT_DeleteExportPreset,
           MOWAS2_OT_ImportPMX,
           MOWAS2_OT_FixTextures,
           MOWAS2_OT_HumanRestConvert,
           MOWAS2_OT_HumanRestExport,
           MOWAS2_OT_BuildTarget,
           MOWAS2_OT_AlignOnly,
           MOWAS2_OT_FullPipeline,
           MOWAS2_PT_Panel,
           MOWAS2_PT_Advanced,
           MOWAS2_PT_HumanRest,
           MOWAS2_PT_GenericExport,
           MOWAS2_PT_TextureTools,
           MOWAS2_PT_Vehicles,
           MOWAS2_PT_AnimationAssets,
           MOWAS2_SceneProps) + _CLOSE_FIT_CLASSES


def _thickness_translation_dictionary():
    prefixes = ('mowas2.prop.goh_arm_thickness', 'mowas2.prop.goh_hand_thickness',
                'mowas2.prop.goh_upper_arm_thickness')
    english = _load_locale('en')
    locales = {'en_US': 'en', 'en_GB': 'en', 'zh_HANS': 'zh',
               'zh_CN': 'zh', 'ru_RU': 'ru', 'uk_UA': 'uk'}
    return {locale: {('*', value): _locale_text(key, language)
                     for key, value in english.items() if key.startswith(prefixes)}
            for locale, language in locales.items()}


def unregister_runtime():
    _remove_mowas2_settings_handlers()
    uninstall_texture_guard()
    try:
        bpy.app.translations.unregister(__name__)
    except (RuntimeError, ValueError):
        pass


def register():
    # E6.19: 幂等注册 —— 先清理旧注册 (F3 Reload Scripts 不会先 unregister,
    # 直接重注册会 'already registered' 失败且场景 mowas2_props 停留旧实例,
    # 面板 draw 访问新属性抛 AttributeError → 面板后半段消失 = "一键按钮被拆")
    try:
        unregister()
    except Exception:
        pass
    registered = []
    try:
        bpy.app.translations.register(__name__, _thickness_translation_dictionary())
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            registered.append(cls)
        bpy.types.Scene.mowas2_props = bpy.props.PointerProperty(
            type=MOWAS2_SceneProps, options={'SKIP_SAVE'})
        # Keep texture repair attached to the add-on lifecycle.  Without this
        # call the guard implementation existed but no import path ever
        # installed its depsgraph handler or mmd_tools patch.
        install_texture_guard()
        _register_mowas2_settings_handlers()
        # During Blender startup add-ons register while bpy.data is _RestrictData.
        # load_post restores settings once Scene data is available; manual enabling
        # and bridge registration still restore immediately.
        try:
            bpy.data.scenes
        except AttributeError:
            pass
        else:
            _restore_all_mowas2_settings(force=True)
    except Exception:
        unregister_runtime()
        try:
            del bpy.types.Scene.mowas2_props
        except Exception:
            pass
        for cls in reversed(registered):
            try:
                bpy.utils.unregister_class(cls)
            except Exception:
                pass
        raise


def unregister():
    unregister_runtime()
    try:
        del bpy.types.Scene.mowas2_props
    except Exception:
        pass
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
