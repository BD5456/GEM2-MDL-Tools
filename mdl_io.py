"""
MDL text format parser and writer for GEM2 skeleton data.
Handles recursive descent parsing of bone blocks,
Matrix34/Position/Orientation metadata, and nested hierarchy.
"""
import os
import json
import re
import tempfile
import bpy
from mathutils import Matrix, Vector

from .core import (
    row34_to_blender, ori_to_blender, blender_to_row34, blender_to_row33,
    find_matching_brace, TAB, resolve_link_collection,
)
from .export_options import object_mode
from .import_transaction import restore_selection
from .engine_text import (code_mask as _code_mask, live_matches as _live_matches,
                          live_search as _live_search)
from .mdl_structure import (
    find_bone_block, parse_skeleton, primary_lod_view, quoted_argument, render_reference_map,
    skeleton_metadata,
)
from .mdl_transform_contract import LOCAL_KEY, local_snapshot, number, preserved_local_transforms


def parse_mdl(content):
    """Parse native bone declarations using the shared scoped MDL reader."""
    return parse_skeleton(content)


def flatten_bones(root_bones):
    """将根骨骼列表扁平化为 {name: info} 字典"""
    flat = {}
    def _flatten(node, parent_name=None):
        if node['name'] in flat:
            raise ValueError('MDL skeleton contains duplicate bone name %r' % node['name'])
        flat[node['name']] = {
            'matrix': node['matrix'],
            'position': node['position'],
            'orientation': node['orientation'],
            'parent': parent_name,
            'bone_type': node.get('bone_type', ''),
            'is_revolute': node.get('is_revolute', False),
            'is_prizmatic': node.get('is_prizmatic', False),
            'has_volumeview': node.get('has_volumeview', False),
            'volume_views': list(node.get('volume_views', [])),
            'params': node.get('params'),
            'limits': node.get('limits'),
            'speed': node.get('speed'),
            'duplicate_declarations': node.get('duplicate_declarations', 1),
        }
        for child in node.get('children', []):
            _flatten(child, node['name'])
    for bone in root_bones:
        _flatten(bone, None)
    return flat


def _world_matrices_from_flat(flat):
    """Build stored MDL world frames before touching Blender's mode state."""
    local_mats = {}
    for name, info in flat.items():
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
            info = flat[name]
            parent = info.get('parent')
            if parent == name:
                raise ValueError('MDL bone %r cannot parent itself' % name)
            local = local_mats[name]
            if parent and parent in flat:
                world = compute_world(parent) @ local
            else:
                world = local.copy()
            world_mats[name] = world
            return world
        finally:
            visiting.discard(name)

    for name in flat:
        compute_world(name)
    return world_mats


def _bone_header_regex(bone_name):
    return re.compile(
        r'\{\s*bone(?:\s+[A-Za-z_][A-Za-z0-9_]*)*\s+"'
        + re.escape(str(bone_name)) + r'"',
        re.IGNORECASE)


def _skeleton_search_span(content):
    """Search the Skeleton block when present.

    Vehicle/weapon MDLs repeat ``{Bone "body"}`` inside collision Volume
    blocks. Those are attachments, not bone declarations, so a whole-file
    case-insensitive ``{bone "body"`` search reports duplicates.
    """
    match = _live_search(r'\{\s*skeleton\b', content, re.IGNORECASE)
    if match is None:
        return 0, len(content)
    end = find_matching_brace(content, match.start())
    if end < 0:
        raise RuntimeError("Unbalanced MDL skeleton block")
    return match.start(), end + 1


def find_named_bone_span(content, bone_name, label="MDL bone"):
    """Return the unique skeleton bone block span named *bone_name*."""
    node = find_bone_block(content, bone_name, label)
    return node['start'], node['end'] - 1


_VOLUME_VIEW_HEADER = re.compile(
    r'\{\s*VolumeView\s+"(?P<filename>[^"]*)"',
    re.IGNORECASE)


def match_direct_volume_view(content, index, limit):
    """Match a direct VolumeView, including `{VolumeView "x.ply" {Ground}}`."""
    match = _VOLUME_VIEW_HEADER.match(content, index)
    if match is None:
        return None
    end = find_matching_brace(content, index)
    if end < 0 or end > limit:
        return None
    return match.group('filename'), end


_LODVIEW_HEADER = re.compile(r'\{\s*LODView\b', re.IGNORECASE)
_LOD_NAME_RE = re.compile(r'(?:^|_)lod\d*$', re.IGNORECASE)


def _primary_lod_view(content, index, limit):
    """Return the highest-detail VolumeView inside a direct LODView block."""
    if _LODVIEW_HEADER.match(content, index) is None:
        return None
    end = find_matching_brace(content, index)
    if end < 0 or end > limit:
        return None
    from .engine_text import blocks
    inner = content[index:end + 1]
    primary = primary_lod_view(blocks(inner)[0])
    return (quoted_argument(inner, primary) if primary else None), end


def _direct_render_view_spans(content, bone_name):
    """Direct render-block spans, retaining nested commands such as Ground."""
    from .engine_text import command
    node = find_bone_block(content, bone_name)
    result = []
    for child in node['children']:
        kind = command(child)
        if child['close'] != '}' or kind not in {'volumeview', 'lodview'}:
            continue
        view = child if kind == 'volumeview' else primary_lod_view(child)
        filename = quoted_argument(content, view) if view else None
        if kind == 'volumeview' and filename is None:
            continue
        item = {'kind': kind, 'filename': filename,
                'start': child['start'], 'end': child['end']}
        if kind == 'volumeview':
            _value, start, end = child['values'][1]
            item['filename_span'] = (start + 1, end - 1)
        result.append(item)
    return node['start'], node['end'] - 1, result


def direct_volume_view_spans(content, bone_name):
    """Return one bone span and lossless offsets of its direct PLY views."""
    start, end, views = _direct_render_view_spans(content, bone_name)
    return start, end, [view for view in views if view['kind'] == 'volumeview']


def direct_volume_views(content, bone_name):
    """Simultaneous direct PLYs, or every independent LOD group's primary."""
    _start, _end, views = _direct_render_view_spans(content, bone_name)
    direct = [view['filename'] for view in views if view['kind'] == 'volumeview']
    primaries = [view['filename'] for view in views
                 if view['kind'] == 'lodview' and view['filename']]
    return direct or primaries


def append_direct_volume_view(content, bone_name, ply_filename):
    """Add a sibling PLY view without editing comments, child bones or Ground."""
    filename = str(ply_filename)
    if not filename or any(char in filename for char in ('"', '\r', '\n')):
        raise ValueError('Invalid split VolumeView filename: ' + filename)
    _start, _end, views = direct_volume_view_spans(content, bone_name)
    if not views:
        raise RuntimeError('Expected a base VolumeView on MDL mesh parent %r' % bone_name)
    if any(view['filename'].casefold() == filename.casefold() for view in views):
        raise RuntimeError('Split VolumeView already exists: ' + filename)
    anchor = views[-1]
    line_start = content.rfind('\n', 0, anchor['start']) + 1
    indent = content[line_start:anchor['start']]
    newline = '\r\n' if '\r\n' in content else '\n'
    separator = ' ' if indent.strip() else newline + indent
    insertion = separator + '{VolumeView "' + filename + '"}'
    return content[:anchor['end']] + insertion + content[anchor['end']:]


def direct_volume_view_map(content):
    """Return direct, simultaneously visible PLY references for every MDL bone."""
    return render_reference_map(content)


def build_armature(mesh_name, root_bones, mesh_parent_name, mdl_path,
                    preserve_rest_matrix=False, target_collection=None):
    """从根骨骼列表创建 Blender 骨架，返回 arm_obj"""
    flat = flatten_bones(root_bones)

    # Validate all source transforms before linking a new datablock.  A cycle
    # in a malformed MDL must not strand an empty armature in Edit Mode.
    world_mats = _world_matrices_from_flat(flat)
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

            # PASS 1: 创建骨骼，设置世界矩阵
            created = {}
            for name in flat:
                eb = edit_bones.new(name)
                created[name] = eb
                display_matrix = world_mats[name]
                if preserve_rest_matrix and display_matrix.to_3x3().determinant() < 0:
                    # Blender cannot store a reflected bone rotation. Feeding
                    # a negative frame straight into EditBone.matrix makes its
                    # quaternion extraction drop ordinary native rest rotations.
                    # A fixed right-hand change of display axes makes the frame
                    # proper and preserves left-applied rest edits. Keep the raw
                    # GEM frame below unchanged, including its reflection.
                    display_matrix = display_matrix @ Matrix((
                        (1, 0, 0, 0), (0, 0, 1, 0),
                        (0, 1, 0, 0), (0, 0, 0, 1)))
                eb.matrix = display_matrix

            # PASS 2: 设置父子关系
            for name, info in flat.items():
                parent_name = info.get('parent')
                if parent_name and parent_name in created:
                    eb = created[name]
                    eb.parent = created[parent_name]
                    eb.use_connect = False

            # Vehicle parts use the stored bone transform as a rigid pivot. Re-aiming
            # tails at the first child changes that rest orientation, so preserve the
            # imported matrix when requested and adjust only the display length.
            for eb in edit_bones:
                if preserve_rest_matrix:
                    eb.length = 0.2
                elif eb.children:
                    first_child = list(eb.children)[0]
                    eb.tail = first_child.head.copy()
                else:
                    x_axis = eb.matrix.col[0].xyz
                    if x_axis.length < 0.001:
                        x_axis = Vector((1, 0, 0))
                    eb.tail = eb.head + x_axis.normalized() * 0.2

            bpy.ops.object.mode_set(mode='OBJECT')

            # 存储原始数据
            mat_data = {name: [[float(v) for v in row] for row in mat]
                        for name, mat in world_mats.items()}
            parent_data = {name: (info.get('parent') or '') for name, info in flat.items()}
            meta_data, duplicates = skeleton_metadata(flat)
            arm_obj['gem2_world_mats'] = json.dumps(mat_data)
            arm_obj['gem2_parents'] = json.dumps(parent_data)
            arm_obj['gem2_meta'] = json.dumps(meta_data)
            arm_obj[LOCAL_KEY] = local_snapshot(flat, mat_data)
            if duplicates:
                arm_obj['gem2_mdl_leaf_duplicates'] = json.dumps(duplicates)
                print('[mdl] Identical duplicate helper declarations share a Blender bone; '
                      'native source retained:', duplicates)
            arm_obj['gem2_mesh_parent'] = mesh_parent_name or ''
            arm_obj['gem2_mdl_path'] = mdl_path
            arm_obj['gem2_mdl_skeleton_only'] = not mesh_parent_name and not any(
                info.get('has_volumeview') for info in flat.values())
            arm_obj.display_type = 'WIRE'
            arm_obj.show_in_front = True
            from .native_human_weights import configure_imported_deform
            configure_imported_deform(arm_obj)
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


def mesh_parent_local_matrix(arm_obj):
    """Return the VolumeView attachment matrix in PLY/model space.

    Stored MDL matrices are world frames.  A skinned human PLY is written
    below the attachment's immediate ancestor, so its local attachment frame is
    ``inverse(parent_world) * mesh_parent_world``.  This is distinct from the
    raw matrix emitted into MDL and from Blender's normalized display rest.
    """
    if arm_obj is None:
        return Matrix.Identity(4)

    from .native_rig_contract import ply_skin_placeholder
    if ply_skin_placeholder(arm_obj):
        return Matrix.Identity(4)

    mesh_parent = str(arm_obj.get('gem2_mesh_parent') or '')
    raw_value = arm_obj.get('gem2_world_mats')
    parents_value = arm_obj.get('gem2_parents')
    if raw_value or parents_value:
        skeleton_only = (not mesh_parent
                         and arm_obj.get('gem2_mdl_skeleton_only')
                         and not arm_obj.get('gem2_human_rest_display_rest'))
        if not (raw_value and parents_value and (mesh_parent or skeleton_only)):
            raise ValueError(
                'Incomplete GEM2 mesh-parent metadata for %s'
                % getattr(arm_obj, 'name', '<armature>'))
        try:
            raw = json.loads(raw_value) if isinstance(raw_value, str) else raw_value
            parents = (json.loads(parents_value)
                       if isinstance(parents_value, str) else parents_value)
            if not isinstance(raw, dict) or not isinstance(parents, dict):
                raise ValueError('raw MDL metadata is not a mapping')
            if skeleton_only:
                # A paired skeleton-only MDL supplies a rig, not a VolumeView
                # transform. Keep the PLY coordinates unchanged. This explicit
                # import marker does not relax missing-attachment checks on a
                # normal MDL or a normalized human display rig.
                return Matrix.Identity(4)
            if mesh_parent not in raw:
                raise ValueError(
                    'mesh parent is absent from gem2_world_mats: ' + mesh_parent)
            mesh_world = Matrix(raw[mesh_parent])
            ancestor = parents.get(mesh_parent)
            # Complete-folder import deliberately keeps the raw PLY vertex
            # coordinates and places its object at the MDL owner's *world*
            # matrix, including for native SKIN weapons. Reversing only the
            # owner-local frame reflects their vertices a second time.
            # Human/PMX imports that actually bake the parent matrix remain
            # on the legacy attachment-local path.
            folder_raw_vertices = bool(arm_obj.get('gem2_vehicle_dir'))
            if ancestor and not (arm_obj.get('gem2_ply_rigid_attachment')
                                 or folder_raw_vertices):
                if ancestor not in raw:
                    raise ValueError(
                        'mesh parent references missing ancestor: ' + str(ancestor))
                result = Matrix(raw[ancestor]).inverted() @ mesh_world
            else:
                result = mesh_world
            if abs(float(result.to_3x3().determinant())) <= 1.0e-8:
                raise ValueError('mesh parent attachment matrix is singular')
            return result
        except (TypeError, ValueError, KeyError, IndexError, RuntimeError) as exc:
            raise ValueError(
                'Invalid GEM2 mesh-parent metadata for %s: %s'
                % (getattr(arm_obj, 'name', '<armature>'), exc)) from exc

    if arm_obj.get('gem2_human_rest_display_rest'):
        raise ValueError(
            'Normalized human display rest requires raw MDL metadata before '
            'PLY export')

    # Ordinary hand-built rigs have no MDL metadata.  Retain the historical
    # fallback for those callers; normalized human rigs are rejected above.
    bone = arm_obj.data.bones.get(mesh_parent or 'skin')
    return bone.matrix_local.copy() if bone else Matrix.Identity(4)


# ═══════════════════════════════════════════════════════════════
#  MDL EXPORT
# ═══════════════════════════════════════════════════════════════

def write_mdl_file(filepath, arm_obj, mesh_obj, ply_name):
    """Atomically write MDL; return the raw mesh-parent world matrix.

    Metadata is user-editable and validation can fail after a bone has been
    serialized. Never truncate a previously working file on that path. Keep
    the temporary file beside the destination so replacement stays atomic.
    """
    skin_world = Matrix.Identity(4)
    filepath = os.path.abspath(os.fspath(filepath))
    descriptor, temporary = tempfile.mkstemp(
        prefix='.gem2-mdl-', suffix='.tmp', dir=os.path.dirname(filepath))
    try:
        stream = os.fdopen(descriptor, "w", encoding="utf-8")
        descriptor = None  # The stream now owns the descriptor, even on error.
        with stream as f:
            f.write("{Skeleton\n")
            if arm_obj:
                stored_mats = arm_obj.get('gem2_world_mats')
                stored_parents = arm_obj.get('gem2_parents')

                if (arm_obj.get('gem2_human_rest_display_rest')
                        and not (stored_mats and stored_parents)):
                    raise ValueError(
                        'Normalized human display rest requires the original '
                        'gem2_world_mats and gem2_parents for MDL export')

                if stored_mats and stored_parents:
                    skin_world = _write_mdl_stored(f, arm_obj, mesh_obj, ply_name)
                else:
                    skin_world = _write_mdl_fallback(f, arm_obj, mesh_obj, ply_name)

            f.write("}\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, filepath)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if os.path.exists(temporary):
            os.remove(temporary)

    return skin_world


def _write_mdl_stored(f, arm_obj, mesh_obj, ply_name):
    """使用存储的原始矩阵写出 MDL"""
    skin_world = Matrix.Identity(4)

    from .native_rig_contract import bone_sources, animation_rest_frames, live_bone_name
    from .native_binding_contract import mesh_bone
    sources = bone_sources(arm_obj)
    names = {source: name for name, source in sources.items()}
    world_mats, parents, meta = animation_rest_frames(arm_obj)
    world_rows = {sources.get(name, name): [list(row) for row in matrix]
                  for name, matrix in world_mats.items()}
    source_parents = {sources.get(name, name): sources.get(parent, parent)
                      for name, parent in parents.items()}
    is_skin = (mesh_bone(mesh_obj, arm_obj) if mesh_obj is not None else
               live_bone_name(arm_obj, arm_obj.get('gem2_mesh_parent', '')))
    local_contract = arm_obj.get(LOCAL_KEY)
    if not local_contract:
        # Old .blend scenes can recover exact locals only when their stored
        # world/parent frames still agree with the available source document.
        source = str(arm_obj.get('gem2_mdl_path') or '')
        if source and os.path.isfile(source):
            from .mdl_resources import read_resource_text
            try:
                source_flat = flatten_bones(parse_mdl(read_resource_text(source))[0])
                source_worlds = _world_matrices_from_flat(source_flat)
                local_contract = local_snapshot(
                    source_flat, {name: [list(row) for row in matrix]
                                  for name, matrix in source_worlds.items()})
            except (ValueError, OSError):
                local_contract = None  # Current metadata remains authoritative.
    cached = preserved_local_transforms(local_contract, world_rows, source_parents)
    locals_to_preserve = {names.get(name, name): value for name, value in cached.items()}

    children = {n: [] for n in world_mats}
    duplicates = json.loads(arm_obj.get('gem2_mdl_leaf_duplicates', '{}'))
    roots = []
    for name in world_mats:
        p = parents.get(name)
        if p and p not in world_mats:
            raise ValueError(
                'Stored MDL bone %r references missing parent %r'
                % (name, p))
        if p and p in children:
            children[p].append(name)
        else:
            roots.append(name)

    # The stored metadata is user-editable RNA, so it cannot be trusted merely
    # because it came from an earlier import.  A cyclic parent map would make
    # the recursive writer omit every cyclic bone and emit a deceptively valid
    # but incomplete MDL.
    for start in world_mats:
        seen = set()
        current = start
        while current:
            if current in seen:
                raise ValueError('Stored MDL bone parent cycle detected at %r'
                                 % current)
            seen.add(current)
            current = parents.get(current) or None
    if world_mats and not roots:
        raise ValueError('Stored MDL metadata has no root bone')

    def _write_bone(name, level):
        nonlocal skin_world
        world = world_mats[name]
        p_name = parents.get(name) if parents.get(name) in world_mats else None
        if p_name:
            local_mat = world_mats[p_name].inverted() @ world
        else:
            local_mat = world.copy()
        local_t = local_mat.transposed()

        from .mdl_structure import IDENTIFIER
        m = meta.get(name, {})
        kind = m.get('t') or ('revolute' if m.get('r') else 'prizmatic' if m.get('z') else '')
        if kind and (not isinstance(kind, str) or IDENTIFIER.fullmatch(kind) is None):
            raise ValueError('Invalid stored MDL bone type for %r: %r' % (name, kind))
        bone_type = 'bone ' + (kind + ' ' if kind else '')
        f.write(TAB * level + '{' + bone_type + '"' + name + '"\n')

        if m.get('l'):
            limits = tuple(m['l'])
            if len(limits) not in (1, 2):
                raise ValueError('Invalid stored MDL limits for %r' % name)
            f.write(TAB * (level+1) + '{limits ' + ' '.join(number(value) for value in limits) + '}\n')
        if m.get('s') is not None:
            f.write(TAB * (level+1) + '{speed ' + number(m['s']) + '}\n')
        if m.get('p'):
            f.write(TAB * (level+1) + '{parameters "' + m['p'] + '"}\n')

        local = locals_to_preserve.get(name)
        has_rot = any(local_t[i][j] != float(i == j) for i in range(3) for j in range(3))
        has_trans = any(local_t[3][j] != 0.0 for j in range(3))

        if local is not None:
            # Never invert/multiply float32 worlds to recover an unchanged
            # native pivot. Preserve Matrix34/Orientation/Position individually,
            # including small translations and explicit identity declarations.
            for field, command in (('matrix', 'Matrix34'), ('orientation', 'Orientation')):
                if local.get(field) is not None:
                    f.write(TAB * (level+1) + '{' + command + '\n')
                    for row in local[field]:
                        f.write(TAB * (level+2) + '\t'.join(number(value) for value in row) + '\n')
                    f.write(TAB * (level+1) + '}\n')
            if local.get('position') is not None:
                f.write(TAB * (level+1) + '{Position ' + '\t'.join(number(value) for value in local['position']) + '}\n')
        elif has_rot and has_trans:
            f.write(TAB * (level+1) + "{Matrix34\n")
            for i in range(4):
                f.write(TAB * (level+2) + '\t'.join(number(value) for value in local_t[i][:3]) + '\n')
            f.write(TAB * (level+1) + "}\n")
        elif has_trans:
            f.write(TAB * (level+1) + '{Position ' + '\t'.join(number(value) for value in local_t[3][:3]) + '}\n')
        elif has_rot:
            f.write(TAB * (level+1) + "{Orientation\n")
            for i in range(3):
                f.write(TAB * (level+2) + '\t'.join(number(value) for value in local_t[i][:3]) + '\n')
            f.write(TAB * (level+1) + "}\n")

        if name == is_skin and mesh_obj:
            skin_world = world.copy()
            f.write(TAB * (level+1) + '{VolumeView "' + ply_name + '"}\n')

        for child_name in children.get(name, []):
            _write_declarations(child_name, level + 1)

        f.write(TAB * level + "}\n")

    def _write_declarations(name, level):
        count = (duplicates.get(sources.get(name, name), 1)
                 if not children[name] and name != is_skin else 1)
        for _index in range(count):
            _write_bone(name, level)

    for r in roots:
        _write_declarations(r, 1)

    if mesh_obj and is_skin not in world_mats:
        f.write(TAB + '{bone "skin"\n')
        f.write(TAB * 2 + "{Position 0\t0\t0}\n")
        f.write(TAB * 2 + '{VolumeView "' + ply_name + '"}\n')
        f.write(TAB + "}\n")

    return skin_world


def _write_mdl_fallback(f, arm_obj, mesh_obj, ply_name):
    """从编辑骨骼回退写出 MDL"""
    skin_world = Matrix.Identity(4)
    from .native_rig_contract import ply_skin_placeholder
    if ply_skin_placeholder(arm_obj, mesh_obj):
        # These bones are name slots, not an MDL bind pose. Their arbitrary
        # Blender display axis must not rotate an otherwise native SKIN PLY.
        for name in list(arm_obj.data.bones.keys()) + ([] if 'skin' in arm_obj.data.bones else ['skin']):
            f.write(TAB + '{bone "' + name + '"\n')
            f.write(TAB * 2 + '{Position 0\t0\t0}\n')
            if name == 'skin' and mesh_obj:
                f.write(TAB * 2 + '{VolumeView "' + ply_name + '"}\n')
            f.write(TAB + '}\n')
        return skin_world
    from .native_binding_contract import mesh_bone
    mesh_parent = mesh_bone(mesh_obj, arm_obj) if mesh_obj is not None else ''
    mesh_parent = mesh_parent if mesh_parent in arm_obj.data.bones else 'skin'
    from .native_rig_contract import export_frames
    metadata = export_frames(arm_obj)[2] if arm_obj.get('gem2_meta') else {}
    previous_selected = list(bpy.context.selected_objects)
    previous_active = bpy.context.view_layer.objects.active
    previous_mode = previous_active.mode if previous_active is not None else 'OBJECT'
    with object_mode(bpy.context):
        try:
            for obj in list(bpy.context.selected_objects):
                obj.select_set(False)
            arm_obj.select_set(True)
            bpy.context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode="EDIT")
            edit_bones = arm_obj.data.edit_bones

            root_bones = [b for b in edit_bones if b.parent is None]
            skin_written = False

            def _write_recursive(eb, level):
                if eb.parent:
                    local_mat = eb.parent.matrix.inverted() @ eb.matrix
                else:
                    local_mat = eb.matrix.copy()
                local_t = local_mat.transposed()

                f.write(TAB * level + '{bone "' + eb.name + '"\n')
                parameters = metadata.get(eb.name, {}).get('p')
                if parameters:
                    f.write(TAB * (level+1) + '{parameters "' + parameters + '"}\n')

                has_rot = any(local_t[i][j] != float(i == j) for i in range(3) for j in range(3))
                has_trans = any(local_t[3][j] != 0.0 for j in range(3))

                if has_rot and has_trans:
                    f.write(TAB * (level+1) + "{Matrix34\n")
                    for i in range(4):
                        f.write(TAB * (level+2) + '\t'.join(number(value) for value in local_t[i][:3]) + '\n')
                    f.write(TAB * (level+1) + "}\n")
                elif has_trans:
                    f.write(TAB * (level+1) + '{Position ' + '\t'.join(number(value) for value in local_t[3][:3]) + '}\n')
                elif has_rot:
                    f.write(TAB * (level+1) + "{Orientation\n")
                    for i in range(3):
                        f.write(TAB * (level+2) + '\t'.join(number(value) for value in local_t[i][:3]) + '\n')
                    f.write(TAB * (level+1) + "}\n")

                nonlocal skin_written, skin_world
                if eb.name == mesh_parent and mesh_obj:
                    skin_written = True
                    skin_world = eb.matrix.copy()
                    f.write(TAB * (level+1) + '{VolumeView "' + ply_name + '"}\n')

                for child in eb.children:
                    _write_recursive(child, level + 1)

                f.write(TAB * level + "}\n")

            try:
                for root_bone in root_bones:
                    _write_recursive(root_bone, 1)

                if mesh_obj and not skin_written:
                    f.write(TAB + '{bone "skin"\n')
                    f.write(TAB * 2 + "{Position 0\t0\t0}\n")
                    f.write(TAB * 2 + '{VolumeView "' + ply_name + '"}\n')
                    f.write(TAB + "}\n")
            finally:
                bpy.ops.object.mode_set(mode="OBJECT")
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
    return skin_world
