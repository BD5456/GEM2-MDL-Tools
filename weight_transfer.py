"""Explicit same-rig weight copying on isolated, unmodified rest meshes."""
import math

import bpy

from .i18n import _
from .multipart_export import resolve_shared_armature

EPSILON = 1e-6
_MAX_ESTIMATED_BYTES = 512 * 1024 * 1024
_MAPPINGS = {'POLYINTERP_NEAREST', 'NEAREST', 'TOPOLOGY'}


def _bone_rows(obj, bones, cutoff=EPSILON):
    names = {g.index: g.name for g in obj.vertex_groups if g.name in bones}
    rows = []
    for vertex in obj.data.vertices:
        row = {}
        for item in vertex.groups:
            if item.group not in names:
                continue
            value = float(item.weight)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(_('weights.transfer.err.invalid'))
            if value > cutoff:
                row[names[item.group]] = value
        rows.append(row)
    return rows


def _check_geometry(obj):
    if obj.mode != 'OBJECT' or obj.parent_type == 'BONE':
        raise ValueError(_('weights.transfer.err.mode'))
    if (any(m.show_viewport and m.type != 'ARMATURE' for m in obj.modifiers)
            or any(m.type == 'ARMATURE' and m.show_viewport and
                   (m.object is None or not m.use_vertex_groups or m.use_bone_envelopes)
                   for m in obj.modifiers)):
        raise ValueError(_('weights.transfer.err.modifiers', name=obj.name))
    ancestor = obj
    while ancestor is not None:
        if ancestor.parent_type == 'BONE' or any(not c.mute for c in ancestor.constraints):
            raise ValueError(_('weights.transfer.err.transforms', name=obj.name))
        ancestor = ancestor.parent
    keys = obj.data.shape_keys
    if (obj.show_only_shape_key or (keys is not None and
            (not keys.use_relative or any(abs(k.value) > EPSILON for k in keys.key_blocks[1:])))):
        raise ValueError(_('weights.transfer.err.shapes', name=obj.name))
    matrix = obj.matrix_world
    determinant = matrix.to_3x3().determinant()
    if (not all(math.isfinite(v) for row in matrix for v in row)
            or not math.isfinite(determinant) or abs(determinant) < 1e-12
            or any(not math.isfinite(v) for vertex in obj.data.vertices
                   for v in (*vertex.co, *(matrix @ vertex.co)))):
        raise ValueError(_('weights.transfer.err.transforms', name=obj.name))


def _same_topology(source, target):
    return (len(source.vertices) == len(target.vertices)
            and len(source.edges) == len(target.edges)
            and len(source.polygons) == len(target.polygons)
            and all(tuple(a.vertices) == tuple(b.vertices)
                    for a, b in zip(source.edges, target.edges))
            and all(tuple(a.vertices) == tuple(b.vertices)
                    for a, b in zip(source.polygons, target.polygons)))


def _scratch_mesh(context, obj, names, rows=None):
    mesh = bpy.data.meshes.new('GEM2_WeightTransfer_Temporary')
    temporary = None
    try:
        mesh.from_pydata([obj.matrix_world @ v.co for v in obj.data.vertices],
                         [tuple(e.vertices) for e in obj.data.edges],
                         [tuple(p.vertices) for p in obj.data.polygons])
        mesh.update()
        temporary = bpy.data.objects.new('GEM2_WeightTransfer_Temporary', mesh)
        context.scene.collection.objects.link(temporary)
        groups = {name: temporary.vertex_groups.new(name=name) for name in names}
        if rows is not None:
            for index, row in enumerate(rows):
                for name, value in row.items():
                    groups[name].add([index], value, 'REPLACE')
        return temporary
    except Exception:
        if temporary is not None:
            bpy.data.objects.remove(temporary, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise


def _native_transfer(context, source, target, mapping, max_distance):
    modifier = target.modifiers.new('GEM2 Weight Transfer', 'DATA_TRANSFER')
    modifier.object = source
    modifier.use_vert_data = True
    modifier.data_types_verts = {'VGROUP_WEIGHTS'}
    modifier.vert_mapping = mapping
    modifier.layers_vgroup_select_src = 'ALL'
    modifier.layers_vgroup_select_dst = 'NAME'
    modifier.mix_mode = 'REPLACE'
    modifier.mix_factor = 1.0
    # Scratch coordinates already include the original world transforms.
    modifier.use_object_transform = False
    modifier.use_max_distance = mapping != 'TOPOLOGY'
    modifier.max_distance = max_distance
    with context.temp_override(object=target, active_object=target,
                               selected_objects=[target], selected_editable_objects=[target]):
        result = bpy.ops.object.modifier_apply(modifier=modifier.name)
    if 'FINISHED' not in result:
        raise RuntimeError(_('weights.transfer.err.native'))


def _clear_rows(group, indices):
    for start in range(0, len(indices), 10000):
        group.remove(indices[start:start + 10000])


def _write_group(group, entries):
    for index, value in entries:
        group.add([index], value, 'REPLACE')


def _commit_rows(target, rows, affected):
    indices = sorted(rows)
    old_names = set(target.vertex_groups.keys())
    active_index = target.vertex_groups.active_index
    index_to_name = {g.index: g.name for g in target.vertex_groups if g.name in affected}
    previous = {name: [] for name in affected if name in old_names}
    for index in indices:
        for item in target.data.vertices[index].groups:
            name = index_to_name.get(item.group)
            if name is not None:
                previous[name].append((index, float(item.weight)))
    try:
        for name in sorted(affected):
            entries = [(index, rows[index][name]) for index in indices if name in rows[index]]
            group = target.vertex_groups.get(name)
            if group is None and not entries:
                continue
            if group is None:
                group = target.vertex_groups.new(name=name)
            _clear_rows(group, indices)
            _write_group(group, entries)
        target.data.update()
    except Exception as error:
        try:
            for group in reversed(list(target.vertex_groups)):
                if group.name not in old_names:
                    target.vertex_groups.remove(group)
            for name, entries in previous.items():
                group = target.vertex_groups[name]
                _clear_rows(group, indices)
                for index, value in entries:
                    group.add([index], value, 'REPLACE')
            target.data.update()
        except Exception as recovery:
            raise RuntimeError(_('weights.transfer.err.rollback', error=str(error), recovery=str(recovery))) from error
        raise
    finally:
        target.vertex_groups.active_index = active_index


def transfer_weights(context, source, target, mapping='POLYINTERP_NEAREST',
                     limit_two=False, selected_only=False, max_distance=0.05):
    """Replace eligible target weights atomically; never bind or retarget rigs.

    Spatial mapping is native Blender Data Transfer on raw base meshes, not
    evaluated poses. Every requested vertex must match a weighted source.
    Existing locked weights take precedence and consume the normalization mass.
    """
    if source is None or source.type != 'MESH' or target is None or target.type != 'MESH':
        raise ValueError(_('weights.transfer.err.meshes'))
    if source == target or source.data == target.data:
        raise ValueError(_('weights.transfer.err.same'))
    if target.data.users > 1 or target.library or target.override_library or target.data.library:
        raise ValueError(_('weights.err.shared'))
    if context.mode != 'OBJECT':
        raise ValueError(_('weights.transfer.err.mode'))
    if mapping not in _MAPPINGS or not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError(_('weights.transfer.err.options'))
    if source.name not in context.view_layer.objects or target.name not in context.view_layer.objects:
        raise ValueError(_('weights.transfer.err.view_layer'))
    context.view_layer.update()
    _check_geometry(source)
    _check_geometry(target)
    try:
        arm = resolve_shared_armature([source, target])
    except RuntimeError as error:
        raise ValueError(_('weights.transfer.err.rig')) from error
    if arm is None or arm.mode == 'EDIT':
        raise ValueError(_('weights.transfer.err.rig'))
    bones = set(arm.data.bones.keys())
    names = [g.name for g in source.vertex_groups if g.name in bones]
    if not names or not source.data.vertices:
        raise ValueError(_('weights.transfer.err.empty'))
    selected = [v.index for v in target.data.vertices if not v.hide and
                (not selected_only or v.select)]
    if not selected:
        raise ValueError(_('weights.err.no_vertices'))
    if mapping == 'TOPOLOGY' and not _same_topology(source.data, target.data):
        raise ValueError(_('weights.transfer.err.topology'))
    if mapping == 'POLYINTERP_NEAREST' and not source.data.polygons:
        raise ValueError(_('weights.transfer.err.surface'))
    vertex_count = len(source.data.vertices) + len(target.data.vertices)
    assignments = sum(len(v.groups) for obj in (source, target) for v in obj.data.vertices)
    estimated = (vertex_count * (512 + len(names) * 16) + assignments * 128
                 + (len(source.data.loops) + len(target.data.loops)) * 128)
    if estimated > _MAX_ESTIMATED_BYTES:
        raise ValueError(_('weights.transfer.err.memory'))
    source_rows = _bone_rows(source, bones)
    used = (set(selected) if mapping == 'TOPOLOGY' else
            {i for p in source.data.polygons for i in p.vertices}
            if mapping == 'POLYINTERP_NEAREST' else set(range(len(source_rows))))
    if any(not source_rows[i] for i in used):
        raise ValueError(_('weights.transfer.err.source_holes'))
    # Even sub-export-cutoff locked weights consume real normalization mass.
    target_rows = _bone_rows(target, bones, cutoff=0.0)
    locked = {g.name for g in target.vertex_groups if g.name in bones and g.lock_weight}
    affected = ((set(names) | set(target.vertex_groups.keys())) & bones) - locked
    if not affected:
        raise ValueError(_('weights.err.no_groups'))
    staged = []
    try:
        src = _scratch_mesh(context, source, names, source_rows)
        staged.append(src)
        dst = _scratch_mesh(context, target, names)
        staged.append(dst)
        _native_transfer(context, src, dst, mapping, max_distance)
        mapped = _bone_rows(dst, bones)
    finally:
        for obj in reversed(staged):
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
    rows = {}
    reduced = 0
    max_loss = 0.0
    for index in selected:
        if not mapped[index]:
            raise ValueError(_('weights.transfer.err.holes', vertex=index))
        fixed = {name: value for name, value in target_rows[index].items() if name in locked}
        mass = sum(fixed.values())
        if mass > 1 + EPSILON:
            raise ValueError(_('weights.err.locked_sum'))
        budget = max(0.0, 1 - mass)
        candidates = sorted(((name, value) for name, value in mapped[index].items()
                             if name not in locked), key=lambda pair: (-pair[1], pair[0]))
        if limit_two:
            slots = 2 - len(fixed)
            if slots < 0 or (slots == 0 and budget > EPSILON):
                raise ValueError(_('weights.transfer.err.locked_limit', vertex=index))
            kept = candidates[:slots]
            if len(kept) < len(candidates) and budget > EPSILON:
                reduced += 1
                total = sum(value for _name, value in candidates)
                max_loss = max(max_loss, budget * (1 - sum(v for _n, v in kept) / total))
            candidates = kept
        total = sum(value for _name, value in candidates)
        if total <= EPSILON and budget > EPSILON:
            raise ValueError(_('weights.transfer.err.locked_coverage', vertex=index))
        rows[index] = {name: value * budget / total for name, value in candidates} if budget > EPSILON else {}
    _commit_rows(target, rows, affected)
    return {'vertices': len(rows), 'groups': len({name for row in rows.values() for name in row}),
            'reduced': reduced, 'max_loss': max_loss}
