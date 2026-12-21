"""Recover native, bone-local vehicle views from a merged Blender skin."""
from collections import defaultdict
import os
import re


def vehicle_rig(rig):
    if rig is None:
        return False
    names = {bone.name.casefold() for bone in rig.data.bones}
    return 'body' in names and any(name.startswith(('turret', 'wheel', 'trackl', 'trackr'))
                                   for name in names)


def merged_sources(rig, meshes, text):
    """Keep authored LODs, animated meshes, belts and native rigid instances intact."""
    from .mdl_structure import render_view_instances
    from .native_binding_contract import mesh_bone
    from .native_lod import lod_objects
    from .native_ply import export_has_skin
    from .vehicle_io import is_collision_volume
    from .vehicle_tracks import TRACK_SIDE

    if not vehicle_rig(rig):
        return []
    result = []
    candidates = defaultdict(list)
    for obj in meshes:
        if (obj.type != 'MESH' or is_collision_volume(obj) or obj.get(TRACK_SIDE)
                or obj.get('gem2_animation_mesh_id') or not export_has_skin(obj, rig)):
            continue
        owner = mesh_bone(obj, rig)
        if owner.casefold().startswith('track') or lod_objects(obj):
            continue
        ref = obj.get('gem2_vehicle_ply_file')
        if ref and any(view is not family for _, view, family in render_view_instances(text, ref)):
            continue
        if ref:
            candidates[(ref.casefold(), obj.get('gem2_vehicle_instance', 0))].append(obj)
        # A palette is often a copy of the whole rig. Only live vertex
        # influences can distinguish a merged vehicle from a single part.
        groups = {g.index: g.name for g in obj.vertex_groups if g.name in rig.data.bones}
        rigid = {}
        for vertex in obj.data.vertices:
            bones = {groups[w.group] for w in vertex.groups if w.weight > 1e-6 and w.group in groups}
            if len(bones) == 1 and owner not in bones:
                rigid[vertex.index] = next(iter(bones))
        if rigid and any(a in rigid and rigid[a] == rigid.get(b) == rigid.get(c)
                         for a, b, c in (tri.vertices for tri in obj.data.loop_triangles)):
            result.append(obj)
    # Blender Separate duplicates the source slot metadata. Gather those
    # siblings before allocating names; real MDL instances have distinct IDs.
    for siblings in candidates.values():
        if len(siblings) > 1:
            result.extend(obj for obj in siblings if obj not in result)
    return result


def split_data(data, rig, owner):
    """Partition encoded triangles using each draw's own palette, before 16-bit splitting."""
    from .multipart_export import _make_export_part
    from .mesh_animation import _weights

    names = data['skin_names']
    palettes = data.get('palettes_by_material')
    parents = {b.name: (b.name, *(p.name for p in b.parent_recursive)) for b in rig.data.bones}
    buckets = defaultdict(lambda: defaultdict(list))
    turret = {n for n, chain in parents.items() if any(p.casefold() == 'turret' for p in chain)}
    cleaned = {}
    for draw in data['active_material_indices']:
        palette = palettes[draw] if palettes else None
        cache = {}
        for ordinal, tri in enumerate(data['tris_by_mat'][draw]):
            for index in tri:
                if index not in cache:
                    weights = _weights(data['records'][index], names, palette)
                    # Imported vehicle auto-weights can leave minute traces
                    # across a detachable joint. Never weld a turret to the
                    # hull on their account. Suspension blends stay untouched.
                    sides = {n in turret for n, _ in weights}
                    if len(sides) > 1 and max(w for _, w in weights) >= .999:
                        weights = [max(weights, key=lambda item: item[1])]
                        cleaned[draw, index] = names.index(weights[0][0]) + 1
                    cache[index] = tuple(n for n, _ in weights)
            used = {n for i in tri for n in cache[i]}
            rigid = len(used) == 1 and all(cache[i] for i in tri)
            # Retain real blends. Their nearest shared parent is the only
            # frame that can move the entire draw without losing articulation.
            if rigid:
                bone = next(iter(used))
            else:
                chain = parents.get(next(iter(used)), ()) if used else ()
                bone = next((b for b in chain if all(b in parents.get(n, ()) for n in used)), owner)
            buckets[bone, rigid][draw].append((ordinal, tri))
    for (bone, rigid), assignment in buckets.items():
        part = dict(data, **_make_export_part(data, assignment))
        if rigid:
            part.update(has_skin=False, skin_names=[], palettes_by_material=None,
                        records=[r[:12] + r[20:] for r in part['records']], stride=data['stride'] - 8)
        else:
            # A detached sub-tree must not depend on unused bones in the
            # original whole-vehicle SKIN table. Slots are local to each draw.
            # Translate local indices before deduplication: the same record
            # may be referenced from draws with different palettes.
            records, positions, lookup, remap = [], [], {}, {}
            for draw in part['active_material_indices']:
                palette = (palettes[draw] if palettes else None) or range(len(names) + 1)
                draw_map = {}
                for index in {i for tri in part['tris_by_mat'][draw] for i in tri}:
                    record = part['records'][index]
                    fixed = cleaned.get((draw, part['global_record_indices'][index]))
                    slots = (fixed, 0, 0, 0) if fixed else tuple(palette[s] if s else 0 for s in record[16:20])
                    key = (index, slots)
                    if key not in remap:
                        remap[key] = len(records)
                        weight = b'\x00\x00\x80\x3f' if fixed else record[12:16]
                        ids = bytes(lookup.setdefault(n, len(lookup)+1) if n else 0 for n in slots)
                        records.append(record[:12] + weight + ids + record[20:])
                        positions.append(part['positions'][index])
                    draw_map[index] = remap[key]
                part['tris_by_mat'][draw] = [tuple(draw_map[i] for i in tri) for tri in part['tris_by_mat'][draw]]
            part.update(records=records, positions=positions, palettes_by_material=None)
            part['skin_names'] = [names[n - 1] for n in lookup]
        yield bone, part


def set_import_names(obj, filename, bone):
    """Remember Blender's actual names, including any automatic numeric suffix."""
    if bone:
        stem = os.path.splitext(filename)[0]
        suffix = '__' + bone
        obj.name = stem if stem.endswith(suffix) else stem + suffix
    obj['gem2_vehicle_import_object'] = obj.name
    obj['gem2_vehicle_import_mesh'] = obj.data.name


def _renamed_stem(obj):
    """Use an explicit object rename first, then a mesh-datablock-only rename."""
    from .export_files import generated_device_stem
    from .multipart_export import _ascii_component
    original = obj.get('gem2_vehicle_ply_file')
    if not original:
        return None
    stem = os.path.splitext(original)[0]
    bone = obj.get('gem2_vehicle_bone')
    # Older .blends have no import-name snapshot. Reconstruct the original
    # display label from the source slot, never from the live weight binding.
    label = stem + '__' + bone if bone else os.path.basename(stem)
    for current, key, default in (
            (obj.name, 'gem2_vehicle_import_object', label),
            (obj.data.name, 'gem2_vehicle_import_mesh', os.path.basename(stem))):
        initial = obj.get(key, default)
        if current == initial or re.sub(r'\.\d{3,}$', '', current) == initial:
            continue
        value = current[:-4] if current.lower().endswith('.ply') else current
        value = _ascii_component(value, '')
        if value and value.casefold() != stem.casefold():
            return generated_device_stem(value, '_part')
        break
    return None


def reserve_renames(meshes, occupied, source_files):
    """Keep renamed primaries distinct even if two instances have identical bytes."""
    reserved = occupied | source_files
    result = {}
    for obj in meshes:
        stem = _renamed_stem(obj)
        if stem:
            name = part_name(stem, False, 0, reserved, max_length=120)
            occupied.add(name.casefold())
            result[obj] = name
    return result


def part_name(bone, skinned, index, occupied, *, max_length=48):
    from .multipart_export import _ascii_component
    base = _ascii_component(bone, 'part', max_length=max_length)
    stem = base + ('_skin' if skinned else '') + ('_split%02d' % index if index else '')
    name = stem + '.ply'
    suffix = 1
    while name.casefold() in occupied:
        suffix += 1
        name = stem + '_' + str(suffix) + '.ply'
    occupied.add(name.casefold())
    return name


def rebuilt_name(obj, source, bone, index, plan):
    """Reserve a local name without accumulating previous export hashes."""
    if name := plan.vehicle_renames.get(obj):
        if not index:
            return name
        return part_name(name[:-4], False, index, plan.vehicle_part_names, max_length=120)
    stem = os.path.splitext(os.path.basename(source))[0]
    stem = re.sub(r'(?:__gem2_part_[0-9a-f]{12})+$', '', stem, flags=re.I)
    if not stem or os.path.basename(os.path.dirname(source)).startswith('_gem2_parts'):
        stem = bone
    if not index and os.path.normcase(os.path.dirname(source)) == os.path.normcase(plan.source_dir):
        old = os.path.basename(source).casefold()
        if old in plan.vehicle_unique_parts:
            plan.vehicle_part_names.discard(old)
            plan.vehicle_unique_parts.remove(old)
    return part_name(stem, False, index, plan.vehicle_part_names)


def standalone_parts(family, rig):
    """Split a hand-built vehicle with no complete-folder resource plan."""
    from .native_lod import lod_objects
    from .vehicle_tracks import TRACK_SIDE
    if (not family.data['has_skin'] or not vehicle_rig(rig)
            or any(o.get(TRACK_SIDE) or o.get('gem2_animation_mesh_id') or lod_objects(o)
                   for o in family.sources)):
        return []
    return list(split_data(family.data, rig, family.bone))
