# -*- coding: utf-8 -*-
"""Decoupled close-fit overlay pass for socks/gloves vs body.

A/B/C/D are independent toggles. The pipeline may call ``apply()`` before
export; users can also run the operator alone. This module does not import
``mowas2_pipeline``.
"""
from __future__ import annotations

import os
import re

import bmesh
import bpy
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .i18n import _


OVERLAY_KW = (
    'sock', 'socks', 'stocking', 'glove', 'gloves', 'mitten',
    'tebukuro', 'kutushita', 'cf_m_sock', 'cf_m_glove',
    '靴下', '手袋', 'グローブ', 'ソックス',
)
BODY_KW = (
    'body', 'skin', 'cf_m_body', 'cf_n_body', 'n_body', 'o_body',
    '体', '肌', '皮肤', '皮膚',
)
BLOCKER_KW = (
    'boot', 'shoe', 'shoes', 'heel', 'sandal', 'loafer', 'sneaker',
    'pump', 'pumps', 'longboot', 'shortboot',
    'cf_m_shoes', 'cf_m_shoe', 'cf_m_boots',
    '靴', 'ブーツ',
)
CLOTHING_KW = (
    'top', 'bot', 'bra', 'shorts', 'skirt', 'dress', 'shirt', 'coat',
    'jacket', 'armor', 'cloth', 'sailor', 'bunny', 'maid', 'swim',
    'kyouei', 'inner', 'uniform', 'onepiece', 'overall', 'vest',
    'hoodie', 'cardigan', 'apron', '服', '裙', '裤', '衣', '装',
)
FACE_BODY_HAIR_PARTS = frozenset({
    'body', 'face', 'hair', 'eyeline', 'eye', 'hitomi', 'sirome',
    'mayuge', 'noseline', 'tooth', 'tang', 'tongue', 'skin', 'kao',
})
CLOSE_FIT_PARTS = frozenset({
    'sock', 'socks', 'glove', 'gloves',
})
INNER_FIT_PARTS = frozenset({
    'leotard', 'bra', 'panst', 'bodytights', 'garters',
})
SHEER_INNER_PARTS = frozenset({
    'panst',
})
SHOE_PARTS = frozenset({
    'shoes', 'shoe', 'boot', 'boots',
})

EYE_RENDER_KW = (
    'hitomi', 'pupil', 'iris', 'sirome', 'sclera', 'eyewhite',
    'eye_white', 'eyeline', 'eyelash', 'lash', 'mayuge', 'brow',
    'eyelid', 'eye_lid', '瞳', '眼白', '眼线', '睫毛', '眉', '眼睑',
)
# Back → front. Pupil must sit under eyeline/lash or it paints outside the lid.
EYE_DRAW_RANK = {
    'sclera': 0,
    'pupil': 1,
    'eyeline': 2,
    'lash': 3,
    'brow': 4,
}

DEFAULTS = {
    'enabled': False,
    'sheer': False,
    'copy_weights': True,
    'hide_inner': False,
    'reorder': True,
    'inflate': False,
    'inflate_distance': 0.025,
    'inner_gap': 0.05,
    'contain': True,
    'contain_clearance': 0.012,
    'contain_search': 0.12,
    'contain_opening_fade': 0.08,
    'force': False,
}


def material_semantic(material):
    if material is None:
        return ''
    return str(material.get('mowas2_material_semantic_name', material.name) or '')


def _has_keyword(semantic, keywords):
    folded = semantic.casefold()
    return any(keyword.casefold() in folded or keyword in semantic
               for keyword in keywords)


def _kk_prefix_part(semantic):
    """Return ('cf'|'acs'|'', first token after cf_m_/acs_m_)."""
    name = os.path.basename(str(semantic).replace('\\', '/')).casefold()
    name = re.sub(r'@.*$', '', name)
    name = re.sub(r'\.\d{3}$', '', name)
    if name.startswith('cf_m_'):
        rest = name[5:]
        return 'cf', rest.split('_')[0] if rest else ''
    if name.startswith('acs_m_'):
        rest = name[6:]
        return 'acs', rest.split('_')[0] if rest else ''
    return '', ''


def _material_basename(semantic):
    name = os.path.basename(str(semantic).replace('\\', '/')).casefold()
    name = re.sub(r'@.*$', '', name)
    return re.sub(r'\.\d{3}$', '', name)


def is_kk_extra_slot(material):
    """KKPMX extra slots such as s_Eugen_body_1 / _Eugen_body, not cf_m_body."""
    name = _material_basename(material_semantic(material))
    return name.startswith('s_') or name.startswith('_')


def is_overlay_material(material):
    semantic = material_semantic(material)
    kind, part = _kk_prefix_part(semantic)
    if kind == 'cf' and part in CLOSE_FIT_PARTS:
        return True
    return _has_keyword(semantic, OVERLAY_KW)


def is_inner_fit_material(material):
    """Underwear / tights that sit on skin but under outer clothes."""
    if is_overlay_material(material) or is_blocker_material(material):
        return False
    semantic = material_semantic(material)
    kind, part = _kk_prefix_part(semantic)
    if kind == 'cf' and part in INNER_FIT_PARTS:
        return True
    return _has_keyword(semantic, (
        'leotard', 'bra', 'panst', 'bodytights', 'garter', 'garters',
        'underwear', 'panties',
    ))


def is_sheer_inner_material(material):
    """Pantyhose / sheer tights: under the bunny suit, over bare skin/legs."""
    if is_overlay_material(material) or is_blocker_material(material):
        return False
    semantic = material_semantic(material)
    kind, part = _kk_prefix_part(semantic)
    if kind == 'cf' and part in SHEER_INNER_PARTS:
        return True
    return _has_keyword(semantic, ('panst', 'pantyhose'))


def is_body_material(material):
    # Blender uniquifies repeated imports/copies with .001, .002, ... .1000.
    # Preserve authored semantic overrides and every non-suffix token.
    semantic = re.sub(r'\.[0-9]{3,}$', '', material_semantic(material))
    kind, part = _kk_prefix_part(semantic)
    if kind == 'cf' and part in FACE_BODY_HAIR_PARTS:
        return True
    if kind == 'acs' or is_kk_extra_slot(material):
        return False
    folded = semantic.casefold()
    if 'bodytights' in folded or 'bodysuit' in folded:
        return False
    tokens = re.findall(r'[a-z0-9]+', folded)
    if tokens in (['body'], ['skin'], ['bodyskin']):
        return True
    if 'bodyskin' in folded or folded.endswith('_skin'):
        return True
    return _has_keyword(semantic, ('皮肤', '皮膚', '体', '肌', 'n_body', 'o_body',
                                   'cf_n_body', 'bodyskin'))


def is_blocker_material(material):
    semantic = material_semantic(material)
    kind, part = _kk_prefix_part(semantic)
    if kind == 'cf' and part in SHOE_PARTS:
        return True
    return _has_keyword(semantic, BLOCKER_KW)


def is_accessory_material(material):
    kind, _part = _kk_prefix_part(material_semantic(material))
    return kind == 'acs'


def is_clothing_material(material):
    """Tops/skirts/extra slots. Not body, not socks, not shoes, not acs."""
    if (is_accessory_material(material)
            or is_overlay_material(material)
            or is_inner_fit_material(material)
            or is_blocker_material(material)
            or is_body_material(material)):
        return False
    semantic = material_semantic(material)
    if is_kk_extra_slot(material):
        return 'hair' not in semantic.casefold()
    kind, part = _kk_prefix_part(semantic)
    if kind == 'cf' and part:
        return part not in FACE_BODY_HAIR_PARTS
    if _has_keyword(semantic, CLOTHING_KW):
        return True
    folded = semantic.casefold()
    if any(key in folded for key in (
            'hair', 'face', 'head_', 'eye', 'tooth', 'tang', 'mayuge',
            'sirome', 'hitomi')):
        return False
    tokens = re.findall(r'[a-z0-9]+', folded)
    return 'body' in tokens and tokens != ['body']


def is_draw_last_material(material):
    return (is_accessory_material(material)
            or is_blocker_material(material)
            or is_overlay_material(material)
            or is_inner_fit_material(material)
            or is_clothing_material(material))


def is_eye_render_material(material):
    """Return facial layers that should be emitted after hair cards."""
    if material is None:
        return False
    semantic = material_semantic(material).casefold()
    return any(keyword.casefold() in semantic for keyword in EYE_RENDER_KW)


def eye_draw_rank(material):
    """Sclera < pupil < eyeline < lash < brow. Later MESH blocks win in GEM2."""
    folded = material_semantic(material).casefold() if material else ''
    if any(key in folded for key in ('eyelash', 'lash', '睫')):
        return EYE_DRAW_RANK['lash']
    if any(key in folded for key in ('eyeline', '眼线', 'eyelid', 'eye_lid', '眼睑')):
        return EYE_DRAW_RANK['eyeline']
    if any(key in folded for key in ('mayuge', 'eyebrow', 'brow', '眉')):
        return EYE_DRAW_RANK['brow']
    if any(key in folded for key in (
            'sirome', 'sclera', 'eyewhite', 'eye_white', '眼白')):
        return EYE_DRAW_RANK['sclera']
    if any(key in folded for key in ('hitomi', 'pupil', 'iris', '瞳')):
        return EYE_DRAW_RANK['pupil']
    return EYE_DRAW_RANK['pupil']


def layer_kind(material):
    """Return inner_sheer/inner/clothing/overlay/shoe/accessory, or None."""
    if material is None:
        return None
    if is_accessory_material(material):
        return 'accessory'
    if is_blocker_material(material):
        return 'shoe'
    if is_overlay_material(material):
        return 'overlay'
    if is_sheer_inner_material(material):
        return 'inner_sheer'
    if is_inner_fit_material(material):
        return 'inner'
    if is_clothing_material(material):
        return 'clothing'
    return None


LAYER_DRAW_RANK = {
    'inner_sheer': 0,
    'inner': 1,
    'clothing': 2,
    'overlay': 3,
    'shoe': 4,
    'accessory': 5,
}


def classify_slots(mesh):
    overlay, body, blocker, clothing, accessory, inner, sheer = (
        [], [], [], [], [], [], [])
    for index, material in enumerate(mesh.materials):
        if is_accessory_material(material):
            accessory.append(index)
        elif is_blocker_material(material):
            blocker.append(index)
        elif is_overlay_material(material):
            overlay.append(index)
        elif is_sheer_inner_material(material):
            sheer.append(index)
        elif is_inner_fit_material(material):
            inner.append(index)
        elif is_clothing_material(material):
            clothing.append(index)
        elif is_body_material(material):
            body.append(index)
    return overlay, body, blocker, clothing, accessory, inner, sheer


def settings_from_mapping(values=None):
    settings = dict(DEFAULTS)
    if values:
        settings.update(values)
    if settings.get('sheer'):
        settings['hide_inner'] = False
    return settings


def apply(mesh_obj, settings=None):
    """Run the selected close-fit steps on one mesh. Returns a report dict."""
    settings = settings_from_mapping(settings)
    report = {
        'applied': False,
        'copied_vertices': 0,
        'hidden_faces': 0,
        'inflated_vertices': 0,
        'contained_vertices': 0,
        'shoe_weighted_vertices': 0,
        'reordered': False,
        'sheer': bool(settings.get('sheer')),
        'skipped': '',
    }
    if mesh_obj is None or mesh_obj.type != 'MESH' or mesh_obj.data is None:
        report['skipped'] = 'not a mesh'
        return report
    if not settings.get('enabled'):
        report['skipped'] = 'disabled'
        return report
    if mesh_obj.get('gem2_close_fit_applied') and not settings.get('force'):
        report['skipped'] = 'already applied'
        return report

    overlay, body, blocker, clothing, accessory, inner, sheer = classify_slots(
        mesh_obj.data)
    eye = [index for index, material in enumerate(mesh_obj.data.materials)
           if is_eye_render_material(material)]
    contain = bool(settings.get('contain'))
    close_slots = list(overlay) + list(inner) + list(sheer)
    if (not close_slots and not clothing and not accessory and not eye
            and not (contain and blocker and body)):
        report['skipped'] = 'no clothing materials'
        return report

    # This function is also used as a data-level pass by the multipart and
    # pipeline code.  Do not use ``bpy.context.object`` here: when ``mesh_obj``
    # is not active, changing the active object's mode mutates an unrelated
    # edit session and leaves the requested mesh untouched.  The mesh APIs
    # below operate on object-mode data, so report the precondition explicitly
    # for the target instead of trying to repair another object's context.
    if mesh_obj.mode != 'OBJECT':
        report['skipped'] = 'mesh must be in Object mode'
        return report

    cage = boot_cage_slots(mesh_obj.data, blocker, accessory)
    search = _scaled_search(
        mesh_obj.data, cage or blocker, float(settings.get('contain_search') or 0.12))
    if close_slots and settings.get('copy_weights') and body:
        report['copied_vertices'] = _copy_overlay_weights(
            mesh_obj, close_slots, body)
    if close_slots and contain and cage:
        report['shoe_weighted_vertices'] = _blend_overlay_to_shell_weights(
            mesh_obj, close_slots, cage, search)
    if overlay and settings.get('inflate'):
        report['inflated_vertices'] = _inflate_overlay(
            mesh_obj, overlay, cage or blocker,
            float(settings.get('inflate_distance') or 0.0),
            search)
    if contain and cage:
        clearance = float(settings.get('contain_clearance') or 0.012)
        opening = max(
            float(settings.get('contain_opening_fade') or 0.08),
            _slot_extent(mesh_obj.data, cage) * 0.08)
        stuffed = list(dict.fromkeys(
            list(body) + list(sheer) + list(inner)
            + list(overlay) + list(clothing)))
        report['contained_vertices'] = _contain_inner_in_shell(
            mesh_obj, stuffed, cage, clearance, search, opening)
        report['contain_search'] = round(search, 4)
        report['boot_cage_slots'] = len(cage)
    if settings.get('reorder') and (
            eye or sheer or inner or clothing or overlay
            or blocker or accessory):
        eye = sorted(eye, key=lambda index: (
            eye_draw_rank(mesh_obj.data.materials[index])
            if 0 <= index < len(mesh_obj.data.materials) else 9,
            index))
        report['reordered'] = _reorder_eye_then_draw_last(
            mesh_obj, eye,
            [sheer, inner, clothing, overlay, blocker, accessory])

    mesh_obj['gem2_close_fit_applied'] = True
    mesh_obj['gem2_close_fit_sheer'] = bool(settings.get('sheer'))
    report['applied'] = True
    return report


def _slot_vertices(mesh, slots):
    wanted = set(slots)
    found = set()
    for polygon in mesh.polygons:
        if polygon.material_index in wanted:
            found.update(polygon.vertices)
    return found


def _slot_extent(mesh, slots):
    verts = _slot_vertices(mesh, slots)
    if not verts:
        return 0.0
    xs = [mesh.vertices[index].co.x for index in verts]
    ys = [mesh.vertices[index].co.y for index in verts]
    zs = [mesh.vertices[index].co.z for index in verts]
    return max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 0.0)


def _scaled_search(mesh, shell_slots, requested):
    """Boot-sized proximity, not the tiny z-fight epsilon."""
    extent = _slot_extent(mesh, shell_slots)
    xs = [vertex.co.x for vertex in mesh.vertices] or [0.0]
    ys = [vertex.co.y for vertex in mesh.vertices] or [0.0]
    zs = [vertex.co.z for vertex in mesh.vertices] or [0.0]
    diagonal = (
        (max(xs) - min(xs)) ** 2
        + (max(ys) - min(ys)) ** 2
        + (max(zs) - min(zs)) ** 2
    ) ** 0.5
    return max(float(requested or 0.0), extent * 0.45, diagonal * 0.03, 0.25)


def _set_vertex_groups(obj, vertex_index, weights_by_group):
    groups = {group.index: group for group in obj.vertex_groups}
    current = {
        item.group for item in obj.data.vertices[vertex_index].groups
    }
    for group_index, weight in weights_by_group.items():
        group = groups.get(group_index)
        if group is None:
            continue
        if weight > 1e-6:
            group.add([vertex_index], weight, 'REPLACE')
        elif group_index in current:
            group.remove([vertex_index])
    for group_index in current:
        if group_index in weights_by_group:
            continue
        group = groups.get(group_index)
        if group is not None:
            group.remove([vertex_index])


def _copy_overlay_weights(obj, overlay_slots, body_slots):
    mesh = obj.data
    if not obj.vertex_groups:
        return 0
    body_verts = sorted(_slot_vertices(mesh, body_slots))
    overlay_verts = sorted(_slot_vertices(mesh, overlay_slots))
    if not body_verts or not overlay_verts:
        return 0
    tree = KDTree(len(body_verts))
    for index, vertex_index in enumerate(body_verts):
        tree.insert(mesh.vertices[vertex_index].co, index)
    tree.balance()
    copied = 0
    for vertex_index in overlay_verts:
        _co, nearest, dist = tree.find(mesh.vertices[vertex_index].co)
        if nearest is None:
            continue
        source = body_verts[nearest]
        _set_vertex_groups(obj, vertex_index, {
            item.group: item.weight
            for item in mesh.vertices[source].groups
        })
        copied += 1
    return copied


def _blend_overlay_to_shell_weights(obj, overlay_slots, shell_slots, search):
    """Sock verts near a boot follow the boot during animation."""
    mesh = obj.data
    if not obj.vertex_groups or search <= 0.0:
        return 0
    overlay_verts = sorted(_slot_vertices(mesh, overlay_slots))
    shell_verts = sorted(_slot_vertices(mesh, shell_slots))
    if not overlay_verts or not shell_verts:
        return 0
    tree = KDTree(len(shell_verts))
    for index, vertex_index in enumerate(shell_verts):
        tree.insert(mesh.vertices[vertex_index].co, index)
    tree.balance()
    changed = 0
    for vertex_index in overlay_verts:
        _co, nearest, dist = tree.find(mesh.vertices[vertex_index].co)
        if nearest is None or dist is None or dist > search:
            continue
        blend = 1.0 - (dist / search)
        blend = blend * blend
        if blend <= 1e-4:
            continue
        source = shell_verts[nearest]
        current = {
            item.group: item.weight
            for item in mesh.vertices[vertex_index].groups
        }
        shell = {
            item.group: item.weight
            for item in mesh.vertices[source].groups
        }
        mixed = {}
        for group_index in set(current) | set(shell):
            mixed[group_index] = (
                current.get(group_index, 0.0) * (1.0 - blend)
                + shell.get(group_index, 0.0) * blend)
        _set_vertex_groups(obj, vertex_index, mixed)
        changed += 1
    return changed


def _inflate_overlay(obj, overlay_slots, blocker_slots, distance, search=0.12):
    if distance <= 0.0:
        return 0
    mesh = obj.data
    overlay_verts = _slot_vertices(mesh, overlay_slots)
    if not overlay_verts:
        return 0
    blocker_tree = _slot_bvh(mesh, blocker_slots)
    bm = bmesh.new()
    changed = 0
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.normal_update()
        shoe_limit = max(float(search or 0.0), distance * 2.0, 0.04)
        for vertex_index in overlay_verts:
            vert = bm.verts[vertex_index]
            if blocker_tree is not None:
                _hit, _normal, _index, near = blocker_tree.find_nearest(
                    vert.co, shoe_limit)
                if near is not None and near < shoe_limit:
                    continue
            normal = vert.normal
            if normal.length_squared < 1e-12:
                continue
            vert.co = vert.co + normal.normalized() * distance
            changed += 1
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return changed


def _slot_bvh(mesh, slots):
    faces = [
        tuple(polygon.vertices) for polygon in mesh.polygons
        if polygon.material_index in set(slots)
    ]
    if not faces:
        return None
    vertices = [vertex.co.copy() for vertex in mesh.vertices]
    return BVHTree.FromPolygons(vertices, faces)


def boot_cage_slots(mesh, shoe_slots, accessory_slots, search=None):
    """Shoes plus decorations whose verts mostly sit on the boot."""
    slots = list(shoe_slots)
    if not shoe_slots:
        return slots
    if search is None:
        search = _scaled_search(mesh, shoe_slots, 0.12)
    shoe_verts = sorted(_slot_vertices(mesh, shoe_slots))
    if not shoe_verts or not accessory_slots:
        return slots
    tree = KDTree(len(shoe_verts))
    for index, vertex_index in enumerate(shoe_verts):
        tree.insert(mesh.vertices[vertex_index].co, index)
    tree.balance()
    for slot in accessory_slots:
        verts = _slot_vertices(mesh, [slot])
        if not verts:
            continue
        near = 0
        for vertex_index in verts:
            _co, _idx, dist = tree.find(mesh.vertices[vertex_index].co)
            if dist is not None and dist < search:
                near += 1
        if near >= max(1, int(0.35 * len(verts))):
            slots.append(slot)
    return slots


def _opening_kdtree(mesh, slots):
    """Boot *collar* only (highest 25% of open edges), not the whole shaft."""
    wanted = set(slots)
    edge_faces = {}
    for polygon in mesh.polygons:
        if polygon.material_index not in wanted:
            continue
        verts = list(polygon.vertices)
        count = len(verts)
        for index in range(count):
            a, b = verts[index], verts[(index + 1) % count]
            key = (a, b) if a < b else (b, a)
            edge_faces[key] = edge_faces.get(key, 0) + 1
    points = []
    for (a, b), uses in edge_faces.items():
        if uses != 1:
            continue
        points.append((mesh.vertices[a].co + mesh.vertices[b].co) * 0.5)
    if not points:
        return None
    zs = [point.z for point in points]
    span = max(zs) - min(zs)
    if span > 1e-6:
        cut = max(zs) - span * 0.25
        top = [point for point in points if point.z >= cut]
        if top:
            points = top
    tree = KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    return tree


def _contain_inner_in_shell(obj, inner_slots, shell_slots, clearance, search, opening_fade):
    """Push leaking body/sock verts just inside a shoe shell. No faces deleted."""
    mesh = obj.data
    if search <= 0.0 or not inner_slots or not shell_slots:
        return 0
    tree = _slot_bvh(mesh, shell_slots)
    if tree is None:
        return 0
    opening = _opening_kdtree(mesh, shell_slots)
    inner_verts = _slot_vertices(mesh, inner_slots)
    if not inner_verts:
        return 0
    bm = bmesh.new()
    changed = 0
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        for vertex_index in inner_verts:
            vert = bm.verts[vertex_index]
            hit, normal, _index, distance = tree.find_nearest(vert.co, search)
            if hit is None or normal is None or distance is None:
                continue
            if normal.length_squared < 1e-12:
                continue
            outward = normal.normalized()
            offset = (vert.co - hit).dot(outward)
            if offset <= clearance:
                continue
            fade = 1.0
            if opening is not None and opening_fade > 0.0:
                _point, _idx, open_dist = opening.find(vert.co)
                if open_dist is not None and open_dist < opening_fade:
                    fade = max(0.0, open_dist / opening_fade)
            if fade <= 1e-4:
                continue
            target = hit - outward * clearance
            vert.co = vert.co.lerp(target, fade)
            changed += 1
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return changed


def _reorder_draw_last(obj, layer_groups):
    """Keep body/face/hair first; panst, leotard, outer clothes, socks, shoes, accessories."""
    mesh = obj.data
    count = len(mesh.materials)
    assigned = []
    seen = set()
    for group in layer_groups:
        for index in group:
            if 0 <= index < count and index not in seen:
                assigned.append(index)
                seen.add(index)
    if count < 2 or not assigned:
        return False
    new_order = [index for index in range(count) if index not in seen]
    new_order.extend(assigned)
    if new_order == list(range(count)):
        return False
    remap = {old: new for new, old in enumerate(new_order)}
    materials = [mesh.materials[index] for index in range(count)]
    for polygon in mesh.polygons:
        polygon.material_index = remap.get(polygon.material_index, 0)
    for new_index, old_index in enumerate(new_order):
        mesh.materials[new_index] = materials[old_index]
    return True


def _reorder_eye_then_draw_last(obj, eye_group, layer_groups):
    """Keep body/face/hair first, eye layers next, and clothes last."""
    mesh = obj.data
    count = len(mesh.materials)
    eye = []
    assigned = set()
    for index in eye_group:
        if 0 <= index < count and index not in assigned:
            eye.append(index)
            assigned.add(index)
    outer = []
    for group in layer_groups:
        for index in group:
            if 0 <= index < count and index not in assigned:
                outer.append(index)
                assigned.add(index)
    if count < 2 or not (eye or outer):
        return False
    new_order = [index for index in range(count) if index not in assigned]
    new_order.extend(eye)
    new_order.extend(outer)
    if new_order == list(range(count)):
        return False
    remap = {old: new for new, old in enumerate(new_order)}
    materials = [mesh.materials[index] for index in range(count)]
    for polygon in mesh.polygons:
        polygon.material_index = remap.get(polygon.material_index, 0)
    for new_index, old_index in enumerate(new_order):
        mesh.materials[new_index] = materials[old_index]
    return True


class MOWAS2_OT_CloseFit(bpy.types.Operator):
    """Run the close-fit overlay pass on the active converted mesh."""
    bl_idname = 'gem2.mowas2_close_fit'
    bl_label = _('mowas2.close_fit.op.label')
    bl_description = _('mowas2.close_fit.op.desc')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        mesh = context.object
        if mesh is None or mesh.type != 'MESH':
            for obj in context.selected_objects:
                if obj.type == 'MESH':
                    mesh = obj
                    break
        if mesh is None or mesh.type != 'MESH':
            self.report({'ERROR'}, _('mowas2.close_fit.err.no_mesh'))
            return {'CANCELLED'}
        props = getattr(context.scene, 'mowas2_props', None)
        settings = settings_from_props(props)
        settings['enabled'] = True
        settings['force'] = True
        report = apply(mesh, settings)
        if report.get('skipped') and not report.get('applied'):
            self.report({'WARNING'}, _('mowas2.close_fit.warn.skipped',
                                       reason=report['skipped']))
            return {'CANCELLED'}
        self.report({'INFO'}, _('mowas2.close_fit.info.done',
                                copied=report['copied_vertices'],
                                contained=report['contained_vertices'],
                                shoe=report['shoe_weighted_vertices'],
                                inflated=report['inflated_vertices']))
        return {'FINISHED'}


def settings_from_props(props):
    if props is None:
        return dict(DEFAULTS)
    return settings_from_mapping({
        'enabled': bool(getattr(props, 'close_fit_enable', False)),
        'sheer': bool(getattr(props, 'close_fit_sheer', False)),
        'copy_weights': bool(getattr(props, 'close_fit_copy_weights', True)),
        'hide_inner': bool(getattr(props, 'close_fit_hide_inner', False)),
        'reorder': bool(getattr(props, 'close_fit_reorder', True)),
        'inflate': bool(getattr(props, 'close_fit_inflate', False)),
        'inflate_distance': float(getattr(props, 'close_fit_inflate_distance', 0.025)),
        'inner_gap': float(getattr(props, 'close_fit_inner_gap', 0.05)),
        'contain': bool(getattr(props, 'close_fit_contain', True)),
        'contain_clearance': float(getattr(props, 'close_fit_contain_clearance', 0.012)),
    })


CLASSES = (MOWAS2_OT_CloseFit,)
