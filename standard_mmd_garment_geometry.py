"""Retained, disabled-by-default MG4 garment geometry experiment.

This is not a generic standard-MMD repair: its material names, UV rectangles,
height ranges, and knee expansion are specific to the MG4 test mesh. The knee
bump worsened the full-crouch result and must not run in alignment or export
pipelines. It is retained only for explicit, per-mesh diagnostic comparisons.
Set the mesh property ``gem2_mg4_garment_experiment`` to ``MG4-clearance-v1``
before calling apply() directly; force=True never bypasses that opt-in.
"""
from __future__ import annotations

import json

from mathutils import Vector


VERSION = 1
SKIRT_OFFSET = 1.5
COAT_OFFSET = 1.5
KNEE_BUMP = 1.4

_SKIRT_RECTS = (
    (0.33251953125, 0.884765625, 0.552734375, 0.8916015625),
    (0.6977539, 0.88378906, 0.9931641, 0.89013672),
    (0.78955078, 0.47631836, 0.79199219, 0.70507812),
    (0.76855469, 0.47631836, 0.78564453, 0.70507812),
    (0.75976562, 0.47631836, 0.76416016, 0.70507812),
    (0.6977539, 0.84814453, 0.9931641, 0.87841797),
    (0.6977539, 0.83544922, 0.9931641, 0.84326172),
    (0.64453125, 0.00879669, 0.89550781, 0.46435547),
    (0.79736328, 0.47973633, 0.984375, 0.82763672),
    (0.89941406, 0.00879669, 0.90234375, 0.46435547),
    (0.98974609, 0.47973633, 0.99316406, 0.82763672),
)

_MARKER = "mowas2_standard_mmd_garment_geometry_version"
_BASE_ATTRIBUTE = "gem2_standard_mmd_garment_geometry_base"
_OPT_IN_PROPERTY = "gem2_mg4_garment_experiment"
_OPT_IN_VALUE = "MG4-clearance-v1"


def enabled(source_mode, route, mesh=None):
    """Require explicit MG4 mesh opt-in as well as the compatible route."""
    return (mesh is not None
            and mesh.get(_OPT_IN_PROPERTY) == _OPT_IN_VALUE
            and str(source_mode).casefold() == "mmd"
            and str(route or "").upper() in {"GOH", "CUSTOM"})


def _smooth(value):
    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def _ensure_base(mesh):
    """Create/read a local-coordinate baseline for safe repeated previews."""
    data = mesh.data
    attr = data.attributes.get(_BASE_ATTRIBUTE)
    if (attr is None or attr.domain != "POINT"
            or attr.data_type != "FLOAT_VECTOR"
            or len(attr.data) != len(data.vertices)):
        if attr is not None:
            data.attributes.remove(attr)
        attr = data.attributes.new(name=_BASE_ATTRIBUTE, type="FLOAT_VECTOR",
                                   domain="POINT")
        for vertex, item in zip(data.vertices, attr.data):
            item.vector = vertex.co
    return attr


def _restore_base(mesh, attr):
    changed = 0
    for vertex, item in zip(mesh.data.vertices, attr.data):
        base = Vector(item.vector)
        if (vertex.co - base).length > 1e-8:
            vertex.co = base
            changed += 1
    return changed


def _material_index(mesh, token):
    token = str(token).casefold()
    for index, material in enumerate(mesh.data.materials):
        if token in material.name.casefold():
            return index
    return None


def _skirt_vertices(mesh, material_index):
    uv_layer = mesh.data.uv_layers.active
    if uv_layer is None:
        return set()
    vertices = set()
    for polygon in mesh.data.polygons:
        if polygon.material_index != material_index:
            continue
        uv = [uv_layer.data[loop_index].uv for loop_index in polygon.loop_indices]
        if any(all(u0 - 1e-6 <= point.x <= u1 + 1e-6
                   and v0 - 1e-6 <= point.y <= v1 + 1e-6
                   for point in uv)
               for u0, v0, u1, v1 in _SKIRT_RECTS):
            vertices.update(polygon.vertices)
    return vertices


def _material_vertices(mesh, material_index):
    return {index for polygon in mesh.data.polygons
            if polygon.material_index == material_index
            for index in polygon.vertices}


def _set_vertex_world(mesh, vertex, world):
    vertex.co = mesh.matrix_world.inverted_safe() @ world


def _world(mesh, vertex):
    return mesh.matrix_world @ vertex.co


def _source_value(attributes, role, index):
    # apply() keeps the short anatomical role as the dictionary key.
    attr = attributes.get(role)
    return float(attr.data[index].value) if attr is not None else 0.0


def _move_garment(mesh, source_attributes, skirt, coat_ids, center):
    positions = [_world(mesh, vertex) for vertex in mesh.data.vertices]
    changed_skirt = changed_coat = 0
    for index in sorted(skirt):
        point = positions[index]
        radial = Vector((point.x - center.x, point.y - center.y, 0.0))
        if radial.length <= 1e-6:
            continue
        u = max(0.0, min(1.0, (point.z - 16.45) / 6.95))
        distance = SKIRT_OFFSET * (0.20 * (1.0 - u) + 0.08 * u)
        _set_vertex_world(mesh, mesh.data.vertices[index], point
                          + radial.normalized() * distance)
        positions[index] = _world(mesh, mesh.data.vertices[index])
        changed_skirt += 1

    # C01/C02 central coat panels are moved as one shell. Source arm/head
    # ownership excludes sleeves, badges, hair-side pieces, and hand parts.
    for index in sorted(coat_ids - skirt):
        point = positions[index]
        arm = _source_value(source_attributes, "arm", index)
        head = _source_value(source_attributes, "head", index)
        torso = _source_value(source_attributes, "torso", index)
        body = _source_value(source_attributes, "body", index)
        if not (15.2 <= point.z <= 30.1 and arm < 0.20 and head < 0.08
                and (torso >= 0.20 or body >= 0.05)):
            continue
        radial = Vector((point.x - center.x, point.y - center.y, 0.0))
        if radial.length <= 1e-6:
            continue
        distance = COAT_OFFSET * (0.105 if point.z < 24.0 else 0.075)
        _set_vertex_world(mesh, mesh.data.vertices[index],
                          point + radial.normalized() * distance)
        positions[index] = _world(mesh, mesh.data.vertices[index])
        changed_coat += 1
    return changed_skirt, changed_coat, positions


def _move_knees(mesh, armature, stocking_ids, positions):
    """Expand three knee rings and leave original vertex weights intact."""
    left = Vector(armature.matrix_world @ armature.data.bones["foot1l"].head_local)
    right = Vector(armature.matrix_world @ armature.data.bones["foot1r"].head_local)
    axis_side = (left - right).normalized()
    mid = (left + right) * 0.5
    changed = 0
    for side in ("l", "r"):
        root = Vector(armature.matrix_world
                      @ armature.data.bones["foot1" + side].head_local)
        knee = Vector(armature.matrix_world
                      @ armature.data.bones["foot2" + side].head_local)
        ankle = Vector(armature.matrix_world
                       @ armature.data.bones["foot3" + side].head_local)
        thigh = knee - root
        calf = ankle - knee
        if thigh.length <= 1e-5 or calf.length <= 1e-5:
            continue
        thigh_axis = thigh.normalized()
        calf_axis = calf.normalized()
        sign = 1.0 if side == "l" else -1.0
        for index in sorted(stocking_ids):
            point = positions[index]
            if (point - mid).dot(axis_side) * sign < -0.05:
                continue
            thigh_t = (point - root).dot(thigh_axis) / thigh.length
            calf_t = 1.0 + (point - knee).dot(calf_axis) / calf.length
            t = thigh_t if thigh_t <= 1.02 else calf_t
            if not 0.68 <= t <= 1.32:
                continue
            if t <= 1.0:
                origin = root + thigh_axis * max(-0.45, min(1.05, thigh_t)) * thigh.length
                axis = thigh_axis
            else:
                origin = knee + calf_axis * max(0.0, min(1.05, t - 1.0)) * calf.length
                axis = calf_axis
            radial = point - origin
            radial -= axis * radial.dot(axis)
            radial.z = 0.0
            if radial.length <= 1e-6:
                continue
            bump = (_smooth((t - 0.68) / 0.28)
                    * (1.0 - _smooth((t - 1.04) / 0.28)))
            _set_vertex_world(mesh, mesh.data.vertices[index],
                              point + radial.normalized()
                              * (KNEE_BUMP * 0.28 * bump * radial.length))
            positions[index] = _world(mesh, mesh.data.vertices[index])
            changed += 1
    return changed


def apply(mesh, src=None, tgt=None, source_mode="mmd", route="GOH", force=False):
    """Run the withdrawn MG4 comparison only on an explicitly opted-in mesh.

    src is used only to confirm the route; anatomical role attributes are
    captured by the existing PMX import/alignment stage. tgt supplies target
    leg pivots. The function is idempotent and writes a small marker so a later
    direct comparison does not stack the offsets. No normal pipeline invokes
    this helper, and force only controls repetition after the opt-in check.
    """
    if mesh is None or mesh.type != "MESH":
        return {"changed": 0, "reason": "missing mesh"}
    if not enabled(source_mode, route, mesh=mesh):
        return {"changed": 0, "reason": "MG4 experiment opt-in required or incompatible route"}
    if tgt is None or tgt.type != "ARMATURE":
        return {"changed": 0, "reason": "missing target armature"}
    if any(name not in tgt.data.bones for name in
           ("body", "foot1l", "foot1r", "foot2l", "foot2r", "foot3l", "foot3r")):
        return {"changed": 0, "reason": "missing target leg bones"}
    previous = int(mesh.get(_MARKER, 0))
    if previous >= VERSION and not force:
        return {"changed": 0, "reason": "already applied", "version": previous}
    source_attributes = {
        name: mesh.data.attributes.get("gem2_source_" + name + "_weight")
        for name in ("arm", "head", "torso", "body")}
    if any(value is None for value in source_attributes.values()):
        return {"changed": 0, "reason": "missing source anatomy attributes"}
    baseline = _ensure_base(mesh)
    restored = _restore_base(mesh, baseline)
    body_center = Vector(tgt.matrix_world @ tgt.data.bones["body"].head_local)
    center = Vector((body_center.x, body_center.y, 0.0))
    c01 = _material_index(mesh, "C_01")
    c02 = _material_index(mesh, "C_02")
    stocking = _material_index(mesh, "stocking")
    if c01 is None or c02 is None or stocking is None:
        return {"changed": 0, "restored": restored,
                "reason": "missing C01/C02/stocking materials"}
    skirt = _skirt_vertices(mesh, c02)
    coat = _material_vertices(mesh, c01) | _material_vertices(mesh, c02)
    stocking_ids = _material_vertices(mesh, stocking)
    changed_skirt, changed_coat, positions = _move_garment(
        mesh, source_attributes, skirt, coat, center)
    changed_knee = _move_knees(mesh, tgt, stocking_ids, positions)
    mesh.data.update()
    try:
        import bpy
        bpy.context.view_layer.update()
    except Exception:
        # The helper is also importable by static validators outside Blender.
        pass
    mesh[_MARKER] = VERSION
    mesh["mowas2_standard_mmd_garment_geometry_settings"] = json.dumps({
        "skirt_offset": SKIRT_OFFSET, "coat_offset": COAT_OFFSET,
        "knee_bump": KNEE_BUMP, "skirt_vertices": len(skirt),
        "coat_vertices": len(coat), "stocking_vertices": len(stocking_ids),
        "changed_skirt": changed_skirt, "changed_coat": changed_coat,
        "changed_knee": changed_knee}, sort_keys=True)
    return {"version": VERSION, "changed": changed_skirt + changed_coat + changed_knee,
            "restored": restored, "skirt_vertices": changed_skirt,
            "coat_vertices": changed_coat, "knee_vertices": changed_knee,
            "settings": {"skirt_offset": SKIRT_OFFSET,
                         "coat_offset": COAT_OFFSET, "knee_bump": KNEE_BUMP}}


def needs_rebuild(mesh):
    """Diagnostic-only marker check; never require generic MMD rebuilding."""
    return (enabled("mmd", "GOH", mesh=mesh)
            and int(mesh.get(_MARKER, 0)) < VERSION)
