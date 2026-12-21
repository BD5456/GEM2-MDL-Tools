"""Independent GOH narrow-mode leg girth, without pelvis or rest-rig edits.

All distances are relative to the target leg, not a particular PMX's scale.
Width follows the target hips across the whole hip-to-knee thigh, with a small
proportional depth adjustment. Bone weights select anatomy, not a short band.
Only the horizontal radius changes. Close garments receive this body field
through goh_clothing_geometry; they never use a second inward expansion.
"""
from mathutils import Vector

VERSION = 3
BODY_CURVE_VERSION = 16
# Ratio of CHANGES, not final scale: slider 1.20 gives width 1.20 and depth
# 1.05 before anatomy/weight fades. Never move bone pivots or leg height.
DEPTH_FOLLOW_RATIO = 0.25
# Blend above the hip joint, not over the first half of the actual thigh.
# Central groin clearance is protected independently by CENTER_* below.
ROOT_LOCK = -0.12
ROOT_FULL = 0.0
KNEE_BLEND_START = 0.84
KNEE_BLEND_END = 1.16
# The axis blends on either side of the knee for continuity, but the slider
# must keep its full thigh value through the knee and blend only BELOW it.
THIGH_TO_CALF_START = 1.0
THIGH_TO_CALF_END = 1.16
ANKLE_FADE_START = 1.72
ANKLE_LOCK = 2.0
CENTER_LOCK_RATIO = 0.10
CENTER_FULL_RATIO = 0.50


def _smooth(value):
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def axis_radius(point, geometry):
    """Blend both extended bone axes at the knee instead of switching axes."""
    thigh = ((point - geometry['root']).dot(geometry['thigh_axis'])
             / geometry['thigh_len'])
    calf = 1.0 + ((point - geometry['knee']).dot(geometry['calf_axis'])
                  / geometry['calf_len'])
    blend = _smooth((thigh - KNEE_BLEND_START)
                    / (KNEE_BLEND_END - KNEE_BLEND_START))
    parameter = thigh + (calf - thigh) * blend
    thigh_origin = (geometry['root'] + geometry['thigh_axis']
                    * (thigh * geometry['thigh_len']))
    calf_origin = (geometry['knee'] + geometry['calf_axis']
                   * ((calf - 1.0) * geometry['calf_len']))
    radial = point - thigh_origin.lerp(calf_origin, blend)
    radial.z = 0.0
    return parameter, radial


def protection_gain(point, geometry, center, horizontal, half_span):
    """The same geometric lock for skin and nearby fitted garments."""
    if half_span <= 1e-7:
        return 0.0
    parameter, _radial = axis_radius(point, geometry)
    root = _smooth((parameter - ROOT_LOCK) / (ROOT_FULL - ROOT_LOCK))
    ankle = 1.0 - _smooth((parameter - ANKLE_FADE_START)
                          / (ANKLE_LOCK - ANKLE_FADE_START))
    signed = (point - center).dot(horizontal)
    center_gain = _smooth((abs(signed) - half_span * CENTER_LOCK_RATIO)
                          / (half_span * (CENTER_FULL_RATIO - CENTER_LOCK_RATIO)))
    return root * ankle * center_gain


def protect_clothing_plan(mesh, plan, geometry, center, lateral, half_span):
    """Prevent triangle interpolation from leaking into locked cloth regions.

    Away from a fade this is byte-for-byte the original matching plan. At its
    boundary the garment's own anatomical fade may attenuate, never amplify,
    the matched skin field; center bridges and the upper pelvis stay protected.
    The garment's upper-leg edges follow the now fully covered thigh surface.
    """
    horizontal = lateral.copy()
    horizontal.z = 0.0
    horizontal.normalize()
    gains = {}

    def gain(index):
        if index not in gains:
            point = mesh.matrix_world @ mesh.data.vertices[index].co
            side = 'l' if (point - center).dot(horizontal) >= 0.0 else 'r'
            gains[index] = (protection_gain(point, geometry[side], center, horizontal, half_span)
                            if side in geometry else 0.0)
        return gains[index]

    matches = []
    for index, ids, weights, fit_gain in plan.get('matches', ()):
        own_gain = gain(index)
        if own_gain <= 1e-7:
            continue
        surface_gain = sum(gain(i) * w for i, w in zip(ids, weights))
        fit_gain *= min(1.0, own_gain / max(surface_gain, 1e-7))
        matches.append((index, ids, weights, fit_gain))
    result = dict(plan)
    result['matches'] = matches
    result['groin_ankle_protected_matches'] = len(plan.get('matches', ())) - len(matches)
    return result


def displacement(point, geometry, center, lateral, half_span, influence,
                 thigh_factor, calf_factor):
    """Body-only world delta; protect the groin, foot and center clearance.

    Lateral radius uses the full slider change; the orthogonal horizontal
    radius follows only DEPTH_FOLLOW_RATIO of that change. The lateral basis
    comes from the target hips, never a hardcoded Blender X/Y direction.
    Leg/pelvis membership selects anatomy, while spatial fades preserve underwear's
    central bridge even if a card gives it incidental thigh weights. Inward
    expansion approaches (never crosses) the protected center strip. The
    rational limiter stays continuous even at large legacy slider values.
    """
    zero = Vector((0.0, 0.0, 0.0))
    if influence <= 1e-7 or half_span <= 1e-7:
        return zero
    if abs(thigh_factor - 1.0) <= 1e-6 and abs(calf_factor - 1.0) <= 1e-6:
        return zero
    parameter, radial = axis_radius(point, geometry)
    horizontal = lateral.copy()
    horizontal.z = 0.0
    if horizontal.length <= 1e-7:
        return zero
    horizontal.normalize()
    signed = (point - center).dot(horizontal)
    center_lock = half_span * CENTER_LOCK_RATIO
    calf_mix = _smooth((parameter - THIGH_TO_CALF_START)
                       / (THIGH_TO_CALF_END - THIGH_TO_CALF_START))
    factor = thigh_factor + (calf_factor - thigh_factor) * calf_mix
    gain = (min(1.0, max(0.0, influence))
            * protection_gain(point, geometry, center, horizontal, half_span))
    width_radius = horizontal * radial.dot(horizontal)
    depth_radius = radial - width_radius
    delta = ((width_radius + depth_radius * DEPTH_FOLLOW_RATIO)
             * ((factor - 1.0) * gain))
    inward = -delta.dot(horizontal) * (1.0 if signed >= 0.0 else -1.0)
    if inward > 0.0:
        available = max(0.0, abs(signed) - center_lock)
        limited = inward * available / max(available + inward, 1e-12)
        delta += horizontal * ((inward - limited)
                               * (1.0 if signed >= 0.0 else -1.0))
    delta.z = 0.0
    return delta
