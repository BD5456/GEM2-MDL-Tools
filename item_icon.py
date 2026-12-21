"""Native GEM2 inventory previews: model framing and MDL preview extenders.

The engine renders the item's own geometry. This module writes camera/light
metadata, never an icon bitmap. Generation is opt-in and initially limited
to rigid PLY views; existing previews can always be retained unchanged.
"""
import itertools
import math
import os
import re
import struct


PROFILES = ("Stuff", "Stuff_primary", "Stuff_secondary", "Stuff_preview")
DEFAULTS = {
    "profile": "Stuff", "replace": False, "yaw": 135.0,
    "elevation": 20.0, "roll": 0.0, "fov": 45.0, "padding": 1.15,
    "width": 1, "height": 1, "lights": True,
}
PROPERTY_NAMES = ('export_item_icon',) + tuple('item_icon_' + key for key in DEFAULTS)
_PROFILE_ITEMS = {}
_IDENTITY = tuple(tuple(float(i == j) for j in range(4)) for i in range(4))
_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_PREVIEW = re.compile(r'\{\s*extender\s+"preview"\s*(?=\{|\})', re.I)
_PROFILE = re.compile(r'\{\s*"([^"\r\n]+)"', re.I)
_BONE = re.compile(r'\{\s*bone(?:\s+[A-Za-z_]+)?\s+"([^"\r\n]+)"', re.I)
_VIEW = re.compile(r'\{\s*VolumeView\s+"([^"\r\n]+)"', re.I)


def _code_text(text):
    """Mask comments without changing offsets or strings (including paths)."""
    out = list(text)
    index, quoted = 0, False
    while index < len(text):
        char = text[index]
        if quoted:
            if char == "\\":
                index += 2
                continue
            if char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == ';' or text.startswith('//', index):
            end = text.find('\n', index)
            end = len(text) if end < 0 else end
            out[index:end] = [' ' if c not in '\r\n' else c for c in text[index:end]]
            index = end
            continue
        elif text.startswith('/*', index):
            end = text.find('*/', index + 2)
            if end < 0:
                raise ValueError('Unclosed MDL comment')
            end += 2
            out[index:end] = [' ' if c not in '\r\n' else c for c in text[index:end]]
            index = end
            continue
        index += 1
    if quoted:
        raise ValueError('Unclosed MDL string')
    return ''.join(out)


def _blocks(code, start=0, end=None):
    """Return direct brace blocks as half-open spans; ignore quoted braces."""
    end = len(code) if end is None else end
    spans, depth, quoted, index = [], 0, False, start
    while index < end:
        char = code[index]
        if quoted:
            if char == '\\':
                index += 2
                continue
            if char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == '{':
            if depth == 0:
                begin = index
            depth += 1
        elif char == '}':
            depth -= 1
            if depth < 0:
                raise ValueError('Unbalanced MDL block')
            if depth == 0:
                spans.append((begin, index + 1))
        index += 1
    if depth or quoted:
        raise ValueError('Unbalanced MDL block')
    return spans


def _preview_span(code):
    spans = [span for span in _blocks(code) if _PREVIEW.match(code, span[0])]
    if len(spans) > 1:
        raise ValueError('Multiple MDL preview extenders; choose one before exporting')
    return spans[0] if spans else None


def preview_profiles(content):
    """Return live preview profile blocks, preserving their exact source text."""
    code = _code_text(content)
    span = _preview_span(code)
    profiles = {}
    if span:
        for start, end in _blocks(code, span[0] + 1, span[1] - 1):
            match = _PROFILE.match(code, start)
            if match:
                name = match.group(1)
                key = name.casefold()
                if key in profiles:
                    raise ValueError('Duplicate MDL preview profile: ' + name)
                profiles[key] = {"name": name, "span": (start, end),
                                 "text": content[start:end]}
    return profiles


def normalize_settings(settings):
    options = dict(DEFAULTS, **dict(settings))
    profiles = {name.casefold(): name for name in PROFILES}
    name = str(options['profile']).casefold()
    if name not in profiles:
        raise ValueError('Unknown item icon profile: ' + name)
    options['profile'] = profiles[name]
    for key, minimum, maximum in (
            ('yaw', -360.0, 360.0), ('elevation', -85.0, 85.0),
            ('roll', -180.0, 180.0), ('fov', 5.0, 120.0),
            ('padding', 1.0, 3.0)):
        value = float(options[key])
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError('Invalid item icon setting: ' + key)
        options[key] = value
    for key in ('width', 'height'):
        value = options[key]
        if isinstance(value, bool) or int(value) != value or not 1 <= value <= 16:
            raise ValueError('Item icon grid size must be an integer from 1 to 16')
        options[key] = int(value)
    for key in ('replace', 'lights'):
        if not isinstance(options[key], bool):
            raise ValueError('Invalid item icon flag: ' + key)
    return options


def _multiply(left, right):
    return tuple(tuple(sum(left[i][k] * right[k][j] for k in range(4))
                       for j in range(4)) for i in range(4))


def _position(matrix, point):
    return tuple(sum(matrix[i][k] * point[k] for k in range(3)) + matrix[i][3]
                 for i in range(3))


def model_views(content):
    """Resolve engine-space bone matrices and every highest-detail rigid view.

    Every direct view is visible, and each independent LODView contributes its
    first view. Reading all LODs together or keeping only one per bone would
    frame multipart/foliage items incorrectly.

    Walk declarations in their own parent frames. Stock models can repeat
    helper names, and framing views does not require a unique bone-name map.
    """
    code = _code_text(content)
    skeletons = [span for span in _blocks(code)
                 if re.match(r'\{\s*skeleton\b', code[span[0]:], re.I)]
    if len(skeletons) != 1:
        raise ValueError('Item icon generation requires one MDL skeleton')
    views = []

    def visit(span, parent):
        start, end = span
        match = _BONE.match(code, start)
        if not match:
            return
        name = match.group(1)
        children = _blocks(code, start + 1, end - 1)
        local, refs = _IDENTITY, []
        transforms = {}
        for begin, finish in children:
            block = code[begin:finish]
            field = re.match(r'\{\s*(matrix34|orientation|position)\b', block, re.I)
            if field:
                kind = field.group(1).lower()
                if kind in transforms:
                    raise ValueError('Duplicate MDL bone transform: ' + name)
                values = tuple(float(v) for v in _NUMBER.findall(block[field.end():]))
                count = {'matrix34': 12, 'orientation': 9, 'position': 3}[kind]
                if len(values) != count or not all(math.isfinite(v) for v in values):
                    raise ValueError('Invalid MDL bone transform: ' + name)
                transforms[kind] = values
            view = _VIEW.match(block)
            if view:
                refs.append(view.group(1))
            elif re.match(r'\{\s*LODView\b', block, re.I):
                for a, b in _blocks(code, begin + 1, finish - 1):
                    view = _VIEW.match(code, a)
                    if view:
                        refs.append(view.group(1))
                        break
        if 'matrix34' in transforms:
            values = transforms['matrix34']
            local = tuple(tuple(values[j * 3 + i] if j < 3 else values[9 + i]
                                for j in range(4)) for i in range(3)) + (_IDENTITY[3],)
        else:
            if 'orientation' in transforms:
                values = transforms['orientation']
                local = tuple(tuple(values[j * 3 + i] if j < 3 else 0.0
                                    for j in range(4)) for i in range(3)) + (_IDENTITY[3],)
            position = transforms.get('position')
            if position is not None:
                local = tuple(row[:3] + (position[i],)
                              for i, row in enumerate(local[:3])) + (_IDENTITY[3],)
        world = _multiply(parent, local)
        for reference in refs:
            views.append((name, reference, world))
        for child in children:
            if _BONE.match(code, child[0]):
                visit(child, world)

    start, end = skeletons[0]
    for span in _blocks(code, start + 1, end - 1):
        if _BONE.match(code, span[0]):
            visit(span, _IDENTITY)
    if not views:
        raise ValueError('MDL has no visible PLY views for an item icon')
    return views


def model_bounds(content, directory):
    """Frame final emitted PLY BNDS in their raw MDL attachment space."""
    minimum, maximum, files = [math.inf] * 3, [-math.inf] * 3, []
    for bone, reference, matrix in model_views(content):
        if not reference.lower().endswith('.ply'):
            raise ValueError('Unsupported item icon view: ' + reference)
        path = os.path.join(directory, reference.replace('\\', os.sep).replace('/', os.sep))
        with open(path, 'rb') as handle:
            header = handle.read(40)
        if len(header) < 36 or header[:8] != b'EPLYBNDS':
            raise ValueError('Unsupported item icon PLY bounds: ' + reference)
        if header[32:36] == b'SKIN':
            raise ValueError('Experimental item icons currently require rigid '
                             'PLY geometry: ' + reference)
        if header[32:36] != b'MESH':
            raise ValueError('Item icon PLY has no mesh: ' + reference)
        bounds = struct.unpack_from('<6f', header, 8)
        if (not all(math.isfinite(v) for v in bounds) or
                any(bounds[i] > bounds[i + 3] for i in range(3))):
            raise ValueError('Invalid item icon PLY bounds: ' + reference)
        for corner in itertools.product(
                *[(bounds[i], bounds[i + 3]) for i in range(3)]):
            point = _position(matrix, corner)
            if not all(math.isfinite(v) for v in point):
                raise ValueError('Invalid item icon model coordinates')
            for axis in range(3):
                minimum[axis] = min(minimum[axis], point[axis])
                maximum[axis] = max(maximum[axis], point[axis])
        files.append({"bone": bone, "reference": reference})
    return tuple(minimum + maximum), files


def camera_frame(bounds, settings):
    options = normalize_settings(settings)
    if (len(bounds) != 6 or not all(math.isfinite(v) for v in bounds) or
            any(bounds[i] > bounds[i + 3] for i in range(3))):
        raise ValueError('Invalid item icon model bounds')
    center = tuple((bounds[i] + bounds[i + 3]) * 0.5 for i in range(3))
    radius = math.sqrt(sum(((bounds[i + 3] - bounds[i]) * 0.5) ** 2
                           for i in range(3)))
    if radius <= 1e-9:
        raise ValueError('Item icon model has no measurable size')
    yaw = math.radians(options['yaw'])
    elevation = math.radians(options['elevation'])
    outward = (math.cos(yaw) * math.cos(elevation),
               math.sin(yaw) * math.cos(elevation), math.sin(elevation))
    # Be conservative for both horizontal and vertical native FOV conventions.
    aspect = options['width'] / options['height']
    half_angle = math.atan(math.tan(math.radians(options['fov']) * 0.5) /
                           max(aspect, 1.0 / aspect))
    distance = radius / math.sin(half_angle) * options['padding']
    origin = tuple(center[i] + outward[i] * distance for i in range(3))
    return {"origin": origin, "lookat": center, "fov": options['fov'],
            "horizon": options['roll'], "radius": radius, "distance": distance,
            "aspect": aspect, "bounds": tuple(bounds)}


def _profile_text(name, frame, options, newline):
    lines = ['{"%s"' % name, '\t{camera',
             '\t\t{origin %.9g %.9g %.9g}' % frame['origin'],
             '\t\t{lookat %.9g %.9g %.9g}' % frame['lookat'],
             '\t\t{fov %.9g}' % frame['fov'],
             '\t\t{horizon %.9g}' % frame['horizon'], '\t}']
    if options['lights']:
        yaw = math.radians(options['yaw'])
        # Native directional-light vectors use length 0.5 in stock equipment.
        lights = ((0.25, -0.35, -0.25), (-0.4, -0.1, -0.28), (0.2, 0.4, -0.22))
        lines.append('\t{lights')
        for index, direction in enumerate(lights):
            x, y, z = direction
            rotated = (x * math.cos(yaw) - y * math.sin(yaw),
                       x * math.sin(yaw) + y * math.cos(yaw), z)
            scale = 0.5 / math.sqrt(sum(v * v for v in rotated))
            rotated = tuple(v * scale for v in rotated)
            lines.extend(['\t\t{"%d"' % index, '\t\t\t{type directional}',
                          '\t\t\t{direction %.9g %.9g %.9g}' % rotated])
            if index == 0:
                lines.append('\t\t\t{ambient 0x202020}')
            lines.append('\t\t}')
        lines.append('\t}')
    lines.append('}')
    return newline.join(lines)


def replace_preview_profile(content, name, block):
    """Replace, append or remove one profile without rewriting its siblings."""
    existing = preview_profiles(content).get(name.casefold())
    newline = '\r\n' if '\r\n' in content else '\n'
    if block is None:
        if existing is None:
            return content
        start, end = existing['span']
        return content[:start] + content[end:]
    if existing:
        start, end = existing['span']
        indent_start = content.rfind('\n', 0, start) + 1
        indent = content[indent_start:start]
        indent = indent if not indent.strip() else '\t'
        block = block.replace(newline, newline + indent)
        updated = content[:start] + block + content[end:]
    else:
        span = _preview_span(_code_text(content))
        block = '\t' + block.replace(newline, newline + '\t')
        if span:
            close = span[1] - 1
            updated = content[:close] + newline + block + newline + content[close:]
        else:
            prefix = '' if not content or content.endswith('\n') else newline
            updated = (content + prefix + '{Extender "preview"' + newline +
                       block + newline + '}' + newline)
    return updated


def prepare_item_icon(content, directory, settings):
    """Return updated MDL text and a report, touching only the chosen profile."""
    options = normalize_settings(settings)
    existing = preview_profiles(content).get(options['profile'].casefold())
    if existing is not None and not options['replace']:
        return content, {"profile": existing['name'], "status": "preserved"}
    bounds, files = model_bounds(content, directory)
    frame = camera_frame(bounds, options)
    newline = '\r\n' if '\r\n' in content else '\n'
    name = existing['name'] if existing else options['profile']
    updated = replace_preview_profile(content, name, _profile_text(name, frame, options, newline))
    preview_profiles(updated)
    return updated, {"profile": name, "status": "replaced" if existing else "generated",
                     "camera": frame, "views": files, "lights": options['lights']}


def write_item_icon(mdl_path, settings):
    from .entity_resources import decode_def_bytes
    with open(mdl_path, 'rb') as handle:
        raw = handle.read()
    content, encoding = decode_def_bytes(raw)
    updated, report = prepare_item_icon(content, os.path.dirname(mdl_path), settings)
    if updated != content:
        with open(mdl_path, 'wb') as handle:
            handle.write(updated.encode(encoding))
    return report


def _preview_update(self, context):
    from .item_icon_preview import settings_changed
    settings_changed(self, context)


def export_properties(update=None):
    """Fresh RNA declarations shared by ordinary and complete-folder export."""
    import bpy
    from .i18n import _locale_text
    # Stable English RNA strings let Blender translate tooltips after a language
    # switch. Draw labels and enum items use the current add-on language.
    def _(key):
        return _locale_text(key, 'en')

    return {
        'export_item_icon': bpy.props.BoolProperty(
            name=_("item_icon.enable"), description=_("item_icon.enable.desc"),
            default=False),
        'item_icon_profile': bpy.props.EnumProperty(
            name=_("item_icon.profile"), default=0, items=_profile_items, update=update),
        'item_icon_replace': bpy.props.BoolProperty(
            name=_("item_icon.replace"), description=_("item_icon.replace.desc"),
            default=False),
        'item_icon_yaw': bpy.props.FloatProperty(
            name=_("item_icon.yaw"), default=135.0, min=-360.0, max=360.0, update=update),
        'item_icon_elevation': bpy.props.FloatProperty(
            name=_("item_icon.elevation"), default=20.0, min=-85.0, max=85.0, update=update),
        'item_icon_roll': bpy.props.FloatProperty(
            name=_("item_icon.roll"), default=0.0, min=-180.0, max=180.0, update=update),
        'item_icon_fov': bpy.props.FloatProperty(
            name=_("item_icon.fov"), default=45.0, min=5.0, max=120.0, update=update),
        'item_icon_padding': bpy.props.FloatProperty(
            name=_("item_icon.padding"), description=_("item_icon.padding.desc"),
            default=1.15, min=1.0, max=3.0, update=update),
        'item_icon_width': bpy.props.IntProperty(
            name=_("item_icon.width"), default=1, min=1, max=16, update=update),
        'item_icon_height': bpy.props.IntProperty(
            name=_("item_icon.height"), default=1, min=1, max=16, update=update),
        'item_icon_lights': bpy.props.BoolProperty(
            name=_("item_icon.lights"), default=True, update=update),
    }


def _profile_items(_self, _context):
    from .i18n import _detect_language, _locale_text
    language = _detect_language()
    labels = tuple(_locale_text('item_icon.profile.' + name.lower(), language)
                   for name in PROFILES)
    cache_key = (language, labels)
    if cache_key not in _PROFILE_ITEMS:
        # Keep callback strings alive and numeric values stable across languages
        # and the original static enum used in 1.3.59. Retain earlier strings
        # even when registration refreshes the locale dictionaries.
        _PROFILE_ITEMS[cache_key] = tuple(
            (name, labels[index], '', index)
            for index, name in enumerate(PROFILES))
    return _PROFILE_ITEMS[cache_key]


def copy_export_options(source, target, only_unset=False):
    for name in PROPERTY_NAMES:
        properties = getattr(target, 'properties', target)
        if only_unset and properties.is_property_set(name):
            continue
        setattr(target, name, getattr(source, name))


def inherit_scene_options(operator, context):
    """Use sidebar defaults while retaining explicitly supplied operator args."""
    settings = getattr(context.scene, 'gem2_item_icon', None)
    if settings is not None:
        copy_export_options(settings, operator, only_unset=True)


def operator_settings(operator):
    if not getattr(operator, 'export_item_icon', False):
        return None
    settings = {key: getattr(operator, 'item_icon_' + key)
                for key in DEFAULTS}
    from .item_icon_preview import sync_export_settings
    if sync_export_settings(operator):
        return None
    return normalize_settings(settings)


def draw_export_options(layout, operator):
    from .i18n import _
    box = layout.box()
    box.prop(operator, 'export_item_icon', text=_("item_icon.enable"))
    if not operator.export_item_icon:
        return
    box.label(text=_("item_icon.rigid_only"))
    box.prop(operator, 'item_icon_profile', text=_("item_icon.profile"))
    box.prop(operator, 'item_icon_replace', text=_("item_icon.replace"))
    row = box.row(align=True)
    row.prop(operator, 'item_icon_yaw', text=_("item_icon.yaw"), slider=True)
    row.prop(operator, 'item_icon_elevation', text=_("item_icon.elevation"), slider=True)
    box.prop(operator, 'item_icon_roll', text=_("item_icon.roll"), slider=True)
    box.prop(operator, 'item_icon_fov', text=_("item_icon.fov"), slider=True)
    box.prop(operator, 'item_icon_padding', text=_("item_icon.padding"), slider=True)
    row = box.row(align=True)
    row.prop(operator, 'item_icon_width', text=_("item_icon.width"))
    row.prop(operator, 'item_icon_height', text=_("item_icon.height"))
    box.prop(operator, 'item_icon_lights', text=_("item_icon.lights"))
