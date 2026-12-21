"""Resolve an imported entity's DEF without assuming its MDL has the same name."""
import os
import re

from .engine_text import blocks, code_mask, command
from .export_files import filesystem_path

_MDL_EXTENSION_RE = re.compile(
    r'\{\s*extension\s+"(?P<filename>[^"\r\n]+\.mdl)"', re.IGNORECASE)
_HUMAN_INCLUDE_RE = re.compile(r'(?:^|[_-])humanskin(?:[_-][\w.-]+)?\.(?:ext|inc)$')
_ENTITY_ROOTS = {'actor', 'game_entity', 'human', 'entity'}


def _entity_contract_nodes(root):
    """Do not let declarations, child entities or render/IK callbacks type the owner."""
    yield root
    pending = list(reversed(root['children']))
    scoped = _ENTITY_ROOTS | {'define', 'extender', 'animation',
                              'sequence', 'inversekinematics', 'ik'}
    while pending:
        node = pending.pop()
        yield node
        if command(node) not in scoped:
            pending.extend(reversed(node['children']))


def mdl_extension_matches(text):
    """Return live MDL extension matches, excluding comments and quoted text.

    Each match exposes the reference and its exact character span through the
    named group ``filename`` so callers can retarget it without rewriting DEF.
    """
    mask = code_mask(text)
    return [match for match in _MDL_EXTENSION_RE.finditer(text)
            if mask[match.start()]]


def decode_def_bytes(raw):
    """Return DEF text and its byte-roundtrip encoding, keeping BOM characters.

    Explicit UTF-16 endianness retains the BOM in the text, so callers can
    replace an extension reference and encode without adding/removing bytes.
    """
    if raw.startswith(b'\xff\xfe'):
        return raw.decode('utf-16-le'), 'utf-16-le'
    if raw.startswith(b'\xfe\xff'):
        return raw.decode('utf-16-be'), 'utf-16-be'
    for encoding in ('utf-8', 'cp1251', 'latin-1'):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError('Cannot decode source DEF')


def _read_resource_text(path):
    with open(filesystem_path(path), 'rb') as handle:
        return decode_def_bytes(handle.read())[0]


def mdl_reference_matches(reference, def_path, mdl_path):
    """Whether this DEF-local reference resolves to the imported MDL file."""
    from .mdl_resources import resource_read_path
    try:
        referenced = resource_read_path(os.path.dirname(os.path.abspath(def_path)), reference)
    except (RuntimeError, ValueError):
        return False
    return (os.path.normcase(os.path.realpath(referenced))
            == os.path.normcase(os.path.realpath(mdl_path)))


def entity_model_matches(text):
    """Return only the owner entity's live direct model-extension spans."""
    matches = mdl_extension_matches(text)
    try:
        top_level = blocks(text)
        roots = [node for node in top_level
                 if command(node) in _ENTITY_ROOTS]
    except ValueError:
        return matches  # Stock legacy define-call delimiters can be malformed.
    direct = ([node for root in roots for node in root['children']]
              if roots else top_level)
    spans = [(node['start'], node['end']) for node in direct if command(node) == 'extension']
    return [match for match in matches
            if any(start <= match.start() < end for start, end in spans)]


def read_entity_model_matches(path, *, warnings=None):
    """An unreadable discovery neighbour cannot identify the selected entity."""
    try:
        return entity_model_matches(_read_resource_text(path))
    except (OSError, RuntimeError, ValueError) as error:
        from .import_recovery import warn
        warn({'kind': 'def_skipped', 'path': path, 'error': str(error)}, warnings)
        return []


def resolve_entity_model(def_path, *, warnings=None):
    """Resolve the selected DEF's model, preferring its closest usable variant.

    Ignore unexecuted macro definitions and nested child-entity references.
    Legacy DEFs with malformed define-call delimiters still get the established
    live-token fallback. Multiple live Extensions use the same best-effort
    choice as folder imports, while a missing Extension still needs a model.
    """
    from .mdl_resources import resource_read_path
    definition = os.path.abspath(def_path)
    text = _read_resource_text(definition)
    matches = entity_model_matches(text)
    models = {}
    for match in matches:
        path = resource_read_path(os.path.dirname(definition), match.group('filename'))
        models.setdefault(os.path.normcase(os.path.realpath(path)), path)
    if not models:
        raise ValueError('DEF has no direct model Extension; select its .mdl instead: ' + definition)
    if len(models) != 1:
        from .import_recovery import mdl_choice, nearest_mdl
        from .mdl_resources import read_ply_reference_map
        candidates = []
        for path in models.values():
            try:
                mapping = read_ply_reference_map(path, validate_skeleton=False)
            except (OSError, RuntimeError, ValueError):
                mapping = {}
            candidates.append((path, mapping))
        model = nearest_mdl(os.path.dirname(definition), candidates,
                            filepath=definition)[0]
        if warnings is not None:
            warnings.append(mdl_choice(model, candidates))
        models = {os.path.normcase(os.path.realpath(model)): model}
    model = next(iter(models.values()))
    if not os.path.isfile(filesystem_path(model)):
        raise FileNotFoundError('DEF model reference is missing: ' + model)
    return model


def retarget_entity_definition(def_path, mdl_path, mdl_filename):
    """Change only the selected model reference, keeping source bytes lossless."""
    with open(filesystem_path(def_path), 'rb') as handle:
        text, encoding = decode_def_bytes(handle.read())
    matches = [match for match in entity_model_matches(text)
               if mdl_reference_matches(match.group('filename'), def_path, mdl_path)]
    if not matches:
        raise ValueError('Selected DEF does not reference the imported MDL: ' + str(def_path))
    for match in reversed(matches):
        text = text[:match.start('filename')] + mdl_filename + text[match.end('filename'):]
    return text.encode(encoding, errors='surrogateescape')


def find_source_entity_def(source_dir, mdl_path, *, for_import=False,
                           definition=None, allow_ambiguous=False):
    """Return the source DEF that references this MDL, or None if absent.

    Prefer the DEF named for the source directory when it references this exact
    model. Otherwise require one unique referencing DEF. Multiple alternatives
    are ambiguous and are rejected before exporting under a guessed identity.
    Matching uses resolved local paths, so an unrelated MDL with the same
    basename or a commented-out extension cannot select the wrong entity.
    """
    if not mdl_path:
        return None
    if definition:
        definition = os.path.abspath(definition)
        if not any(mdl_reference_matches(match.group('filename'), definition, mdl_path)
                   for match in entity_model_matches(_read_resource_text(definition))):
            raise ValueError('Selected DEF no longer references the imported MDL: ' + definition)
        return definition
    source_dir = os.path.abspath(source_dir)
    source_name = os.path.basename(os.path.normpath(source_dir)).casefold()
    candidates = []
    with os.scandir(source_dir) as entries:
        definitions = sorted(entry.path for entry in entries
                             if entry.is_file() and entry.name.lower().endswith('.def'))
    for source_def in definitions:
        for match in read_entity_model_matches(source_def):
            if not mdl_reference_matches(match.group('filename'), source_def, mdl_path):
                continue
            name = os.path.splitext(os.path.basename(source_def))[0]
            if name.casefold() == source_name:
                return source_def
            candidates.append(source_def)
            break
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        if allow_ambiguous:
            # A complete-folder copy preserves every variant, not a guessed
            # single gameplay identity. Only a single-DEF rebuild needs one.
            return None
        if for_import:
            # Gameplay variants may legitimately share one render skeleton.
            # Import only needs display classification, not an export identity.
            stem = os.path.splitext(os.path.basename(mdl_path))[0].casefold()
            paired = [path for path in candidates
                      if os.path.splitext(os.path.basename(path))[0].casefold() == stem]
            if len(paired) == 1:
                return paired[0]
            try:
                signatures = {(report['category'], report['root'], report['plain_model'], report['vehicle_kind'])
                              for path in candidates
                              for report in [classify_entity_definition(_read_resource_text(path))]}
            except ValueError:
                return None
            return candidates[0] if len(signatures) == 1 else None
        raise RuntimeError('Multiple source DEFs reference the imported MDL: '
                           + ', '.join(os.path.basename(path) for path in candidates))
    return None


def classify_entity_definition(text):
    """Recognize an entity contract from live DEF commands, never mesh filenames.

    Unknown resources can still use lossless export. Only the explicit vanilla
    tank DEF builder requires a positively identified supported vehicle type.
    """
    roots = [node for node in blocks(text)
             if command(node) in _ENTITY_ROOTS]
    report = {'category': 'unknown', 'vehicle_kind': None, 'root': None,
              'includes': [], 'calls': [], 'items': [], 'plain_model': False}
    if len(roots) != 1:
        return report
    root = roots[0]
    nodes = list(_entity_contract_nodes(root))
    report['root'] = command(root)
    # Both exported models and native GOH skins use neutral game_entity DEFs.
    # Native skins can add the empty {RimLight} rendering flag. It is not a
    # gameplay class and must not route their skinned meshes as vehicles.
    # Keep the whitelist structural: nested commands or unknown properties
    # remain opaque contracts, never permission to guess a human/vehicle.
    report['plain_model'] = (report['root'] in {'game_entity', 'entity'} and len(root['values']) == 1
                             and any(command(node) == 'extension' for node in root['children'])
                             and all(node['close'] == '}' and not node['children'] and
                                     ((command(node) == 'extension' and len(node['values']) == 2)
                                      or (command(node) == 'rimlight' and len(node['values']) == 1))
                                     for node in root['children']))
    report['includes'] = [node['values'][1][0].replace('\\', '/').casefold()
                          for node in root['children']
                          if command(node) == 'include' and len(node['values']) >= 2]
    names = {path.rsplit('/', 1)[-1] for path in report['includes']}
    calls = {command(node) for node in nodes if node['close'] == ')'
             and command(node) not in {'include', 'define'}}
    report['calls'] = sorted(calls)
    stuff = [node for node in root['children'] if command(node) == 'extender'
             and len(node['values']) >= 2 and node['values'][1][0].casefold() == 'stuff']
    report['items'] = [node['values'][1][0] for extender in stuff
                       for node in extender['children']
                       if command(node) == 'item' and len(node['values']) >= 2]
    if (report['root'] == 'human'
            or any(_HUMAN_INCLUDE_RE.search(name) or name in {'human.ext', 'human.inc'} for name in names)):
        report['category'] = 'human'
    elif report['root'] == 'actor' and (stuff or any(name.startswith('stuff') for name in names)):
        report['category'] = ('weapon' if 'stuff_weapon.ext' in names else
                              'ammo' if any('ammo' in name for name in names) else 'equipment')
    elif report['root'] in {'game_entity', 'entity'}:
        wheeled = any(name in {'car.ext', 'truck.ext', 'armored_car.ext', 'armoured_car.ext',
                               'armoredcar.ext', 'armouredcar.ext',
                               'vehicle_car.ext', 'car_vehicle.ext'}
                      or name.endswith('_car_vehicle.ext') for name in names)
        tracked = any(name in {'tank.ext', 'tank_assaultgun.ext', 'track_vehicle.ext'}
                      or name.endswith('_track_vehicle.ext') for name in names)
        tracked = tracked or {'tank_trace', 'mobility_tank'} <= calls
        wheeled = wheeled or bool({'mobility_car', 'mobility_wheel'} & calls)
        # A native property include describes an engine contract, not merely
        # the physical chassis. MOWAS2's tracked 203B4 uses tank.ext together
        # with selection/cannon.inc; it must not authorize a tank DEF rebuild.
        artillery = (any(name in {'cannon.ext', 'cannon_mgun.ext', 'cannon_mgun_1.ext',
                                  'mortar.ext', 'cannon.inc', 'mortar.inc',
                                  'cannon_elongated.inc', 'cannon_big.inc'} for name in names)
                     or 'mobility_cannon' in calls)
        props = {value[0].casefold() for node in root['children'] if command(node) == 'props'
                 for value in node['values'][1:]}
        stationary_mgun = ('cannon_mgun.ext' in names and 'fixed' in props
                           and not tracked and not wheeled and 'mobility_cannon' not in calls)
        structure = any(command(node) == 'extender' and len(node['values']) >= 2
                        and node['values'][1][0].casefold() == 'structure'
                        for node in root['children'])
        if stationary_mgun:
            report['category'] = 'emplacement'
        elif artillery:
            report.update(category='artillery', vehicle_kind='tracked' if tracked else 'towed')
        elif any(name in {'mgun.ext', 'mgun_stationary.ext', 'emplacement.ext'}
                 for name in names):
            report['category'] = 'emplacement'
        elif structure or any(name in {'building.inc', 'building_roof.inc', 'bridge.inc'}
                              or name.startswith(('building_', 'wooden_building_',
                                                      'metal_building_')) for name in names):
            report['category'] = 'building'
        elif 'animal.ext' in names:
            report['category'] = 'animal'
        elif any(name in {'tree.inc', 'bush.inc', 'grass.inc', 'flora.ext'} for name in names):
            report['category'] = 'vegetation'
        elif 'railway.ext' in names:
            report.update(category='vehicle', vehicle_kind='railway')
        elif 'airborne.ext' in names:
            report.update(category='vehicle', vehicle_kind='aircraft')
        elif 'marine.ext' in names:
            report.update(category='vehicle', vehicle_kind='watercraft')
        elif wheeled:
            report.update(category='vehicle', vehicle_kind='wheeled')
        elif tracked:
            report.update(category='vehicle', vehicle_kind='tracked')
        elif any('vehicle' in name for name in names) or any(command(node) == 'chassis' for node in nodes):
            report.update(category='vehicle', vehicle_kind='unsupported')
        elif any(name in {'construction.inc', 'construction_vaultable.inc',
                           'construction_generic.inc', 'decor.ext', 'small_part.inc',
                           'big_part.inc', 'small_part_harmless.inc', 'post.inc',
                           'wire.inc', 'straw.ext', 'big_stone.inc'} for name in names):
            report['category'] = 'prop'
    return report


def source_entity_contract(mdl_path, *, for_import=False, definition=None,
                           allow_ambiguous=False):
    """Return a paired DEF's contract, keeping unknown native roots lossless."""
    if not mdl_path or not os.path.isfile(filesystem_path(mdl_path)):
        return None
    definition = find_source_entity_def(os.path.dirname(mdl_path), mdl_path,
                                        for_import=for_import, definition=definition,
                                        allow_ambiguous=allow_ambiguous)
    if not definition:
        return None
    try:
        report = classify_entity_definition(_read_resource_text(definition))
    except ValueError as error:
        # Some stock DEFs contain mismatched define-call delimiters. They
        # cannot authorize a gameplay rebuild, but opaque complete-folder
        # copying must not invent a class or require rewriting the source.
        report = {'category': 'unknown', 'vehicle_kind': None, 'root': None,
                  'includes': [], 'calls': [], 'items': [], 'plain_model': False,
                  'classification_error': str(error)}
    report['definition'] = definition
    return report
