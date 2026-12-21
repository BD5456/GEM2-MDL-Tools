"""Shared MDL text and PLY ownership rules, independent of import dispatchers."""

import glob
import os
import posixpath
import re

from .entity_resources import decode_def_bytes
from .export_files import filesystem_path


_SPLIT_RE = re.compile(r'^(?P<base>.+?)_split(?P<index>\d+)$', re.IGNORECASE)


def read_resource_document(path):
    """Return lossless text and its codec for surgical engine-text writers."""
    with open(filesystem_path(path), 'rb') as handle:
        raw = handle.read()
    if raw.startswith(b'\xef\xbb\xbf'):
        # A declared UTF-8 document must not fall through to a permissive
        # single-byte codec when its remaining bytes are corrupt.
        return raw.decode('utf-8-sig'), 'utf-8-sig'
    return decode_def_bytes(raw)


def read_resource_text(path):
    """Decode engine text without discarding legacy names or UTF-16 syntax."""
    content, _encoding = read_resource_document(path)
    return content.removeprefix('\ufeff')


def split_identity(filepath):
    stem = os.path.splitext(os.path.basename(filepath))[0]
    match = _SPLIT_RE.fullmatch(stem)
    return (match.group('base'), int(match.group('index'))) if match else (stem, -1)


def deduplicate_paths(paths):
    result, seen = [], set()
    for path in paths:
        absolute = os.path.abspath(path)
        key = os.path.normcase(absolute)
        if key not in seen:
            seen.add(key)
            result.append(absolute)
    return result


def is_engine_reference(reference):
    return str(reference).replace('\\', '/').casefold().startswith('/entity/')


def engine_reference_path(directory, reference):
    """Resolve a GEM /entity/... read reference under its actual resource root."""
    if not is_engine_reference(reference):
        return None
    from .export_files import relative_path
    relative = relative_path(posixpath.normpath(str(reference).replace('\\', '/')).lstrip('/'))
    parent = os.path.abspath(directory)
    while parent:
        if os.path.basename(parent).casefold() == 'resource':
            return os.path.join(parent, relative.replace('/', os.sep))
        ancestor = os.path.dirname(parent)
        if ancestor == parent:
            break
        parent = ancestor
    return None


def resource_read_path(directory, reference):
    """Resolve an explicitly authored read, independently of output-path rules.

    DEFs can refer to models in a sibling directory or a GEM resource root.
    Such reads create no output files and must not inherit the restrictions on
    names written into an exported package. Writers still use relative_path,
    safe_reference_path and their staging/overlap checks.
    """
    if is_engine_reference(reference):
        path = engine_reference_path(directory, reference)
        if path is None:
            raise RuntimeError('Cannot locate the game resource root for ' + str(reference))
        return path
    relative = os.fsdecode(reference).replace('\\', os.sep).replace('/', os.sep)
    if not relative or '\0' in relative:
        raise ValueError('Empty or invalid resource reference')
    return os.path.abspath(os.path.join(directory, relative))


def normalized_read_reference(reference):
    """Stable authored read identity, not permission to create an output path."""
    value = os.fsdecode(reference).replace('\\', '/')
    if not value or any(char in value for char in ('\0', '\r', '\n')):
        raise ValueError('Empty or invalid resource reference')
    return posixpath.normpath(value)


def safe_reference_path(directory, reference):
    if is_engine_reference(reference):
        path = engine_reference_path(directory, reference)
        if path is None:
            raise RuntimeError('Cannot locate the game resource root for ' + str(reference))
        return path
    root = os.path.realpath(os.path.abspath(directory))
    relative = str(reference).replace('\\', os.sep).replace('/', os.sep)
    if os.path.isabs(relative) or os.path.splitdrive(relative)[0]:
        raise RuntimeError('MDL contains an absolute PLY reference: ' + str(reference))
    candidate = os.path.abspath(os.path.join(directory, relative))
    try:
        inside = os.path.commonpath((root, os.path.realpath(candidate))) == root
    except ValueError:
        inside = False
    if not inside:
        raise RuntimeError('MDL PLY reference leaves the model folder: ' + str(reference))
    return candidate


def reference_matches_path(directory, reference, filepath):
    """Compare resolved paths, never the basename of a different subfolder."""
    try:
        candidate = resource_read_path(directory, reference)
    except (RuntimeError, ValueError):
        return False
    return (os.path.normcase(os.path.realpath(candidate))
            == os.path.normcase(os.path.realpath(filepath)))


def matching_ply_bones(direct_map, filepath, mdl_path=None):
    if mdl_path:
        directory = os.path.dirname(os.path.abspath(mdl_path))

        def matches(reference):
            return reference_matches_path(directory, reference, filepath)
    else:
        # Compatibility for parser-only callers supplying an MDL-relative name.
        # Keep the whole relative path rather than reducing it to a basename.
        def normalized(value):
            return os.path.normcase(os.path.normpath(
                str(value).replace('\\', os.sep).replace('/', os.sep)))

        def matches(reference):
            return normalized(reference) == normalized(filepath)
    return [bone for bone, references in direct_map.items()
            if any(matches(reference) for reference in references)]


def resolve_ply_material_path(filepath, reference, mdl_path=None):
    """Use a proven owning MDL's material root before a legacy PLY-local read.

    Native humans keep heads/clothes below the model's shared MTL files. A
    basename search through arbitrary parents can select another entity's
    material; model-root resolution therefore requires an exact live PLY
    reference. Standalone PLYs retain their local material lookup.
    """
    local = resource_read_path(os.path.dirname(os.path.abspath(filepath)), reference)
    if not mdl_path or not os.path.isfile(filesystem_path(mdl_path)):
        return local
    owner_dir = os.path.dirname(os.path.abspath(mdl_path))
    if os.path.normcase(owner_dir) == os.path.normcase(os.path.dirname(os.path.abspath(filepath))):
        return local
    references = read_ply_reference_map(mdl_path, primary_only=False, validate_skeleton=False)
    if not matching_ply_bones(references, filepath, mdl_path):
        return local
    try:
        candidate = resource_read_path(owner_dir, reference)
    except (RuntimeError, ValueError):
        return local
    return candidate if os.path.isfile(filesystem_path(candidate)) else local


def read_ply_reference_map(mdl_path, *, primary_only=True, validate_skeleton=True):
    from .mdl_structure import render_reference_map
    content = read_resource_text(mdl_path)
    return {
        bone: [reference for reference in references
               if os.path.splitext(reference)[1].casefold() == '.ply']
        for bone, references in render_reference_map(content, primary_only=primary_only,
                                                     validate_skeleton=validate_skeleton).items()
        if any(os.path.splitext(reference)[1].casefold() == '.ply'
               for reference in references)
    }


def mdl_candidates(filepath):
    directory = os.path.dirname(os.path.abspath(filepath))
    selected_stem = os.path.splitext(os.path.basename(filepath))[0]
    base_stem, _index = split_identity(filepath)
    ordered = [os.path.join(directory, stem + '.mdl')
               for stem in (base_stem, selected_stem, 'skin')]
    ordered.extend(sorted(glob.glob(os.path.join(directory, '*.mdl'))))
    # Native humans often keep heads/clothes below the MDL directory. Search
    # only nearby ancestor folders, never their siblings or descendants; exact
    # scoped reference paths below decide whether any candidate owns the PLY.
    parent = directory
    for _level in range(3):
        ancestor = os.path.dirname(parent)
        if ancestor == parent:
            break
        ordered.extend(sorted(glob.glob(os.path.join(ancestor, '*.mdl'))))
        parent = ancestor
    return [path for path in deduplicate_paths(ordered)
            if os.path.isfile(filesystem_path(path)) and not os.path.islink(path)]


def mdl_owner_groups(filepath, *, include_lods=False, warnings=None):
    """Resolve model ownership without confusing shared instances with models."""
    filepath = os.path.abspath(filepath)
    owners = []
    for mdl_path in mdl_candidates(filepath):
        try:
            direct_map = read_ply_reference_map(mdl_path, validate_skeleton=False)
            attachment_map = (read_ply_reference_map(mdl_path, primary_only=False,
                                                   validate_skeleton=False)
                              if include_lods else direct_map)
        except (OSError, RuntimeError, ValueError) as error:
            # Scanning a neighbourhood is discovery, not importing every
            # neighbour. Keep the failure visible and keep looking for a
            # usable live owner instead of requiring every variant to parse.
            if warnings is not None:
                warnings.append({'kind': 'mdl_skipped', 'path': mdl_path, 'error': str(error)})
            continue
        matching = matching_ply_bones(attachment_map, filepath, mdl_path)
        if matching:
            owners.append((mdl_path, tuple(matching), direct_map))
    return owners


def direct_mdl_owners(filepath, *, include_lods=False):
    """Single-attachment API; a bare PLY must not guess its instance pivot."""
    owners = []
    for mdl_path, matching, direct_map in mdl_owner_groups(filepath, include_lods=include_lods):
        if len(matching) > 1:
            raise RuntimeError(
                'Selected PLY is referenced by multiple MDL bones: '
                + ', '.join(matching) + '; import the complete model or select its MDL explicitly')
        owners.append((mdl_path, matching[0], direct_map))
    return owners


def preferred_ply_mdl_owner(filepath, owners, *, warnings=None):
    """Resolve shared render files using paired files and explicit DEF identity.

    Prefer a uniquely paired model, then DEF identity, then the nearest usable
    variant. Import callers report alternative choices instead of stopping.
    """
    if len(owners) == 1:
        return owners[0]
    def chosen(candidate, reason):
        if warnings is not None:
            from .import_recovery import mdl_choice
            warnings.append(mdl_choice(candidate[0], owners, reason=reason))
        return candidate
    directory = os.path.dirname(os.path.abspath(filepath))
    base, _index = split_identity(filepath)
    stems = [base, os.path.splitext(os.path.basename(filepath))[0], os.path.basename(directory)]
    for stem in dict.fromkeys(stems):
        matches = [item for item in owners if os.path.normcase(os.path.abspath(item[0]))
                   == os.path.normcase(os.path.join(directory, stem + '.mdl'))]
        if len(matches) == 1:
            return chosen(matches[0], 'paired')
    from .entity_resources import read_entity_model_matches
    for folder in dict.fromkeys(os.path.dirname(os.path.abspath(item[0])) for item in owners):
        definitions = sorted(glob.glob(os.path.join(folder, '*.def')))
        for rank in (0, 1):
            matched = set()
            for definition in definitions:
                canonical = os.path.splitext(os.path.basename(definition))[0].casefold() == os.path.basename(folder).casefold()
                if canonical != (rank == 0):
                    continue
                for match in read_entity_model_matches(definition, warnings=warnings):
                    try:
                        path = resource_read_path(os.path.dirname(definition), match.group('filename'))
                    except (RuntimeError, ValueError):
                        continue  # Unresolved external reads cannot rank local candidates.
                    matched.add(os.path.normcase(os.path.realpath(path)))
            choices = [item for item in owners if os.path.normcase(os.path.realpath(item[0])) in matched]
            if len(choices) == 1:
                return chosen(choices[0], 'definition')
            if choices:
                from .import_recovery import nearest_mdl
                return chosen(nearest_mdl(directory, choices, filepath), 'nearest')
    from .import_recovery import nearest_mdl
    return chosen(nearest_mdl(directory, owners, filepath), 'nearest') if owners else None


def _legacy_skeleton_path(filepath):
    """Retain conventional skeleton-only pairs, not another model's views."""
    from .mdl_io import flatten_bones, parse_mdl
    directory = os.path.dirname(os.path.abspath(filepath))
    stem = os.path.splitext(os.path.basename(filepath))[0]
    preferred = [os.path.join(directory, stem + '.mdl'),
                 os.path.join(directory, 'skin.mdl')]
    all_mdls = [path for path in sorted(glob.glob(os.path.join(directory, '*.mdl')))
                if not os.path.islink(path)]
    if len(all_mdls) == 1:
        preferred.extend(all_mdls)
    for path in deduplicate_paths(preferred):
        if not os.path.isfile(filesystem_path(path)) or os.path.islink(path):
            continue
        try:
            roots, _attachment = parse_mdl(read_resource_text(path))
        except (OSError, ValueError):
            if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.join(directory, stem + '.mdl')):
                raise
            continue
        if roots and not any(info.get('has_volumeview') for info in
                             flatten_bones(roots).values()):
            return path
    return None


def single_ply_mdl_owner(filepath, *, warnings=None):
    """Resolve one PLY without requiring every sibling referenced by its MDL."""
    groups = mdl_owner_groups(filepath, include_lods=True, warnings=warnings)
    if len(groups) > 1:
        preferred = preferred_ply_mdl_owner(filepath, groups, warnings=warnings)
        if preferred is not None:
            groups = [preferred]
    owners = []
    for mdl_path, matching, direct_map in groups:
        if len(matching) > 1:
            raise RuntimeError('Selected PLY is referenced by multiple MDL bones: '
                               + ', '.join(matching) + '; import the complete model or select its MDL explicitly')
        owners.append((mdl_path, matching[0], direct_map))
    if len(owners) > 1:
        raise RuntimeError(
            'Several MDL attachments reference this PLY; select its owning '
            'MDL explicitly: ' + ', '.join(
                os.path.basename(path) + ':' + bone for path, bone, _map in owners))
    if owners:
        read_ply_reference_map(owners[0][0])  # Validate the chosen rig, not every neighbouring model.
        return owners[0][:2]
    return _legacy_skeleton_path(filepath), None
