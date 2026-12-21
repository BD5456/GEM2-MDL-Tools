"""Nearest usable MDL selection and persistent, operator-visible warnings."""
import json
import os
import re
import struct
from contextlib import contextmanager
from contextvars import ContextVar


KEY = 'gem2_import_warnings'
_WARNINGS = ContextVar('gem2_import_warnings', default=None)


@contextmanager
def warning_scope(rows):
    token = _WARNINGS.set(rows)
    try:
        yield
    finally:
        _WARNINGS.reset(token)


def warn(row, warnings=None):
    rows = _WARNINGS.get() if warnings is None else warnings
    if rows is not None and row not in rows:
        rows.append(row)


def path_key(path):
    return os.path.normcase(os.path.realpath(path))


def reject_mdl(path, error, excluded, warnings):
    excluded.add(path_key(path))
    # Identification describes the successful import, not a failed attempt.
    warnings[:] = [row for row in warnings if not (
        row.get('kind') == 'mdl_choice' and path_key(row['selected']) == path_key(path))]
    warn({'kind': 'mdl_unusable', 'path': path, 'error': str(error)}, warnings)


def try_mdl_candidates(candidates, choose, attempt, excluded, warnings):
    """Try only the preferred candidate; inspect alternatives after failure."""
    first_error = None
    remaining = list(candidates)
    while remaining:
        candidate = choose(remaining)
        try:
            return attempt(candidate)
        except (OSError, RuntimeError, ValueError) as error:
            if first_error is None:
                first_error = error
            reject_mdl(candidate[0], error, excluded, warnings)
            remaining = [row for row in remaining if path_key(row[0]) not in excluded]
    if first_error is not None:
        raise first_error
    raise RuntimeError('No remaining MDL candidate can represent this model')


def import_with_recovery(planner, importer, *, automatic=True):
    """Retry actual atomic imports, so legacy PLY dialects keep their parser."""
    excluded, warnings, first_error = set(), [], None
    with warning_scope(warnings):
        while True:
            try:
                plan = planner(excluded, warnings)
            except Exception:
                if first_error is not None:
                    raise first_error
                raise
            try:
                result = importer(plan)
            except Exception as error:
                if not automatic or not plan.get('mdl_path'):
                    raise
                if first_error is None:
                    first_error = error
                reject_mdl(plan['mdl_path'], error, excluded, warnings)
                continue
            rejected = [row for row in warnings if row.get('kind') == 'mdl_unusable']
            if rejected and plan.get('mdl_path'):
                selected = plan['mdl_path']
                warnings[:] = [row for row in warnings if not (
                    row.get('kind') == 'mdl_choice' and path_key(row['selected']) == path_key(selected))]
                warnings.append(mdl_choice(selected, [(row['path'], {}) for row in rejected] + [(selected, {})]))
            result['import_warnings'] = warnings
            return record(result)


def nearest_mdl(directory, candidates, filepath=None):
    """Break an ownership tie deterministically, using mesh/rig compatibility."""
    from .export_files import filesystem_path
    from .mdl_structure import bone_blocks, bone_header
    from .mdl_resources import read_resource_text, resource_read_path, split_identity
    from .native_ply_layout import read_layout

    folder = os.path.basename(directory).casefold()
    paired = set()
    if filepath:
        paired.update((split_identity(filepath)[0].casefold(),
                       os.path.splitext(os.path.basename(filepath))[0].casefold()))

    def score(candidate):
        path, mapping = candidate[0], candidate[-1]
        stem = os.path.splitext(os.path.basename(path))[0].casefold()
        missing, skin_names = 0, set()
        references = {ref for refs in mapping.values() for ref in refs}
        for reference in references:
            try:
                source = resource_read_path(os.path.dirname(path), reference)
                if os.path.isfile(filesystem_path(source)):
                    with open(filesystem_path(source), 'rb') as handle:
                        skin_names.update(read_layout(handle.read())['skin'])
                else:
                    missing += 1
            except (OSError, RuntimeError, ValueError, struct.error):
                missing += 1
        try:
            text = read_resource_text(path)
            bones = {bone_header(text, node)[0] for node in bone_blocks(text, allow_root_bones=True)}
            incompatible = len(skin_names - bones)
            invalid = not bool(bones)
        except (OSError, RuntimeError, ValueError):
            invalid, incompatible = True, len(skin_names)
        # Source/DEF identity is used by callers first. At an unresolved tie,
        # an available mesh and compatible rig beat a broken lookalike.
        variant = bool(re.search(r'(?:^|_)(?:no_contact|broken|destroyed|wreck|lod\d+)(?:_|$)', stem))
        return (not os.path.isfile(filesystem_path(path)), invalid, missing, incompatible, stem not in paired,
                stem != folder, variant, stem, os.path.normcase(path))

    return min(candidates, key=score)


def mdl_choice(selected, candidates, *, reason='nearest'):
    return {'kind': 'mdl_choice', 'selected': os.path.abspath(selected),
            'reason': reason, 'level': 'WARNING' if reason == 'nearest' else 'INFO',
            'candidates': sorted({os.path.abspath(item[0]) for item in candidates})}


def read_mdl_candidates(paths, warnings=None):
    """Discovery failures belong to the candidate, not its healthy neighbours."""
    from .mdl_resources import read_ply_reference_map
    result = []
    for path in paths:
        try:
            result.append((path, read_ply_reference_map(path)))
        except (OSError, RuntimeError, ValueError) as error:
            if warnings is not None:
                warnings.append({'kind': 'mdl_skipped', 'path': path, 'error': str(error)})
    return result


def record(result):
    """Keep recovery evidence on the model, including save/reopen workflows."""
    rows = result.get('import_warnings') or []
    if rows:
        for owner in (result.get('group'), result.get('armature')):
            if owner is not None:
                try:
                    previous = json.loads(owner.get(KEY, '[]'))
                except (TypeError, ValueError):
                    previous = []
                if not isinstance(previous, list):
                    previous = []
                owner[KEY] = json.dumps(previous + [row for row in rows if row not in previous])
    return result


def report(operator, summaries):
    from .i18n import _
    rows = []
    for summary in summaries:
        rows.extend(summary.get('import_warnings') or [])
        owners = [*(summary.get('objects') or []), summary.get('group'), summary.get('armature')]
        for owner in owners:
            if owner is None:
                continue
            for obj in (owner, *owner.children_recursive):
                try:
                    rows.extend(json.loads(obj.get(KEY, '[]')))
                except (TypeError, ValueError):
                    pass
    seen = set()
    for row in rows:
        if row.get('kind') == 'volume_mount':
            key = (row['kind'], row['volume'], row['source'], row['bone'])
            if key not in seen:
                seen.add(key)
                operator.report({'WARNING'}, _('import_recovery.volume_mount', volume=row['volume'],
                    source=row['source'], bone=row['bone'] or _('import_recovery.model_space')))
            continue
        if row.get('kind') in {'mdl_skipped', 'mdl_unusable', 'def_skipped'}:
            key = (row['kind'], os.path.normcase(row['path']))
            if key not in seen:
                seen.add(key)
                operator.report({'WARNING'}, _('import_recovery.' + row['kind'],
                    file=os.path.basename(row['path']), error=row['error'])[:1024])
            continue
        if row.get('kind') != 'mdl_choice':
            continue
        selected = row['selected']
        key = os.path.normcase(selected)
        if key in seen:
            continue
        seen.add(key)
        names = ', '.join(os.path.basename(path) for path in row['candidates'][:6])
        level = row.get('level', 'WARNING')
        operator.report({level}, _('import_recovery.mdl_identified' if level == 'INFO' else 'import_recovery.mdl_choice',
            selected=os.path.basename(selected), candidates=names)[:1024])
