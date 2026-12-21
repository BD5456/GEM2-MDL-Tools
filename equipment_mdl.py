"""Surgical, opt-out MOWAS2 repair for legacy rigid inventory headgear.

This is not a skeleton converter. Only a portable headgear actor with a rigid
PLY and the proven static ``socket skin -> ordinary named root`` shape qualifies.
No source file, Blender bone, transform, render payload or material is changed.
"""
import os
import re

from .engine_text import blocks as _blocks, command as _command, walk as _walk, live_search as _live_search
from .export_policy import normalize_object_type, headgear_type_allowed

_HEAD_ITEM = re.compile(r'(?:^|[_-])(?:helmet\d*|headgear|beret\d*)(?:$|[_-])', re.I)


def _headgear_item(definition, *, manual_headgear=False):
    # An unrelated, malformed non-Actor DEF still cannot be portable gear.
    # This optional repair must not block opaque native folder export.
    if not _live_search(r'\{\s*actor\b', definition, re.IGNORECASE):
        return None
    actors = [node for node in _blocks(definition) if _command(node) == 'actor']
    if len(actors) != 1:
        return None
    actor = actors[0]
    includes = [node['values'][1][0].replace('\\', '/').rsplit('/', 1)[-1].casefold()
                for node in actor['children']
                if _command(node) == 'include' and len(node['values']) == 2]
    if 'stuff_small.ext' not in includes:
        return None
    stuff = [node for node in actor['children']
             if _command(node) == 'extender' and len(node['values']) == 2
             and node['values'][1][0].casefold() == 'stuff']
    items = [node['values'][1][0] for extender in stuff for node in extender['children']
             if _command(node) == 'item' and len(node['values']) == 2]
    if len(items) != 1:
        return None
    # The inventory item ID is corroborated by its portable actor contract;
    # a mesh/MDL filename containing "helmet" alone is not sufficient evidence.
    tags = [node['values'][1][0].casefold().split() for node in _walk([actor])
            if _command(node) == 'tag' and len(node['values']) == 2]
    head_tag = any('head' in group or 'headgear' in group for group in tags)
    return items[0] if manual_headgear or head_tag or _HEAD_ITEM.search(items[0]) else None


def normalize_headgear_root(text, definition, *, is_rigid, enabled=True,
                           target_game='MOWAS2', export_object_type='AUTO'):
    """Return repaired MDL text and evidence; unsupported/ordinary rigs are no-ops."""
    report = {'changed': False, 'warning': False, 'reason': 'not_headgear'}
    object_type = normalize_object_type(export_object_type)
    if not headgear_type_allowed(object_type):
        report['reason'] = 'object_type_excludes_headgear'
        return text, report
    if not enabled:
        report['reason'] = 'disabled'
        return text, report
    if str(target_game or 'MOWAS2').upper() != 'MOWAS2':
        report['reason'] = 'other_target'
        return text, report
    if not is_rigid:
        report['reason'] = 'skinned_or_unknown'
        return text, report
    try:
        item = _headgear_item(definition, manual_headgear=object_type == 'HEADGEAR')
    except ValueError:
        report.update(reason='unrecognized_definition', warning=True)
        return text, report
    if item is None:
        return text, report
    nodes = _blocks(text)
    skeletons = [node for node in nodes if _command(node) == 'skeleton']
    if len(skeletons) != 1:
        return text, report
    roots = [node for node in skeletons[0]['children'] if _command(node) == 'bone']
    if len(roots) != 1:
        return text, report
    root = roots[0]
    values = root['values']
    if (len(values) != 3 or values[1][0].casefold() != 'socket'
            or values[2][0].casefold() != 'skin'):
        report['reason'] = 'root_already_safe_or_unsupported'
        return text, report
    report.update({'item': item, 'old_name': values[2][0]})
    bones = [node for node in _walk([root]) if _command(node) == 'bone']
    if (len(bones) != 2 or len(bones[1]['values']) != 2
            or bones[1]['values'][1][0].casefold() != 'handle'):
        report.update(reason='complex_skeleton', warning=True)
        return text, report
    if (not any(_command(node) in {'volumeview', 'lodview'} for node in root['children'])
            or any(_command(node) in {'volumeview', 'lodview'}
                   for node in _walk(bones[1]['children']))):
        report.update(reason='complex_skeleton', warning=True)
        return text, report
    if any(_command(node) in {'animation', 'sequence', 'inversekinematics', 'ik'}
           for node in _walk(nodes)):
        report.update(reason='animated_model', warning=True)
        return text, report
    if any(_command(node) == 'bone' and len(node['values']) >= 2
           and node['values'][-1][0].casefold() == values[2][0].casefold()
           for node in _walk(_blocks(definition))):
        report.update(reason='external_bone_reference', warning=True)
        return text, report

    # Up/down are inventory variants, not a different attachment skeleton.
    # Deriving the name from the item avoids a per-model Altyn special case.
    name = re.sub(r'_(?:up|down)$', '', item, flags=re.I)
    name = re.sub(r'[^A-Za-z0-9_]', '_', name).strip('_')[:48]
    if not name or name.casefold() in {'skin', 'handle'}:
        name = 'headgear_root'
    if name[0].isdigit():
        name = 'headgear_' + name
    old_name = values[2][0]
    edits = [(values[1][1], values[2][1], ''),
             (values[2][1], values[2][2], '"' + name + '"')]
    references = 0
    for node in _walk(nodes):
        if node is root or _command(node) != 'bone' or len(node['values']) != 2:
            continue
        value, start, end = node['values'][1]
        if value.casefold() == old_name.casefold():
            edits.append((start, end, '"' + name + '"'))
            references += 1
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    _blocks(text)
    report.update(changed=True, reason='repaired', new_name=name,
                  reference_count=references, transforms_preserved=True)
    return text, report


def repair_exported_headgear_mdl(filepath, def_path, *, is_rigid, enabled=True,
                                target_game='MOWAS2', export_object_type='AUTO'):
    """Repair only the caller's staged export, retaining its codec and BOM."""
    if not def_path or not os.path.isfile(def_path):
        return {'changed': False, 'warning': False, 'reason': 'missing_equipment_def'}
    from .mdl_resources import read_resource_document, read_resource_text
    content, encoding = read_resource_document(filepath)
    repaired, report = normalize_headgear_root(
        content, read_resource_text(def_path), is_rigid=is_rigid,
        enabled=enabled, target_game=target_game, export_object_type=export_object_type)
    if report['changed']:
        with open(filepath, 'wb') as handle:
            handle.write(repaired.encode(encoding))
        print('[headgear-root] %s -> %s (matrix/handle/PLY unchanged)'
              % (report['old_name'], report['new_name']))
    return report
