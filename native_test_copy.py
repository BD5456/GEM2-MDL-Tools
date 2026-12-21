"""Optional test entry points using the existing native package layout."""
import os
import re

from .engine_text import blocks, command, walk
from .export_files import filesystem_path
from .mdl_resources import read_resource_document


def test_name(name):
    return name if re.search(r'_test(?:_\d+)?$', name, re.I) else name + '_test'


def finalize_test_copy(directory, def_report=None):
    """Rename root DEFs and their local references after normal native export.

    Child entities and MDL/PLY/material/animation resource names stay usable
    at their existing paths. Edit live reference commands, retaining comments
    and each document's original encoding.
    """
    definitions = sorted((name for name in os.listdir(filesystem_path(directory))
                          if name.casefold().endswith('.def')), key=str.casefold)
    used = {name.casefold() for name in os.listdir(filesystem_path(directory))}
    renames = {}
    for name in definitions:
        stem, extension = os.path.splitext(name)
        target_stem = test_name(stem)
        if target_stem == stem:
            continue
        target, suffix = target_stem + extension, 2
        while target.casefold() in used or (target + '.mowas2.bak').casefold() in used:
            target = target_stem + '_' + str(suffix) + extension
            suffix += 1
        used.add(target.casefold())
        renames[name] = target
    destinations = {os.path.normcase(os.path.abspath(os.path.join(directory, source))): target
                    for source, target in renames.items()}
    references = []
    walking_directory = filesystem_path(directory)
    for parent, _folders, files in os.walk(walking_directory):
        parent = os.path.join(directory, os.path.relpath(parent, walking_directory))
        for name in files:
            if not name.casefold().endswith(('.mdl', '.def')):
                continue
            path = os.path.join(parent, name)
            text, encoding = read_resource_document(path)
            nodes = list(walk(blocks(text)))
            places = {id(child) for node in nodes
                      if command(node) == 'extender' and len(node['values']) >= 2
                      and node['values'][1][0].casefold() == 'structure'
                      for child in walk(node['children']) if command(child) == 'place'}
            edits = []
            for node in nodes:
                kind = command(node)
                index = 2 if id(node) in places else 1 if kind in {'include', 'extension'} else None
                if index is None or len(node['values']) <= index:
                    continue
                value, start, end = node['values'][index]
                normalized = value.replace('\\', '/')
                if os.path.isabs(normalized):
                    continue
                candidate = os.path.normcase(os.path.abspath(os.path.join(parent, normalized)))
                explicit = normalized.casefold().endswith('.def')
                target = destinations.get(candidate if explicit else candidate + '.def')
                if target is None:
                    continue
                target_path = os.path.join(directory, target)
                updated = os.path.relpath(target_path, parent).replace('\\', '/')
                if not explicit:
                    updated = os.path.splitext(updated)[0]
                if '\\' in value:
                    updated = updated.replace('/', '\\\\' if '\\\\' in value else '\\')
                replacement = '"' + updated + '"' if text[start:start + 1] == '"' else updated
                edits.append((start, end, replacement))
                relative = os.path.relpath(path, directory).replace('\\', '/')
                references.append({'file': renames.get(relative, relative), 'command': kind,
                                   'source': value, 'output': updated})
            if edits:
                for start, end, replacement in sorted(edits, reverse=True):
                    text = text[:start] + replacement + text[end:]
                with open(filesystem_path(path), 'wb') as handle:
                    handle.write(text.encode(encoding))
    all_renames = dict(renames)
    for source, target in renames.items():
        backup = source + '.mowas2.bak'
        if os.path.isfile(filesystem_path(os.path.join(directory, backup))):
            all_renames[backup] = target + '.mowas2.bak'
    for source, target in all_renames.items():
        os.rename(filesystem_path(os.path.join(directory, source)),
                  filesystem_path(os.path.join(directory, target)))
    if def_report is not None:
        for key in ('output_def', 'backup_def'):
            path = def_report.get(key)
            if path and os.path.basename(path) in all_renames:
                def_report[key] = os.path.join(os.path.dirname(path), all_renames[os.path.basename(path)])
    return {'definitions': [{'source': source, 'output': target} for source, target in renames.items()],
            'references': references, 'renames': all_renames}
