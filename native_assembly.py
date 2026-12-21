"""Native construction ownership, distinct from vehicle/gameplay categories.

The legacy ``gem2_vehicle_*`` keys describe the lossless per-file importer.
Assemblies reuse that writer. External and overlapping/repeated entities get
independent in-package folders so normal per-instance edits remain exportable.
"""
import json
import os

from .i18n import _
from .export_files import filesystem_path

ASSEMBLY_KEY = 'gem2_native_assembly'
PARTS_KEY = 'gem2_native_assembly_parts'
OWNER_KEY = 'gem2_native_assembly_owner'
SLOT_KEY = 'gem2_native_assembly_slot'
HOME_KEY = 'gem2_native_assembly_home'


class _ChildPlan(tuple):
    """Keep the existing (root, output-directory) API with an export-only slot."""
    def __new__(cls, child, relative, slot, entry=None, recorded=False):
        item = super().__new__(cls, (child, relative))
        item.slot, item.entry, item.recorded = slot, entry, recorded
        return item


class _Children(list):
    def __init__(self, entries=()):
        super().__init__()
        self.entries = list(entries)
        # Deleted instances still own their old source folders. Copying those
        # as ordinary sidecars would resurrect them in the exported package.
        self.managed_sources = [entry['directory'] for entry in self.entries]


def _slot(instance):
    return instance.slot if isinstance(instance, _ChildPlan) else int(instance[0][SLOT_KEY])


def mark_assembly(root, plan, children):
    from .vehicle_io import FOLDER_KEY
    root[ASSEMBLY_KEY] = True
    root['gem2_vehicle_root'] = True
    root[FOLDER_KEY] = plan['directory']
    if plan.get('mdl_path'):
        root['gem2_vehicle_mdl_file'] = os.path.basename(plan['mdl_path'])
    parts = []
    for slot, instance in enumerate(children):
        child, directory = instance[:2]
        placement = instance[2] if len(instance) > 2 else {}
        child[OWNER_KEY] = root
        child[SLOT_KEY] = slot
        child[HOME_KEY] = json.dumps([list(row) for row in child.matrix_local])
        parts.append({'slot': slot, 'directory': os.path.abspath(directory), **placement})
    root[PARTS_KEY] = json.dumps({'version': 2, 'parts': parts})


def assembly_ancestor(obj):
    """The complete-folder route selects the outermost owning construction."""
    result = None
    while obj is not None:
        if obj.get(ASSEMBLY_KEY):
            result = obj
        obj = obj.parent
    return result


def validated_children(root):
    """Plan the live child roots; the import record only maps original places."""
    if not root.get(ASSEMBLY_KEY):
        return []
    from .vehicle_io import FOLDER_KEY
    try:
        record = json.loads(root[PARTS_KEY])
        if record.get('version') not in (1, 2) or not isinstance(record.get('parts'), list):
            raise ValueError('invalid ownership record')
        actual = [child for child in root.children
                  if child.get('gem2_vehicle_root') and child.get(FOLDER_KEY)]
        directory = os.path.normcase(os.path.realpath(root[FOLDER_KEY]))
        result = _Children(record['parts'])
        remaining = list(actual)
        jobs = []
        for entry in record['parts']:
            source = os.path.normcase(os.path.realpath(entry['directory']))
            child = next((child for child in remaining
                          if child.get(OWNER_KEY) == root
                          and child.get(SLOT_KEY) == entry['slot']
                          and os.path.normcase(os.path.realpath(child[FOLDER_KEY])) == source), None)
            if child is not None:
                remaining.remove(child)
                jobs.append((child, int(entry['slot']), entry, True))
        next_slot = max((int(entry['slot']) for entry in record['parts']), default=-1) + 1
        for child in remaining:
            # A duplicated imported subtree retains its original home matrix;
            # use that place as its coordinate frame, but allocate a new slot.
            source = os.path.normcase(os.path.realpath(child[FOLDER_KEY]))
            entry = next((entry for entry in record['parts']
                          if child.get(SLOT_KEY) == entry['slot']
                          and os.path.normcase(os.path.realpath(entry['directory'])) == source), None)
            jobs.append((child, next_slot, entry, False))
            next_slot += 1
        allocated = []
        prefix, suffix = '_gem2_parts', 1
        while os.path.lexists(filesystem_path(os.path.join(root[FOLDER_KEY], prefix))):
            suffix += 1
            prefix = '_gem2_parts_' + str(suffix)
        for child, slot, entry, recorded in jobs:
            source = os.path.normcase(os.path.realpath(child[FOLDER_KEY]))
            result.managed_sources.append(child[FOLDER_KEY])
            validated_children(child)
            try:
                inside = os.path.commonpath((directory, source)) == directory
            except ValueError:
                inside = False  # Explicit references on another drive are valid.
            relative = (os.path.relpath(child[FOLDER_KEY], root[FOLDER_KEY])
                        if inside and recorded else None)
            candidate = relative.replace('\\', '/').casefold() if relative else None
            overlap = candidate is not None and any(
                candidate == old or candidate.startswith(old + '/') or old.startswith(candidate + '/')
                for old in allocated)
            if relative is None or overlap:
                # Keep the leaf entity name: GEM expects its conventional DEF
                # and MDL names there. Only the containing namespace is new.
                relative = os.path.join(prefix, 'i%04d' % slot,
                                        os.path.basename(os.path.normpath(child[FOLDER_KEY])))
            allocated.append(relative.replace('\\', '/').casefold())
            result.append(_ChildPlan(child, relative, slot, entry, recorded))
        return result
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise RuntimeError(_('export_assets.err.assembly_changed')) from error


def directory_is_managed(path, children):
    from .vehicle_io import FOLDER_KEY
    candidate = os.path.normcase(os.path.realpath(path))
    sources = (children.managed_sources if isinstance(children, _Children)
               else [child[FOLDER_KEY] for child, _relative in children])
    for source in sources:
        source = os.path.normcase(os.path.realpath(source))
        try:
            if os.path.commonpath((source, candidate)) == source:
                return True
        except ValueError:
            pass
    return False


def export_children(output_dir, children, target_game, highest_only, fix_headgear, progress=None,
                    *, package_source_dir=None, package_stage_dir=None, resource_allocation=None):
    """Write every instance without shared-file edit conflicts or external IO."""
    from .vehicle_io import FOLDER_KEY, export_vehicle_folder
    reports = []
    for instance in children:
        child, relative = instance
        destination = os.path.join(output_dir, relative)
        source = child[FOLDER_KEY]
        isolated = not package_relationship_matches(source, destination,
                                                   package_source_dir, package_stage_dir)
        summary = {}
        export_vehicle_folder(destination, root_obj=child, target_game=target_game,
                              export_highest_lod_only=highest_only,
                              export_fix_headgear_root=fix_headgear, _staging=True,
                              _summary=summary, _preserve_layout=True,
                              _package_source_dir=source if isolated else package_source_dir,
                              _package_stage_dir=destination if isolated else package_stage_dir,
                              _resource_allocation=None if isolated else resource_allocation)
        reports.append({'directory': relative.replace('\\', '/'),
                        'slot': _slot(instance), 'isolated_package': isolated, **summary})
    return reports


def package_relationship_matches(source, destination, package_source, package_stage):
    if not package_source or not package_stage:
        return False
    source, destination, package_source, package_stage = (
        os.path.normcase(os.path.realpath(path))
        for path in (source, destination, package_source, package_stage))
    try:
        return (os.path.commonpath((source, package_source)) == package_source
                and os.path.commonpath((destination, package_stage)) == package_stage
                and os.path.relpath(source, package_source)
                == os.path.relpath(destination, package_stage))
    except ValueError:
        return False


def shared_package_parts(children, reports):
    """Do not mix independent instance materials into the parent's MTL donors."""
    by_slot = {row['slot']: row for row in reports}
    result = []
    for instance in children:
        child, _relative = instance
        report = by_slot[_slot(instance)]
        if report.get('isolated_package'):
            continue
        result.extend(obj for obj in child.children
                      if obj.type == 'MESH' and obj.get('gem2_vehicle_ply_file'))
        result.extend(shared_package_parts(validated_children(child), report.get('children') or []))
    return result


def rewrite_placements(output_dir, root, children, reports):
    """Serialize live places and edited transforms without altering shared bones."""
    if not root.get(ASSEMBLY_KEY):
        return []
    from mathutils import Matrix
    from .engine_text import blocks, command, walk
    from .entity_resources import find_source_entity_def
    from .mdl_resources import read_resource_document, resource_read_path, normalized_read_reference
    from .multipart_import import _structure_placements, _bone_world_matrices
    from .mdl_structure import bone_header
    from .mdl_transform_contract import number
    from .vehicle_io import (FOLDER_KEY, MATRIX_EPS, _matrix_delta, DISPLAY_MATRIX_KEY,
                             _is_gem_basis_y_mirror, _DISPLAY_UNMIRROR)
    source_dir = root[FOLDER_KEY]
    mdl = root.get('gem2_vehicle_mdl_file')
    mdl_path = os.path.join(source_dir, mdl) if mdl else None
    definition = find_source_entity_def(source_dir, mdl_path, for_import=True,
        definition=root.get('gem2_entity_def_path')) if mdl_path else None
    if not definition:
        return []
    destination = os.path.join(output_dir, os.path.basename(definition))
    if not os.path.isfile(filesystem_path(destination)):
        return []
    text, encoding = read_resource_document(destination)
    definition_nodes = blocks(text)
    structures = [node for node in walk(definition_nodes)
                  if command(node) == 'extender' and len(node['values']) > 1
                  and node['values'][1][0].casefold() == 'structure']
    places = [child for node in structures for child in node['children']
              if command(child) == 'place' and len(child['values']) >= 3]
    source_places = _structure_placements(source_dir, mdl_path, def_path=definition)
    entries = (children.entries if isinstance(children, _Children)
               else json.loads(root[PARTS_KEY])['parts'])
    outputs = {row['slot']: row['directory'] for row in reports}
    live = {_slot(instance): instance for instance in children
            if not isinstance(instance, _ChildPlan) or instance.recorded}
    used, edits, changes, new_places = set(), [], [], []
    exported_mdl = os.path.join(output_dir, mdl) if mdl else None
    mdl_text, mdl_encoding = (read_resource_document(exported_mdl)
                              if exported_mdl else ('', None))
    mdl_nodes = blocks(mdl_text) if mdl_text else []
    bone_nodes = {}
    for node in walk(mdl_nodes):
        header = bone_header(mdl_text, node)
        if header:
            bone_nodes.setdefault(header[0].casefold(), node)
    worlds = _bone_world_matrices(exported_mdl) if exported_mdl else {}
    mdl_insertions = {}
    names = set(bone_nodes)

    def locator(instance, original_bone):
        from .native_binding_contract import resolve_root_armature
        from .native_rig_contract import live_bone_name
        original_bone = live_bone_name(resolve_root_armature(root), original_bone)
        child, _relative = instance
        original = worlds.get(str(original_bone).casefold(), Matrix.Identity(4))
        home_raw = child.get(HOME_KEY)
        if home_raw and isinstance(instance, _ChildPlan) and instance.entry:
            world = child.matrix_local @ Matrix(json.loads(home_raw)).inverted() @ original
        else:
            # Native folder import supplies this root's own coordinate frame.
            # Its display matrix also participates in assembly parenting; it
            # must not be mistaken for an authored placement on re-import.
            base_raw = child.get(DISPLAY_MATRIX_KEY)
            child_mdl = child.get('gem2_vehicle_mdl_file')
            child_worlds = (_bone_world_matrices(os.path.join(child[FOLDER_KEY], child_mdl))
                            if child_mdl else {})
            base = (Matrix(json.loads(base_raw)) if base_raw else _DISPLAY_UNMIRROR.copy()
                    if _is_gem_basis_y_mirror(child_worlds) else Matrix.Identity(4))
            world = child.matrix_local @ base.inverted()
        parent = str(original_bone).casefold()
        if parent not in bone_nodes:
            parent = 'basis' if 'basis' in bone_nodes else ''
        local = worlds[parent].inverted() @ world if parent in worlds else world
        name = 'gem2_place_%04d' % _slot(instance)
        suffix = 1
        while name.casefold() in names:
            suffix += 1
            name = 'gem2_place_%04d_%d' % (_slot(instance), suffix)
        names.add(name.casefold())
        values = ' '.join(number(value) for row in local.transposed() for value in row[:3])
        bone = '\n{bone "' + name + '" {Matrix34 ' + values + '}}\n'
        node = bone_nodes.get(parent)
        if node is None:
            node = next(node for node in walk(mdl_nodes) if command(node) == 'skeleton')
        mdl_insertions.setdefault(node['end'] - 1, []).append(bone)
        return name

    def edited(instance):
        child = instance[0]
        home = child.get(HOME_KEY)
        return bool(home and _matrix_delta(child.matrix_local, Matrix(json.loads(home))) > MATRIX_EPS)

    for entry in entries:
        index = entry.get('place_index')
        if index is None:
            # Older .blend files retain source directories and slot order, but
            # not command spans. Recover the corresponding authored place.
            source = os.path.normcase(os.path.realpath(entry['directory']))
            for candidate, (_bone, reference) in enumerate(source_places):
                if candidate in used:
                    continue
                resolved = resource_read_path(source_dir, reference)
                if os.path.normcase(os.path.realpath(resolved)) == source:
                    index = candidate
                    break
        if index is None or index >= len(places) or index in used:
            continue  # Folder-discovered children may not have had a DEF place.
        used.add(index)
        place = places[index]
        original, start, end = place['values'][2]
        instance = live.get(int(entry['slot']))
        if instance is None:
            edits.append((place['start'], place['end'], ''))
            changes.append({'source_reference': original, 'removed': True,
                            'bone': place['values'][1][0]})
            continue
        relative = outputs[_slot(instance)]
        bone = place['values'][1][0]
        if edited(instance):
            bone = locator(instance, bone)
            _old, bone_start, bone_end = place['values'][1]
            edits.append((bone_start, bone_end, '"' + bone + '"'))
        if normalized_read_reference(original) != normalized_read_reference(relative):
            edits.append((start, end, '"' + relative + '"'))
        if edited(instance) or normalized_read_reference(original) != normalized_read_reference(relative):
            changes.append({'source_reference': original, 'output_reference': relative, 'bone': bone})
        live.pop(int(entry['slot']))
    # Remaining recorded roots came from folder discovery; new roots include
    # ordinary duplication/import. Every one receives an independent locator.
    added = list(live.values()) + [instance for instance in children
                                  if isinstance(instance, _ChildPlan) and not instance.recorded]
    for instance in added:
        entry = instance.entry if isinstance(instance, _ChildPlan) else None
        bone = locator(instance, (entry or {}).get('bone', ''))
        relative = outputs[_slot(instance)]
        new_places.append('\n{place "' + bone + '" "' + relative + '"}')
        changes.append({'output_reference': relative, 'bone': bone, 'added': True})
    if new_places:
        value = ''.join(new_places) + '\n'
        if structures:
            edits.append((structures[0]['end'] - 1, structures[0]['end'] - 1, value))
        else:
            entity = next(node for node in definition_nodes
                          if command(node) in {'actor', 'game_entity', 'human', 'entity'})
            edits.append((entity['end'] - 1, entity['end'] - 1,
                          '\n{extender "structure"' + value + '}\n'))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    if edits:
        with open(filesystem_path(destination), 'wb') as handle:
            handle.write(text.encode(encoding))
    for offset, bones in sorted(mdl_insertions.items(), reverse=True):
        mdl_text = mdl_text[:offset] + ''.join(bones) + mdl_text[offset:]
    if mdl_insertions:
        with open(filesystem_path(exported_mdl), 'wb') as handle:
            handle.write(mdl_text.encode(mdl_encoding))
    return changes


def finalize_child_metadata(output_dir, reports, highest_only):
    """Hash final shared MTL bindings, deepest children first, after texture IO."""
    from .sidecar_files import write_metadata
    written = set()

    def update(directory, children):
        for report in children:
            destination = os.path.join(directory, report['directory'])
            update(destination, report.get('children') or [])
            key = os.path.normcase(os.path.realpath(destination))
            if key not in written:
                write_metadata(destination, None, highest_only)
                written.add(key)

    update(output_dir, reports)
