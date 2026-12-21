"""Complete actual MDL file references without mixing assets from other models.

Adapted from the contributor branch's resource-completion idea. References are
parsed as commands, and scene writers must identify the exact source file.
"""
import hashlib
import json
import os
import posixpath
import re
import shutil

from .export_files import (file_map, filesystem_path as _filesystem_path,
                           path_identity, relative_path, validate_destination)
from .engine_text import blocks, command
from .mdl_structure import bone_header, quoted_argument
from .texture_resources import (MATERIAL_TEXTURE_KEYS, TEXTURE_FORMATS,
                                texture_candidate_names, texture_family_member)


_FILE_KINDS = {'volumeview': '.ply', 'polyhedron': '.vol', 'file': '.anm'}
METADATA = '.gem2_export_assets.json'


def relative_reference(value):
    return relative_path(str(value))


def _nodes(text):
    def convert(block, parent=None):
        kind = command(block) if block['close'] == '}' else ''
        header = bone_header(text, block)
        argument = header[0] if header else quoted_argument(text, block)
        model_bone = bool(header and (parent is None or parent['model_bone']
                          or (parent['kind'] == 'skeleton' and parent['parent'] is None)))
        render_lod = kind == 'lodview' and (parent is None or parent['model_bone'])
        render_view = kind == 'volumeview' and (parent is None or parent['model_bone']
                                               or parent['render_lod'])
        collision = kind == 'polyhedron' and (parent is None or
                    (parent['kind'] == 'volume' and parent['parent'] is None))
        animation_sequence = (kind == 'sequence' and parent is not None
                              and parent['kind'] == 'animation'
                              and (parent['parent'] is None or parent['parent']['kind'] == 'skeleton'))
        animation_file = kind == 'file' and parent is not None and parent['animation_sequence']
        node = {'kind': kind, 'start': block['start'], 'end': block['end'], 'parent': parent,
                'lod': render_lod or bool(parent and parent['lod']), 'children': [],
                'reference': None, 'argument': argument, 'model_bone': model_bone,
                'render_lod': render_lod, 'animation_sequence': animation_sequence}
        if (render_view or collision or animation_file) and argument and argument.casefold().endswith(_FILE_KINDS[kind]):
            node['reference'] = argument
            _value, start, end = block['values'][1]
            node['reference_span'] = (start + 1, end - 1)
        node['children'] = [convert(child, node) for child in block['children']]
        return node

    return [convert(node) for node in blocks(text)]


def _flatten(nodes):
    for node in nodes:
        yield node
        yield from _flatten(node['children'])


def referenced_sidecar_names(text, *, include_engine=False, include_external=False):
    seen, names = set(), []
    for node in _flatten(_nodes(text)):
        if node['reference'] is None:
            continue
        from .mdl_resources import is_engine_reference, normalized_read_reference
        if is_engine_reference(node['reference']):
            if not include_engine:
                continue  # Preserve game-global references in MDL, not as output paths.
            value = normalized_read_reference(node['reference'])
        else:
            try:
                value = relative_reference(node['reference'])
            except ValueError:
                if not (include_external or include_engine):
                    continue  # Authored shared reads are localized by the writer.
                value = normalized_read_reference(node['reference'])
        if value.casefold() not in seen:
            seen.add(value.casefold())
            names.append(value)
    return names


def _primary_view(nodes):
    # MDL item order defines detail. A name such as body_lod0 is still the
    # primary view when it occupies the first item.
    for node in nodes:
        if node['kind'] == 'volumeview' and node['reference']:
            return node
        if node['kind'] in {'off', 'spriteview'}:
            return None
    return None


def retarget_render_views(text, bone_name, reference, cleanup=False, *, source_references=()):
    """Retarget one render family without retaining other merged primaries."""
    nodes = list(_flatten(_nodes(text)))

    def owner(node):
        current = node['parent']
        while current and current['kind'] != 'bone':
            current = current['parent']
        return current['argument'] if current else None

    views = [node for node in nodes if node['kind'] == 'volumeview'
             and node['reference'] and owner(node) == bone_name]
    from .mdl_resources import normalized_read_reference
    selected = {normalized_read_reference(value).casefold() for value in source_references if value}
    candidates = [node for node in views
                  if normalized_read_reference(node['reference']).casefold() in selected
                  and (not node['lod'] or _primary_view(node['parent']['children']) is node)]
    primary = (candidates[0] if candidates else
               next((node for node in views if not node['lod']), views[0] if views else None))
    if primary is None:
        raise RuntimeError('MDL mesh parent has no render view: ' + bone_name)
    # A merged primary cannot use one component's lower LOD: that component
    # omits the other selected parts. Keep the merged geometry as a direct view.
    combined = cleanup and len(candidates) > 1
    promoted = primary['parent'] if combined and primary['lod'] else None
    if promoted:
        edits = [(promoted['start'], promoted['end'],
                  '{VolumeView "' + relative_reference(reference) + '"}')]
    else:
        edits = [(*primary['reference_span'], relative_reference(reference))]
    if cleanup:
        # Other bones' LOD groups include a simultaneously visible primary,
        # just like direct views. Remove the group, not just its first item,
        # which would turn its next item into another visible primary.
        removed_groups = [node for node in nodes if node['render_lod']
                          and not (node['parent'] and node['parent']['lod'])
                          and node is not promoted
                          and (combined or owner(node) not in (None, bone_name) or
                               (owner(node) == bone_name and primary['lod']
                                and not node['start'] <= primary['start'] < node['end']))]
        edits.extend((node['start'], node['end'], '') for node in removed_groups)
        for node in nodes:
            if node['kind'] != 'volumeview' or not node['reference'] or node is primary:
                continue
            if node['lod'] or owner(node) is None:
                continue
            edits.append((node['start'], node['end'], ''))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def promote_bone_lod(text, bone_name):
    """Give an automatically split family a direct attachment on its bone.

    Source LOD records describe one unsplit PLY, not the new split family.
    Keep the primary and leave other bones and non-render blocks unchanged.
    """
    edits = []
    for node in _flatten(_nodes(text)):
        if (node['render_lod'] and node['parent']
                and node['parent']['kind'] == 'bone'
                and node['parent']['argument'] == bone_name):
            primary = _primary_view(node['children'])
            edits.append((node['start'], node['end'],
                          text[primary['start']:primary['end']] if primary else ''))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def lod_info(text):
    groups, files = [], []
    for node in _flatten(_nodes(text)):
        if not node['render_lod']:
            continue
        primary = _primary_view(node['children'])
        from .mdl_resources import normalized_read_reference
        names = [normalized_read_reference(view['reference']) for view in node['children']
                 if view['kind'] == 'volumeview' and view['reference'] and view is not primary]
        groups.append(names)
        files.extend(names)
    return {'had_lod': bool(groups), 'groups': len(groups), 'files': list(dict.fromkeys(files))}


def highest_detail_mdl(text, exported_ply_names=None):
    """Replace LOD groups by their primary view, avoiding duplicate direct views.

    Generic export supplies its generated PLY names to omit other source meshes.
    Complete-folder export retains the primary view belonging to every bone.
    """
    edits = []
    wanted = None if exported_ply_names is None else {name.casefold() for name in exported_ply_names}
    for node in _flatten(_nodes(text)):
        if not node['render_lod']:
            continue
        primary = _primary_view(node['children'])
        replacement = ''
        if primary:
            from .mdl_resources import normalized_read_reference
            reference = normalized_read_reference(primary['reference'])
            direct = {normalized_read_reference(child['reference']).casefold()
                      for child in node['parent']['children'] if child['kind'] == 'volumeview'
                      and child['reference']} if node['parent'] else set()
            # Existing direct views are already the bone's primary render
            # family. A LOD group containing only lower views is an alternative,
            # not another simultaneous mesh to promote beside that family.
            if not direct and (wanted is None or reference.casefold() in wanted):
                replacement = text[primary['start']:primary['end']]
        edits.append((node['start'], node['end'], replacement))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _inside(root, reference):
    target = os.path.realpath(os.path.join(root, relative_reference(reference)))
    base = os.path.realpath(root)
    if os.path.commonpath((os.path.normcase(base), os.path.normcase(target))) != os.path.normcase(base):
        raise ValueError('Entity reference leaves its source directory: ' + reference)
    return target


def _digest(path):
    with open(_filesystem_path(path), 'rb') as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def stage_referenced_sidecars(stage_dir, mdl_text, source_dir=None, scene_writers=None,
                              *, source_mdl=None):
    """Stage referenced files and local PLY material/texture dependencies.

    ``scene_writers`` maps canonical source paths to writers from the selected
    model's own hierarchy. No lookup by a global scene object's basename occurs.
    ``source_mdl`` authorizes only the same live, exact MDL-owned material
    fallback used at import; unrelated parents/MDLs are never searched.
    """
    copied, missing = [], []
    scene_writers = scene_writers or {}

    def copy(reference):
        reference = relative_reference(reference)
        dest = _inside(stage_dir, reference)
        if os.path.isfile(_filesystem_path(dest)):
            return dest
        source = _inside(source_dir, reference) if source_dir else None
        writer = scene_writers.get(os.path.normcase(source)) if source else None
        if writer is None and not (source and os.path.isfile(_filesystem_path(source))):
            if reference not in missing:
                missing.append(reference)
            return None
        os.makedirs(_filesystem_path(os.path.dirname(dest)), exist_ok=True)
        if writer is not None:
            writer(_filesystem_path(dest))
        else:
            shutil.copy2(_filesystem_path(source), _filesystem_path(dest))
        copied.append(reference)
        return dest

    for reference in referenced_sidecar_names(mdl_text):
        dest = copy(reference)
        if dest is None or not reference.casefold().endswith('.ply') or reference not in copied:
            continue
        from .native_ply_layout import read_layout
        with open(_filesystem_path(dest), 'rb') as handle:
            materials = read_layout(handle.read())['meshes']
        for mesh in materials:
            material = mesh['material']
            if not material:
                continue
            if not material.casefold().endswith('.mtl'):
                material += '.mtl'
            if source_dir and source_mdl:
                from .mdl_resources import resolve_ply_material_path
                path = resolve_ply_material_path(_inside(source_dir, reference), material, source_mdl)
                material = relative_reference(os.path.relpath(path, source_dir))
            else:
                material = relative_reference(os.path.join(os.path.dirname(reference), material))
            mtl = copy(material)
            if mtl is None:
                continue
            from .entity_resources import decode_def_bytes
            with open(_filesystem_path(mtl), 'rb') as handle:
                material_text = decode_def_bytes(handle.read())[0]
            for node in _flatten(_nodes(material_text)):
                if (node['kind'] not in MATERIAL_TEXTURE_KEYS | {'tex', 'texture'}
                        or not node['argument']):
                    continue
                try:
                    texture = relative_reference(os.path.join(os.path.dirname(material), node['argument']))
                except ValueError:
                    # Engine texture paths can refer to shared resources outside
                    # the entity. Preserve the MTL reference without copying there.
                    continue
                from .mtl_io import TEXTURE_EXTENSIONS
                candidates = texture_candidate_names(texture, TEXTURE_EXTENSIONS)
                found = next((name for name in candidates
                              if source_dir and os.path.isfile(
                                  _filesystem_path(_inside(source_dir, name)))), None)
                if found:
                    source_folder = os.path.dirname(_inside(source_dir, found))
                    for filename in sorted(os.listdir(source_folder), key=str.casefold):
                        member = os.path.join(os.path.dirname(found), filename).replace('\\', '/')
                        if (texture_family_member(found, member) and
                                os.path.isfile(_filesystem_path(_inside(source_dir, member)))):
                            copy(member)
                # Global engine texture references need not be local assets.
    return copied, missing


def validate_model_scene_bindings(meshes):
    """Verify native hierarchies whose resources ordinary export can write.

    Render selection alone is not the whole export: referenced collision and
    LOD resources are written from these roots too. Validate their contracts
    and resolve the imported armature ID, never its mutable display name.
    """
    from .native_binding_contract import MESH_KEY, ROOT_KEY, ROOT_ARMATURE_KEY, validate_root
    from .native_rig_contract import validate
    roots = set()
    for mesh in meshes:
        parent = mesh.parent
        while parent and not parent.get('gem2_vehicle_root'):
            parent = parent.parent
        if parent:
            roots.add(parent)
    bindings = {}
    for root in roots:
        # A material-only source locator on an authored model is not a native
        # MDL import. Do not invent skeleton provenance from that UI marker.
        if (not any(root.get(key) for key in (
                ROOT_KEY, ROOT_ARMATURE_KEY, 'gem2_vehicle_mdl_file', 'gem2_vehicle_armature'))
                and not any((obj.type == 'ARMATURE' and obj.get('gem2_mdl_path')) or obj.get(MESH_KEY)
                            or obj.get('gem2_ply_material_mdl') for obj in root.children)):
            bindings[root] = None
            continue
        # Ordinary export can add authored parts and unrelated files. Its
        # contract is the live MDL/DEF/references and imported child bindings,
        # not the complete source-directory inventory copied by folder export.
        arm = validate_root(root, verify_inventory=False, require_child_contracts=False)
        if arm is not None:
            validate(arm)
        bindings[root] = arm
    return bindings


def model_scene_writers(meshes):
    """Use only verified hierarchies containing the chosen render meshes."""
    from . import vehicle_io
    from .native_binding_contract import model_meshes
    writers = {}
    for root, arm in validate_model_scene_bindings(meshes).items():
        from .native_rig_contract import export_frames
        matrices = export_frames(arm)[0] if arm is not None else {}
        groups = {}
        for obj in model_meshes(root):
            source = obj.get('gem2_vol_source' if obj.get(vehicle_io.VOL_KEY) else 'gem2_ply_source')
            if source:
                groups.setdefault(os.path.normcase(os.path.realpath(source)), []).append(obj)
        for source, objects in groups.items():
            if source in writers:
                raise RuntimeError('Multiple selected hierarchies own source file: ' + source)
            writer = vehicle_io._export_part_vol if objects[0].get(vehicle_io.VOL_KEY) else vehicle_io._export_part_ply
            writers[source] = lambda dest, objs=objects, mats=matrices, fn=writer: fn(dest, objs, mats)
    return writers


def _load_metadata(directory):
    """Unrecognized, aliased or invalid records never authorize deletion."""
    try:
        validate_destination(directory, METADATA)
        with open(_filesystem_path(os.path.join(directory, METADATA)), encoding='utf-8') as handle:
            record = json.load(handle)
        if (not isinstance(record, dict) or type(record.get('version')) is not int
                or record['version'] != 1 or not isinstance(record.get('files'), dict)):
            return None
        files, identities = {}, {}
        for name, digest in record['files'].items():
            name = relative_reference(name)
            key = path_identity(name)
            if (key == METADATA.casefold() or not isinstance(digest, str)
                    or re.fullmatch('[0-9a-fA-F]{64}', digest) is None):
                return None
            digest = digest.lower()
            if key in identities:
                if files[identities[key]] != digest:
                    return None
                continue
            identities[key] = name
            files[name] = digest
        return {**record, 'files': files}
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _save_metadata(directory, record):
    validate_destination(directory, METADATA)
    with open(_filesystem_path(os.path.join(directory, METADATA)), 'w', encoding='utf-8') as handle:
        json.dump(record, handle, indent=2, sort_keys=True)


def write_metadata(stage_dir, copied=None, highest_detail_only=False):
    """Record actual generated files, or an explicit normalized subset.

    The root record is excluded from its own hash set. Empty records are not
    emitted; a previous valid record can be retired by the commit planner.
    """
    names = file_map(stage_dir, strict=True).values() if copied is None else copied
    canonical = {}
    for name in names:
        name = relative_reference(name)
        key = path_identity(name)
        if key != METADATA.casefold():
            canonical.setdefault(key, name)
    if not canonical:
        if _load_metadata(stage_dir) is not None:
            os.remove(_filesystem_path(os.path.join(stage_dir, METADATA)))
        return
    record = {'version': 1, 'highest_detail_only': bool(highest_detail_only),
              'files': {}}
    for name in sorted(canonical.values(), key=str.casefold):
        validate_destination(stage_dir, name)
        record['files'][name] = _digest(_inside(stage_dir, name))
    _save_metadata(stage_dir, record)


_DEPENDENCY_FORMATS = {'.mdl', '.def', '.mtl', '.ply', '.inc', '.set', '.ext'}
_TEXTURE_SUFFIXES = TEXTURE_FORMATS


def _local_reference(owner, value):
    """Resolve legal ../ only within this entity; never read external assets."""
    value = str(value).replace('\\', '/')
    if not value or value.startswith(('/', '$')) or ':' in value:
        return None
    candidate = posixpath.normpath(posixpath.join(posixpath.dirname(owner), value))
    try:
        return path_identity(candidate)
    except ValueError:
        return None


def _mdl_material_owners(available):
    """Index exact live logical MDL ownership in the effective output overlay."""
    from .entity_resources import decode_def_bytes
    from .mdl_structure import render_reference_map
    owners = {}
    for owner, (relative, path) in available.items():
        if posixpath.splitext(owner)[1] != '.mdl':
            continue
        try:
            with open(_filesystem_path(path), 'rb') as stream:
                references = render_reference_map(decode_def_bytes(stream.read())[0],
                                                   primary_only=False, validate_skeleton=False)
            directory = posixpath.dirname(owner)
            for values in references.values():
                for value in values:
                    key = _local_reference(relative, value)
                    if (key in available and posixpath.splitext(key)[1] == '.ply'
                            and (not directory or key.startswith(directory + '/'))):
                        owners.setdefault(key, set()).add(owner)
        except (OSError, ValueError, UnicodeError, KeyError, IndexError, TypeError):
            # Opaque retained MDLs already protect the full candidate set in
            # the cleanup walk; they cannot authorize a guessed root fallback.
            continue
    return owners


def _dependencies(relative, path, available, material_owners=None):
    """Local effective-output dependencies, ignoring comments/quoted syntax."""
    from .engine_text import blocks, command, walk
    from .entity_resources import decode_def_bytes
    extension = posixpath.splitext(relative)[1].casefold()
    if extension not in _DEPENDENCY_FORMATS:
        return set()
    with open(_filesystem_path(path), 'rb') as handle:
        raw = handle.read()
    references, folder_references, resolved = [], [], set()
    if extension == '.ply':
        from .native_ply_layout import read_layout
        for mesh in read_layout(raw)['meshes']:
            material = mesh['material']
            if material:
                material = material if material.casefold().endswith('.mtl') else material + '.mtl'
                references.append((material, False))
                if _local_reference(relative, material) not in available:
                    # Match import's local-before-owned-root contract without
                    # choosing a basename from an unrelated parent. Preserve
                    # all proven possible owners here: this is deletion safety,
                    # not authority to write through an ambiguous source model.
                    for owner in (material_owners or {}).get(path_identity(relative), ()):
                        key = _local_reference(owner, material)
                        directory = posixpath.dirname(owner)
                        if key in available and (not directory or key.startswith(directory + '/')):
                            resolved.add(key)
    else:
        nodes = list(walk(blocks(decode_def_bytes(raw)[0])))
        structure_places = {id(child) for node in nodes
                            if command(node) == 'extender' and len(node['values']) >= 2
                            and node['values'][1][0].casefold() == 'structure'
                            for child in walk(node['children']) if command(child) == 'place'}
        for node in nodes:
            kind = command(node)
            values = [entry[0] for entry in node['values'][1:]]
            if not values:
                continue
            value = values[0]
            if kind in {'volumeview', 'polyhedron', 'extension', 'include'}:
                references.append((value, False))
            elif kind == 'file' and value.casefold().endswith('.anm'):
                references.append((value, False))
            elif kind == 'sequence':
                explicit = any(command(child) == 'file' for child in node['children'])
                if not explicit:
                    references.append((value + '.anm', False))
            elif id(node) in structure_places and extension == '.def' and len(values) >= 2:
                # {place "locator bone" "child entity"}, not Weaponry.place.
                child = values[1]
                references.append((child if child.casefold().endswith('.def')
                                   else child + '.def', False))
                folder_references.append(child)
            elif extension == '.mtl' and kind in MATERIAL_TEXTURE_KEYS | {'tex', 'texture'}:
                references.append((value, True))
    result = resolved
    for value in folder_references:
        key = _local_reference(relative, value)
        if key is not None:
            # A placed subentity is a folder contract; its DEF can have a
            # different basename and contain opaque state/script resources.
            result.update(name for name in available if name.startswith(key + '/'))
    for value, is_texture in references:
        key = _local_reference(relative, value)
        if key is None:
            continue
        if key in available:
            result.add(key)
        if is_texture:
            # Protect every locally available format alternative; material
            # lookup priority can vary between the two engine generations.
            # The base and #variants form one native resource contract too.
            result.update(name for name in available
                          if texture_family_member(key, name))
    return result


def _asset_cleanup_plan(output_dir, stage_dir):
    old = _load_metadata(output_dir)
    result = {'stale': set(), 'retained': [], 'old': old}
    if old is None:
        return result
    skipped_links = []
    output = file_map(output_dir, skipped_links=skipped_links)
    stage = file_map(stage_dir, strict=True)
    tracked = {path_identity(name): (name, digest) for name, digest in old['files'].items()}
    absent = {key for key in tracked if key in output and key not in stage}
    candidates = set()
    for key in absent:
        try:
            if _digest(os.path.join(output_dir, output[key])) == tracked[key][1]:
                candidates.add(key)
        except OSError:
            pass  # An unreadable or user-modified file is never obsolete.
    available = {key: (name, os.path.join(output_dir, name)) for key, name in output.items()}
    # A staged replacement is the file that will survive, not its old version.
    available.update((key, (name, os.path.join(stage_dir, name))) for key, name in stage.items())
    protected, visited = set(), set()
    pending = list(set(available) - candidates - {METADATA.casefold()})
    if skipped_links:
        # Uninspected linked resources might depend on local owned files. Do
        # not follow them out of scope, nor delete potentially needed assets.
        protected.update(candidates)
    if candidates:
        material_owners = _mdl_material_owners(available)
        while pending:
            key = pending.pop()
            if key in visited:
                continue
            visited.add(key)
            name, path = available[key]
            try:
                dependencies = _dependencies(name, path, available, material_owners)
            except (OSError, ValueError, UnicodeError, KeyError, IndexError, TypeError):
                # Bound the fallback by what the format can reference. An
                # opaque PLY can need materials/textures, not sibling PLYs or
                # MDLs. An opaque MTL can need textures. MDL/DEF/script failure
                # still protects the entire entity's obsolete dependency set.
                extension = posixpath.splitext(name)[1].casefold()
                if extension in {'.ply', '.mtl'}:
                    kinds = _TEXTURE_SUFFIXES | ({'.mtl'} if extension == '.ply' else set())
                    uncertain = {entry for entry in candidates if posixpath.splitext(entry)[1] in kinds}
                    protected.update(uncertain)
                    pending.extend(uncertain - visited)
                    continue
                protected.update(candidates)
                break
            protected.update(dependencies & candidates)
            pending.extend(dependencies - visited)
    removable = candidates - protected
    result['stale'] = {output[key] for key in removable}
    result['retained'] = sorted((output[key] for key in absent - removable), key=str.casefold)
    if METADATA.casefold() not in stage and not result['retained']:
        result['stale'].add(METADATA)
    return result


def stale_owned_assets(output_dir, stage_dir):
    """Remove only unchanged owned assets unused by the effective output."""
    return _asset_cleanup_plan(output_dir, stage_dir)['stale']


def prepare_asset_commit(output_dir, stage_dir):
    """Plan cleanup and carry protected ownership into the staged transaction.

    Keep the OLD digest of edited files. Re-hashing them would incorrectly
    adopt the user's edit and authorize deleting it during a later export.
    """
    plan = _asset_cleanup_plan(output_dir, stage_dir)
    staged = _load_metadata(stage_dir)
    if staged is not None and plan['old'] is not None and plan['retained']:
        old_files = {path_identity(name): digest for name, digest in plan['old']['files'].items()}
        existing = {path_identity(name) for name in staged['files']}
        for name in plan['retained']:
            key = path_identity(name)
            if key not in existing:
                staged['files'][name] = old_files[key]
        _save_metadata(stage_dir, staged)
    return {'stale': plan['stale'], 'retained': plan['retained']}
