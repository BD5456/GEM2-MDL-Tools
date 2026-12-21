"""Source-only inventory and staging choices for recoverable native exports."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_EXCLUDED = ContextVar('gem2_source_exclusions', default=())


def relink_source_folder(root, blend_filepath, recoveries):
    """Recover a moved project from its adjacent original entity resources."""
    from .export_files import filesystem_path
    source = root.get('gem2_vehicle_dir')
    filename = str(root.get('gem2_vehicle_mdl_file') or '')
    if not source or not filename or os.path.basename(filename) != filename or not blend_filepath:
        return source
    if os.path.isfile(filesystem_path(os.path.join(source, filename))):
        return source
    project = os.path.dirname(os.path.abspath(blend_filepath))
    candidates = (os.path.join(project, os.path.basename(os.path.normpath(source))), project)
    destination = next((folder for folder in candidates
                        if os.path.isfile(filesystem_path(os.path.join(folder, filename)))), None)
    if destination is None:
        return source
    old = os.path.normcase(os.path.realpath(source))

    def rebase(value):
        if not isinstance(value, str) or not value:
            return value
        path = os.path.normcase(os.path.realpath(value))
        try:
            if os.path.commonpath((old, path)) == old:
                return os.path.join(destination, os.path.relpath(path, old))
        except ValueError:
            pass
        return value

    members = [root]
    for obj in root.children_recursive:
        if obj.get('gem2_vehicle_root'):
            continue
        owner = obj.parent
        while owner is not None and owner is not root and not owner.get('gem2_vehicle_root'):
            owner = owner.parent
        if owner is root:
            members.append(obj)
    materials = {}
    for obj in members:
        for key in ('gem2_vehicle_dir', 'gem2_mdl_path', 'gem2_entity_def_path',
                    'gem2_ply_source', 'gem2_ply_material_mdl', 'gem2_vol_source'):
            if obj.get(key):
                obj[key] = rebase(obj[key])
        if obj.type == 'MESH':
            for slot in obj.material_slots:
                if slot.material is not None:
                    materials[slot.material.as_pointer()] = slot.material
    for material in materials.values():
        for key in ('gem2_mtl_source', 'gem2_ply_mtl_source'):
            if material.get(key):
                material[key] = rebase(material[key])
        if material.node_tree is not None:
            for node in material.node_tree.nodes:
                if node.type == 'TEX_IMAGE' and node.image is not None and node.image.filepath:
                    filepath = rebase(node.image.filepath)
                    if filepath != node.image.filepath:
                        node.image.filepath = filepath
    recoveries.append({'route_recovery': 'source_relinked', 'object': root.name + ' -> ' + destination,
                       'source_reference': source, 'output_reference': destination})
    return root.get('gem2_vehicle_dir')


@contextmanager
def source_scope(source, destination):
    source, destination = map(os.path.realpath, (source, destination))
    exclusions = _EXCLUDED.get()
    try:
        nested = (os.path.normcase(source) != os.path.normcase(destination)
                  and os.path.commonpath((source, destination)) == source)
    except ValueError:
        nested = False
    token = _EXCLUDED.set(exclusions + ((destination,) if nested else ()))
    try:
        yield
    finally:
        _EXCLUDED.reset(token)


def source_files(source, recoveries):
    from .export_files import file_map
    skipped = []
    files = file_map(os.path.realpath(source), skipped_links=skipped, excluded_roots=_EXCLUDED.get())
    for path in skipped:
        recoveries.append({'route_recovery': 'source_skipped', 'object': path})
    return files


def stage_parent(source, destination):
    """Keep os.replace on the destination volume, outside both overlapping trees."""
    source, destination = map(os.path.realpath, (source, destination))
    try:
        common = os.path.commonpath((source, destination))
    except ValueError:
        common = None
    overlap = common in (source, destination)
    return (os.path.dirname(common) if overlap else os.path.dirname(destination)), overlap


def selected_native_route(context, meshes):
    """Resolve moved sources before classification, then choose a usable writer.

    A shared, absent or opaque DEF identifies no single gameplay wrapper. Its
    native folder is still exportable without inventing or dropping behavior.
    Legacy Entity contracts retain their original dialect through that route.
    """
    from .native_binding_contract import model_root
    from .multipart_export import _native_entity_contract, resolve_shared_armature
    roots = {model_root(obj) for obj in meshes}
    recoveries = []
    for root in roots - {None}:
        relink_source_folder(root, context.blend_data.filepath, recoveries)
    armature = resolve_shared_armature(meshes)
    contract = _native_entity_contract(armature)
    root = next(iter(roots)) if len(roots) == 1 and None not in roots else None
    fallback = bool(root is not None and (not contract
        or contract.get('classification_error')
        or contract['root'] not in {'actor', 'game_entity', 'human', 'entity'}
        or (contract['root'] == 'entity' and contract['category'] != 'human'
            and not contract['plain_model'])))
    if fallback:
        recoveries.append({'route_recovery': 'native_folder', 'object': root.name})
    return root if fallback else None, contract, recoveries


def analyze_native_folder(context, root, record_limit, classification):
    """Preflight the same complete set of render members as folder recovery."""
    from .native_binding_contract import model_meshes, resolve_root_armature, mesh_bone
    from .native_grouped_export import analyze_groups
    from .vehicle_io import is_collision_volume
    meshes = [obj for obj in model_meshes(root) if not is_collision_volume(obj)]
    armature = resolve_root_armature(root)
    groups = {}
    for obj in meshes:
        groups.setdefault(mesh_bone(obj, armature), []).append(obj)
    return analyze_groups(context, meshes, record_limit, classification,
                          native_context=(root, armature, groups))


def selected_native_fallback(context, filepath, meshes, *, recoveries=(), **options):
    from .native_binding_contract import model_root
    from .multipart_export import resolve_export_destination
    from .vehicle_io import export_vehicle_folder, _primary_volumeview_map
    from .mdl_resources import read_resource_text, resource_read_path
    from .native_ply_layout import read_layout
    roots = {model_root(obj) for obj in meshes}
    if len(roots) != 1 or None in roots:
        raise RuntimeError('Native resource recovery needs one owning model')
    root = roots.pop()
    _entity, output, _mdl = resolve_export_destination(filepath)
    summary = {}
    export_vehicle_folder(output, root_obj=root, _summary=summary, _preserve_layout=True, **options)
    mdl = os.path.join(output, root['gem2_vehicle_mdl_file'])
    parts, seen = [], set()
    for bone, refs in _primary_volumeview_map(read_resource_text(mdl)).items():
        for reference in refs:
            if reference.casefold() in seen:
                continue
            seen.add(reference.casefold())
            path = resource_read_path(output, reference)
            with open(path, 'rb') as handle:
                data = read_layout(handle.read())
            parts.append({'filename': reference, 'path': path, 'bone': bone,
                          'records': data['count'], 'triangles': len(data['indices']) // 3})
    summary.update(parts=parts, total_records=sum(part['records'] for part in parts),
                   truncated_influence_vertices=0, mdl_path=mdl,
                   entity_name=os.path.splitext(os.path.basename(mdl))[0])
    summary.setdefault('export_recovery', []).extend(recoveries)
    if not any(row.get('route_recovery') == 'native_folder' for row in recoveries):
        summary['export_recovery'].append({'route_recovery': 'native_folder', 'object': root.name})
    return summary
