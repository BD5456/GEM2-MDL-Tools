"""Stage independent native models together, then commit one consistent batch."""
from contextlib import ExitStack
import json
import os
import shutil
import tempfile


def export_models(directory, roots, *, summary=None, **options):
    from .authored_animation import output_scope
    from .export_files import filesystem_path
    from .export_options import rebase_output_paths
    from .multipart_export import _ascii_component, _commit_staged_files
    from .native_export_recovery import source_scope
    from .sidecar_files import prepare_asset_commit
    from .vehicle_io import FOLDER_KEY, _vehicle_entity_name, export_vehicle_folder
    from .mdl_resources import read_resource_text, resource_read_path
    from .native_ply_layout import read_layout
    from .vehicle_io import _primary_volumeview_map
    directory = os.path.abspath(directory)
    parent = os.path.dirname(directory)
    sources = {os.path.realpath(root.get(FOLDER_KEY, '')) for root in roots if root.get(FOLDER_KEY)}
    for source in sources:
        while True:
            try:
                inside = os.path.commonpath((os.path.normcase(parent), os.path.normcase(source))) == os.path.normcase(source)
            except ValueError:
                inside = False
            if not inside:
                break
            parent = os.path.dirname(parent)
    os.makedirs(filesystem_path(parent), exist_ok=True)
    children, recoveries, reserved, stale = [], [], set(), set()
    with ExitStack() as scopes:
        for source in sources:
            scopes.enter_context(source_scope(source, directory))
        stage_path = scopes.enter_context(tempfile.TemporaryDirectory(
            prefix='.vehicle_batch_', dir=filesystem_path(parent, force=True)))
        stage = os.path.join(parent, os.path.basename(stage_path))
        jobs = []
        for root in roots:
            source = root.get(FOLDER_KEY, '')
            mdl = os.path.join(source, root.get('gem2_vehicle_mdl_file', ''))
            try:
                name = _vehicle_entity_name(root, source, mdl)
            except (ValueError, RuntimeError, OSError):
                name = os.path.splitext(os.path.basename(mdl))[0] or root.name
            if options.get('test_copy'):
                from .native_test_copy import test_name
                name = test_name(name)
            stem = _ascii_component(name, 'model', max_length=48)
            slug, index = stem, 2
            while slug.casefold() in reserved:
                slug, index = stem + '_' + str(index), index + 1
            reserved.add(slug.casefold())
            target, final = os.path.join(stage, slug), os.path.join(directory, slug)
            jobs.append((root, mdl, slug, target, final))
        # The chosen batch parent may itself be a source folder. Exclude all
        # actual child destinations before scanning any source on re-export.
        for source in sources:
            for _root, _mdl, _slug, _target, final in jobs:
                scopes.enter_context(source_scope(source, final))
        for root, mdl, slug, target, final in jobs:
            child = {}
            try:
                with output_scope(target, final):
                    export_vehicle_folder(target, root_obj=root, _staging=True,
                        _preserve_layout=True, _summary=child, **options)
                from .native_binding_contract import validate_root
                rig = validate_root(root)
                if rig is not None:
                    from .native_rig_contract import validate
                    validate(rig)
                # Decode staged output before committing. A statistics/report
                # failure must not turn a completed write into a reported error.
                staged_mdl = child.get('mdl_path') or os.path.join(target, os.path.basename(mdl))
                child_parts, seen = [], set()
                for bone, references in _primary_volumeview_map(read_resource_text(staged_mdl)).items():
                    for reference in references:
                        if reference.casefold() in seen:
                            continue
                        seen.add(reference.casefold())
                        path = resource_read_path(target, reference)
                        with open(filesystem_path(path), 'rb') as handle:
                            layout = read_layout(handle.read())
                        relative = os.path.relpath(path, target)
                        child_parts.append({'filename': os.path.join(slug, relative),
                            'path': os.path.join(final, relative), 'bone': bone,
                            'records': layout['count'], 'triangles': len(layout['indices']) // 3})
                child['mdl_path'] = staged_mdl
                child['parts'] = child_parts
                child['total_records'] = sum(part['records'] for part in child_parts)
                cleanup = prepare_asset_commit(final, target)
                stale.update((slug + '/' + name.replace('\\', '/')).casefold() for name in cleanup['stale'])
                child['retained_output_files'] = cleanup['retained']
                child['source_model'] = root.name
                children.append((root, child, target, final))
            except (ValueError, RuntimeError, OSError) as error:
                # Only this disposable model's partial staging tree is removed.
                if os.path.isdir(filesystem_path(target)):
                    shutil.rmtree(filesystem_path(target))
                recoveries.append({'route_recovery': 'model_skipped', 'object': root.name + ': ' + str(error)})
        if not children:
            raise RuntimeError('No model could be exported: ' + '; '.join(row['object'] for row in recoveries))
        _commit_staged_files(stage, directory, lambda relative: relative.replace('\\', '/').casefold() in stale)
        for root, child, target, final in children:
            rebase_output_paths(child, target, final)
            child['output_dir'] = final
            root['gem2_vehicle_last_export_assets'] = json.dumps(child)
    recoveries.append({'route_recovery': 'root_batch',
                       'object': ', '.join(root.name for root, *_rest in children)})
    result = {'output_dir': directory, 'children': [child for _root, child, *_rest in children],
              'export_recovery': recoveries, 'parts': [], 'total_records': 0,
              'truncated_influence_vertices': 0, 'entity_name': os.path.basename(directory)}
    # Keep the ordinary model-export operator's result contract usable as well.
    for root, child, _target, final in children:
        result.setdefault('mdl_path', child['mdl_path'])
        result['parts'].extend(child['parts'])
        prefix = os.path.relpath(final, directory)
        for key in ('missing_sidecars', 'retained_output_files'):
            result.setdefault(key, []).extend(prefix + '/' + name for name in child.get(key, []))
    result['total_records'] = sum(part['records'] for part in result['parts'])
    if summary is not None:
        summary.update(result)
    return directory
