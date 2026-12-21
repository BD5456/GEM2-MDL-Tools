"""Resolve current native bindings while retaining imported precision caches.

Source paths and scene membership are live export inputs. Saved hashes and
display flags are not permissions to edit or export an imported resource.
"""
import hashlib
import json
import os

from .i18n import _
from .export_files import filesystem_path
from .mdl_transform_contract import pack_snapshot, unpack_snapshot


MESH_KEY = 'gem2_native_binding_contract'
ARMATURE_KEY = 'gem2_native_binding_armature'
TRACK_SIDE = 'gem2_generated_track_side'
ROOT_KEY = 'gem2_native_folder_contract'
ROOT_ARMATURE_KEY = 'gem2_native_folder_armature'
_SOURCE_EXTENSIONS = {'.mdl', '.def', '.ply', '.vol'}
_MODIFIER_FIELDS = ('use_vertex_groups', 'use_bone_envelopes', 'use_deform_preserve_volume',
                    'use_multi_modifier', 'vertex_group', 'invert_vertex_group')


def canonical_path(path):
    if not isinstance(path, str):
        raise ValueError('Invalid native source path')
    return os.path.normcase(os.path.realpath(path)) if path else ''


def file_identity(path):
    path = canonical_path(path)
    digest = hashlib.sha256()
    with open(filesystem_path(path), 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': path, 'sha256': digest.hexdigest()}


def definition_identity(directory):
    # Do not require classification here: opaque/malformed native DEFs are
    # still valid inputs for lossless folder copying. The set matters too;
    # adding a competing DEF must not change ordinary export's entity choice.
    with os.scandir(directory) as entries:
        paths = sorted(entry.path for entry in entries if entry.is_file()
                       and entry.name.lower().endswith('.def'))
    return {os.path.basename(path).casefold(): file_identity(path) for path in paths}


def reference_identity(mdl_path, text):
    from .sidecar_files import referenced_sidecar_names
    from .mdl_resources import is_engine_reference, engine_reference_path, resource_read_path
    directory = os.path.dirname(os.path.abspath(mdl_path))
    result = {}
    for reference in referenced_sidecar_names(text, include_engine=True):
        if is_engine_reference(reference):
            resolved = engine_reference_path(directory, reference)
            result[reference.casefold()] = (file_identity(resolved)
                if resolved and os.path.isfile(filesystem_path(resolved))
                else {'path': reference, 'sha256': None, 'engine_resource': True})
            continue
        path = canonical_path(resource_read_path(directory, reference))
        # Import can still display a resource with missing lower LOD/collision
        # sidecars. Keep the absence in its contract, not an invented file.
        result[reference.casefold()] = (file_identity(path) if os.path.isfile(filesystem_path(path))
                                       else {'path': path, 'sha256': None})
    return result


def _source_inventory(directory):
    result = {}
    for parent, _dirs, files in os.walk(directory):
        for filename in sorted(files):
            if os.path.splitext(filename)[1].lower() in _SOURCE_EXTENSIONS:
                path = os.path.join(parent, filename)
                key = os.path.relpath(path, directory).replace('\\', '/').casefold()
                if key in result:
                    raise ValueError('Ambiguous native source identity: ' + key)
                result[key] = file_identity(path)
    return result


def _relative(value):
    if not isinstance(value, str):
        raise ValueError('Invalid native relative reference')
    return value.replace('\\', '/').casefold()


def mesh_bone(obj, armature=None):
    """Read the live rigid attachment from its ordinary single-bone weights."""
    from .native_rig_contract import live_bone_name
    from .vehicle_io import BONE_KEY, RIGID_MOD_KEY
    armature = armature or obj.get(ARMATURE_KEY) or obj.get('gem2_ply_armature')
    name = live_bone_name(armature, obj.get(BONE_KEY,
                          (armature or {}).get('gem2_mesh_parent', '')))
    # A TextureScroller targets a render view. Its suspension weights can
    # legitimately all belong to a different bone.
    if obj.get(TRACK_SIDE) and armature and name in armature.data.bones:
        return name
    authored = not obj.get(MESH_KEY) and not obj.get('gem2_vehicle_ply_file')
    if (armature is not None and obj.parent_type == 'BONE' and obj.parent is armature
            and obj.parent_bone in armature.data.bones):
        return obj.parent_bone
    if armature is not None and (obj.get(RIGID_MOD_KEY) or authored):
        used = {index for polygon in obj.data.polygons for index in polygon.vertices}
        weights = [{obj.vertex_groups[entry.group].name
                    for entry in obj.data.vertices[index].groups
                    if entry.weight > 1e-6 and obj.vertex_groups[entry.group].name in armature.data.bones}
                   for index in used]
        if obj.get(RIGID_MOD_KEY):
            weights = [value for value in weights if value]
        if weights and len(weights[0]) == 1 and all(value == weights[0] for value in weights):
            return next(iter(weights[0]))
    if armature is not None and name and name not in armature.data.bones:
        return _fallback_mesh_bone(obj, armature, name)
    return name


def _fallback_mesh_bone(obj, armature, name):
    """Use the nearest shared source ancestor, then the live target root.

    A copied rigid part can retain the deleted donor's preview group. Its
    scene geometry is still usable; never add donor bones to the target rig.
    """
    from .native_rig_contract import live_bone_name
    source = obj.get('gem2_ply_material_mdl')
    if source and os.path.isfile(filesystem_path(source)):
        from .mdl_io import flatten_bones, parse_mdl
        from .mdl_resources import read_resource_text
        try:
            parents = flatten_bones(parse_mdl(read_resource_text(source))[0])
        except (OSError, ValueError):
            parents = {}
        visited = set()
        while name and name not in visited:
            visited.add(name)
            name = parents.get(name, {}).get('parent', '')
            if not name:
                break
            current = live_bone_name(armature, name)
            if current in armature.data.bones:
                return current
    # gem2_mesh_parent is the last imported view owner, not necessarily a
    # model root (on vehicles it can be a wheel). Do not use it as a fallback.
    return next((bone.name for bone in armature.data.bones if bone.parent is None), '')


def foreign_render_part(obj, root=None, armature=None):
    """A donor resource is not a same-named view slot in the target MDL."""
    source = obj.get('gem2_ply_material_mdl')
    root = root or model_root(obj)
    armature = armature or (resolve_root_armature(root) if root is not None else None)
    target = armature.get('gem2_mdl_path') if armature is not None else None
    if source and target:
        return canonical_path(source) != canonical_path(target)
    if root is not None and obj.get('gem2_vehicle_dir') and root.get('gem2_vehicle_dir'):
        return canonical_path(obj['gem2_vehicle_dir']) != canonical_path(root['gem2_vehicle_dir'])
    return False


def attachment_recovery(obj, armature=None):
    """Disclose transferred/recovered attachments without editing scene state."""
    root = model_root(obj)
    armature = armature or (resolve_root_armature(root) if root is not None else None)
    if armature is None:
        return None
    from .vehicle_io import BONE_KEY
    from .native_rig_contract import live_bone_name
    old = live_bone_name(armature, obj.get(BONE_KEY, ''))
    current = mesh_bone(obj, armature)
    if foreign_render_part(obj, root, armature) or (old and old not in armature.data.bones and current):
        return {'object': obj.name, 'binding_recovery': 'part_transferred',
                'source_bone': old, 'bone': current}


def imported_mesh_bone(obj, armature=None):
    """Identify the original MDL view slot independently of a live rebind."""
    from .native_rig_contract import live_bone_name
    from .vehicle_io import BONE_KEY
    name = obj.get(BONE_KEY, '')
    if obj.get(MESH_KEY):
        try:
            name = unpack_snapshot(obj[MESH_KEY], 'native mesh binding cache').get('state', {}).get('bone', name)
        except ValueError:
            pass
    return live_bone_name(armature, name)


def rigid_skin_bones(obj, armature):
    """Multiple live influences need SKIN records instead of one rigid mount."""
    from .vehicle_io import RIGID_MOD_KEY
    if not obj.get(RIGID_MOD_KEY) or armature is None:
        return []
    used = {index for polygon in obj.data.polygons for index in polygon.vertices}
    names = {obj.vertex_groups[entry.group].name
             for index in used for entry in obj.data.vertices[index].groups
             if entry.weight > 1e-6 and obj.vertex_groups[entry.group].name in armature.data.bones}
    return sorted(names) if len(names) > 1 else []


def _mesh_state(obj):
    from .vehicle_io import BONE_KEY, FOLDER_KEY, RIGID_MOD_KEY, SKIN_MOD_KEY
    armature = obj.get(ARMATURE_KEY) or obj.get('gem2_ply_armature')
    return {'source': canonical_path(obj.get('gem2_ply_source', '')),
            'owner': canonical_path(obj.get('gem2_ply_material_mdl', '')),
            'volume_source': canonical_path(obj.get('gem2_vol_source', '')),
            'folder': canonical_path(obj.get(FOLDER_KEY, '')),
            'file': _relative(obj.get('gem2_vehicle_ply_file', '')),
            'volume_file': _relative(obj.get('gem2_vol_file', '')),
            'bone': mesh_bone(obj, armature),
            'skin': obj.get('gem2_has_skin'),
            'rigid_preview': bool(obj.get(RIGID_MOD_KEY)),
            'skin_preview': bool(obj.get(SKIN_MOD_KEY))}


def _armature_modifiers(obj, armature=None):
    """Include the imported preview even when both display switches are off.

Extra parked Armature modifiers remain parked. The stored armature ID, not
the modifier's editable name or viewport visibility, identifies the preview.
"""
    armature = armature or obj.get(ARMATURE_KEY) or obj.get('gem2_ply_armature')
    modifiers = [mod for mod in obj.modifiers if mod.type == 'ARMATURE']
    enabled = [mod for mod in modifiers if mod.show_viewport or mod.show_render]
    if armature is not None and not any(mod.object is armature for mod in enabled):
        preview = next((mod for mod in modifiers if mod.object is armature), None)
        if preview is not None:
            enabled.insert(0, preview)
    return enabled


def _modifier_state(obj, armature=None):
    return [{field: getattr(mod, field) for field in _MODIFIER_FIELDS}
            for mod in _armature_modifiers(obj, armature)]


def _preserves_rig(obj, armature):
    if not armature or not armature.get('gem2_mdl_path'):
        return False
    if obj.get('gem2_vehicle_dir') or obj.get('gem2_has_skin') is False:
        return True
    if armature.get('gem2_human_rest_display_rest'):
        return False
    from .entity_resources import source_entity_contract
    contract = source_entity_contract(armature['gem2_mdl_path'], for_import=True,
                                      definition=armature.get('gem2_entity_def_path'))
    return bool(contract and contract['root'] in {'actor', 'game_entity', 'human', 'entity'}
                and contract['category'] != 'human')


def capture_mesh(obj, armature):
    owner = obj.get('gem2_ply_material_mdl') or (armature or {}).get('gem2_mdl_path')
    if not owner:
        return  # Authored models and standalone PLYs have no native MDL owner.
    from .vehicle_io import RIGID_MOD_KEY, SKIN_MOD_KEY
    state = _mesh_state(obj)
    obj[MESH_KEY] = pack_snapshot({'version': 1, 'state': state,
        'has_armature': armature is not None, 'modifiers': _modifier_state(obj, armature),
        'markers': {key: str(obj.get(key) or '') for key in (RIGID_MOD_KEY, SKIN_MOD_KEY)},
        'preserve_rig': _preserves_rig(obj, armature)})
    if armature is not None:
        obj[ARMATURE_KEY] = armature


def _active_drivers(id_block):
    animation = id_block.animation_data
    return [curve for curve in animation.drivers if not curve.mute] if animation else []


def modifier_recovery(obj):
    """GEM2 stores bones/weights, not Blender's Armature deformation options."""
    modifiers = _armature_modifiers(obj)
    if any(mod.object is None for mod in modifiers):
        targets = {mod.object for mod in modifiers if mod.object is not None}
        armature = (next(iter(targets)) if len(targets) == 1 else
                    obj.get(ARMATURE_KEY) or obj.get('gem2_ply_armature'))
        if armature is not None and armature.type == 'ARMATURE':
            return {'object': obj.name, 'binding_recovery': 'armature_target',
                    'armature': armature.name}
    changed = len(modifiers) > 1 or any(
        not mod.use_vertex_groups or mod.use_bone_envelopes or mod.use_deform_preserve_volume
        or mod.use_multi_modifier or mod.vertex_group or mod.invert_vertex_group
        for mod in modifiers)
    driven_fields = {mod.path_from_id() + '.' + field
                     for mod in modifiers for field in _MODIFIER_FIELDS}
    if changed or any(curve.data_path in driven_fields for curve in _active_drivers(obj)):
        return {'object': obj.name, 'binding_recovery': 'modifier_settings'}


def rigid_recovery(obj, armature=None):
    """Describe missing rigid preview weights and edits requiring SKIN output."""
    from .vehicle_io import RIGID_MOD_KEY
    if not obj.get(RIGID_MOD_KEY):
        return None
    armature = armature or obj.get(ARMATURE_KEY) or obj.get('gem2_ply_armature')
    if armature is None:
        return None
    bone = mesh_bone(obj, armature)
    used = {index for polygon in obj.data.polygons for index in polygon.vertices}
    missing = sum(not any(entry.weight > 1e-6
                          and obj.vertex_groups[entry.group].name in armature.data.bones
                          for entry in obj.data.vertices[index].groups) for index in used)
    if names := rigid_skin_bones(obj, armature):
        return {'object': obj.name, 'binding_recovery': 'rigid_skin',
                'rigid_vertices': missing, 'bone': bone, 'skin_bones': names}
    if missing and bone in armature.data.bones:
        return {'object': obj.name, 'binding_recovery': 'rigid_weights',
                'rigid_vertices': missing, 'bone': bone}


def validate_mesh(obj):
    """Read a native part's current binding; None means genuinely authored."""
    if not obj.get(MESH_KEY) and not obj.get('gem2_ply_material_mdl'):
        return None
    from .vehicle_io import RIGID_MOD_KEY, SKIN_MOD_KEY
    record = {}
    if obj.get(MESH_KEY):
        try:
            record = unpack_snapshot(obj[MESH_KEY], 'native mesh binding cache')
        except ValueError:
            pass  # An old precision cache is not required to resolve live bindings.
    state = _mesh_state(obj)
    armature = obj.get(ARMATURE_KEY) or obj.get('gem2_ply_armature')
    modifiers = _armature_modifiers(obj, armature)

    def problem(reason, **parameters):
        raise RuntimeError(_('export_assets.err.native_binding_detail',
                             file=obj.name,
                             reason=_('export_assets.binding_reason.' + reason, **parameters)))

    if modifiers:
        targets = {mod.object for mod in modifiers if mod.object is not None}
        if len(targets) > 1:
            problem('multiple_armatures')
        if targets:
            armature = next(iter(targets))
        elif armature is None or armature.type != 'ARMATURE':
            problem('missing_target')
    if record.get('has_armature') and (armature is None or armature.type != 'ARMATURE'):
        problem('missing_armature')
    if obj.parent and obj.parent.type == 'ARMATURE' and obj.parent is not armature:
        problem('different_parent')
    # Deformation-option drivers use the same native bone/weight export as
    # static options and are reported by modifier_recovery. Target drivers
    # still affect which skeleton owns the resource.
    driven_fields = {mod.path_from_id() + '.object' for mod in modifiers}
    if any(curve.data_path in driven_fields for curve in _active_drivers(obj)):
        problem('animated_binding')
    # Edited rigid preview weights can use the ordinary SKIN writer. The
    # imported rigid layout is not a restriction on the current scene weights.
    if not state['rigid_preview'] and state['skin'] is False and any(
            entry.weight > 1e-6 for vertex in obj.data.vertices for entry in vertex.groups):
        problem('rigid_layout')
    record.update(state=state, has_armature=armature is not None,
                  preserve_rig=_preserves_rig(obj, armature),
                  markers={key: str(obj.get(key) or '') for key in (RIGID_MOD_KEY, SKIN_MOD_KEY)})
    return record


def _root_state(root):
    from .vehicle_io import FOLDER_KEY
    return {'folder': canonical_path(root.get(FOLDER_KEY, '')),
            'mdl': _relative(root.get('gem2_vehicle_mdl_file', '')),
            'parts': root.get('gem2_vehicle_part_count'),
            'primitives': root.get('gem2_vehicle_primitive_volume_count'),
            'views': json.loads(root.get('gem2_vehicle_primary_vv_map', '{}'))}


def capture_root(root, armature):
    state = _root_state(root)
    root[ROOT_KEY] = pack_snapshot({'version': 1, 'state': state,
        'has_armature': armature is not None,
        'armature_name': armature.name if armature is not None else ''})
    if armature is not None:
        root[ROOT_ARMATURE_KEY] = armature


def model_root(obj):
    """Nearest native entity owning an object, including ordinary Empty groups."""
    owner = obj.parent
    while owner is not None and not owner.get('gem2_vehicle_root'):
        owner = owner.parent
    return owner


def model_meshes(root):
    """Live render/collision members, with assembled child entities kept separate."""
    from .native_lod import is_lod
    return [obj for obj in root.children_recursive
            if obj.type == 'MESH' and model_root(obj) is root and not is_lod(obj)]


def resolve_root_armature(root):
    """Use the current stored ID/name without freezing its imported parent."""
    import bpy
    armature = root.get(ROOT_ARMATURE_KEY)
    if armature is None:
        name = root.get('gem2_vehicle_armature', '')
        armature = bpy.data.objects.get(name) if name else None
    if armature is None:
        armature = next((obj for obj in root.children if obj.type == 'ARMATURE'), None)
    if armature is not None and armature.type != 'ARMATURE':
        raise RuntimeError(_('export_assets.err.native_binding_detail',
                             file=root.name,
                             reason=_('export_assets.binding_reason.invalid_skeleton')))
    return armature


def validate_root(root, *, verify_inventory=True, require_child_contracts=True):
    """Resolve live members; historical paths/counts/hash inventories are caches.

The keyword arguments remain compatible with existing callers. Necessary
source reads and layout handling belong to the concrete export writers.
"""
    armature = resolve_root_armature(root)
    for obj in model_meshes(root):
        validate_mesh(obj)
    return armature
