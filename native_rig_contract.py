"""Write live native rest edits while retaining untouched source declarations."""
import json

from mathutils import Matrix

from .mdl_transform_contract import (
    LOCAL_KEY, number, pack_snapshot, preserved_local_transforms, unpack_snapshot,
)


RIG_KEY = 'gem2_mdl_rig_contract'
BONE_SOURCE_KEY = 'gem2_mdl_source_bone'
EXPORTED_NAMES_KEY = 'gem2_mdl_exported_names'
PLY_PLACEHOLDER_KEY = 'gem2_ply_placeholder_rig'


def ply_skin_placeholder(armature, mesh=None):
    """A standalone SKIN table supplies names, never native bone frames.

    Older imports have no explicit marker. Recognize their unchanged dummy
    bones only alongside native PLY provenance; a similarly shaped authored
    rig or a rig with real MDL/rest edits keeps the ordinary writer.
    """
    if armature is None or any(armature.get(key) for key in (
            'gem2_world_mats', 'gem2_parents', 'gem2_mdl_path',
            'gem2_human_rest_display_rest', 'mowas2_frame0_rest')):
        return False
    if armature.mode == 'EDIT':
        armature.update_from_editmode()
    bones = armature.data.bones
    dummy = ((0., 1., 0., 0.), (-1., 0., 0., 0.),
             (0., 0., 1., 0.), (0., 0., 0., 1.))
    if not bones or any(bone.parent is not None or any(
            abs(bone.matrix_local[r][c] - dummy[r][c]) > 1e-6
            for r in range(4) for c in range(4)) for bone in bones):
        return False
    if armature.get(PLY_PLACEHOLDER_KEY):
        return True
    if any(abs(bone.length - .5) > 1e-6 for bone in bones):
        return False
    if mesh is not None:
        candidates = (mesh,)
    else:
        import bpy
        candidates = (obj for obj in bpy.data.objects if obj.type == 'MESH'
                      and (obj.parent is armature or any(
                          mod.type == 'ARMATURE' and mod.object is armature
                          for mod in obj.modifiers)))
    for obj in candidates:
        if (obj.get('gem2_ply_native_vert') is not True
                or obj.get('gem2_has_skin') is not True
                or obj.get('gem2_ply_material_mdl') or obj.get('gem2_vehicle_dir')):
            continue
        try:
            names = json.loads(obj.get('gem2_ply_skin_names', '[]'))
            attachment = json.loads(obj.get('gem2_import_attachment_matrix', 'null'))
            if (set(names) == set(bones.keys()) and attachment is not None
                    and Matrix(attachment) == Matrix.Identity(4)):
                return True
        except (TypeError, ValueError):
            continue
    return False


def _state(armature):
    # Pose bones are deliberately excluded: preview is not a rest edit. Bone
    # length is a display control while its frame is unchanged. Object basis
    # is relative to the model's display/placement root, not scene world space.
    if armature.mode == 'EDIT':
        armature.update_from_editmode()
    raw = {}
    for key in ('gem2_world_mats', 'gem2_parents', 'gem2_meta'):
        value = armature.get(key)
        raw[key] = json.loads(value) if isinstance(value, str) else value
    return {'bones': {bone.name: {'parent': bone.parent.name if bone.parent else '',
                                 'matrix': [list(row) for row in bone.matrix_local],
                                 'deform': {key: getattr(bone, key) for key in (
                                     'use_deform', 'inherit_scale', 'use_inherit_rotation',
                                     'use_local_location', 'bbone_segments')}}
                      for bone in armature.data.bones},
            'basis': [list(row) for row in armature.matrix_basis],
            'parent_inverse': [list(row) for row in armature.matrix_parent_inverse],
            'raw': raw, 'mesh_parent': str(armature.get('gem2_mesh_parent') or ''),
            'local': unpack_snapshot(armature[LOCAL_KEY], 'local MDL contract')
                     if armature.get(LOCAL_KEY) else None}


def capture(armature):
    if armature is not None and armature.get('gem2_mdl_path'):
        for bone in armature.data.bones:
            if not bone.get(BONE_SOURCE_KEY):
                bone[BONE_SOURCE_KEY] = bone.name
        armature[RIG_KEY] = pack_snapshot({'version': 1, 'state': _state(armature)})


def _import_state(armature):
    value = armature.get(RIG_KEY)
    if value:
        try:
            return unpack_snapshot(value, 'native MDL rest cache').get('state', {})
        except ValueError:
            pass  # Older scenes can still write their stored native frames.
    return {}


def bone_sources(armature):
    """Map live bones to their native identities, including saved renames."""
    if armature is None:
        return {}
    imported = _import_state(armature).get('bones', {})
    raw = json.loads(armature.get('gem2_world_mats', '{}'))
    source_names = set(imported) | set(raw)
    result, used = {}, set()
    bones = list(armature.data.bones)
    for bone in sorted(bones, key=lambda item: item.name != item.get(BONE_SOURCE_KEY)):
        source = bone.get(BONE_SOURCE_KEY)
        if source in source_names and source not in used:
            result[bone.name] = source
            used.add(source)
    for bone in bones:
        if bone.name not in result and bone.name in source_names and bone.name not in used:
            result[bone.name] = bone.name
            used.add(bone.name)
    # Older saved scenes predate per-bone identities. An unchanged, uniquely
    # matching rest frame still identifies an ordinary legacy rename.
    for bone in bones:
        if bone.name in result:
            continue
        matrix = [list(row) for row in bone.matrix_local]
        candidates = [name for name, value in imported.items()
                      if name not in used and value['matrix'] == matrix]
        if len(candidates) == 1:
            result[bone.name] = candidates[0]
            used.add(candidates[0])
    return result


def renamed_bones(armature):
    return {source: name for name, source in bone_sources(armature).items() if source != name}


def live_bone_name(armature, name):
    return renamed_bones(armature).get(name, name)


def rewrite_bone_references(text, names):
    """Rename explicit native bone references, not comments or resource paths."""
    if not names:
        return text
    from .engine_text import blocks, command, walk
    from .mdl_structure import skeleton_block
    nodes = blocks(text)
    skeleton = skeleton_block(nodes)
    edits = []
    for node in walk(nodes):
        if skeleton and skeleton['start'] <= node['start'] < skeleton['end']:
            continue
        kind, values = command(node), node['values']
        index = 1 if ((kind in {'bone', 'parentbone'} and len(values) == 2)
                      or (kind == 'place' and len(values) >= 3)) else None
        if index is not None and values[index][0] in names:
            _old, start, end = values[index]
            value = names[_old].replace('\\', '\\\\').replace('"', '\\"')
            edits.append((start, end, '"' + value + '"'))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def export_frames(armature):
    """Transfer Blender rest edits onto the original, possibly reflected frames.

    Blender normalizes its displayed bones. Unedited native matrices therefore
    stay exact; an edited bone contributes only its change from that display.
    Pose animation is deliberately not baked into the rest skeleton.
    """
    if armature.mode == 'EDIT':
        armature.update_from_editmode()
    imported = _import_state(armature)
    original_bones = imported.get('bones', {})
    sources = bone_sources(armature)
    names = {source: name for name, source in sources.items()}
    raw = json.loads(armature.get('gem2_world_mats', '{}'))
    parents = json.loads(armature.get('gem2_parents', '{}'))
    meta = json.loads(armature.get('gem2_meta', '{}'))
    basis = Matrix.Identity(4)
    if imported.get('basis') and [list(row) for row in armature.matrix_basis] != imported['basis']:
        basis = armature.matrix_basis @ Matrix(imported['basis']).inverted()
    worlds, live_parents, live_meta = {}, {}, {}
    for bone in armature.data.bones:
        name = bone.name
        source = sources.get(name)
        frame = Matrix(raw[source]) if source in raw else bone.matrix_local.copy()
        original = original_bones.get(source)
        if original and [list(row) for row in bone.matrix_local] != original['matrix']:
            frame = bone.matrix_local @ Matrix(original['matrix']).inverted() @ frame
        worlds[name] = basis @ frame if basis != Matrix.Identity(4) else frame
        parent = bone.parent.name if bone.parent else ''
        original_parent = names.get(original['parent'], original['parent']) if original else None
        native_parent = parents.get(source, parent)
        live_parents[name] = (names.get(native_parent, native_parent)
                             if original and parent == original_parent else parent)
        live_meta[name] = meta.get(source, meta.get(name, {}))
    return worlds, live_parents, live_meta


def animation_rest_frames(armature):
    """The native bind shared by MDL writing and ANM playback.

    Human display conventions intentionally differ from the authoritative MDL
    rest. Their old bones retain that native bind; only newly authored sockets
    need conversion from display space. A display reflection is not a rest edit.
    """
    worlds, parents, meta = export_frames(armature)
    normalized = armature.get('gem2_human_rest_display_rest')
    if not (normalized or armature.get('mowas2_frame0_rest')):
        return worlds, parents, meta
    raw = json.loads(armature['gem2_world_mats'])
    names = {source: name for name, source in bone_sources(armature).items()}
    if normalized:
        raw_parents = json.loads(armature['gem2_parents'])
        ancestor = raw_parents.get(armature.get('gem2_mesh_parent', ''))
        bridge = Matrix(raw[ancestor]) if ancestor else Matrix.Identity(4)
    else:
        bridge = Matrix.Diagonal((1., -1., 1., 1.))
    retained = {names.get(name, name): Matrix(rows) for name, rows in raw.items()
                if names.get(name, name) in armature.data.bones}
    worlds = {name: retained[name] if name in retained else bridge @ matrix
              for name, matrix in worlds.items()}
    return worlds, parents, meta


def validate(armature):
    """Read the current export frames, not a source-hash permission check."""
    if armature is None:
        return
    return export_frames(armature)


def _removed_member_edits(armature, text, source_text, root, meshes, bones):
    """Remove deleted imported instances without changing later source additions."""
    from collections import Counter
    from .mdl_resources import normalized_read_reference
    from .mdl_structure import (bone_header, quoted_argument, render_view_blocks,
                               render_view_instances, volume_blocks)
    from .engine_text import command
    from .vehicle_io import VOL_KEY, PRIMITIVE_VOL_KEY
    from .native_binding_contract import foreign_render_part

    expected = Counter((bone, normalized_read_reference(ref).casefold())
                       for bone, refs in json.loads(root.get('gem2_vehicle_primary_vv_map', '{}')).items()
                       for ref in refs)
    present = {(normalized_read_reference(str(mesh['gem2_vehicle_ply_file'])).casefold(),
                mesh.get('gem2_vehicle_instance', 0))
               for mesh in meshes if mesh.get('gem2_vehicle_ply_file')
               and not foreign_render_part(mesh, root, armature)}
    edits = []
    for reference in {ref for _bone, ref in expected}:
        ordinals = Counter()
        for index, (source_owner, _view, _family) in enumerate(render_view_instances(source_text, reference)):
            name = bone_header(source_text, source_owner)[0]
            ordinal = ordinals[name]
            ordinals[name] += 1
            if ordinal >= expected[name, reference] or (reference, index) in present:
                continue
            owner = bones.get(live_bone_name(armature, name))
            if owner is None:
                continue  # Removing its bone already removed the old declaration.
            views = [view for view in render_view_blocks(owner, primary_only=True)
                     if normalized_read_reference(str(quoted_argument(text, view) or '')).casefold() == reference]
            if ordinal < len(views):
                view = views[ordinal]
                family = next((child for child in owner['children']
                               if command(child) == 'lodview'
                               and child['start'] <= view['start'] < child['end']), view)
                edits.append((family['start'], family['end'], ''))
    cached_volumes = root.get('gem2_vehicle_imported_volume_names')
    if cached_volumes is None:
        # Saved scenes from before the per-volume import list still identify
        # their supported native collision declarations from the source MDL.
        from .vehicle_io import _find_volume_map, _find_primitive_volumes
        imported_volumes = {row['volume_name'] for rows in _find_volume_map(source_text).values() for row in rows}
        imported_volumes.update(row['volume_name'] for row in _find_primitive_volumes(source_text))
    else:
        imported_volumes = set(json.loads(cached_volumes))
    live_volumes = {mesh.get('gem2_vehicle_volume_name') for mesh in meshes
                    if mesh.get(PRIMITIVE_VOL_KEY) or
                    (mesh.get(VOL_KEY) and mesh.get('gem2_vehicle_volume_referenced'))}
    deleted_volumes = imported_volumes - live_volumes
    edits.extend((node['start'], node['end'], '') for node in volume_blocks(text)
                 if quoted_argument(text, node) in deleted_volumes)
    return edits


def _collision_names(meshes, source_text):
    """Keep native names and give copied collision members independent slots."""
    from .mdl_structure import quoted_argument, volume_blocks
    from .vehicle_io import PRIMITIVE_VOL_KEY, VOL_KEY
    reserved = {quoted_argument(source_text, node) for node in volume_blocks(source_text)}
    members = [mesh for mesh in meshes if mesh.get(PRIMITIVE_VOL_KEY) or
               (mesh.get(VOL_KEY) and mesh.get('gem2_vehicle_volume_referenced'))]
    names, used = {}, set()
    for mesh in sorted(members, key=lambda item: item.name):
        name = mesh['gem2_vehicle_volume_name']
        if name in used:
            suffix = 2
            while name + '_' + str(suffix) in reserved | used:
                suffix += 1
            name += '_' + str(suffix)
        names[mesh] = name
        used.add(name)
    return names


def _collision_member_edits(armature, text, meshes, references, source_text, resources_only):
    from .engine_text import command
    from .mdl_resources import normalized_read_reference
    from .mdl_structure import quoted_argument, volume_blocks
    from .native_binding_contract import mesh_bone
    volumes = {quoted_argument(text, node): node for node in volume_blocks(text)}
    edits = []
    for mesh, name in _collision_names(meshes, source_text).items():
        original = mesh['gem2_vehicle_volume_name']
        node = volumes.get(name)
        if node is None:
            if resources_only:
                continue
            node = volumes.get(original)
        if node is None:
            # Authored collision helpers have no source declaration to copy.
            # Write their ordinary shape and attachment before the transform
            # pass evaluates any mesh/modifier edits into a Polyhedron VOL.
            from .vehicle_io import PRIMITIVE_VOL_KEY
            bone = mesh_bone(mesh, armature)
            quote = lambda value: '"' + str(value).replace('\\', '\\\\').replace('"', '\\"') + '"'
            if mesh.get(PRIMITIVE_VOL_KEY):
                kind = str(mesh['gem2_vehicle_primitive_type']).capitalize()
                values = json.loads(mesh['gem2_vehicle_primitive_values'])
                shape = '{' + kind + ' ' + ' '.join(number(value) for value in values) + '}'
            else:
                original_ref = mesh.get('gem2_vol_file')
                reference = references.get(mesh, {}).get(
                    normalized_read_reference(original_ref).casefold(), original_ref)
                if not reference:
                    continue
                shape = '{Polyhedron ' + quote(reference) + '}'
            local = Matrix(json.loads(mesh['gem2_vehicle_volume_local_matrix']))
            frame = '{Matrix34 ' + ' '.join(number(value) for row in local.transposed()
                                            for value in row[:3]) + '}'
            value = '{Volume ' + quote(name) + ' {Bone ' + quote(bone) + '} ' + shape + ' ' + frame + '}'
            edits.append((len(text), len(text), '\n' + value + '\n'))
            continue
        value = text[node['start']:node['end']]
        fields = []
        if quoted_argument(text, node) != name:
            _old, start, end = node['values'][1]
            fields.append((start, end, name))
        for field in node['children']:
            replacement = None
            if command(field) == 'bone' and not resources_only:
                replacement = mesh_bone(mesh, armature) or None
                if replacement and replacement.casefold() == (quoted_argument(text, field) or '').casefold():
                    continue
            elif command(field) == 'polyhedron':
                replacement = references.get(mesh, {}).get(
                    normalized_read_reference(quoted_argument(text, field)).casefold())
            if replacement is not None and quoted_argument(text, field) != replacement:
                _old, start, end = field['values'][1]
                fields.append((start, end, replacement))
        for start, end, replacement in sorted(fields, reverse=True):
            quoted = '"' + replacement.replace('\\', '\\\\').replace('"', '\\"') + '"'
            start, end = start - node['start'], end - node['start']
            value = value[:start] + quoted + value[end:]
        if name in volumes:
            if fields:
                edits.append((node['start'], node['end'], value))
        else:
            edits.append((len(text), len(text), '\n' + value + '\n'))
    return edits


def rewrite_mesh_attachments(armature, text, meshes, references=None, *, source_text=None,
                             resources_only=False, root=None, render_families=None, current_template=False):
    """Move the actual render family or collision slot to its live rigid bone."""
    from .engine_text import blocks, command, walk
    from .mdl_resources import normalized_read_reference
    from .mdl_structure import (bone_blocks, bone_header, quoted_argument, render_view_blocks,
                               render_view_instances)
    from .native_binding_contract import foreign_render_part, imported_mesh_bone, mesh_bone
    nodes = blocks(text)
    declarations = list(bone_blocks(text, nodes))
    bones = {bone_header(text, node)[0]: node for node in declarations}
    source_text = source_text or text
    source_bones = {bone_header(source_text, node)[0]: node for node in bone_blocks(source_text)}
    sources = bone_sources(armature)
    references = references or {}
    render_families = render_families or {}
    edits, inserted, moved = [], {}, set()
    if root is not None and not resources_only:
        edits.extend(_removed_member_edits(armature, text, source_text, root, meshes, bones))
    edits.extend(_collision_member_edits(armature, text, meshes, references, source_text, resources_only))
    promoted_helpers = set()
    newline = '\r\n' if '\r\n' in text else '\n'

    def target_bone(name):
        target = bones[name]
        if name not in promoted_helpers:
            edits.extend((node['start'], node['end'], '') for node in declarations
                         if node is not target and bone_header(text, node)[0] == name)
            promoted_helpers.add(name)
        return target

    def generated_views(mesh, target, family=None):
        # A direct view suppresses a bone's LOD views in native discovery.
        # Follow the destination's existing family form for authored parts.
        lod = (family is not None and command(family) == 'lodview') or (
            not any(command(child) == 'volumeview' for child in target['children'])
            and any(command(child) == 'lodview' for child in target['children']))
        refs = render_families.get(mesh)
        if mesh not in render_families:
            primary = normalized_read_reference(mesh['gem2_vehicle_ply_file']).casefold()
            refs = [references[mesh][primary]]
        values = ['{VolumeView "' + reference + '"}' for reference in refs]
        return newline.join('{LODView ' + value + '}' if lod else value for value in values)

    for key in render_families:
        if isinstance(key, tuple):
            target = target_bone(key[1])
            inserted.setdefault(target['end'] - 1, []).append(generated_views(key, target))

    for mesh in meshes:
        if mesh.get('gem2_vol_file') or mesh.get('gem2_vehicle_primitive_type'):
            continue
        old, current = imported_mesh_bone(mesh, armature), mesh_bone(mesh, armature)
        replacements = references.get(mesh, {})
        reference = str(mesh.get('gem2_vehicle_ply_file') or '')
        reference = normalized_read_reference(reference) if reference else ''
        foreign = foreign_render_part(mesh, root, armature)
        source_slots = render_view_instances(source_text, reference) if reference else []
        absent_slot = not (0 <= mesh.get('gem2_vehicle_instance', 0) < len(source_slots))
        # Imported names/instance ordinals belong to the donor MDL. Insert its
        # rebuilt/selected view independently, including same-name collisions.
        if (foreign or absent_slot) and (mesh in render_families or replacements.get(reference.casefold())):
            target = target_bone(current)
            inserted.setdefault(target['end'] - 1, []).append(generated_views(mesh, target))
            continue
        template_slot = None
        if current_template and reference:
            slots = render_view_instances(text, reference)
            index = mesh.get('gem2_vehicle_instance', 0)
            if index < len(slots):
                template_slot = slots[index]
                old = bone_header(text, template_slot[0])[0]
        if mesh in render_families and not mesh.get('gem2_vehicle_ply_file'):
            target = target_bone(current)
            inserted.setdefault(target['end'] - 1, []).append(generated_views(mesh, target))
            continue
        if not old or (old == current and not replacements and mesh not in render_families):
            continue
        owner = template_slot[0] if template_slot is not None else bones.get(current if resources_only else old)
        family_text = text
        missing_owner = owner is None
        if missing_owner:
            owner = source_bones.get(sources.get(old, old))
            family_text = source_text
        if not reference or owner is None:
            continue
        views = render_view_blocks(owner, primary_only=True)
        if template_slot is not None:
            views = [template_slot[1]]
        elif not resources_only:
            slots = render_view_instances(source_text, reference)
            if slots:
                index = mesh.get('gem2_vehicle_instance', 0)
                original_owner = slots[index][0]['start']
                ordinal = sum(slot[0]['start'] == original_owner for slot in slots[:index])
                matches = [view for view in views if normalized_read_reference(
                    str(quoted_argument(family_text, view) or '')).casefold() == reference.casefold()]
                views = matches[ordinal:ordinal + 1]
        for view in views:
            primary_ref = normalized_read_reference(str(quoted_argument(family_text, view) or '')).casefold()
            if primary_ref != reference.casefold() and not resources_only:
                continue
            family = next((child for child in owner['children']
                           if command(child) == 'lodview' and child['start'] <= view['start'] < child['end']), view)
            family_key = (family['start'] if resources_only else
                          (old, reference.casefold(), mesh.get('gem2_vehicle_instance', 0)))
            duplicate = family_key in moved
            if duplicate and resources_only:
                continue
            value = family_text[family['start']:family['end']]
            ref_edits = []
            for field in walk([family]):
                if command(field) != 'volumeview':
                    continue
                old_ref = normalized_read_reference(str(quoted_argument(family_text, field) or '')).casefold()
                replacement = replacements.get(old_ref)
                if replacement is not None:
                    _value, start, end = field['values'][1]
                    ref_edits.append((start - family['start'], end - family['start'], '"' + replacement + '"'))
            if resources_only and not ref_edits:
                continue
            for start, end, replacement in sorted(ref_edits, reverse=True):
                value = value[:start] + replacement + value[end:]
            if mesh in render_families:
                value = generated_views(mesh, bones[current], family)
            if resources_only or (old == current and not duplicate):
                if (ref_edits or mesh in render_families) and not missing_owner:
                    edits.append((family['start'], family['end'], value))
                moved.add(family_key)
                break
            target = target_bone(current)
            inserted.setdefault(target['end'] - 1, []).append(value)
            if not missing_owner and not duplicate:
                edits.append((family['start'], family['end'], ''))
            moved.add(family_key)
            break
    edits.extend((position, position, newline + newline.join(values) + newline)
                 for position, values in inserted.items())
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    # An added LOD family and an existing direct family are independent parts.
    # Give them the same form so native primary-view discovery includes both.
    edits = []
    for owner in bone_blocks(text):
        if bone_header(text, owner)[0] not in promoted_helpers:
            continue
        if not any(command(child) == 'lodview' for child in owner['children']):
            continue
        edits.extend((child['start'], child['end'], '{LODView ' + text[child['start']:child['end']] + '}')
                     for child in owner['children'] if command(child) == 'volumeview')
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def rewrite_primitive_transforms(armature, text, meshes, *, output_dir, source_text=None, write_geometry=True):
    """Serialize primitive object transforms in their current attachment frame."""
    from .engine_text import command
    from .mdl_structure import quoted_argument, volume_blocks
    from .native_binding_contract import mesh_bone, model_root
    from .vehicle_io import PRIMITIVE_VOL_KEY, _mesh_geometry_hash
    from .vehicle_template import evaluated_collision_mesh
    worlds = export_frames(armature)[0] if armature is not None else {}
    volumes = {quoted_argument(text, node): node for node in volume_blocks(text)}
    edits = []
    for mesh, name in _collision_names(meshes, source_text or text).items():
        if not mesh.get(PRIMITIVE_VOL_KEY):
            continue
        node = volumes.get(name)
        if node is None:
            continue
        if write_geometry:
            with evaluated_collision_mesh(mesh) as current_mesh:
                if _mesh_geometry_hash(current_mesh.data) != mesh.get('gem2_vehicle_primitive_geometry_hash'):
                    import hashlib
                    import os
                    from .ply_io import export_vol
                    identity = str((armature or {}).get('gem2_mdl_path') or '') + '|' + name
                    filename = '_gem2_collision_' + hashlib.sha256(identity.encode('utf-8')).hexdigest()[:12] + '.vol'
                    os.makedirs(output_dir, exist_ok=True)
                    export_vol(os.path.join(output_dir, filename), current_mesh)
                    for field in node['children']:
                        if command(field) in {'box', 'cylinder', 'sphere'}:
                            edits.append((field['start'], field['end'], '{Polyhedron "' + filename + '"}'))
        home = Matrix(json.loads(mesh['gem2_vehicle_home_matrix']))
        local = Matrix(json.loads(mesh['gem2_vehicle_volume_local_matrix']))
        bone = mesh_bone(mesh, armature)
        imported = Matrix(json.loads(mesh['gem2_vehicle_import_basis']))
        root = model_root(mesh)
        # Constraints change the evaluated object frame without editing its
        # matrix_basis; retain that frame instead of the imported home frame.
        active_constraints = any(not constraint.mute and constraint.influence
                                 for constraint in mesh.constraints)
        current = (home if mesh.parent is root and mesh.matrix_basis == imported
                   and not active_constraints
                   and mesh.matrix_parent_inverse == Matrix.Identity(4)
                   else root.matrix_world.inverted() @ mesh.matrix_world)
        frame = worlds[bone] if bone else Matrix.Identity(4)
        if frame @ local == current:
            continue
        local = frame.inverted() @ current
        fields = [child for child in node['children'] if command(child) in {'matrix34', 'position', 'orientation'}]
        value = '{Matrix34 ' + ' '.join(number(component) for row in local.transposed() for component in row[:3]) + '}'
        if fields:
            edits.extend((field['start'], field['end'], value if index == 0 else '')
                         for index, field in enumerate(fields))
        else:
            edits.append((node['end'] - 1, node['end'] - 1, ' ' + value))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    return text


def _export_scope(armature, text, meshes, worlds, parents, meta, sources):
    """Exclude unused source-rig islands joined onto a native non-human rig.

    Native bones remain authoritative, including unweighted gameplay helpers.
    Added branches belong to this model through a native parent, geometry,
    an authored role/reference or animation. Never identify foreign rigs by
    human bone names or remove bones from the Blender scene.
    """
    from .entity_resources import source_entity_contract
    from .native_binding_contract import mesh_bone
    from .native_lod import with_lods

    available = set(worlds)
    raw = json.loads(armature.get('gem2_world_mats', '{}'))
    native = {name for name, source in sources.items() if source in raw}
    if (not native or not armature.get('gem2_mdl_path')
            or armature.get('gem2_human_rest_display_rest') or armature.get('mowas2_frame0_rest')):
        return available
    contract = source_entity_contract(armature['gem2_mdl_path'], for_import=True,
                                      definition=armature.get('gem2_entity_def_path'))
    if contract and contract['category'] == 'human':
        return available

    seeds = set(native)
    live_names = {source: name for name, source in sources.items()}
    for obj in with_lods(meshes):
        seeds.add(mesh_bone(obj, armature))
        if obj.parent is armature and obj.parent_type == 'BONE':
            seeds.add(obj.parent_bone)
        used = {index for poly in obj.data.polygons for index in poly.vertices}
        seeds.update(obj.vertex_groups[entry.group].name for index in used
                     for entry in obj.data.vertices[index].groups if entry.weight > 1e-6)
        if obj.get('gem2_has_skin') and obj.get('gem2_ply_native_skin_order'):
            order = obj.get('gem2_skin_order', '[]')
            seeds.update(json.loads(order) if isinstance(order, str) else order)
    seeds.update(name for name in available if meta.get(name) or not armature.data.bones[name].use_deform)

    from .engine_text import blocks, command, walk
    from .mdl_structure import skeleton_block
    from .mdl_resources import read_resource_text
    documents = [text]
    if contract and not contract.get('classification_error'):
        documents.append(read_resource_text(contract['definition']))
    for document in documents:
        nodes = blocks(document)
        skeleton = skeleton_block(nodes)
        for node in walk(nodes):
            if skeleton and skeleton['start'] <= node['start'] < skeleton['end']:
                continue
            kind, values = command(node), node['values']
            if (kind in {'bone', 'parentbone'} and len(values) == 2
                    or kind == 'place' and len(values) >= 3):
                seeds.add(live_names.get(values[1][0], values[1][0]))

    animation = armature.animation_data
    if animation:
        from .anm_io import _action_all_fcurves
        actions = {strip.action for track in animation.nla_tracks for strip in track.strips if strip.action}
        if animation.action:
            actions.add(animation.action)
        paths = [curve.data_path for action in actions for curve in _action_all_fcurves(action)]
        seeds.update(bone.name for bone in armature.pose.bones
                     if any(path.startswith((bone.path_from_id() + '.', bone.path_from_id() + '['))
                            for path in paths))

    seeds &= available
    # Retain new sockets beneath owned branches, then the ancestors needed to
    # place them. Required ancestors do not pull in their unrelated siblings.
    children = {name: [] for name in available}
    for name, parent in parents.items():
        if parent in children:
            children[parent].append(name)
    keep, pending = set(seeds), list(seeds)
    while pending:
        for name in children[pending.pop()]:
            if name not in keep:
                keep.add(name)
                pending.append(name)
    for name in list(keep):
        parent = parents.get(name)
        while parent and parent not in keep:
            keep.add(parent)
            parent = parents.get(parent)
    return keep


def rewrite_mdl(armature, text, *, meshes=None, recoveries=None):
    """Update rest frames/hierarchy in MDL without dropping views or gameplay."""
    if armature is None:
        return text
    from .engine_text import blocks, command
    from .mdl_io import _world_matrices_from_flat, flatten_bones, parse_mdl
    from .mdl_structure import bone_blocks, bone_header, skeleton_block, skeleton_metadata

    nodes = blocks(text)
    skeleton = skeleton_block(nodes)
    if skeleton is None:
        return text
    flat = flatten_bones(parse_mdl(text)[0])
    source_worlds = _world_matrices_from_flat(flat)
    worlds, parents, meta = animation_rest_frames(armature)
    source_meta = skeleton_metadata(flat)[0]
    sources = bone_sources(armature)
    if meshes is not None:
        keep = _export_scope(armature, text, meshes, worlds, parents, meta, sources)
        omitted = sorted(set(worlds) - keep)
        if omitted:
            worlds = {name: matrix for name, matrix in worlds.items() if name in keep}
            parents = {name: parent for name, parent in parents.items() if name in keep}
            meta = {name: value for name, value in meta.items() if name in keep}
            sources = {name: source for name, source in sources.items() if name in keep}
            if recoveries is not None:
                recoveries.append({'object': armature.name, 'skeleton_recovery': 'unused_foreign',
                                   'bones': omitted})
            from .i18n import _
            print(_('export_recovery.unused_foreign', count=len(omitted), names=', '.join(omitted[:12])))
    names = {source: name for name, source in sources.items()}
    # A destination MDL can already contain an earlier exported rename. Keep
    # those spellings on the bone so another rename reuses its existing views
    # and unknown commands, also after saving and reopening the Blender scene.
    for bone in armature.data.bones:
        aliases = json.loads(bone.get(EXPORTED_NAMES_KEY, '[]'))
        for alias in aliases:
            names.setdefault(alias, bone.name)
        if bone.name != sources.get(bone.name, bone.name) and bone.name not in aliases:
            bone[EXPORTED_NAMES_KEY] = json.dumps([*aliases, bone.name], ensure_ascii=False)
    rename_map = {source: name for source, name in names.items() if source != name}
    flat = {names.get(name, name): dict(value, parent=names.get(value.get('parent'), value.get('parent')))
            for name, value in flat.items()}
    source_worlds = {names.get(name, name): matrix for name, matrix in source_worlds.items()}
    source_meta = {names.get(name, name): value for name, value in source_meta.items()}
    rows = {source: [list(row) for row in worlds[name]] for name, source in sources.items()}
    cached_parents = {source: sources.get(parents.get(name), parents.get(name))
                      for name, source in sources.items()}
    cached = preserved_local_transforms(armature.get(LOCAL_KEY), rows, cached_parents)
    exact = {name: cached[source] for name, source in sources.items() if source in cached}
    newline = '\r\n' if '\r\n' in text else '\n'
    bone_nodes = {}
    declarations = []
    for node in bone_blocks(text, nodes):
        name = bone_header(text, node)[0]
        name = names.get(name, name)
        bone_nodes.setdefault(name, []).append(node)
        declarations.append((name, node))

    def transform(name):
        local = exact.get(name)
        if local is not None:
            fields = []
            for key, label in (('matrix', 'Matrix34'), ('orientation', 'Orientation')):
                if local.get(key) is not None:
                    fields.append('{' + label + ' ' + ' '.join(
                        number(value) for row in local[key] for value in row) + '}')
            if local.get('position') is not None:
                fields.append('{Position ' + ' '.join(number(value) for value in local['position']) + '}')
            return ' '.join(fields)
        parent = parents.get(name)
        matrix = worlds[parent].inverted() @ worlds[name] if parent else worlds[name]
        transposed = matrix.transposed()
        return '{Matrix34 ' + ' '.join(number(value) for row in transposed for value in row[:3]) + '}'

    def field_edits(node, kinds, replacement):
        fields = [child for child in node['children'] if command(child) in kinds]
        if fields:
            return [(child['start'], child['end'], replacement if index == 0 else '')
                    for index, child in enumerate(fields)]
        position = node['values'][-1][2]
        return [(position, position, ' ' + replacement)] if replacement else []

    def joint_declaration(name):
        current = meta.get(name, {})
        kind = current.get('t') or ('revolute' if current.get('r')
                                    else 'prizmatic' if current.get('z') else '')
        header = '{bone ' + (kind + ' ' if kind else '') + '"' + name + '"'
        fields = {}
        for field, value in (('limits', current.get('l')), ('speed', current.get('s')),
                             ('parameters', current.get('p'))):
            encoded = ''
            if value is not None:
                encoded = ('"' + str(value) + '"' if field == 'parameters' else
                           ' '.join(number(item) for item in value) if field == 'limits'
                           else number(value))
                encoded = '{' + field + ' ' + encoded + '}'
            fields[field] = encoded
        return header, fields

    def edits_for(name, node):
        edits = []
        parent = parents.get(name) or ''
        if (name not in source_worlds or worlds[name] != source_worlds[name]
                or parent != (flat[name].get('parent') or '')
                or (parent and worlds[parent] != source_worlds.get(parent))):
            edits.extend(field_edits(node, {'matrix34', 'orientation', 'position'}, transform(name)))
        current_meta = meta.get(name, {})
        if current_meta != source_meta.get(name, {}) or bone_header(text, node)[0] != name:
            header, fields = joint_declaration(name)
            edits.append((node['start'], node['values'][-1][2], header))
            for field, replacement in fields.items():
                edits.extend(field_edits(node, {field}, replacement))
        return edits

    def apply_edits(value, edits, offset=0):
        for start, end, replacement in sorted(edits, reverse=True):
            value = value[:start - offset] + replacement + value[end - offset:]
        return value

    hierarchy_changed = (set(worlds) != set(flat) or any(
        (parents.get(name) or '') != (flat[name].get('parent') or '') for name in worlds if name in flat))
    if not hierarchy_changed:
        edits = [edit for name, node in declarations for edit in edits_for(name, node)]
        return rewrite_bone_references(apply_edits(text, edits), rename_map)

    # Reuse each bone's non-skeleton commands when nodes move in the hierarchy.
    # Only edited structure is rebuilt; ordinary unedited exports stay byte exact.
    children = {name: [] for name in worlds}
    roots = []
    for name in worlds:
        parent = parents.get(name)
        (children[parent] if parent else roots).append(name)

    def render(name):
        descendants = newline.join(render(child) for child in children[name])
        source_nodes = bone_nodes.get(name, [])
        # Identical native leaf helpers can have several declarations but one
        # Blender bone. Keep each source block after a hierarchy edit. A helper
        # that now owns children becomes one ordinary branch declaration.
        if descendants:
            source_nodes = source_nodes[:1]
        values = []
        for node in source_nodes or [None]:
            if node:
                edits = edits_for(name, node)
                edits.extend((child['start'], child['end'], '') for child in node['children']
                             if bone_header(text, child) is not None)
                value = apply_edits(text[node['start']:node['end']], edits, node['start'])
            else:
                header, fields = joint_declaration(name)
                value = header + ' ' + ' '.join(filter(None, [transform(name), *fields.values()])) + '}'
            values.append(value[:-1] + (newline + descendants + newline if descendants else '') + '}')
        return newline.join(values)

    old_roots = [node for node in skeleton['children'] if bone_header(text, node) is not None]
    replacement = newline.join(render(name) for name in roots)
    if old_roots:
        edits = [(node['start'], node['end'], replacement if index == 0 else '')
                 for index, node in enumerate(old_roots)]
    else:
        edits = [(skeleton['end'] - 1, skeleton['end'] - 1, newline + replacement + newline)]
    return rewrite_bone_references(apply_edits(text, edits), rename_map)
