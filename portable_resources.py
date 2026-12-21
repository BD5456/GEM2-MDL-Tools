"""Localize explicitly authored shared MDL resources into one export package.

Input references may be sibling, absolute or GEM resource-root reads. Output
names are allocated separately below the staging directory. Only resource-name
fields are rewritten: skeletons, binds, palettes and vertex/index bytes remain
the responsibility of their existing native writers.
"""
import hashlib
import json
import os
import shutil
import struct

from .export_files import filesystem_path, relative_path
from .mdl_resources import (normalized_read_reference, resource_read_path,
                            resolve_ply_material_path)
from .native_ply_layout import read_layout, rewrite_skin_draws, SkinDrawRecoveryError


def _identity(path):
    return os.path.normcase(os.path.realpath(path))


class ResourceAllocation:
    """One export-local namespace shared by all MDLs and construction pieces."""
    def __init__(self, source_dir, stage_dir):
        self.source_dir = os.path.abspath(source_dir)
        self.stage_dir = os.path.abspath(stage_dir)
        self.source_root = _identity(source_dir)
        self.paths = {}
        self.names = {}
        self.material_outputs = {}
        self.material_donors = {}
        self.material_variants = {}
        self.material_filenames = {}
        self.material_name_recovery = {}
        self.generated_materials = set()
        self.ply_material_roots = {}
        self.prefix = None

    def check_scope(self, source_dir, stage_dir):
        if (self.source_root != _identity(source_dir)
                or _identity(self.stage_dir) != _identity(stage_dir)):
            raise ValueError('Resource allocation belongs to a different export package')

    def output_path(self, source, *, variant=''):
        if variant:
            key = (_identity(source), variant)
            if key in self.paths:
                return self.paths[key]
            stem, extension = os.path.splitext(self.output_path(source))
            relative = stem + '__gem2_' + variant + extension
            self.names[relative.casefold()] = key
            self.paths[key] = relative
            return relative
        key = _identity(source)
        if key in self.paths:
            return self.paths[key]
        try:
            inside = os.path.commonpath((self.source_root, key)) == self.source_root
        except ValueError:
            inside = False
        if inside:
            relative = relative_path(os.path.relpath(key, self.source_root))
        else:
            if self.prefix is None:
                prefix, index = '_gem2_shared', 1
                while (os.path.lexists(filesystem_path(os.path.join(self.source_dir, prefix)))
                       or os.path.lexists(filesystem_path(os.path.join(self.stage_dir, prefix)))):
                    index += 1
                    prefix = '_gem2_shared_' + str(index)
                self.prefix = prefix
            try:
                parent = os.path.relpath(os.path.dirname(key), self.source_root)
            except ValueError:
                parent = os.path.dirname(key)
            group = hashlib.sha256(parent.replace('\\', '/').casefold().encode('utf-8')).hexdigest()[:12]
            filename = os.path.basename(source)
            if len(filename.encode('utf-8')) > 180:
                filename = hashlib.sha256(filename.encode('utf-8')).hexdigest()[:20] + os.path.splitext(filename)[1]
            relative = relative_path('/'.join((self.prefix, group, filename)))
            index = 1
            while relative.casefold() in self.names and self.names[relative.casefold()] != key:
                index += 1
                relative = relative_path('/'.join((self.prefix, group + '_' + str(index), filename)))
        if relative.casefold() in self.names and self.names[relative.casefold()] != key:
            raise ValueError('Two source resources resolve to one package filename: ' + relative)
        self.names[relative.casefold()] = key
        self.paths[key] = relative
        return relative


class ModelResourcePlan:
    def __init__(self, stage_dir, source_mdl, scene_writers=None, *, output_mdl=None,
                 package_source_dir=None, package_stage_dir=None, allocation=None,
                 bone_names=None, written_plys=()):
        self.stage_dir = os.path.abspath(stage_dir)
        self.source_mdl = os.path.abspath(source_mdl)
        self.source_dir = os.path.dirname(self.source_mdl)
        self.package_source_dir = os.path.abspath(package_source_dir or self.source_dir)
        self.package_stage_dir = os.path.abspath(package_stage_dir or self.stage_dir)
        self.allocation = allocation or ResourceAllocation(self.package_source_dir, self.package_stage_dir)
        self.allocation.check_scope(self.package_source_dir, self.package_stage_dir)
        self._source_root = _identity(self.package_source_dir)
        if (os.path.commonpath((self._source_root, _identity(self.source_dir))) != self._source_root
                or os.path.commonpath((_identity(self.package_stage_dir), _identity(self.stage_dir)))
                != _identity(self.package_stage_dir)
                or os.path.normcase(os.path.relpath(self.source_dir, self.package_source_dir))
                != os.path.normcase(os.path.relpath(self.stage_dir, self.package_stage_dir))):
            raise ValueError('Model resource plan must retain its package directory relationship')
        self.output_mdl = os.path.abspath(output_mdl) if output_mdl else None
        self.material_directory = os.path.dirname(self.output_mdl) if self.output_mdl else self.stage_dir
        self.scene_writers = scene_writers or {}
        self.bone_names = bone_names or {}
        self.written_plys = set(self.scene_writers) | {_identity(source) for source in written_plys if source}
        self.rig_variant = (hashlib.sha256(json.dumps(
            [_identity(self.source_mdl), sorted(self.bone_names.items())],
            ensure_ascii=True).encode('utf-8')).hexdigest()[:12]
            if self.bone_names else '')
        self.paths = {}
        self.resources = {}
        self.material_outputs = {}
        self.copied = []
        self.missing = []
        self.localized = []
        self.export_recovery = []

    def _destination(self, relative):
        from .sidecar_files import _inside
        # A nested MDL can legitimately point to ../103.mtl inside its complete
        # entity package. Validate the write against that package, not the child.
        target = os.path.abspath(os.path.join(self.stage_dir, relative))
        name = relative_path(os.path.relpath(target, self.package_stage_dir))
        return _inside(self.package_stage_dir, name)

    def allocate_ply(self, source, *, variant=''):
        """Different MDL directories cannot share model-relative MTL tokens."""
        key = (_identity(source), variant)
        owner = _identity(self.material_directory)
        first = self.allocation.ply_material_roots.setdefault(key, owner)
        if first != owner:
            suffix = 'mdl_' + hashlib.sha256(_identity(self.source_dir).encode('utf-8')).hexdigest()[:12]
            variant = variant + '_' + suffix if variant else suffix
        return self.allocation.output_path(source, variant=variant)

    def material_reference(self, destination):
        # _destination expands Windows 8.3 TEMP aliases; compare like paths.
        return os.path.relpath(os.path.realpath(destination),
                               os.path.realpath(self.material_directory)).replace('\\', '/')

    def output_path(self, source):
        """Allocate an output name from a resolved source, never its read token."""
        key = _identity(source)
        if key in self.paths:
            return self.paths[key]
        variant = self.rig_variant if source.casefold().endswith('.anm') else ''
        if self.bone_names and source.casefold().endswith('.ply') and key not in self.written_plys:
            with open(filesystem_path(source), 'rb') as handle:
                skin = read_layout(handle.read())['skin']
            if any(name in self.bone_names for name in skin):
                variant = self.rig_variant
        relative = (self.allocate_ply(source, variant=variant) if source.casefold().endswith('.ply')
                    else self.allocation.output_path(source, variant=variant))
        relative = os.path.relpath(os.path.join(self.package_stage_dir, relative),
                                  self.stage_dir).replace('\\', '/')
        self.paths[key] = relative
        return relative

    def reference(self, value, *, fallback=None):
        source = resource_read_path(self.source_dir, value)
        if not os.path.isfile(filesystem_path(source)):
            allocated = self.paths.get(_identity(source))
            if allocated is not None and os.path.isfile(filesystem_path(self._destination(allocated))):
                return allocated  # A recovered shared VOL already has its package filename.
            try:
                local = relative_path(normalized_read_reference(value))
                if os.path.isfile(filesystem_path(self._destination(local))):
                    return local  # A PLY/VOL already written from this scene.
            except ValueError:
                pass
            if fallback is not None:
                row = {'object': os.path.basename(self.source_mdl),
                       'resource_recovery': 'lod_reused', 'source_reference': str(value),
                       'output_reference': fallback}
                if row not in self.export_recovery:
                    self.export_recovery.append(row)
                return fallback
            if value not in self.missing:
                self.missing.append(value)
            try:
                return relative_path(normalized_read_reference(value))
            except ValueError:
                return str(value).replace('\\', '/')
        relative = self.output_path(source)
        self.resources.setdefault(_identity(source), {'source': source, 'relative': relative})
        if normalized_read_reference(value) != relative:
            row = {'source_reference': str(value), 'output_reference': relative}
            if row not in self.localized:
                self.localized.append(row)
        return relative

    def rewrite_mdl(self, text):
        from .sidecar_files import _flatten, _nodes
        edits = []
        lod_outputs = {}
        for node in _flatten(_nodes(text)):
            reference = node['reference']
            if reference is None:
                if (node['animation_sequence'] and node['argument']
                        and not any(child['kind'] == 'file' for child in node['children'])):
                    # Sequence identity is a gameplay name, not an output
                    # filename. An external conventional ANM gets an explicit
                    # file command rather than changing that sequence name.
                    conventional = node['argument'] + '.anm'
                    source = resource_read_path(self.source_dir, conventional)
                    if os.path.isfile(filesystem_path(source)):
                        output = self.reference(conventional)
                        if output != normalized_read_reference(conventional):
                            edits.append((node['end'] - 1, node['end'] - 1,
                                          ' {file "' + output + '"}'))
                continue
            parent = node['parent']
            lod = parent if (node['kind'] == 'volumeview' and parent
                             and parent['render_lod']) else None
            # Keep the level's position and any trailing Off/SpriteView. A
            # missing lower mesh uses the nearest preceding available detail.
            output = self.reference(reference, fallback=lod_outputs.get(id(lod)) if lod else None)
            if lod is not None and reference not in self.missing:
                lod_outputs[id(lod)] = output
            if output != reference.replace('\\', '/'):
                edits.append((*node['reference_span'], output))
        for start, end, output in sorted(edits, reverse=True):
            text = text[:start] + output + text[end:]
        return text

    def stage_animations(self):
        """Complete external MDL animation dependencies without rebaking keys."""
        for row in self.resources.values():
            if row['relative'].casefold().endswith('.anm'):
                self._copy(row['source'], row['relative'])

    def write_payload(self, source, relative, payload, *, materials_staged=False):
        """Register an edited instance as a resource with the original MTL owner."""
        destination = self._destination(relative)
        os.makedirs(filesystem_path(os.path.dirname(destination)), exist_ok=True)
        with open(filesystem_path(destination), 'wb') as handle:
            handle.write(payload)
        self.resources[(_identity(source), relative)] = {
            'source': source, 'relative': relative, 'materials_staged': materials_staged}

    def _copy(self, source, relative):
        destination = self._destination(relative)
        if not os.path.isfile(filesystem_path(destination)):
            os.makedirs(filesystem_path(os.path.dirname(destination)), exist_ok=True)
            writer = self.scene_writers.get(_identity(source))
            if writer:
                writer(filesystem_path(destination))
            elif self.bone_names and relative.casefold().endswith(('.anm', '.ply')):
                from .anm_io import rewrite_bone_names
                from .native_ply_layout import rewrite_skin_names
                with open(filesystem_path(source), 'rb') as handle:
                    raw = handle.read()
                rewrite = rewrite_bone_names if relative.casefold().endswith('.anm') else rewrite_skin_names
                with open(filesystem_path(destination), 'wb') as handle:
                    handle.write(rewrite(raw, self.bone_names))
            else:
                # Staged MTLs can be patched after copying. Source read-only
                # permissions must not make the independent working copy
                # unwritable; original attributes are not changed.
                shutil.copyfile(filesystem_path(source), filesystem_path(destination))
            if relative not in self.copied:
                self.copied.append(relative)
        return destination

    def _stage_materials(self, source_ply, relative, *, preserve_invalid=False):
        destination = self._destination(relative)
        with open(filesystem_path(destination), 'rb') as handle:
            raw = handle.read()
        if preserve_invalid:
            try:
                read_layout(raw)
            except (ValueError, RuntimeError, struct.error) as error:
                self.export_recovery.append({'route_recovery': 'source_mesh_opaque',
                                             'object': relative + ': ' + str(error)})
                return
        patched = self.fit_skin_draws(relative, self._material_payload(source_ply, relative, raw))
        if patched != raw:
            with open(filesystem_path(destination), 'wb') as handle:
                handle.write(patched)

    def fit_skin_draws(self, name, raw, *, record_limit=None):
        try:
            patched = rewrite_skin_draws(raw, record_limit=record_limit or 65535)
        except SkinDrawRecoveryError as error:
            if record_limit is not None:
                raise  # A scene-backed part can use the multipart writer.
            row = {'route_recovery': 'skin_draw_preserved', 'object': name + ': ' + str(error)}
            patched = raw
        else:
            if patched is raw:
                return raw
            row = {'route_recovery': 'skin_draw_split', 'object': name}
        if row not in self.export_recovery:
            self.export_recovery.append(row)
        return patched

    def scene_material_payload(self, obj, source_ply, raw, *, copy_textures=True):
        """Bind primary and retained LOD MTLs to this live render instance."""
        primary = obj.get('gem2_ply_source')
        materials = [slot.material for slot in obj.material_slots]
        if _identity(source_ply) != _identity(primary):
            with open(filesystem_path(primary), 'rb') as handle:
                primary_layout = read_layout(handle.read())
            donors = {}
            for section, material in zip(primary_layout['meshes'], materials):
                token = section['material']
                if token and material is not None:
                    source = resolve_ply_material_path(primary,
                        token if token.casefold().endswith('.mtl') else token + '.mtl', self.source_mdl)
                    donors.setdefault(_identity(source), []).append(material)
            materials = []
            occurrences = {}
            for section in read_layout(raw)['meshes']:
                token = section['material']
                source = resolve_ply_material_path(source_ply,
                    token if token.casefold().endswith('.mtl') else token + '.mtl', self.source_mdl) if token else ''
                key = _identity(source) if source else ''
                choices = donors.get(key, [])
                occurrence = occurrences.get(key, 0)
                materials.append(choices[min(occurrence, len(choices) - 1)] if choices else None)
                occurrences[key] = occurrence + 1
        # Retained LODs bypass the primary template writer. Apply their own
        # live material's culling/blend edits before localizing its MTL name.
        # Keep all other native flags, palettes and vertex records intact.
        from .native_material import template_mesh_flags
        data = bytearray(raw)
        for section, material in zip(read_layout(raw)['meshes'], materials):
            if section['count'] and material is not None:
                flags = template_mesh_flags(material, section['flags'])
                # LOD authors may choose different native culling. Propagate
                # an actual edit, retaining that choice on untouched imports.
                imported_flags = material.get('gem2_ply_mesh_flags')
                if (imported_flags is not None and material.get('gem2_two_sided')
                        == bool(int(imported_flags) & 1)):
                    flags = (flags & ~1) | (section['flags'] & 1)
                struct.pack_into('<I', data, section['flags_offset'], flags)
        return self._material_payload(source_ply, self.output_path(source_ply), bytes(data), materials,
                                      copy_textures=copy_textures)

    def _restore_material(self, material, allocated, output, *, copy_textures):
        """Emit a lost sidecar from the live material without rebuilding its PLY."""
        key = os.path.normcase(os.path.normpath(allocated))
        destination = self._destination(output)
        if key not in self.allocation.generated_materials:
            from .gem2_export import _material_key, _stage_material_textures
            from .mtl_io import export_mtl, material_wants_bump
            from .multipart_export import _stage_flat_diffuse
            from .export_recovery import material_recovery
            directory = os.path.dirname(destination)
            os.makedirs(filesystem_path(directory), exist_ok=True)
            bump = {material.name} if material_wants_bump(material) else set()
            textures = _stage_material_textures(directory, [material], bump) if copy_textures else {}
            refs = textures.get(_material_key(material), {})
            rows = refs.get('_export_recovery', [])
            self.export_recovery.extend(rows)
            if not any(row.get('material_recovery') == 'material_restored' for row in rows):
                self.export_recovery.append(material_recovery(
                    material, 'material_restored', os.path.basename(destination)))
            refs = _stage_flat_diffuse(directory, material, refs)
            export_mtl(destination, material, 'BUMP' if bump else 'SIMPLE', texture_names=refs)
            self.allocation.generated_materials.add(key)
        return destination

    def _material_payload(self, source_ply, relative, raw, materials=None, *, copy_textures=True):
        destination = self._destination(relative)
        layout = read_layout(raw)
        edits = []
        for slot, mesh in enumerate(layout['meshes']):
            token = mesh['material']
            if not token:
                continue
            has_extension = token.casefold().endswith('.mtl')
            material = token if has_extension else token + '.mtl'
            source = resolve_ply_material_path(source_ply, material, self.source_mdl)
            donor = materials[slot] if materials is not None and slot < len(materials) else None
            if donor is not None:
                source = donor.get('gem2_mtl_source') or donor.get('gem2_ply_mtl_source') or source
            source_exists = os.path.isfile(filesystem_path(source))
            if not source_exists and donor is None:
                # An already-emitted authored/generic material is not a
                # missing native sidecar merely because no source file owns it.
                local = os.path.abspath(os.path.join(self.material_directory, material.replace('\\', '/')))
                if not os.path.isfile(filesystem_path(local)) and material not in self.missing:
                    self.missing.append(material)
                continue
            variant = self.allocation.material_variants.get(donor.as_pointer(), '') if donor is not None else ''
            filename = (self.allocation.material_filenames.get(donor.as_pointer())
                        if donor is not None else None)
            allocated = (self.allocation.output_path(os.path.join(
                self.source_dir, '_gem2_materials', filename)) if filename else
                self.allocation.output_path(source, variant=variant))
            recovery = (self.allocation.material_name_recovery.get(donor.as_pointer())
                        if donor is not None else None)
            if recovery and recovery not in self.export_recovery:
                self.export_recovery.append(recovery)
            output = os.path.relpath(os.path.join(self.package_stage_dir, allocated), self.stage_dir).replace('\\', '/')
            if source_exists:
                material_destination = self._copy(source, output)
                self.material_outputs.setdefault(_identity(source), set()).add(output)
                # The allocator already owns the package-relative filename. A
                # resolved destination can expand a Windows 8.3 TEMP alias while
                # package_stage_dir still uses it; relpath would invent an escape.
                self.allocation.material_outputs.setdefault(_identity(source), set()).add(allocated)
                if donor is not None:
                    donors = self.allocation.material_donors.setdefault(
                        os.path.normcase(os.path.normpath(allocated)), [])
                    if donor not in donors:
                        donors.append(donor)
            else:
                # This output is complete, including its staged shader maps.
                # Do not send the missing source back through the copy writer.
                material_destination = self._restore_material(
                    donor, allocated, output, copy_textures=copy_textures)
            # GEM resolves the PLY's MTL token from the owning MDL directory.
            # PLY-local ../ paths pass a filesystem/reimport check but load the
            # dummy material in-game when the PLY lives under _gem2_shared.
            reference = self.material_reference(material_destination)
            if not has_extension:
                reference = reference[:-4]
            # Preserve the native spelling when the same relationship holds.
            # A changed name is the only reason to rebuild its length byte.
            if normalized_read_reference(token) == reference:
                continue
            encoded = reference.encode('ascii')
            if len(encoded) > 255:
                raise ValueError('Localized native material reference exceeds 255 bytes: ' + reference)
            start, end = mesh['material_span']
            edits.append((start, end, bytes((len(encoded),)) + encoded))
        for start, end, replacement in sorted(edits, reverse=True):
            raw = raw[:start] + replacement + raw[end:]
        if edits:
            # Assert that material-name surgery did not touch a single bind,
            # palette, FVF, vertex record, index or opaque trailing byte.
            checked = read_layout(raw)
            original = layout['raw']
            if (original[layout['offset']:] != raw[checked['offset']:]
                    or checked['skin'] != layout['skin']
                    or len(checked['meshes']) != len(layout['meshes'])
                    or any({key: row[key] for key in ('fvf', 'first', 'count', 'flags', 'palette')}
                           != {key: old[key] for key in ('fvf', 'first', 'count', 'flags', 'palette')}
                           for row, old in zip(checked['meshes'], layout['meshes']))):
                raise ValueError('Native resource localization changed mesh data')
        return raw

    def stage(self, *, process_preexisting=False, preserve_invalid_plys=False):
        for row in self.resources.values():
            source, relative = row['source'], row['relative']
            existed = os.path.isfile(filesystem_path(self._destination(relative)))
            self._copy(source, relative)
            if (relative.casefold().endswith('.ply') and not row.get('materials_staged')
                    and (process_preexisting or not existed)):
                self._stage_materials(source, relative, preserve_invalid=preserve_invalid_plys)
        return self.copied, self.missing

    def material_map(self, output_root=None):
        """Rebase explicit MTL copies for the native texture/material writer."""
        root = os.path.realpath(output_root or self.stage_dir)
        return {source: {relative_path(os.path.relpath(self._destination(relative), root))
                         for relative in names}
                for source, names in self.material_outputs.items()}
