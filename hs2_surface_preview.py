"""Retain HS2 reflectance on native PLY round trips without altering game RGB.

GOH diffuse/normal maps already contain the verified source layer composites.
Its Phong/Toon specular slot cannot represent Principled metallic/roughness.
Keep that remaining source data beside the MTL for Blender editing/inspection;
the engine continues to read only its ordinary native material resources.
"""
import hashlib
import json
import math
from pathlib import Path

import bpy

from .texture_export import TextureStager

FILENAME = '.gem2_hs2_surface.json'
FORMAT = 'gem2-hs2-surface-preview-1'
SOCKETS = ('Roughness', 'Metallic', 'Specular IOR Level')
NORMAL_ENCODING = 'goh-ag-inverted-green-1'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _upstream(socket):
    seen = set()
    while socket.is_linked:
        node = socket.links[0].from_node
        output = socket.links[0].from_socket
        if node.type != 'REROUTE':
            return node, output
        if node.as_pointer() in seen:
            raise ValueError('cyclic source surface graph')
        seen.add(node.as_pointer())
        socket = node.inputs[0]
    return None, socket


def write(directory, mesh, packed_normals=None):
    """Called in the export staging transaction, with final material names."""
    if mesh.get('mowas2_source_mode') != 'hs2':
        return
    directory = Path(directory)
    folder = directory / 'hs2_surface'
    stager = None
    entries = {}
    for material in mesh.data.materials:
        path = directory / (material.name + '.mtl') if material else None
        if not path or not path.is_file() or not material.use_nodes:
            continue
        tree = material.node_tree
        output = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
        shader, _ = _upstream(output.inputs['Surface']) if output else (None, None)
        if shader is None or shader.type != 'BSDF_PRINCIPLED':
            continue
        sockets = {}
        for name in SOCKETS:
            socket = shader.inputs.get(name)
            if socket is None:
                continue
            node, output = _upstream(socket)
            if node is None:
                value = float(output.default_value)
                if math.isfinite(value) and 0. <= value <= 1.:
                    sockets[name] = dict(value=value)
                continue
            if node.type != 'TEX_IMAGE' or node.image is None or output.name not in {'Color', 'Alpha'}:
                print('[hs2-surface] unrepresented source socket:', material.name, name)
                continue
            vector, _ = _upstream(node.inputs['Vector'])
            if vector is not None and not (vector.type == 'UVMAP' and
                    vector.uv_map in {'', mesh.data.uv_layers.active.name}):
                print('[hs2-surface] unrepresented source UV:', material.name, name)
                continue
            if stager is None:
                folder.mkdir(exist_ok=True)
                stager = TextureStager(str(folder))
            ref = stager.stage(node.image, role='surface-preview', source_label=material.name+':'+name)
            file = Path(ref['path'])
            sockets[name] = dict(file=file.relative_to(directory).as_posix(), sha256=_sha(file),
                colorspace=node.image.colorspace_settings.name, alpha_mode=node.image.alpha_mode,
                output=output.name, interpolation=node.interpolation, extension=node.extension)
        normal, _ = _upstream(shader.inputs['Normal'])
        if normal and normal.type == 'NORMAL_MAP' and not normal.inputs['Strength'].is_linked:
            sockets['Normal Strength'] = dict(value=float(normal.inputs['Strength'].default_value))
        entry = dict(mtl_sha256=_sha(path), sockets=sockets)
        # The exporter supplies this only after actually packing a verified
        # OpenGL source map into GOH A/G/B. Never infer packing from a filename
        # or reinterpret arbitrary imported native normals.
        stem = (packed_normals or {}).get(material.name)
        if stem:
            image_path = next((directory / (stem + ext) for ext in ('.dds', '.tga')
                               if (directory / (stem + ext)).is_file()), None)
            if image_path:
                entry['normal'] = dict(encoding=NORMAL_ENCODING,
                    file=image_path.name, sha256=_sha(image_path))
        if sockets or 'normal' in entry:
            entries[path.name.casefold()] = entry
    if entries:
        (directory / FILENAME).write_text(json.dumps(dict(format=FORMAT, materials=entries),
            ensure_ascii=True, indent=2), encoding='utf8')


def load(mtl_path):
    """Validate a local material's optional surface maps before cache selection."""
    path = Path(mtl_path).resolve()
    sidecar = path.parent / FILENAME
    if not sidecar.is_file():
        return None
    try:
        document = json.loads(sidecar.read_text(encoding='utf8'))
        if document.get('format') != FORMAT:
            return None
        entry = document['materials'].get(path.name.casefold())
        if entry is None:
            return None
        if entry['mtl_sha256'] != _sha(path):
            raise ValueError('native material changed')
        rows = {}
        for name, row in entry['sockets'].items():
            if name not in SOCKETS + ('Normal Strength',):
                raise ValueError('unknown surface socket')
            if 'value' in row:
                value = float(row['value'])
                if not math.isfinite(value) or not 0. <= value <= (10. if name=='Normal Strength' else 1.):
                    raise ValueError('invalid surface scalar')
                rows[name] = dict(value=value)
            else:
                file = (path.parent / row['file']).resolve()
                if (not file.is_relative_to(path.parent) or not file.is_file() or _sha(file) != row['sha256']
                        or row['output'] not in {'Color', 'Alpha'}):
                    raise ValueError('surface image changed or missing')
                rows[name] = dict(row, path=str(file))
        normal = entry.get('normal')
        if normal is not None:
            file = (path.parent / normal['file']).resolve()
            if (normal['encoding'] != NORMAL_ENCODING or not file.is_relative_to(path.parent)
                    or not file.is_file() or _sha(file) != normal['sha256']):
                raise ValueError('native normal encoding or image changed')
            from .mtl_source import parse_mtl_bytes
            if parse_mtl_bytes(path.read_bytes())['bump'] != file.stem:
                raise ValueError('native normal does not match material')
            normal = dict(normal, path=str(file))
        return dict(sockets=rows, normal=normal, signature=hashlib.sha256(
            json.dumps(entry,sort_keys=True).encode()).hexdigest())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print('[hs2-surface] retain native material; optional source surface unavailable:', path.name, str(exc))
        return None


def apply(material, shader, plan):
    if plan is None:
        return
    normal_plan = plan.get('normal')
    normal, _ = _upstream(shader.inputs['Normal'])
    if normal_plan and normal and normal.type == 'NORMAL_MAP':
        source, _ = _upstream(normal.inputs['Color'])
        if source and source.type == 'TEX_IMAGE':
            # Own the decoding image; do not relabel a shared/user datablock.
            image = bpy.data.images.load(normal_plan['path'], check_existing=False)
            image.colorspace_settings.name = 'Non-Color'
            image.alpha_mode = 'CHANNEL_PACKED'
            source.image = image
            nodes, links = material.node_tree.nodes, material.node_tree.links
            split = nodes.new('ShaderNodeSeparateColor')
            split.mode = 'RGB'
            green = nodes.new('ShaderNodeMath')
            green.operation = 'SUBTRACT'; green.inputs[0].default_value = 1.
            combined = nodes.new('ShaderNodeCombineColor')
            combined.mode = 'RGB'
            combined.name = combined.label = 'HS2 native AG normal decode'
            links.new(source.outputs['Color'], split.inputs['Color'])
            links.new(split.outputs['Green'], green.inputs[1])
            links.new(source.outputs['Alpha'], combined.inputs['Red'])
            links.new(green.outputs[0], combined.inputs['Green'])
            links.new(split.outputs['Blue'], combined.inputs['Blue'])
            links.new(combined.outputs['Color'], normal.inputs['Color'])
            material['gem2_hs2_native_normal_encoding'] = NORMAL_ENCODING
    for name, row in plan['sockets'].items():
        if name == 'Normal Strength':
            normal, _ = _upstream(shader.inputs['Normal'])
            if normal and normal.type == 'NORMAL_MAP':
                normal.inputs['Strength'].default_value = row['value']
            continue
        socket = shader.inputs[name]
        if 'value' in row:
            for link in list(socket.links):
                material.node_tree.links.remove(link)
            socket.default_value = row['value']
        else:
            # Separate images preserve the user's existing datablock treatment.
            image = bpy.data.images.load(row['path'], check_existing=False)
            image.colorspace_settings.name = row['colorspace']
            image.alpha_mode = row['alpha_mode']
            node = material.node_tree.nodes.new('ShaderNodeTexImage')
            node.name = node.label = 'HS2 retained ' + name
            node['gem2_hs2_surface_preview_only'] = True
            node.image = image
            node.interpolation, node.extension = row['interpolation'], row['extension']
            material.node_tree.links.new(node.outputs[row['output']], socket)
    material['gem2_hs2_surface_preview'] = FORMAT
    material['gem2_hs2_surface_preview_signature'] = plan['signature']
