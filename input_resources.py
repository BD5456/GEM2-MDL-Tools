"""Read-only dependency checks, written for GEM2 tools without vendor code."""
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import struct
from urllib.parse import unquote, urlsplit
import zipfile

from .support_diagnostics import trace_operation

MODEL_EXTENSIONS = {'.fbx', '.obj', '.gltf', '.glb'}
MAX_FILES = 10000
MAX_READ = 64 * 1024 * 1024


def _tokens(text):
    return [part.strip('"\'') for part in shlex.split(text, comments=True, posix=False)]


def _safe_name(value):
    name = str(value).replace('\\', '/')
    parts = PurePosixPath(name).parts
    if (not name or name.startswith('/') or any(p in {'..', ''} for p in parts)
            or any(':' in p for p in parts)):
        raise ValueError('unsafe_resource_path: ' + name)
    return str(PurePosixPath(name))


class Bundle:
    def __init__(self, source, extra=''):
        self.source = Path(source).resolve()
        self.archive = None
        self.files = {}
        self.file_count = 0
        self.issues = []
        if self.source.suffix.lower() == '.zip':
            self.archive = zipfile.ZipFile(self.source)
            try:
                entries = self.archive.infolist()
                if len(entries) > MAX_FILES:
                    raise ValueError('resource_scan_limit')
                for entry in entries:
                    if entry.is_dir():
                        continue
                    name = _safe_name(entry.filename)
                    if stat.S_ISLNK(entry.external_attr >> 16):
                        raise ValueError('archive_link: ' + name)
                    self.files.setdefault(name.casefold(), []).append((name, entry))
                    self.file_count += 1
            except Exception:
                self.archive.close()
                raise
        else:
            root = self.source if self.source.is_dir() else self.source.parent
            self._scan(root, '')
        try:
            if extra:
                self._scan(Path(extra).resolve(), '@textures/')
        except Exception:
            self.close()
            raise

    def _scan(self, root, prefix):
        if not root.is_dir():
            raise ValueError('texture_folder_missing: ' + str(root))
        visited = 0
        for directory, dirs, files in os.walk(root, followlinks=False):
            current = Path(directory)
            visited += 1
            if visited > MAX_FILES:
                raise ValueError('resource_scan_limit')
            dirs[:] = [name for name in dirs if not (current / name).is_symlink()
                       and (current / name).resolve().is_relative_to(root)
                       and len((current / name).relative_to(root).parts) <= 12]
            for filename in files:
                path = current / filename
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    continue
                if self.file_count >= MAX_FILES:
                    raise ValueError('resource_scan_limit')
                name = prefix + path.relative_to(root).as_posix()
                self.files.setdefault(name.casefold(), []).append((name, path))
                self.file_count += 1

    def close(self):
        if self.archive:
            self.archive.close()

    def read(self, entry):
        name, location = entry
        size = location.file_size if isinstance(location, zipfile.ZipInfo) else location.stat().st_size
        if size > MAX_READ:
            raise ValueError('resource_read_limit: ' + name)
        if isinstance(location, zipfile.ZipInfo):
            return self.archive.read(location)
        return location.read_bytes()

    def resolve(self, owner, reference, role):
        if reference.startswith('data:'):
            return {'owner': owner, 'reference': 'data URI', 'role': role, 'status': 'embedded'}
        value = unquote(reference).replace('\\', '/')
        # Network references are reported; checking dependencies never fetches them.
        uri = urlsplit(value)
        if uri.scheme and not re.match(r'^[A-Za-z]:/', value):
            return {'owner': owner, 'reference': reference, 'role': role, 'status': 'external'}
        from posixpath import normpath, dirname
        joined = normpath(dirname(owner) + '/' + value) if dirname(owner) else normpath(value)
        exact = self.files.get(joined.casefold(), []) if not joined.startswith(('/', '../')) else []
        if not exact and os.path.isabs(value):
            normalized = os.path.normcase(os.path.abspath(value))
            exact = [entry for entries in self.files.values() for entry in entries
                     if isinstance(entry[1], Path)
                     and os.path.normcase(os.path.abspath(entry[1])) == normalized]
        candidates = exact or [entry for entries in self.files.values() for entry in entries
                               if PurePosixPath(entry[0]).name.casefold() == PurePosixPath(value).name.casefold()]
        status = 'found' if len(candidates) == 1 else 'ambiguous' if candidates else 'missing'
        return {'owner': owner, 'reference': reference, 'role': role, 'status': status,
                'candidates': [entry[0] for entry in candidates]}


def _gltf_document(data, extension):
    if extension == '.gltf':
        return json.loads(data.decode('utf-8-sig'))
    if len(data) < 20 or data[:4] != b'glTF':
        raise ValueError('invalid_glb_header')
    version, total, length, kind = struct.unpack_from('<4I', data, 4)
    if version != 2 or total != len(data) or kind != 0x4E4F534A or 20 + length > len(data):
        raise ValueError('invalid_glb_json')
    return json.loads(data[20:20 + length].decode('utf-8'))


def _fbx_references(data):
    if not data.startswith(b'Kaydara FBX Binary  \x00\x1a\x00'):
        text = data.decode('utf-8-sig', errors='replace')
        return [(ref, False) for ref in re.findall(r'(?:RelativeFilename|FileName|Filename)\s*:\s*"([^"\r\n]+)"', text)]
    version = struct.unpack_from('<I', data, 23)[0]
    header = struct.Struct('<QQQB' if version >= 7500 else '<IIIB')
    nodes, records = 0, []

    def visit(cursor, boundary, depth, holder=None):
        nonlocal nodes
        if depth > 64:
            raise ValueError('fbx_depth_limit')
        while cursor + header.size <= boundary:
            end, properties, length, name_length = header.unpack_from(data, cursor)
            if end == 0:
                return
            nodes += 1
            begin = cursor + header.size
            prop_start = begin + name_length
            child_start = prop_start + length
            if nodes > 200000 or not child_start <= end <= boundary or end <= cursor:
                raise ValueError('invalid_fbx_node')
            name = data[begin:prop_start].decode('ascii', errors='replace')
            local = {'refs': [], 'relative_refs': [], 'embedded': False} if name in {'Video', 'Texture'} else holder
            if local is not None and properties and length >= 5:
                kind, size = data[prop_start:prop_start + 1], struct.unpack_from('<I', data, prop_start + 1)[0]
                if kind in {b'S', b'R'} and prop_start + 5 + size <= child_start:
                    value = data[prop_start + 5:prop_start + 5 + size]
                    if name in {'RelativeFilename', 'FileName', 'Filename'} and kind == b'S':
                        target = 'relative_refs' if name == 'RelativeFilename' else 'refs'
                        reference = value.decode('utf-8', errors='replace')
                        if reference:
                            local[target].append(reference)
                    if name == 'Content' and kind == b'R' and size:
                        local['embedded'] = True
            visit(child_start, end, depth + 1, local)
            if name in {'Video', 'Texture'}:
                # FBX commonly stores both names for one image. Its portable
                # relative reference is authoritative when supplied.
                records.extend((ref, local['embedded'])
                               for ref in (local['relative_refs'] or local['refs']))
            cursor = end
    visit(27, len(data), 0)
    from posixpath import normpath
    def reference_key(reference):
        return normpath(reference.replace('\\', '/')).casefold()
    # Video and Texture can describe the same embedded image. A matching
    # basename alone cannot identify it when separate directories reuse names.
    embedded = {reference_key(ref) for ref, packed in records if packed}
    return [(ref, packed or reference_key(ref) in embedded)
            for ref, packed in records]


@trace_operation('gem2.check_input_file_resources')
def inspect_file(source, texture_directory=''):
    from .i18n import _
    path = Path(source).resolve()
    if not path.exists():
        raise ValueError(_('support.resources.err.path'))
    if path.is_file() and path.suffix.lower() not in MODEL_EXTENSIONS | {'.zip'}:
        raise ValueError(_('support.resources.err.format'))
    bundle = Bundle(path, texture_directory)
    rows, models = [], []
    try:
        if path.is_dir() or path.suffix.lower() == '.zip':
            models = [entry for entries in bundle.files.values() for entry in entries
                      if not entry[0].startswith('@textures/') and Path(entry[0]).suffix.lower() in MODEL_EXTENSIONS]
        else:
            models = bundle.files.get(path.name.casefold(), [])
        if not models:
            raise ValueError(_('support.resources.err.models'))
        pending = list(models)
        visited = set()
        while pending:
            entry = pending.pop(0)
            name = entry[0]
            if name in visited:
                continue
            visited.add(name)
            extension = Path(name).suffix.lower()
            data = bundle.read(entry)
            refs = []
            if extension in {'.gltf', '.glb'}:
                document = _gltf_document(data, extension)
                refs = [(item['uri'], role, False) for key, role in (('buffers', 'buffer'), ('images', 'texture'))
                        for item in document.get(key, []) if item.get('uri')]
            elif extension == '.obj':
                for line in data.decode('utf-8-sig', errors='replace').splitlines():
                    match = re.match(r'^\s*mtllib\s+(.+?)\s*$', line)
                    if match:
                        refs.extend((value, 'material', False) for value in _tokens(match[1]))
            elif extension == '.mtl':
                for line in data.decode('utf-8-sig', errors='replace').splitlines():
                    match = re.match(r'^\s*(map_\w+|bump|disp|decal|refl)\s+(.+?)\s*$', line, re.I)
                    if not match:
                        continue
                    fields = _tokens(match[2])
                    while fields and fields[0].startswith('-'):
                        option = fields.pop(0).lower()
                        if option in {'-s', '-o', '-t'}:
                            for _axis in range(3):
                                try:
                                    float(fields[0])
                                except (ValueError, IndexError):
                                    break
                                fields.pop(0)
                        else:
                            del fields[:2 if option == '-mm' else 1]
                    if fields:
                        refs.append((' '.join(fields), 'texture', False))
            elif extension == '.fbx':
                refs = [(value, 'texture', packed) for value, packed in _fbx_references(data)]
            for reference, role, packed in refs:
                row = ({'owner': name, 'reference': reference, 'role': role, 'status': 'embedded'} if packed
                       else bundle.resolve(name, reference, role))
                if row not in rows:
                    rows.append(row)
                if role == 'material' and row['status'] == 'found':
                    pending.extend(bundle.files[row['candidates'][0].casefold()])
                if len(rows) > MAX_FILES:
                    raise ValueError('resource_scan_limit')
        return {'source': str(path), 'texture_directory': texture_directory,
                'models': [entry[0] for entry in models], 'dependencies': rows,
                'issues': [row for row in rows if row['status'] not in {'found', 'embedded'}],
                'file_contents_decoded': False, 'read_only': True}
    finally:
        bundle.close()


@trace_operation('gem2.check_selected_resources')
def inspect_selected(context):
    """Inspect nested material image nodes without creating image datablocks."""
    import bpy
    rows = []
    meshes = [obj for obj in context.selected_objects if obj.type == 'MESH']
    if not meshes:
        from .i18n import _
        raise ValueError(_('support.resources.err.mesh'))
    for obj in meshes:
        for slot in obj.material_slots:
            mat = slot.material
            pending, visited = ([mat.node_tree] if mat and mat.use_nodes else []), set()
            while pending:
                tree = pending.pop()
                if tree is None or tree.as_pointer() in visited:
                    continue
                visited.add(tree.as_pointer())
                for node in tree.nodes:
                    if node.type == 'GROUP':
                        pending.append(node.node_tree)
                    if node.type != 'TEX_IMAGE' or not node.image:
                        continue
                    image = node.image
                    path = bpy.path.abspath(image.filepath, library=image.library)
                    if image.source in {'TILED', 'SEQUENCE'}:
                        # A token path is not a missing ordinary image. Full
                        # tile/frame coverage is outside this static check.
                        rows.append({'owner': obj.name + '/' + mat.name, 'reference': path or image.name,
                                     'role': 'texture', 'status': 'unverified', 'image': image.name,
                                     'image_source': image.source})
                        continue
                    packed = bool(image.packed_file or image.source in {'GENERATED', 'VIEWER'})
                    exists = Path(path).is_file() if path else False
                    status = ('embedded' if packed else 'found' if exists else 'missing')
                    if (packed or exists) and min(image.size) <= 0:
                        status = 'undecodable'
                    rows.append({'owner': obj.name + '/' + mat.name, 'reference': path or image.name,
                                 'role': 'texture', 'status': status, 'image': image.name})
    return {'source': 'selected_meshes', 'models': [obj.name for obj in meshes],
            'dependencies': rows, 'issues': [row for row in rows if row['status'] not in {'found', 'embedded'}],
            'file_contents_decoded': False, 'read_only': True}
