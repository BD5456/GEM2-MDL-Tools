"""Read-only KKS renderer identities, including hair mounted in accessory slots.

Workbench sources require the final PMX hash and original metadata hash from
report.json. Native exports use their exact texture instance IDs, not slot
numbers, atlas colors or a fuzzy material-name match. No geometry is inferred.
"""
import hashlib
import json
from pathlib import Path
import re

try:
    from .material_semantic import ANIMAL_EAR_RE, has_hair_identity
except ImportError:
    from material_semantic import ANIMAL_EAR_RE, has_hair_identity


_MAX_JSON = 32 * 1024 * 1024
_INSTANCE = re.compile(r'(?:_kkcf_m|kkwb_(?:graded|eye_surface)_)(-?\d+)(?=\D|$)', re.I)
_STRANDS = re.compile(
    r'(?:front|back|side|top|long|short)[ _-]*hair|hair[ _-]*(?:front|back|side|strand|mesh|ext)'
    r'|(?:^|[^a-z])(?:bangs?|braids?|sidelocks?|forelock|ahoge|ponytail|twintail)(?:[^a-z]|$)'
    r'|(?:^|[_ -])[fbs][ _-]+hair(?=$|[_ .-]|\d)'
    r'|hair[ _-]+[fbs](?=$|[_ .-]|\d)'
    r'|侧发|側髮|側髪|横髪|刘海|劉海|後ろ髪|つむじ', re.I)
_EARS = re.compile(r'(?:^|[_ -])ears?(?=$|[_ .-]|\d)', re.I)
_RIGID = re.compile(
    r'headset|earphone|hair[ _-]*(?:clip|band|pin|ornament)|ribbon|(?:^|[_ -])bow(?:$|[_ .-])'
    r'|(?:^|[^a-z])(?:halo|hat|cap|helmet|headgear|eyeglasses)(?:$|[^a-z])'
    r'|髪飾|髪留|发夹|髮夾|发箍|髮箍|发饰|髮飾|蝴蝶结|蝴蝶結|光环|光環|头盔|頭盔', re.I)
_PROTECTED = re.compile(r'(?:^|[_ /-])(?:skin|eye|eyew|hitomi|sirome|weapon|rifle|gun)(?:$|[_ /-])', re.I)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        # The native exporter repeats unused shader properties such as _Color.
        # Accept those exactly as its own loader does; identity/render/hash
        # fields must remain unambiguous and are never overridden.
        if key in result and not key.startswith('_'):
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_jsonc(path):
    """KKS JSON has comments/trailing commas; keep quoted paths byte-literal."""
    path = Path(path)
    if path.stat().st_size > _MAX_JSON:
        raise ValueError('KKS metadata too large')
    value = path.read_text('utf-8-sig')
    output, index, quoted = [], 0, False
    while index < len(value):
        char = value[index]
        if quoted:
            output.append(char)
            if char == '\\':
                index += 1
                if index < len(value):
                    output.append(value[index])
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
            output.append(char)
        elif value.startswith('//', index):
            end = value.find('\n', index)
            index = len(value) if end < 0 else end
            output.append('\n')
            continue
        elif value.startswith('/*', index):
            end = value.find('*/', index + 2)
            if end < 0:
                raise ValueError('unterminated JSON comment')
            index = end + 2
            output.append(' ')
            continue
        elif char == ',':
            # Only remove commas outside strings. Look through comments too.
            cursor = index + 1
            while cursor < len(value):
                if value[cursor].isspace():
                    cursor += 1
                elif value.startswith('//', cursor):
                    end = value.find('\n', cursor)
                    cursor = len(value) if end < 0 else end
                elif value.startswith('/*', cursor):
                    end = value.find('*/', cursor + 2)
                    if end < 0:
                        raise ValueError('unterminated JSON comment')
                    cursor = end + 2
                else:
                    break
            if cursor < len(value) and value[cursor] not in '}]':
                output.append(char)
        else:
            output.append(char)
        index += 1
    data = json.loads(''.join(output), object_pairs_hook=_unique_pairs,
                      parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)))
    if not isinstance(data, dict):
        raise ValueError('KKS metadata is not an object')
    return data


def _true(value):
    return value is True or (isinstance(value, str) and value.casefold() == 'true')


def _path(value, root):
    path = Path(str(value).replace('\\', '/'))
    return (path if path.is_absolute() else root / path).resolve()


def _recorded_file(report, path, root):
    files = report.get('source_files')
    if not isinstance(files, dict):
        return False
    for filename, expected in files.items():
        if _path(filename, root) == path.resolve():
            return isinstance(expected, str) and expected.casefold() == _sha(path)
    return False


def _native_metadata(path):
    data = read_jsonc(path)
    meta = data.get('meta')
    if not isinstance(meta, dict):
        raise ValueError('not native KK/KKS exporter metadata')
    engine = str(meta.get('engine') or '').upper()
    if engine not in ('KK', 'KKS') or not isinstance(data.get('mats'), dict) or not isinstance(data.get('render'), dict):
        raise ValueError('not native KK/KKS exporter metadata')
    return data


def _native_name(key, material):
    return str(material.get('token') or key.rsplit('#', 1)[0])


def _role(shader, render, material_name):
    renderer = str(render.get('render') or '')
    text = renderer + ' ' + str(material_name or '')
    if has_hair_identity(shader, text):
        return 'hair'
    if _PROTECTED.search(shader):
        return 'protected'
    if _true(render.get('chaClot')):
        return 'cloth'
    if _RIGID.search(text):
        return 'ornament'
    if (ANIMAL_EAR_RE.search(text) or
            (_EARS.search(renderer) and (_true(render.get('chaAccs')) or _true(render.get('chaHair'))))):
        return 'ears'
    # ME copies can replace a hair shader with main_item_studio_alpha. The
    # exact same front/side hair renderer remains stronger than that shader.
    if _STRANDS.search(renderer):
        return 'hair'
    return 'accessory' if _true(render.get('chaAccs')) else 'other'


def attach_kks_render_context(snapshot):
    """Attach native names/shaders/renderers using material instance identity."""
    source = snapshot['source']
    root = Path(source['pmx']).resolve().parent
    report_path = root / 'report.json'
    try:
        aliases = None
        report = read_jsonc(report_path) if report_path.is_file() else {}
        if report.get('metadata'):
            if (str(report.get('pmx_sha256') or '').casefold() != source['sha256'].casefold()
                    or _path(report.get('pmx') or '', root) != Path(source['pmx']).resolve()):
                raise ValueError('workbench-final-PMX-hash-mismatch')
            metadata_path = _path(report.get('metadata') or '', root)
            if not _recorded_file(report, metadata_path, root):
                raise ValueError('workbench-native-metadata-hash-mismatch')
            metadata = _native_metadata(metadata_path)
            aliases = read_jsonc(root / '#generateJSON.json')
            evidence = 'kkwb-pmx-and-metadata-hashes'
        else:
            candidates = []
            for path in sorted(root.glob('*.json')):
                try:
                    data = _native_metadata(path)
                except (OSError, ValueError, TypeError, KeyError):
                    continue
                ids = {str(row.get('matId')) for row in data['mats'].values() if isinstance(row, dict)}
                names = {_native_name(key, item) for key, item in data['mats'].items()
                         if isinstance(item, dict)}
                matches = 0
                for row in snapshot['materials']:
                    instance = _INSTANCE.search(str(row.get('diffuse') or ''))
                    if ((instance and instance.group(1) in ids) or
                            (not instance and row.get('name') in names)):
                        matches += 1
                if matches:
                    candidates.append((path, data))
            if not candidates:
                return snapshot
            if len(candidates) != 1:
                raise ValueError('ambiguous-native-KKS-metadata')
            metadata_path, metadata = candidates[0]
            evidence = 'native-texture-instance-and-renderer'

        mats = metadata['mats']
        by_id, by_name = {}, {}
        for key, item in mats.items():
            if isinstance(item, dict):
                by_id.setdefault(str(item.get('matId')), []).append(key)
                by_name.setdefault(_native_name(key, item), []).append(key)
        metadata_sha = _sha(metadata_path)
        pending = []
        for row in snapshot['materials']:
            key = None
            if aliases is not None:
                names = {str(row.get(name) or '') for name in ('name', 'name_en')} - {''}
                targets = set()
                for name in names:
                    alias = aliases.get(name)
                    if isinstance(alias, dict) and isinstance(alias.get('inherit'), str):
                        inherited = alias['inherit']
                        # The generated alias must still name this exact PMX
                        # material; never attach an unrelated slot by index.
                        if inherited.rsplit('#', 1)[0] == name and inherited in aliases:
                            targets.add(inherited)
                if len(targets) == 1:
                    inherited = targets.pop()
                    instance = inherited.rsplit('#', 1)[-1]
                    keys = by_id.get(instance, [])
                    if len(keys) == 1:
                        key = keys[0]
            else:
                instance = _INSTANCE.search(str(row.get('diffuse') or ''))
                keys = (by_id.get(instance.group(1), []) if instance
                        else by_name.get(row.get('name'), []))
                if len(keys) == 1:
                    key = keys[0]
            if key is None:
                continue
            native = mats[key]
            renderers = [dict(render, identity=identity)
                         for identity, render in metadata['render'].items()
                         if isinstance(render, dict) and key in (render.get('mat') or [])]
            if not renderers:
                continue
            shader = str(native.get('shader') or '')
            native_name = _native_name(key, native)
            roles = {_role(shader, render, native_name) for render in renderers}
            role = 'hair' if 'hair' in roles else roles.pop() if len(roles) == 1 else 'ambiguous'
            context = {
                'verified': True, 'role': role, 'evidence': evidence,
                'pmx_sha256': source['sha256'], 'metadata_sha256': metadata_sha,
                'native_material': key, 'native_name': native_name, 'shader': shader,
                'renderers': [{name: render.get(name) for name in
                               ('identity', 'render', 'parent', 'chaHair', 'chaAccs', 'chaClot')}
                              for render in renderers],
            }
            pending.append((row, context))
        for row, context in pending:
            row['kks_render'] = context
        source['kks_context'] = {'evidence': evidence, 'matched_materials': len(pending),
                                 'metadata_sha256': metadata_sha}
    except (OSError, ValueError, TypeError, KeyError) as error:
        # A material-table reader must still work without the optional
        # renderer sidecar. Name-only behavior remains available, never guess.
        source['kks_context'] = {'evidence': 'unavailable-or-unverified', 'reason': str(error)}
    return snapshot
