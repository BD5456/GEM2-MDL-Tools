"""Read-only NZ2021 Yuebai variants -> verified native PBR source files.

Uses the local open-source UEViewer build and the verified wrapper reader.
No game process, injection, studio, render bake, or client modification.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ADDON = Path(__file__).resolve().parents[1]
COMMON = [
    'Avatar/FamilyHuaKuiGirl_A5/Body/FamilyHuaKuiGirl_A5_Body_001.upk',
    'Avatar/FamilySwimmingGirl/Arms/FamilySwimmingGirl_Arms_001_F.upk',
    'Avatar/FamilyMo/Body/FamilyMo_Body_001.upk',
    'Avatar/Avatar_All.upk', 'Avatar/Avatar_All_PBR.upk', 'Effects/TG_Effects.upk']
BODY = 'Avatar/FamilyGirlMouse/Body/FamilyGirlMouse_Body_001.upk'
BLACK = 'Avatar/FamilyGirlMouseB/Body/FamilyGirlMouseB_Body_001.upk'


@contextmanager
def runtime_lock(runtime):
    """One writer per extraction runtime, automatically unlocked on exit/crash."""
    import msvcrt
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime/'integration.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('NZ extraction is already running for '+str(runtime)) from exc
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameters(path):
    text = Path(path).read_text('utf8')
    result = {}
    for block in re.findall(r'TextureParameterValues\[\d+\]\s*=\s*\{(.*?)\n\s*\}', text, re.S):
        name = re.search(r'ParameterName\s*=\s*(\w+)', block)
        value = re.search(r"ParameterValue\s*=\s*Texture2D'([^']+)'", block)
        if name and value:
            result[name[1]] = value[1].rsplit('.', 1)[-1]
    return result


def run_umodel(runtime, output, package, objects, log_name):
    exe = runtime/'tools/UEViewer-src/umodel_nz.exe'
    # Recursive material exports can schedule the same texture twice in this
    # UModel build. Serial export prevents nondeterministic freed-buffer reads.
    command = [str(exe), '-export', '-gltf', '-png', '-noanim', '-nostat', '-nomt',
        '-path='+str(runtime/'decrypted'), '-out='+str(output)]
    command += ['-pkg='+Path(p).name for p in COMMON[:3]]
    command += ['-obj='+s for s in sorted(set(objects))]+[Path(package).name]
    process = subprocess.run(command, cwd=runtime, capture_output=True, text=True,
                             encoding='utf8', errors='replace')
    log = process.stdout+process.stderr
    (output.parent/log_name).write_text(log, 'utf8')
    missing = [s for s in log.splitlines() if 'was not found' in s or '*** ERROR' in s]
    if process.returncode or missing:
        raise RuntimeError('UEViewer failed: '+str(output.parent/log_name)+'\n'+'\n'.join(missing))
    return log


def extract(args, variant, provenance):
    base = args.runtime/'integrated'/variant
    raw = base/'extracted'
    raw.mkdir(parents=True, exist_ok=True)
    package = BODY if variant == 'white' else BLACK
    family = Path(package).stem
    run_umodel(args.runtime, raw, package, ['SK_Body'], 'mesh.log')
    gltf = raw/family/'SkeletalMesh3/SK_Body.gltf'
    document = json.loads(gltf.read_text('utf8'))
    names = [m['name'] for m in document['materials']]
    run_umodel(args.runtime, raw, package, names, 'materials.log')
    recipes, needed = {}, set()
    known_parameters = {'Char_Diffuse': 'diffuse', 'Char_Normal': 'normal_directx',
        'RMO': 'rmo', 'Char_Specular': 'specular', 'Char_TransmissionMask': 'transmission_mask'}
    for name in names:
        candidates = list(raw.rglob(name+'.props.txt'))
        if len(candidates) != 1:
            raise RuntimeError('Ambiguous material: '+name)
        values = parameters(candidates[0])
        if not {'Char_Diffuse', 'Char_Normal'} <= values.keys():
            raise RuntimeError('Material needs a verified NZ recipe: '+name)
        text = candidates[0].read_text('utf8')
        if 'M_FamilyArmy_All' not in text and name != 'MI_HuaKui05_Head':
            raise RuntimeError('Unknown parent material; preserve dump for adaptation: '+name)
        maps = {kind: values[param] for param, kind in known_parameters.items() if param in values}
        needed.update(maps.values())
        # These two parent shaders were inspected in the real UE3 dumps.
        # RMO channels and Masked .333 are source declarations, not guessed.
        recipes[name] = dict(name=name, maps=maps, blend='test', alpha_clip=.333,
            two_sided=False, normal_encoding='directx', roughness=(2/82)**.5,
            specular_level=.7 if name == 'MI_HuaKui05_Head' else .5,
            role='face' if name == 'MI_HuaKui05_Head' else 'hair' if name.endswith('_Hair') else 'other',
            source_parent='MI_FamilyArmy_Base_Head' if name == 'MI_HuaKui05_Head' else 'M_FamilyArmy_All (PBR)',
            nonportable=['UE3 transmission', 'view-dependent rim light', 'damage/particle effects'])
    # UModel's material export recursively writes its referenced textures,
    # including imported white-variant hair maps used by the black costume.
    # Asking -obj for those imported names searches only explicit packages and
    # incorrectly reports them missing even though the dependency was exported.
    missing_images = [name for name in sorted(needed) if not list(raw.rglob(name+'.png'))]
    if missing_images:
        raise RuntimeError('Material dependency export missing images: '+', '.join(missing_images))
    for entry in recipes.values():
        paths = {}
        for kind, name in entry['maps'].items():
            candidates = list(raw.rglob(name+'.png'))
            if len(candidates) != 1:
                raise RuntimeError('Missing/ambiguous texture: '+name)
            paths[kind] = dict(file=str(candidates[0].resolve()), sha256=digest(candidates[0]))
        entry['maps'] = paths
    recipe = dict(format='nz-ue3-extracted-1', variant=variant,
        character='月白' if variant == 'white' else '月白（黑色变体）',
        source_engine='UE3 764/2', source_gltf=str(gltf), materials=recipes,
        runtime_dir=str(args.runtime.resolve()), client_dir=str(args.client.resolve()),
        packages=provenance, source_client_modified=False)
    path = base/'extraction.json'
    path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2), 'utf8')
    print('NZ_EXTRACTED', variant, 'materials', len(recipes), 'textures', len(needed), flush=True)
    if args.blender:
        command = [str(args.blender), '--background', '--factory-startup', '--python-exit-code', '1',
            '--python', str(ADDON/'tools/nz_build_source.py'), '--', '--recipe', str(path)]
        if args.align:
            command += ['--align']
        with (base/'blender_build.log').open('w', encoding='utf8') as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        result_path = base/'source/result.json'
        if process.returncode or not result_path.is_file():
            raise RuntimeError('Blender build failed: '+str(base/'blender_build.log'))
        return json.loads(result_path.read_text('utf8'))
    return dict(extraction=str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, default=Path(r'G:\NZ_export_workbench'))
    parser.add_argument('--client', type=Path, default=Path(r'G:\NZ2021-单机游玩版'))
    parser.add_argument('--variant', choices=('white', 'black', 'both'), default='both')
    parser.add_argument('--blender', type=Path)
    parser.add_argument('--align', action='store_true', help='Also build GOH-aligned PBR and native outputs')
    args = parser.parse_args()
    args.runtime = args.runtime.resolve()
    if args.align and not args.blender:
        parser.error('--align needs --blender')
    with runtime_lock(args.runtime):
        convert(args)


def convert(args):
    sys.path.insert(0, str(args.runtime))
    # The verified local reader keeps the client's wrapper codec independent
    # from UModel's maintained mesh/texture implementation.
    from nz_resources import decrypt_package
    cooked = args.client/'client/TGame/CookedPC'
    if not cooked.is_dir():
        raise RuntimeError('NZ CookedPC missing: '+str(cooked))
    provenance = []
    packages = [BODY]+([BLACK] if args.variant in {'black', 'both'} else [])+COMMON
    for relative in packages:
        source = cooked/relative
        data = source.read_bytes()
        target = args.runtime/'decrypted'/relative
        if source.resolve() == target.resolve():
            raise ValueError('Decrypted output must not replace source')
        target.parent.mkdir(parents=True, exist_ok=True)
        decoded = decrypt_package(data)
        if not target.is_file() or target.read_bytes() != decoded:
            target.write_bytes(decoded)
        provenance.append(dict(package=relative, source_sha256=hashlib.sha256(data).hexdigest()))
    variants = ('white', 'black') if args.variant == 'both' else (args.variant,)
    results = {variant: extract(args, variant, provenance) for variant in variants}
    for row in provenance:
        if digest(cooked/row['package']) != row['source_sha256']:
            raise RuntimeError('Source client changed during extraction: '+row['package'])
    result = dict(format='nz-one-click-1', variants=results, source_hashes_unchanged=True)
    (args.runtime/'last_extraction.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), 'utf8')
    print('NZ_ONE_CLICK_OK', json.dumps({
        'source_hashes_unchanged': True,
        'variants': {name: {k: row[k] for k in ('fbx', 'blend', 'goh') if k in row}
                     for name, row in results.items()}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
