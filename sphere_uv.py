"""Explicit PMX subtexture UV export contract. No guessed second UV layers."""
import hashlib,json,os,tempfile
from pathlib import Path

MANIFEST = ".gem2_uv_channels.json"


def sphere_uv_layer(mesh):
    required = []
    for material in mesh.materials:
        if material is None: continue
        try:
            record=json.loads(material.get("gem2_source_material_record", "{}"))
            row=record["material"]
            if row.get("sphere_mode") != 3: continue
            if row.get("source_id") != material.get("gem2_source_material_id"): continue
            if not material.get("gem2_sphere_uv1_verified"): continue
            required.append(material)
        except (KeyError,TypeError,ValueError): continue
    if not required:
        declarations = {mat.get('gem2_ply_uv1_layer') for mat in mesh.materials
                        if mat and mat.get('gem2_ply_uv1_layer')}
        preserved = mesh.get("gem2_secondary_uv_layer")
        if preserved:
            layer = mesh.uv_layers.get(preserved)
            if layer is None:
                raise ValueError("Declared native UV1 layer is missing: " + str(preserved))
            if preserved in declarations:
                for declared in declarations:
                    if mesh.uv_layers.get(declared) is None:
                        raise ValueError("Declared native UV1 layer is missing: " + str(declared))
            return layer
        # Native per-material provenance survives Join when the active object
        # did not originally carry the secondary channel.
        for declared in declarations:
            if mesh.uv_layers.get(declared) is None:
                raise ValueError("Declared native UV1 layer is missing: " + str(declared))
        if declarations:
            return next(mesh.uv_layers[declared] for declared in sorted(declarations))
        return None
    layer=mesh.uv_layers.get("UV1")
    if layer is None or layer == mesh.uv_layers.active:
        raise ValueError("PMX mode3 requires its verified UV1 separate from active diffuse UV")
    return layer


def secondary_uv_layers(mesh, layer):
    """Resolve once per export, not once per corner of a large model."""
    declarations = {mat.get('gem2_ply_uv1_layer') for mat in mesh.materials
                    if mat and mat.get('gem2_ply_uv1_layer')}
    preserved = mesh.get('gem2_secondary_uv_layer')
    if preserved and preserved not in declarations:
        return [layer] * len(mesh.materials)
    result = []
    for material in mesh.materials:
        declared = material.get('gem2_ply_uv1_layer') if material else None
        native = mesh.uv_layers.get(declared) if declared else None
        use_preserved = bool(preserved and material and (
            'gem2_ply_fvf' not in material or ((int(material['gem2_ply_fvf']) >> 8) & 0xf) >= 2))
        result.append(native if native is not None else layer if use_preserved or material and material.get('gem2_sphere_uv1_verified')
                      else mesh.uv_layers.active)
    return result


def secondary_uv(mesh, layer, loop_index, material_index, layers=None):
    """Adding UV1 for one mode3 slot must not change other slots' lightmap UV."""
    selected = (layers if layers is not None else secondary_uv_layers(mesh, layer))[material_index]
    return selected.data[loop_index].uv


def record_export(filepath, mesh, enabled):
    path=Path(filepath); manifest=path.parent/MANIFEST
    data={"version":1,"files":{}}
    if manifest.is_file():
        data=json.loads(manifest.read_text(encoding="utf8"))
        if data.get("version") != 1: raise ValueError("unsupported-uv-manifest")
    data["files"].pop(path.name,None)
    if enabled:
        materials={}
        for mat in mesh.materials:
            if mat and mat.get("gem2_sphere_uv1_verified") and mat.get("gem2_source_material_id"):
                materials[mat.name+".mtl"]={"source_id":mat["gem2_source_material_id"],"uv_channel":1,"purpose":"pmx-additional-uv1"}
        data["files"][path.name]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"materials":materials}
    if not data["files"] and not manifest.exists():return
    fd,tmp=tempfile.mkstemp(prefix=".uv_manifest_",dir=str(path.parent));os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8");os.replace(tmp,manifest)
    finally:
        if os.path.exists(tmp):os.remove(tmp)
