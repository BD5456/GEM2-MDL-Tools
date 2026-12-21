# GEM2 Human Rest-Space Conversion

This path converts an already skinned GEM2 human between GOH and MOWAS2. It is
separate from the PMX/MMD alignment pipeline.

## Preconditions

- The mesh is already imported and has meaningful vertex groups named after
  GEM2 bones.
- The source and destination armatures have `gem2_world_mats`,
  `gem2_parents`, `gem2_mesh_parent`, and `gem2_mdl_path` metadata.
- Both armatures are in Object mode with an identity pose. Rest conversion of
  a posed mesh is rejected rather than baking an animation pose.
- The two MDLs have matching weighted bone names and parent hierarchy.
- The destination MDL contains exactly one direct `VolumeView` attachment
  parent for this human skin.

For a canonical cross-game human baseline, use the supplied `MOWAS2.mdl` (or
an original `medicgirl.mdl`) and the matching GOH route template. The bundled
`goh_skin.mdl` and `goh_skin_gfa.mdl` are distinct GOH rest variants; choose the
one required by the destination animation set rather than treating them as
interchangeable visual aliases.

The operator does not import PMX, call `align_rigid`, run GFA bone alignment,
or remap weights. It changes mesh coordinates and rebinds the existing
Armature modifier to the destination armature. The low-level
`ply_io.import_ply` API intentionally keeps the historical raw display for
backward compatibility; the normal file/folder importer opts into normalized
human display exactly once, after the mesh root transform is baked. A pure
legacy PMX frame-0 armature without raw MDL metadata is rejected rather than
rewritten in place. An older native human rig may retain the legacy marker while
its raw matrices, parents, and attachment metadata are present; that rig is
repairable. Vehicle and non-human imports are left untouched.

For an imported Blender file whose mesh is object-parented to the old source
armature, conversion preserves the mesh world matrix and detaches that stale
source-armature parent when the modifier is rebound. This prevents the generic
exporter from treating the old parent and the new modifier target as two active
skeletons.

## Coordinate spaces

There are three distinct spaces in this workflow:

1. **Raw MDL space**: `gem2_world_mats` and `gem2_parents` exactly as parsed from
   the destination MDL. These values are export/animation authority and are
   never replaced by Blender matrices.
2. **Normalized model space**: the space occupied by imported PLY coordinates.
   If `B` is the raw world matrix of the immediate ancestor of the MDL
   `mesh_parent` (normally `basis`), the normalized rest frame is
   `U_i = inverse(B) * W_i`.
3. **Blender display space**: the proper rest frame assigned to EditBones. Most
   `U_i` matrices can be assigned directly. A reflected individual frame (seen
   in the foot chain) cannot be represented by Blender; the converter flips
   only its local X axis, preserving local Y, the bone-length direction. This
   deterministic correction avoids Blender's arbitrary projection of an
   improper matrix.

For a bone `i`, let `W_src_i` and `W_dst_i` be raw MDL world matrices. The
weighted model-space transfer remains:

```text
T_i = inverse(B_dst) * W_dst_i * inverse(W_src_i) * B_src
A_v = sum(w_i * T_i)
v_mesh_dst = A_v * v_mesh_src
```

The transfer is deliberately built from raw matrices plus their attachment
bridges. The Blender display rebuild does not rewrite `W`, and no global
`mirrorY` is conjugated into `T`; imported PLY vertices already have the
unmirrored left/right convention. The operator prepares both rigs from `U`
before applying `A_v`, so the Armature modifier evaluates the same rest frame
used by the affine conversion.

The exporter writes raw destination matrices into MDL, but it uses the
attachment-local matrix for PLY positions:

```text
L_dst = inverse(B_dst) * W_dst_skin
v_armature_dst = inverse(armature.matrix_world) * mesh.matrix_world * v_mesh_dst
v_ply_dst = inverse(L_dst) * v_armature_dst
```

`mdl_io.mesh_parent_local_matrix` is the shared implementation of this
calculation. Both the generic exporter and the multipart exporter use it. For
skinned meshes, the generic `ply_io.export_ply` additionally composes
`armature.matrix_world^-1 * mesh.matrix_world` before peeling `L_dst`; the
multipart exporter bakes the same transform into its temporary evaluated mesh.
Generic static meshes retain their historical object-local export behavior.
The skinned generic path also transforms normals with the inverse-transpose of
that composed matrix. Neither path uses `EditBone.matrix_local`, display
corrections, or a second global mirror. Passing raw `W_dst_skin` here would make
a native human round trip swap left and right again; this is the specific failure
that caused the `hand1r`/left-hand report.

A blend of inverse bone matrices is not the inverse of a blend. When
**Exact Reverse** is enabled and the mesh was converted by this version, the
operator inverts each previously blended per-vertex affine matrix. This gives
stable A -> B -> A round trips within floating-point tolerance.

## SKIN palette order

Blender vertex groups are retained by name and are not physically reordered.
The converter stores a compact destination order in the mesh property
`gem2_skin_order`. Both the dedicated MOWAS2 exporter and the generic multipart
exporter use that order when writing:

- SKIN names;
- weight-byte slots;
- the full one-based MESH palette.

Known orders are provided for GOH and MOWAS2. Empty helper groups are not
added to a converted destination palette merely because Blender retains them.

## Blender workflow

1. Set the desired GOH or MOWAS2 destination MDL in the existing GEM2 panel.
2. Select the imported human mesh, then click **Convert Human Rest Space**.
3. Enable **Duplicate Mesh Before Conversion** when the source should remain
   visible for comparison.
4. Use **Export Converted Human** for the normal PLY/MDL/DEF/MTL export path.
5. For an immediate reverse conversion, select the converted mesh, choose the
   original destination route, and leave **Exact Reverse** enabled.

A newly created conversion target is rebuilt into normalized frame-0 display space from
raw MDL data. Existing raw or explicitly human-marked source and target armatures
are repaired from that raw graph before conversion, including targets made by the
old project-then-mirror implementation. A pure legacy PMX source or target
without raw MDL metadata is rejected so its display bones are never rewritten.
Only Blender display bones change; the raw metadata remains the export authority.
A target with `mowas2_frame0_rest` and a complete raw contract is repairable and may
be reused; the same marker without raw metadata is not. A repaired target carries
raw metadata plus `gem2_human_rest_display_rest`; the legacy frame-0 marker is not
set by the human converter. The stored conversion record has its own schema
`version` (currently `2`), separate from the add-on release version. It also
stores path-independent raw-graph fingerprints, so a copied blend can reverse
correctly when its stored source/destination paths are non-empty but mismatched
because they came from another installation. Missing path fields are still
rejected; Version-1 records without fingerprints use strict path matching.
