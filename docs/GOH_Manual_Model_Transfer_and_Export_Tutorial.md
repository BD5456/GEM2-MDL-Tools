# GOH/GEM2 Beginner Manual Character Transfer and Export Tutorial

**Target:** Call to Arms: Gates of Hell (GOH), including GOH/GFA human skins<br>
**Blender:** 5.2 LTS<br>
**Add-on:** `gem2_goh_tools` 1.3.x<br>
**Audience:** A Blender beginner who needs to move a character onto a GOH/GEM2 human skeleton and paint the weights by hand.

This is a **manual transfer tutorial**. It is intended for models that are not supported by the add-on's automatic PMX conversion route. The add-on is used only for GEM2 model import, inspection, preflight, and final export where appropriate. The main work is done with normal Blender Object Mode, Edit Mode, Weight Paint, and Pose Mode operations.

A viewport that looks correct is not enough. The target rest skeleton, mesh coordinate space, vertex-group names, PLY palettes, UV seams, materials, textures, and MDL attachment must all describe the same model.

> **Important:** The target armature is the animation contract. Move the source model to the target. Do not reshape, rotate, scale, or apply a pose to the target rest skeleton.

## Quick Navigation

- [Prepare files and choose a target](#0-before-opening-blender)
- [Bring in a verified target skeleton](#2-bring-a-verified-target-skeleton-into-blender)
- [Import and align the source](#3-import-and-prepare-the-source-model)
- [Bind and create target groups](#5-bind-the-mesh-to-the-target-armature)
- [Assign and paint weights](#7-assign-and-paint-weights-by-hand)
- [Validate the scene](#8-validate-the-blender-scene-before-export)
- [Export and package](#11-manual-preflight-and-gem2-export)
- [Troubleshooting](#13-common-problems-and-recovery)
- [Final checklist](#final-checklist)

## How to Use This Tutorial

Follow the sections in order and save a new `.blend` checkpoint after every major stage. Stop at a checkpoint when something looks wrong. Do not continue by adding another mirror, another armature modifier, or another round of transforms.

The manual workflow is:

```text
prepare a clean working file
        -> bring in one verified GOH/GFA target armature
        -> import the source mesh and optional source armature
        -> align the source to the target rest pose
        -> bind the mesh to the target armature with empty groups
        -> create exact target vertex groups
        -> assign solid regions in Edit Mode
        -> soften joints in Weight Paint
        -> test target poses and repair coverage
        -> inspect UVs, materials, and images
        -> preflight and export PLY/MDL/MTL/DEF
        -> package in a separate test mod
```

The optional automatic route is described only in [Appendix A](#appendix-a-optional-automatic-route). If your model is not supported by that route, ignore the appendix.

## 0. Before Opening Blender

### 0.1 What the files mean

You will work with several different file types:

| File | Meaning | What you do with it |
|---|---|---|
| `.blend` | Blender scene | Save numbered working copies |
| `.pmx`, `.fbx`, `.obj`, `.glb`, `.gltf` | Source model | Import into the working scene |
| `.mdl` | GEM2 text skeleton/entity description | Use only when it belongs to the chosen target family |
| `.ply` | GEM2 mesh with positions, normals, UVs, and weights | Import as a verified reference or write as an export |
| `.mtl` | GEM2 material description | Check references and blend mode |
| `.tga`, `.dds` | Texture sidecar | Check actual pixels and alpha |
| `.def` | Entity entry point | Check that it names the generated MDL |

Do not use a random character skin `.mdl` just because it contains the same number of bones. Bone names alone do not prove animation compatibility.

### 0.2 Choose one target arm family

Choose the target before you bind or paint any weights:

| Intended animation family | Target rest template | Use it when |
|---|---|---|
| Short-arm stock GOH human | `samples/goh_skin.mdl` | The final skin is meant for the short-arm GOH animation family |
| Long-arm GOH/GFA human | `samples/goh_skin_gfa.mdl` | The final skin is meant for the GFA long-arm animation family |
| MOWAS2 human | A verified MOWAS2 human or medicgirl target | The final entity is for MOWAS2, not GOH |

The short and long GOH/GFA templates share much of the torso but differ in forearm, hand, and helper-bone rest transforms. Never do any of these combinations:

- align to `goh_skin.mdl` and export with `goh_skin_gfa.mdl`;
- copy weights from one arm family to the other without rechecking the rest pose;
- use a MOWAS2 target for a GOH skin;
- use a target mesh from one family with an armature from another family.

### 0.3 Blender words used in this guide

- **Mesh:** the visible surface made from vertices, edges, and faces.
- **Armature:** a Blender object containing bones.
- **Target armature:** the original GOH/GFA skeleton that the game animation drives.
- **Source armature:** the skeleton that came with the imported character, if any.
- **Armature modifier:** the link that tells a mesh which armature deforms it.
- **Vertex group:** a named set of mesh vertices with a weight for one bone.
- **Weight:** a value from `0.0` to `1.0` describing how strongly a bone moves a vertex.
- **Rest Position:** the target skeleton's untouched neutral contract.
- **Pose Position:** a temporary test pose applied to an armature without changing its rest bones.
- **UV map:** 2D coordinates that select texture pixels for mesh corners.
- **PLY record:** one final exported position/normal/UV/weight record. It is not always the same thing as one original Blender vertex.

### 0.4 Create a safe working area

Use folders outside the installed game and outside the original source folder. For example:

```text
D:\GOH_work\my_character\
    source\
    checkpoints\
    reference\
    export_test\
    temp\
```

The drive and folder names are examples. The separation is what matters.

Start Blender and immediately use `File > Save As` to create:

```text
checkpoints\00_empty_working.blend
```

Use `File > Save As` again for these checkpoints:

```text
01_source_imported.blend
02_aligned.blend
03_bound_empty_groups.blend
04_weighted.blend
05_validated.blend
06_exported.blend
```

Never overwrite the original `.blend`, `.pmx`, extracted vanilla skin, or game resource folder. `Ctrl+Z` undoes individual Blender operations; it is not a reliable undo for a complete multi-stage transfer. If a large operation goes wrong, close without saving and reopen the last checkpoint.

## 1. Blender Controls for Beginners

### 1.1 Find the important areas

You only need these parts of the Blender window:

- **3D Viewport:** the large area where you see the character.
- **Outliner:** usually at the upper right; it lists objects and collections.
- **Properties editor:** usually at the lower right; it contains object, modifier, armature, material, and image settings.
- **Viewport Sidebar:** press `N` over the 3D Viewport to open it.
- **Mode selector:** at the upper left of the 3D Viewport. It says `Object Mode`, `Edit Mode`, or `Pose Mode`.

In the Outliner, the triangle-style data icon identifies a mesh and the bone/stick-figure icon identifies an armature. Click the **object row**, not only its data-block name, when you need to select it.

### 1.2 Modes and selection

Use the correct mode for the task:

| Task | Mode |
|---|---|
| Move a whole source model, inspect modifiers, parent, or export | `Object Mode` |
| Select mesh vertices and assign a solid region to a group | `Edit Mode` |
| Paint gradual weights | `Weight Paint` |
| Temporarily rotate a target bone to test deformation | `Pose Mode` |
| Change target bone heads, tails, or rolls | **Never do this on the supplied target** |

Useful shortcuts:

| Action | Shortcut |
|---|---|
| Open the right sidebar | `N` |
| Toggle Object/Edit Mode | `Tab` |
| Enter Pose Mode for the selected armature | `Ctrl+Tab` |
| Select all | `A` |
| Deselect all | `Alt+A` |
| Orbit | press and drag MMB |
| Pan | `Shift` + drag MMB |
| Zoom | mouse wheel |
| Front / side / top view | Numpad `1` / `3` / `7` |
| Frame selected | Numpad `.` |
| Search a Blender command | `F3` |
| Save | `Ctrl+S` |
| Save a new checkpoint | `Ctrl+Shift+S` |

An orange outline means an object is selected. In a multi-selection, the brighter highlighted object is the **active object**. The generic GEM2 exporter uses selected mesh objects, so selection matters there. The manual binding steps also use the active-object order.

### 1.3 Make bones visible through the mesh

For alignment and pose testing, select the target armature and make its bones easy to see:

1. Select the target armature in the Outliner.
2. In the Object Properties tab, find `Viewport Display`.
3. Enable `In Front` if that control is available.
4. In the Armature Data properties, enable bone names only if the text is useful at your current zoom.
5. Keep the target in `Rest Position` while aligning.

The exact location of `In Front` and bone-name display can move slightly between Blender layouts. These display settings do not alter the skeleton.

### 1.4 Isolate objects without deleting them

Use the Outliner eye icon to hide an object while you inspect another. For the manual workflow, also keep unrelated objects in a separate collection or unlink them from the working scene. Hidden objects can still be selected accidentally, and some exporters or scene tools can still inspect them.

Before binding, remove or unlink:

- scans and photogrammetry meshes;
- duplicate reference characters;
- cameras and lights that are not needed;
- MMD rigid-body and joint helpers;
- old target armatures;
- meshes from another character or arm family.

Keep one verified target armature and the source mesh you actually intend to export.

## 2. Bring a Verified Target Skeleton into Blender

The safest manual transfer starts with a target armature that was reconstructed from a verified GEM2 MDL, not with a new armature drawn by eye.

### 2.1 Preferred target sources

Use one of these, in descending order of reliability:

1. A supplied or previously verified `.blend` containing the exact target armature and its GEM2 rest metadata.
2. A complete target GEM2 model folder containing the matching `.mdl`, `.ply`, `.mtl`, and textures.
3. A known-good target `.ply` with its matching `.mdl` in the same folder.

If the target is supplied inside a `.blend`, use `File > Append`, choose that `.blend`, open its `Collection` or `Object` folder, and append only the target collection or armature into your working file. Do not open the target file in place and lose the source scene. If you have only a text `.mdl` and no verified Blender target or matching PLY, do not create 58 bones manually from approximate coordinates. Obtain the matching reference first. A visually similar skeleton with slightly different rest matrices can deform every animation incorrectly.

### 2.2 Import a complete GEM2 reference folder

With `gem2_goh_tools` enabled, the canonical import entries are available under Blender's `File > Import` menu:

- `GEM2 Complete Model Folder`;
- `GEM2 PLY (Auto Multipart)`.

For a beginner, the complete-folder route is easiest:

1. Start from `00_empty_working.blend`.
2. Choose `File > Import > GEM2 Complete Model Folder`.
3. Select the folder containing the target MDL and its PLY files.
4. Confirm the import.
5. Wait for the shared target armature and reference mesh to appear.
6. Save the scene as `01_target_reference.blend` in a checkpoint folder.

If you use `File > Import > GEM2 PLY (Auto Multipart)`, select one PLY from the correct folder and leave `Auto-import Multipart Siblings` enabled when you want all direct sibling PLY parts. The importer searches for the associated MDL, material files, and textures.

Do not import a short-arm reference and then replace its armature with a long-arm armature. Reimport the complete matching target instead.

### 2.3 Verify the target before touching the source

In the Outliner, identify the target armature and reference mesh. The supplied GOH/GFA human target normally has 58 bones. In the armature hierarchy, verify at least:

```text
basis
  body
  ...
  hand1l / hand1r
  hand_rot1l / hand_rot1r
  palm1l / palm1r
  ...
  skin
```

The exact nesting contains additional helper and IK bones. The important checks are:

- `basis` is the expected root;
- `skin` is the original human mesh attachment bone;
- the target has the expected bone count for the selected template;
- the target has not been globally scaled or posed;
- the target rest matrices came from the selected MDL;
- the reference mesh and armature belong to the same template.

If a target import shows an odd-looking bone tail, do not enter Edit Mode and move the tail to make the picture look nicer. A tail/display correction can change the armature data or make you believe that the rest contract was repaired when it was not. Use a verified target `.blend` or a corrected importer version instead.

To check the neutral display, select the target armature, use the Armature Data properties, and choose `Rest Position` if Blender shows a `Pose Position` selector. Do not enter Edit Mode on this target. Do not use `Armature > Recalculate Roll`, move bone heads or tails, change lengths, or choose `Apply Pose as Rest Pose`.

Rename the reference mesh to something unmistakable, such as `REF_goh_gfa_skin`. This is only an object-name convenience. Do not rename target bones or their rest hierarchy.

### 2.4 Keep the reference mesh separate

The reference mesh is useful for seeing where the target bones expect the body, hands, and feet to be. It is not automatically the mesh you should export.

Create or use separate collections:

```text
TARGET_REFERENCE
SOURCE_MODEL
WORKING_EXPORT
```

Place the target armature in `TARGET_REFERENCE` and the source mesh in `SOURCE_MODEL`. When you begin painting, duplicate the source mesh into `WORKING_EXPORT` with `Shift+D` or use a saved checkpoint. Hide the reference mesh only after you understand where the target bones are.

Do not select the reference mesh together with the source mesh for a later export.

## 3. Import and Prepare the Source Model

### 3.1 Import the source using its normal Blender importer

For a PMX source, use the compatible `mmd_tools` import entry under `File > Import`. For FBX, OBJ, glTF, or GLB, use Blender's normal format importer. This manual route does not require the GOH automatic pipeline button.

During source import, preserve the data needed for manual work:

- keep the source UV map;
- keep source materials and image links;
- keep the source armature if it helps you pose or transfer weights;
- avoid `Remove Doubles` when it would weld UV or hard-normal seams;
- use the source format's documented scale rather than guessing a correction factor.

If a PMX importer offers `Rename Bones`, that option only changes source names. It does not make them valid GOH target groups. Source names still have to be mapped or painted into target names later.

Save:

```text
01_source_imported.blend
```

### 3.2 Identify the source mesh and source armature

In the Outliner, identify:

- the visible source mesh that will become the export mesh;
- any source armature that currently deforms it;
- rigid-body, joint, physics, or helper objects;
- duplicate meshes created by the importer.

Select the source mesh and open the wrench Modifiers tab. Record whether it has an Armature modifier and which object is in that modifier's Object field.

A valid source Armature modifier points to an armature object. A modifier named `Armature` that points to a mesh is invalid, even if Blender allows the data block to exist.

Do not apply the source Armature modifier just because you see it. First decide whether you need the source rig for posing or source-weight inspection.

### 3.3 Clean the scene without destroying source data

Keep a checkpoint before cleanup. Then remove or unlink only objects that are definitely unrelated:

- MMD rigid-body meshes and joint empties;
- old target armatures from another attempt;
- imported scans or reconstruction meshes;
- duplicate body meshes;
- cameras and lights if they can be selected by mistake.

If the source has several intentional mesh parts, keep them separate while you inspect their UVs and materials. Do not join them blindly. A join can combine material slots, alter active objects, and make it difficult to identify which mesh has the valid source modifier.

### 3.4 Set the source to a useful neutral pose

The source's modeling pose is not necessarily the target's rest pose:

- a KK/T-pose source may need only a global alignment;
- a standard MMD source may be in an A-pose or relaxed pose;
- a source may have arms hanging down or palms rotated differently.

Keep the source armature until you have finished aligning and, if needed, inspecting source weights. If the source has no armature, align the mesh as a whole and plan to assign target groups manually. Do not try to create a target skeleton by copying source bone lengths.

### 3.5 What manual skeleton transfer means

For a GOH skin, the source armature is normally a temporary working aid. The **target** GOH/GFA armature is the skeleton that remains in the exported MDL. Manual skeleton transfer therefore means:

```text
source anatomy and source weights
        -> map to target bone names
        -> paint/assign those target groups on the mesh
        -> keep the original target rest skeleton for export
```

It does not mean joining two armatures or copying the source rest bones into the target. The target's bone heads, tails, lengths, rolls, parent relationships, and rest matrices must stay unchanged.

Before painting, make a simple mapping sheet. Source names vary between PMX, FBX, and Blender rigs, so the names in the left column below are examples, not names to type literally:

| Source anatomy or source bone | GOH/GFA target group | Use |
|---|---|---|
| pelvis, hips, lower torso | `body` | main torso and pelvis |
| spine, chest, waist | `body`, and only a verified `ik_updown` use | torso bend support |
| head, face, jaw | `head` | head and face |
| left thigh | `foot1l` | upper left leg |
| left calf/shin | `foot2l` | lower left leg |
| left ankle/foot | `foot3l` | left ankle and foot |
| right thigh | `foot1r` | upper right leg |
| right calf/shin | `foot2r` | lower right leg |
| right ankle/foot | `foot3r` | right ankle and foot |
| left clavicle/shoulder | `clavicle_left` | left shoulder transition |
| left upper arm | `hand1l` | left upper arm |
| left forearm | `hand2l` | left forearm |
| left wrist and hand root | `palm1l` first; `hand_rot1l` only when the target reference uses it | wrist/palm transition |
| left palm/finger chain | `palm1l`, `palm2l`, `palm3l` | only when the target reference uses the split |
| right clavicle/shoulder | `clavicle_right` | right shoulder transition |
| right upper arm | `hand1r` | right upper arm |
| right forearm | `hand2r` | right forearm |
| right wrist and hand root | `palm1r` first; `hand_rot1r` only when the target reference uses it | wrist/palm transition |
| right palm/finger chain | `palm1r`, `palm2r`, `palm3r` | only when the target reference uses the split |

To build the map without editing the target:

1. Select the target armature and keep it in Rest Position.
2. In the Armature Data properties, inspect one target bone name at a time.
3. Select the source armature and enter `Pose Mode` only to learn what each source bone moves.
4. Write the source-to-target pair in a text note. Do not rename the target bone to match the source.
5. Return the source armature to neutral with `Pose > Clear Transform > All`.
6. Use the mapping sheet when creating target vertex groups in Section 6.

If source weights are already useful, you may copy them into the mapped target groups on a duplicate mesh, but inspect every side and joint afterward. If source weights are not useful, paint the target groups from scratch. In both cases, the source armature is not the final game skeleton.

### 3.6 Optional source-bone matching

Most manual transfers do not require changing the source armature's bone rest positions. The target armature only needs the mesh to have correct target groups. Use this optional procedure only when the source bones are useful as a visual scaffold for selecting or transferring source weights:

1. Save a separate copy of the source checkpoint.
2. Select the **source** armature, never the target armature.
3. Enter the source armature's `Edit Mode`.
4. Enable the armature's `In Front` display so source and target bones can be compared.
5. Move and rotate source bones to approximate the target pelvis, knees, ankles, shoulders, elbows, wrists, and head.
6. Use uniform scale on the source armature only if the whole source rig needs one scale correction.
7. Keep the source hierarchy and names intact; do not join it to the target.
8. Return to `Object Mode` and check that the source mesh still has the intended shape.
9. If the source mesh changes unexpectedly, close without saving this copy and use Pose Mode alignment instead.

This changes the source armature's rest data and may change how its source modifier deforms the source mesh. It does **not** change the GOH target contract. Never use the target armature's Edit Mode to make it fit the source.

## 4. Align the Source to the Target Rest Pose

The target armature stays fixed. The source mesh and its optional source armature move to the target.

### 4.1 Prepare the viewport

1. Save `01_source_imported.blend` as `02_alignment_work.blend`.
2. Put the mouse over the 3D Viewport and switch to `Object Mode`.
3. Make the target armature visible in front of the mesh.
4. Put the source mesh and source armature in a visible `SOURCE_MODEL` collection.
5. Use `Numpad 1` for front view and `Numpad 3` for side view.
6. Frame the character with Numpad `.` after selecting the source or target.
7. Do not select the target armature when applying source transforms.

If the source mesh is parented to a source armature or Empty, select that existing root/parent so the mesh and source rig move together. If there is no common root, select all intentional source pieces and the source armature before using a transform.

### 4.2 Use only a rigid similarity fit

Use three kinds of whole-source movement:

- `G` to translate;
- `R` to rotate;
- `S` to apply one uniform scale factor.

Do not use `S X`, `S Y`, or `S Z` to force shoulder width, arm span, or leg length. Non-uniform scale changes the character's anatomy and produces bad joint deformation.

Use these landmarks in both front and side views:

| Landmark | What to compare |
|---|---|
| pelvis/hip | source pelvis centered over target body/hip |
| knees | each knee above the matching target leg chain |
| ankles and feet | ankle joints and soles at the target height |
| shoulder midpoint | source shoulders at the target shoulder level |
| chest and waist | torso depth and vertical proportions |
| neck and head | head centered over the target neck/head region |

For a T-pose source, do not use the elbows and wrists to determine the first global body fit. Horizontal arms can make the body height and scale calculation wrong. Align the torso and legs first, then solve the arms.

Open the `N` sidebar and use the `Item` tab to read Location, Rotation, and Scale. Record the values in a text note if you need to reproduce the alignment. Do not type a correction into the target armature's transform fields.

The bundled sample ground reference is `Z = -0.07`. Move the source as a whole until the lowest intended foot surface agrees with that plane. Do not lower the target bones to meet the source.

### 4.3 Align source arms and hands

#### When the source has an armature

1. Select the **source** armature in the Outliner.
2. Press `Ctrl+Tab` to enter `Pose Mode`.
3. Select the source upper-arm bone on one side.
4. Rotate the complete arm chain around the shoulder toward the target arm direction.
5. Include the elbow, wrist, palm, and finger chain when those bones exist.
6. For an A-pose or relaxed MMD source, lift the arms toward the target's horizontal rest direction before fine alignment.
7. Correct elbow and palm roll around the shoulder-to-wrist axis.
8. Return to `Object Mode` and inspect the mesh from front, side, and back views.

Do not rotate only the wrist to hide a shoulder or forearm mismatch. Do not hardcode a 180-degree wrist correction. The current GOH/GFA workflow derives the palm-down orientation from the source wrist rest orientation; a manual correction must preserve the wrist position and rotate the complete arm/hand chain.

A small wrist or elbow residual is normal when the source and target have different proportions. Do not change target bone lengths to eliminate that residual.

#### When the source has no armature

Do not distort the entire body to make the hands touch target bones. Use one of these safer choices:

- obtain or create a temporary source armature outside the target contract and pose the source with it;
- keep the source pose and paint the target groups with the arm/hand geometry in that pose, accepting that later animation may need more local weight work;
- rotate a disconnected limb region in Edit Mode only on a duplicated checkpoint, using the shoulder or hip joint as the pivot, then inspect the seam carefully.

The target armature itself must never be used as a modeling scaffold whose rest bones are moved to fit an unrigged mesh.

### 4.4 Check left and right before weights

Use anatomy, not a guessed axis sign:

- the source left eye, shoulder, hip, knee, and foot must all be on the source left side;
- target `foot1l` and `hand1l` must be on the same anatomical side;
- target `foot1r` and `hand1r` must be on the opposite side;
- hair parting, asymmetrical clothing, or a weapon can reveal a mirror mistake.

If the source is mirrored, fix the source orientation or mapping once before creating groups. Do not mirror the target rest skeleton. Do not swap random numeric PLY palette bytes later.

For standard MMD sources, do not blindly apply a KK-only `Eye_L` versus `foot1l` heuristic. Different MMD import orientations can make that test report a false mirror. Confirm several independent anatomical landmarks.

Never use a bare name test that treats a word ending in `right` as a side suffix. The target helper `ik_leftright` is a real name and must not become `ik_leftleft`.

### 4.5 Accept or reject the alignment

Save:

```text
02_aligned.blend
```

Accept the alignment only when:

- the head is centered over the target neck/body;
- the shoulders are at the target height;
- the left and right hands are on their intended sides;
- knees and ankles are above the matching target bones;
- both feet share one ground plane;
- there is no global 90-degree turn or unexpected mirror;
- the body is not uniformly flattened or widened;
- the source mesh has not been corrected with non-uniform scale.

If one of these checks fails, close without saving and reopen `01_source_imported.blend`. Correct one source transform or pose choice and inspect again. Do not stack a second `G`, `R`, or mirror on top of an unexplained result.

## 5. Bind the Mesh to the Target Armature

Binding tells Blender which target armature will deform the mesh. It does not create correct weights by itself.

### 5.1 Remove the source deformation link only after a checkpoint

If you need the source armature for a final pose test or source-weight reference, keep it visible until the target groups are ready. Before adding the target modifier:

1. Save `02_aligned.blend` as `03_binding_work.blend`.
2. Select the export mesh.
3. Open the wrench Modifiers tab.
4. Note the source Armature modifier and its current target.
5. Do not apply it under a parent chain containing scale or rotation.
6. If the source modifier is no longer needed, disable it or remove it only after the aligned shape is safely stored in the checkpoint.

There must not be two active deforming armatures on the final mesh. Two modifiers can make the mesh appear plausible in one pose and explode in another.

### 5.2 Add one target modifier with empty groups

For one mesh object at a time:

1. Switch to `Object Mode`.
2. Select the mesh first.
3. `Shift`-select the **target armature** last so it is the active object.
4. Press `Ctrl+P` in the 3D Viewport.
5. Choose `Armature Deform > With Empty Groups`.
6. Select the mesh again.
7. Open the wrench Modifiers tab.
8. Confirm that there is one Armature modifier and its Object field names the target armature.
9. Confirm that the mesh is not parented to a single target bone.

`With Empty Groups` creates named groups without guessing their weights. That is what you want for manual painting. Do not choose `With Automatic Weights` as the final GOH solution.

If the mesh already has target groups, do not add a second modifier just to refresh them. Inspect the existing modifier first. Remove only an incorrect source modifier after a checkpoint.

Repeat the binding step for each intentional mesh part. All parts that will be exported together must use the same target armature and compatible rest space.

Save:

```text
03_bound_empty_groups.blend
```

### 5.3 What not to do while parenting

Do not use any of these as a substitute for an Armature modifier:

- `Ctrl+P > Bone` to parent the visible human mesh to `skin`;
- a new Empty as a mesh carrier;
- a newly invented Blender bone for each PLY part;
- joining the source and target armatures;
- applying the target armature's pose as rest.

The Blender armature modifier and the GEM2 MDL `skin` attachment are related but not identical. The game attachment rule is described in Section 12.

## 6. Create Exact Target Vertex Groups

### 6.1 The common GOH/GFA deform-group set

The target armature has helper and IK bones in addition to the bones that normally receive PLY skin weights. The common GOH/GFA 24-group set is:

```text
body
foot1l foot2l foot3l
foot1r foot2r foot3r
ik_leftright ik_updown
clavicle_left hand1l hand2l hand_rot1l palm1l palm2l palm3l
clavicle_right hand1r hand2r hand_rot1r palm1r palm2r palm3r
head
```

The exact order in the PLY `SKIN` block is written by the exporter. The names on the Blender mesh must match the target deform names exactly before export.

Do not create groups named only with numbers. Do not replace `l` with `L` or `r` with `R`. Do not turn `ik_leftright` into a left/right pair; it is one real helper/deform name in this contract.

### 6.2 Create groups in Blender

1. Select the export mesh in `Object Mode`.
2. Open the mesh's `Vertex Groups` panel in the Properties editor.
3. Click `+` to create a group.
4. Double-click the new group name.
5. Type one exact target name from Section 6.1.
6. Repeat for every group that the mesh needs.
7. Save a checkpoint before assigning vertices.

The panel is attached to the selected mesh. If you see armature properties instead, select the mesh again. Empty groups are normal at this stage; empty groups at export are not.

### 6.3 Remove or quarantine source-only groups

Source groups such as these are not automatically valid GOH groups:

```text
cf_s_head
cf_s_spine01
cf_s_waist02
Arm_L
Arm_R
UpperBody
ParentNode
```

Keep a source copy if you need the old weights as a reference. On the working export mesh, every group that remains must have a deliberate mapping to a target bone.

The PMX pipeline normally casts supplemental `cf_s_*` groups to mapped ancestors before measuring coverage. In a manual workflow, do not simply delete them. Use a verified mapping, copy their weights into target groups, normalize, and then inspect the target groups.

If you cannot explain where a source group goes, stop and obtain a verified target mapping. Guessing group names can create a file that exports successfully but moves the head, hands, or legs with the wrong bone.

## 7. Assign and Paint Weights by Hand

The reliable manual order is:

```text
cover every vertex with a simple target group
        -> test the whole body
        -> add gradual blends at joints
        -> limit and normalize influences
        -> test representative poses again
```

Do not begin by painting tiny shoulder or finger blends while half of the torso has no positive group assignment.

### 7.1 Edit Mode: assign solid regions first

Use this procedure for each solid region:

1. Select the export mesh in `Object Mode`.
2. Press `Tab` to enter `Edit Mode`.
3. Choose vertex selection, edge selection, or face selection using the viewport header. The number-row shortcuts `1`, `2`, and `3` normally select vertex, edge, and face modes.
4. Use `B` for box select, `C` for circle select, or `L` over a connected region. Use `Alt+Z` for X-ray only when you intend to select through the mesh.
5. Select one anatomical region.
6. In the Vertex Groups panel, select the correct target group.
7. Set `Weight` to `1.000`.
8. Click `Assign`.
9. Click `Select` to verify the group membership, then `Deselect` before selecting the next region.
10. Press `Tab` to return to `Object Mode` and inspect the result.

Use front, side, and back views. A front-only selection can accidentally assign the back of the body or the opposite limb.

A safe first-pass map is:

| Mesh region | First target group or chain |
|---|---|
| torso, pelvis, and broad abdomen | `body` |
| head, face, ears, and jaw | `head` |
| left upper leg | `foot1l` |
| left lower leg | `foot2l` |
| left ankle and foot | `foot3l` |
| right upper leg | `foot1r` |
| right lower leg | `foot2r` |
| right ankle and foot | `foot3r` |
| left shoulder area | `clavicle_left` |
| left upper arm | `hand1l` |
| left forearm | `hand2l` |
| left wrist and hand root | `palm1l` first; use `hand_rot1l` only when the target reference assigns it |
| right shoulder area | `clavicle_right` |
| right upper arm | `hand1r` |
| right forearm | `hand2r` |
| right wrist and hand root | `palm1r` first; use `hand_rot1r` only when the target reference assigns it |
| left palm and fingers | `palm1l`, `palm2l`, `palm3l` as supported by the target reference |
| right palm and fingers | `palm1r`, `palm2r`, `palm3r` as supported by the target reference |

This is a starting partition, not a universal per-face recipe. Use the target reference mesh to locate joint boundaries. If the source has no usable finger topology, a simple palm assignment is safer than inventing a three-layer split that has not been tested.

Do not assign the entire mesh to `basis` or `skin` merely because those bones are visible in the hierarchy. They are hierarchy/attachment concepts, not a replacement for the target deform groups.

### 7.2 Find vertices that have no group

Before Weight Paint, check for completely ungrouped vertices:

1. Select the mesh and enter `Edit Mode`.
2. Press `Alt+A` to deselect all vertices.
3. Press `F3` and search for `Select Ungrouped`.
4. Run the matching Blender command.
5. If any vertices become selected, assign them to an appropriate target group before continuing.
6. Return to `Object Mode` and save the checkpoint.

This check finds vertices with no group membership. It does not catch a group entry whose weight is exactly zero. The final exporter/preflight must still report that every used triangle vertex has at least one positive valid influence.

### 7.3 Weight Paint: soften joints

Use Weight Paint only after the first-pass groups cover the body:

1. Select the mesh in `Object Mode`.
2. Press `Ctrl+Tab` and choose `Weight Paint`.
3. Select one target group in the Vertex Groups list.
4. Turn on the armature's `In Front` display if you need to see bones.
5. Use the brush mode shown in the Weight Paint header. `Add` builds influence, `Subtract` removes it, and `Blur` or `Smooth` softens a transition.
6. Keep `Auto Normalize` enabled when painting a blend between two groups.
7. Paint one joint at a time.
8. Return to `Object Mode` and test the joint in Pose Mode.

Weight Paint colors are a visual guide:

- blue means little or no influence;
- green and yellow mean a transition;
- red means strong influence.

A blue island inside the body is not automatically wrong, but a blue island on a moving limb usually indicates missing coverage. Use the zero-weight overlay or the ungrouped selection command to find the cause.

Use the following order for blends:

1. hips and pelvis;
2. knees and ankles;
3. shoulders and elbows;
4. wrists and palms;
5. neck and head;
6. tight clothing and accessories.

At each joint, paint a narrow transition rather than washing the entire limb with a second group. The PLY format retains the two strongest influences, so dozens of tiny accidental influences are not preserved reliably.

### 7.4 Normalize and limit influences

After a large paint pass, use the Weight Paint `Weights` menu:

1. Use `Normalize All` so each vertex's retained weights sum correctly.
2. Use `Limit Total` and set the intended maximum to `2` for the GEM2 human PLY contract.
3. Use `Clean` only with a small threshold and only after saving a checkpoint.
4. Inspect the affected joints again after each operation.

Do not use `Limit Total` as a way to hide unweighted vertices. It can remove weak assignments; it cannot create a meaningful target assignment for a vertex that has none.

### 7.5 Optional transfer from a verified target-weighted donor

A verified target-weighted donor can accelerate a manual job, but it is not a substitute for checking the result. Use it only when all of these are true:

- donor and destination are in the same target rest frame;
- donor uses the same target armature family;
- donor's Armature modifier points to a real armature;
- donor groups have positive weights;
- donor is not already posed or mirrored incorrectly.

A conservative Blender procedure is:

1. Duplicate the destination mesh and save a checkpoint.
2. Align the donor and destination in the same rest frame.
3. Select the destination mesh first.
4. `Shift`-select the donor mesh last so it is active.
5. In Weight Paint mode, use Blender's `Weights > Transfer Weights` command.
6. Start with a nearest-face interpolation option.
7. Inspect the target group names and pose tests immediately.
8. Undo or reopen the checkpoint if the transfer creates gaps or side swaps.

Do not transfer weights from a donor whose target modifier, parent chain, or rest pose has not been verified. A wrong donor can copy a wrong answer very accurately.

For a one-to-one source-group rename on the **same mesh**, Blender's Vertex Groups panel may also provide a `Copy` command: copy the source group, rename the copy to the exact target group, inspect its selected vertices, and delete the source group only after the target pose test. This shortcut is not safe for many-to-one mappings such as several `cf_s_*` groups becoming `body`; merge those assignments deliberately and normalize them.

### 7.6 Hands and palms

Hands deserve a separate pass because GOH/GFA uses a deliberate palm chain:

- keep left and right hand groups separate;
- treat `palm1l` and `palm1r` as the first wrist/hand-root candidates; use `hand_rot1l` and `hand_rot1r` only when the target reference assigns visible vertices to them;
- use `palm1*`, `palm2*`, and `palm3*` only when the target/reference contract expects those layers;
- do not replace the GOH/GFA split with a MOWAS2 single-bone hand convention;
- do not rotate only the wrist to compensate for a wrong arm alignment.

Test one side at a time in Pose Mode. A left-hand rotation must not pull the right hand, opposite shoulder, or opposite foot.

### 7.7 Save a weighted checkpoint

Save:

```text
04_weighted.blend
```

Keep the source armature in a hidden collection until the target pose tests pass. You can remove it later from a copy, but deleting it early makes side and source-weight diagnosis harder.

## 8. Validate the Blender Scene Before Export

### 8.1 Modifier check

For every mesh that will be exported:

1. Select the mesh in the Outliner.
2. Open the wrench Modifiers tab.
3. Confirm exactly one active Armature modifier for the final deforming mesh.
4. Confirm its Object field names the GOH/GFA target armature.
5. Confirm the modifier is enabled in the viewport and render.
6. Check that the mesh is not driven by a posed source armature as a second modifier.
7. Do not click `Apply` just to make the stack look simpler.

A modifier named `Armature` is not enough. Its target object, stack order, parent inverse, and current pose all matter.

### 8.2 Vertex-group check

For each target group that should carry a region:

1. Select the group in the Vertex Groups panel.
2. Click `Select` in Edit Mode.
3. Inspect the selected vertices from front, side, and back views.
4. Confirm that left groups occupy the left anatomy and right groups occupy the right anatomy.
5. Confirm that head vertices are not dominated by a leg, helper, or source-only group.
6. Deselect before checking the next group.

A group can exist and contain zero vertices. The group list alone is not proof of valid weights.

### 8.3 Pose tests

Use small, reversible tests on the **target** armature:

1. Select the target armature.
2. Enter `Pose Mode` with `Ctrl+Tab`.
3. Rotate one upper-arm bone a few degrees.
4. Confirm that the matching arm follows.
5. Rotate one thigh or knee-chain bone.
6. Confirm that the matching leg follows.
7. Rotate `head` or the target head-driving bone.
8. Confirm that the head follows without taking the torso or feet.
9. Test `hand1l` and one palm group separately; test `hand_rot1l` only when the target reference uses that group for visible wrist vertices.
10. Return to neutral with `Pose > Clear Transform > All`, or use `Alt+G`, `Alt+R`, and `Alt+S` in Pose Mode.
11. Return to `Object Mode` and save.

The mesh must not jump to the world origin, explode, remain completely still, or move to the opposite side. If it does, stop and inspect the modifier target and group assignments before painting more.

### 8.4 Count and coverage checks

The minimum logical checks are:

```text
used_vertices_without_positive_weight = 0
invalid_target_group_names = 0
invalid_armature_modifiers = 0
unintended_target_pose_transforms = 0
```

For a practical Blender check, use `Select Ungrouped` and the pose tests above. For the final exact check, use the add-on's read-only generic `Analyze` operation on the selected export meshes, or inspect the exporter report. Do not confuse the existence of a group with a positive weight assignment.

### 8.5 Keep the target rest unchanged

Before export, compare the target armature against the reference:

- same bone count and hierarchy;
- same bone names and parent relationships;
- same neutral rest display;
- no edited bone head/tail/roll;
- no applied target pose;
- no accidental target object scale or mirror.

If the target has changed, reopen the clean target checkpoint and rebind the mesh. Do not repair a changed rest skeleton by applying another pose.

## 9. Freeze and Coordinate Space

This section explains why a model can look right in Blender and still have crossed hands, crossed feet, or a half-sized body after export.

### 9.1 Do not apply a modifier under an unknown parent chain

A source mesh can be affected by:

- an Empty with scale;
- a source armature parent;
- an Armature modifier;
- a mirror or geometry modifier;
- a rotated basis object;
- an object parent inverse.

Applying one modifier in place can bake only part of that chain. If the same parent transform is then retained or removed and reapplied, the geometry is transformed twice.

The common symptoms are:

- a mesh that becomes roughly half-sized;
- feet that drop through the ground;
- a second 90-degree rotation;
- hands and feet exchanged across the body;
- a correct-looking Blender pose that fails in the game.

For a normal manual workflow, keep a clean checkpoint and let the canonical exporter evaluate the intended stack. Do not click `Apply All Transforms` on a mesh with a parent chain merely because the object looks untidy.

### 9.2 Safe cases for applying mesh transforms

Applying transforms to a **source mesh** can be acceptable only when all of these are true:

- the mesh has no parent object;
- the mesh has no active deformation modifier that you still need;
- the target armature is not being transformed;
- you saved a checkpoint;
- you have inspected the world-space result before and after.

Even in that simple case, applying `Rotation & Scale` is usually enough. Do not apply transforms to the target armature. If the source has a parent, source Armature modifier, shape keys, or a rotated basis, use an evaluated freeze/export path instead of guessing with Blender's Apply menu.

### 9.3 Evaluated freeze concept

The robust freeze order for a parented or deformed source is:

1. evaluate the mesh in the intended source pose;
2. capture evaluated vertex positions in world space;
3. capture the UVs, normals, materials, and groups that must remain;
4. only then remove source deformation modifiers and parent transforms;
5. set the mesh object transform to identity;
6. write the captured world positions back once;
7. bind the frozen mesh to the target armature.

This is an evaluated-data operation, not the same as clicking Apply on each visible modifier. Use a supplied helper or the canonical exporter implementation when the source has a complicated parent chain. Do not improvise a sequence of Apply commands on the only copy.

### 9.4 The human `skin` attachment transform

For an animated human, the PLY position must be expressed in the attachment bone's expected local space. Use this conceptual formula:

```text
A = the selected target MDL's local skin attachment matrix
v_ply = A^-1 * v_mesh_in_skin_parent_space
```

Remove only the selected target `skin` bone's local attachment matrix. Do not bake the complete runtime `skin_world` matrix when that matrix includes the mirrored `basis` ancestor and the mesh coordinates are already in the target parent/basis space.

This is template-specific:

- the short-arm GOH template can have an Rz90-style local `skin` attachment;
- the GFA long-arm template has a small local attachment translation in the supplied route;
- a transform copied from the other template or from a full world-matrix export is not interchangeable.

Do not repair a coordinate-space error by swapping numeric palette bytes. Check the target template, the mesh parent space, and the PLY attachment calculation, then regenerate the PLY.

### 9.5 Coordinate symptoms

If clean source group centroids show `hand1l` and `hand1r` on opposite output sides, or `foot1l` is nearest the output `foot1r`, suspect one of these before suspecting the PLY palette:

- the complete `basis` mirror was baked into the PLY;
- the source was mirrored twice;
- the target template changed between alignment and export;
- the left/right groups were mapped incorrectly.

A PLY can be syntactically valid while its geometry and bone labels occupy different sides.

## 10. Materials, UVs, and Texture Pixels

### 10.1 Check material slots and face assignment

A PLY writes one `MESH` section per active material span. Empty material slots do not create visible materials.

Beginner check:

1. Select the export mesh in `Object Mode`.
2. Open Material Properties.
3. Note the material-slot list.
4. Enter `Edit Mode` and press `A` to select all faces.
5. Click one material slot and use `Select`.
6. Inspect which faces highlight.
7. Repeat for every slot.
8. If one material selects the entire character while other slots select nothing, repair face material assignment before export.

Do not rename material files or materials with `*`, `?`, `:`, quotes, or other Windows-illegal characters. Keep the source image linked to the intended material.

### 10.2 Inspect UVs without destroying seams

Blender stores UVs on mesh loops/corners. GEM2 PLY stores one UV with each final vertex record. Coincident positions with different UVs must remain separate records at a seam.

Beginner UV check:

1. Select the export mesh.
2. Open the `UV Editing` workspace.
3. Move the mouse over the 3D Viewport and press `Tab` for `Edit Mode`.
4. Press `A` so all faces are selected.
5. Look in the UV Editor and confirm that islands are visible and match the intended texture layout.
6. Check that the correct UV map is active.
7. Return to `Object Mode` and save before changing anything.

Do not run these operations on a prepared pipeline mesh unless you have measured why they are needed:

- `UV > Smart UV Project`;
- `UV > Pack Islands`;
- `Mesh > Merge by Distance`;
- removing doubles across a UV seam.

These operations can change seam vertices and the final PLY record count. Do not pre-flip V and then allow the exporter to flip it again. The current writer uses:

```text
U' = U
V' = 1.0 - V
```

### 10.3 Inspect the actual image

A bad raster cannot be repaired by a correct UV map.

1. Open the `Shading` workspace or change an editor to `Image Editor`.
2. Choose the actual source image used by the material.
3. Confirm that skin, clothing, hair, and eye islands are coherent.
4. Look for radial wedges, triangular streaks, or a scrambled atlas.
5. Check alpha without deleting it merely to hide a black preview.
6. Save the checkpoint before replacing or converting the image.

Changing `.png` to `.tga` in the filename is not a conversion. Pixel data must be decoded and written into the TGA format. The supported PMX route can create 32-bit TGA or use a configured NVTT tool for DDS; the manual exporter must still produce a real image file.

### 10.4 Use the intended alpha mode

| Surface | MTL mode | PLY flag |
|---|---|---|
| opaque body, armor, solid hair | `{blend none}` | no `0x0002` |
| threshold cutout such as lace or holes | `{alpharef 127}`, `{blend test}` | no `0x0002` |
| genuinely semi-transparent surface | `{blend blend}` | `0x0002` |

Do not enable transparency only because an image has an alpha channel. Do not use opaque mode when transparent pixels are expected to reveal the background.

## 11. Manual Preflight and GEM2 Export

### 11.1 Select only the meshes that belong to this character

The source-format-independent GEM2 exporter uses selected mesh objects by default.

1. Return to `Object Mode`.
2. Press `Alt+A` to deselect everything.
3. Select the first intended export mesh in the Outliner.
4. `Shift`-select every additional intentional mesh part.
5. Do not select the target armature as a substitute for a mesh.
6. Do not select the reference mesh, scan, camera, or a different character.
7. Confirm that all selected bound meshes use one target armature.

Do not mix armature-bound and unbound meshes in one generic export. Do not mix meshes bound to different armatures.

### 11.2 Run the read-only analysis first

Use the existing add-on `Analyze` operation (`gem2.multipart_preflight`) before writing files. It should report the selected mesh count, triangles, exact final records, required PLY part count, and the configured record limit.

If it says that no mesh is selected, fix the selection. If it reports more than one armature or an unbound mesh, fix the binding. An analysis that completes is not proof that the rest skeleton or anatomy is correct; the modifier and pose checks in Section 8 are still required.

### 11.3 Export settings for a first manual test

Use the existing `GEM2 Multipart Model (.mdl)` export entry (`export_scene.gem2_multipart`) or the add-on's corresponding export control. In its export dialog:

- keep `Selected Meshes Only` enabled;
- keep `Records per PLY` at `65535` for the first test;
- keep `Copy Source Textures` enabled when the source images are available;
- choose a simple ASCII entity filename;
- export into a new empty folder below `export_test`.

This exporter writes a new MDL from the selected armature's GEM2 metadata. A plain Blender armature with matching names is not automatically enough. For a mirrored GOH human, inspect the generated MDL and PLY coordinate relationship before packaging; a legacy path that applies the complete `skin_world` can bake the `basis` mirror twice.

Do not export directly into a live game `resource` folder. Save `05_validated.blend` before exporting and `06_exported.blend` after inspecting the generated files.

### 11.4 Understand the record limit

The current supported human PLY path uses 16-bit indices and conservatively limits each PLY to `65,535` final records. The relevant count is after position, UV, normal, material, and weight seams are represented. It is not always the raw Blender vertex count.

Theoretical u16 indexing can address index values through `65,535`, but this add-on deliberately enforces a maximum record count of `65,535` per PLY.

If the final record count is too large:

1. Prefer lossless partitioning of finalized records into multiple PLY files.
2. Keep every part at or below `65,535` records.
3. Preserve UVs, normals, positions, and weights in each part.
4. Attach every simultaneous human part directly to the original `skin` bone in the MDL.
5. Use COLLAPSE decimation only when a single PLY is explicitly required and you accept visual loss.

Do not run an arbitrary decimate modifier and Apply it on the only copy. Do not re-unwrap UVs simply to make the number smaller without checking the texture.

### 11.5 Re-import the output before the game

Use a separate temporary Blender scene for this check:

1. Save the working file and open a new empty scene.
2. Choose `File > Import > GEM2 PLY (Auto Multipart)`.
3. Select the generated base PLY and leave multipart sibling import enabled when split files exist.
4. Compare the re-imported mesh with the source and target reference from front, side, and back views.
5. Pose the re-imported target armature a few degrees at the hands, feet, and head.
6. If the re-imported result has crossed sides, a wrong scale, missing materials, or a jump to the origin, do not package it. Return to the checkpoint and inspect the MDL attachment and coordinate-space calculation.

A successful parse or re-import does not prove that every game animation is correct, but it catches missing sidecars, broken MDL references, obvious coordinate errors, and many palette/weight mistakes before game testing.

### 11.6 PLY facts to verify

For the current tested GOH human path, a skinned PLY commonly contains:

- `EPLY`, `BNDS`, `SKIN`, `MESH`, `VERT`, and `INDX` chunks;
- either the current `FVF 0x1118` / stride `40` layout or a legacy `FVF 0x1158` / stride `44` layout, depending on the source/export path;
- positions, one normalized primary weight, four palette-slot bytes, normals, and UVs;
- 16-bit indices below the final record count;
- two strongest influences retained;
- finite positions, normals, and UVs;
- no used triangle corner without a positive valid weight.

The PLY weight byte is a local MESH palette slot:

```text
slot = vertex_byte
encoded = palette[slot]
if encoded > 0:
    target_bone = SKIN[encoded - 1]
else:
    the mesh uses the global/no-bone transform
```

Do not write a Blender group index directly as an assumed global PLY bone index. The exporter must write the palette slot for that MESH section.

## 12. MDL Attachment and Test-Mod Packaging

### 12.1 The `skin` VolumeView rule

For an animated GOH/GFA human, every simultaneous visible PLY part must be a direct child of the original `skin` bone:

```text
basis
  ... original GOH bones ...
  skin
    VolumeView "my_skin.ply"
    VolumeView "my_skin_split01.ply"
```

Do not:

- add a carrier bone for a split mesh;
- parent a visible part to a new Empty;
- put simultaneous parts inside `LODView`;
- attach the visible human to an unrelated helper bone.

The human animation system knows the original `skin` bone. A newly invented carrier may appear correct in Blender and reset to the origin in the game because it has no matching animation channel.

### 12.2 Inspect the generated folder

A normal entity folder resembles:

```text
<output>\\<entity>\\
    <entity>.def
    <entity>.mdl
    <entity>.ply
    <entity>_split01.ply
    <entity>_mat_000_*.mtl
    <entity>_mat_001_*.mtl
    *.tga or *.dds
```

The split and material filenames are examples. Use the exact names written by the generated MDL.

Before packaging, check:

- the `.def` names the same `.mdl` entity;
- every PLY named in the MDL exists beside it;
- every MTL named by a PLY exists;
- every texture named by an MTL exists with the expected extension;
- no stale file from an older entity is in the test folder;
- the MDL retains the target hierarchy and rest matrices;
- every simultaneous PLY is a direct `VolumeView` under `skin`.

Open the MDL in a text editor. The direct attachment should be inside the original `skin` bone block, not in a new bone and not inside an LOD replacement block.

### 12.3 Copy to a separate test mod

Use a new test mod rather than the installed vanilla resource tree:

```text
<GOH mod>\\resource\\entity\\humanskin\\<entity>\\
```

Copy the complete generated entity folder. Keep Windows Explorer file extensions visible so that you do not create names such as `model.mdl.txt` or `skin.tga.png`.

Register or select the entity through the mod's established breed/set path. Do not edit a vanilla set while diagnosing a new model. A valid PLY in an unreferenced folder will not load.

### 12.4 Test in a small sequence

Test the neutral model first. Then test:

1. idle;
2. weapon-holding;
3. walking and running;
4. crouching;
5. death or ragdoll transition when used by the unit;
6. close views of face, hands, feet, hair cards, and transparent surfaces.

If the entity is missing, inspect registration and filenames before changing geometry. If it loads but deforms incorrectly, return to the Blender checkpoint and inspect the target rest, modifier, groups, PLY coordinate space, and MDL attachment.

## 13. Common Problems and Recovery

Use the right-hand recovery first. Do not try several repairs at once.

| Symptom | Likely cause | Recovery |
|---|---|---|
| Target skeleton is missing | No verified target reference was imported | Reopen `00_empty_working.blend` and import the matching complete GEM2 folder |
| Target looks almost right but animations twist | Wrong rest matrices or wrong arm family | Reimport the exact short or long target; do not edit bone rolls |
| GOH target and source face opposite directions | Source mirror or axis mapping is wrong | Reopen the pre-alignment checkpoint and fix the source orientation once |
| Body is wide, flat, or half-sized | Non-uniform scale or parent transform was baked twice | Reopen `01_source_imported.blend`; align with uniform scale only |
| Hands are on opposite sides | Double mirror, wrong side groups, or full basis mirror in PLY | Check anatomical sides and the local `skin` attachment transform |
| Hands are recessed in the forearms | Short-arm and long-arm targets were mixed | Use one complete template from alignment through export |
| Mesh does not move in a pose test | Wrong modifier target or empty groups | Check one Armature modifier and positive target-group assignments |
| Mesh deforms twice | Source and target Armature modifiers are both active | Save a checkpoint and remove/disable the source modifier only |
| Head follows a leg | Head vertices were assigned to a leg/helper group | Select the head group and repaint head-region vertices |
| Export reports an unweighted triangle vertex | A used vertex has no positive valid target weight | Use `Select Ungrouped`, inspect zero-weight entries, and assign the correct group |
| `Analyze` reports no mesh | Nothing intended is selected | Select only the export meshes in Object Mode |
| One material covers the whole body | All faces use one material index | Check each material slot with Edit Mode `Select` |
| UVs are collapsed or unrelated | Wrong UV map or destructive unwrap/weld | Reopen the pre-UV checkpoint; do not Smart UV Project a prepared mesh |
| Texture has radial or triangular streaks | The source image is already damaged, or material mapping is wrong | Open the actual image before changing UVs |
| Model is upside down in texture | V was flipped twice | Apply exactly one exporter V convention |
| Texture is black or too transparent | MTL blend mode, PLY flag, or alpha data is wrong | Compare the material mode with the actual image alpha |
| Hair or accessory disappears | Missing MTL, back-face intent, or skipped material | Check sidecars, material spans, and two-sided intent |
| Split part disappears during animation | Carrier bone or `LODView` was used | Put every simultaneous PLY directly under original `skin` |
| Blender Undo makes the scene worse | The operation changed many data blocks | Close without saving and reopen the last numbered checkpoint |

## 14. Destructive Actions to Avoid

Never do these on the only copy:

- edit target bone heads, tails, lengths, rolls, or rest matrices;
- apply a pose as the target rest pose;
- apply `Armature` or `Apply All Transforms` under an unknown parent chain;
- join the source and target armatures;
- parent a visible human mesh to a new carrier bone or Empty;
- keep two active Armature modifiers on the final mesh;
- run Automatic Weights and assume the result is a valid GOH skin;
- run `Smart UV Project`, `Pack Islands`, or `Merge by Distance` on a prepared seam-sensitive mesh;
- decimate and Apply on the only copy;
- rename target groups into numeric or guessed names;
- swap random PLY palette bytes to repair a left/right problem;
- overwrite the original blend, source model, extracted vanilla resource, or live game folder;
- run a full automatic pipeline on a scene that you are manually weighting unless you intentionally restart from a clean source checkpoint.

Safe actions are reversible actions: save a new checkpoint, duplicate a mesh, hide an object, disable a modifier temporarily, and close without saving when a stage fails.

## 15. Technical Notes for Debugging

### 15.1 Why group names are not enough

A Blender mesh can contain all expected group names and still fail export because every group has zero positive assignments. Always distinguish:

```text
group exists
    !=
vertex has a positive weight in that group
```

The original Gondor failure demonstrated this exact distinction: the target `skin` mesh had used vertices but zero positive-weight vertices, so the missing-weight error was deterministic.

### 15.2 Why a valid PLY can still look wrong

A parser can confirm that indices are in range, UVs are finite, and the file reaches EOF while the model is still wrong in the game. The following contracts are independent:

- valid bytes and invalid bone semantics;
- correct UV coordinates and damaged source pixels;
- correct target group names and wrong left/right coordinate space;
- correct bone count and wrong rest matrices;
- valid PLY files and an MDL that does not reference them.

Check the whole set instead of changing one byte or one UV island at random.

### 15.3 Long-arm versus short-arm evidence

The two GOH/GFA templates have the same broad hierarchy but different local rest matrices. If hands are consistently too far inward or animation twists are large, compare the selected target MDL and its complete local matrices. Do not diagnose this from bone names alone.

### 15.4 Texture scrambling evidence

Radial or triangular streaks can come from a damaged raster image, a one-material face assignment, or a UV/material mismatch. UV values that are finite and inside the expected range do not prove that the source image is intact. Open the image itself before rebuilding the UV map.

## Appendix A: Optional Automatic Route

The add-on includes a PMX-specific automatic route for supported source types. Its operators include:

```text
gem2.mowas2_import_pmx
gem2.mowas2_build_target
gem2.mowas2_align_only
gem2.mowas2_full_pipeline
```

Use that route only when the source model and scene are explicitly supported by the installed build. It is not a replacement for the manual workflow above. Unsupported models should skip this appendix and continue with manual alignment, empty-group binding, Edit Mode assignment, and Weight Paint.

The generic source-format-independent exporter is separate from PMX retargeting. It can write selected meshes that already use a compatible target armature; it does not make an arbitrary source rig compatible by itself.

## References

Canonical add-on references:

- [`README.md`](../README.md): installation, supported workflows, manual weighting scope, and multipart export behavior.
- [`operators.py`](../operators.py): GEM2 import/export entries and the read-only multipart analysis operator.
- [`multipart_export.py`](../multipart_export.py): selected-mesh export, exact-record analysis, palette writing, and direct `skin` views.
- [`mowas2_pipeline.py`](../mowas2_pipeline.py): target-frame, evaluated-freeze, texture, and PMX route implementation details.
- [`mdl_io.py`](../mdl_io.py): MDL skeleton parsing and writing.
- [`ply_io.py`](../ply_io.py): PLY import and legacy generic export paths.
- [`bone_mapping_v2.py`](../bone_mapping_v2.py): GOH/GEM2 target deform-bone mapping.

Official documentation references:

- [Best Way: PLY format (.ply)](https://docs.bestway.com.ua/foundational-knowledge/gem-rts-binary-file-formats/ply-format-.ply) - GEM-family PLY documentation. Cross-check legacy MESH details against GOH/GEM2 samples.
- [Best Way: ANM format (.anm)](https://docs.bestway.com.ua/foundational-knowledge/gem-rts-binary-file-formats/anm-format-.anm) - GEM animation chunks and bone maps.
- [Best Way: Vehicle model setup pipeline](https://docs.bestway.com.ua/modeling/vehicle-model-setup-pipeline) - general GEM hierarchy and staged testing guidance; it is not a substitute for the GOH human-skin contract.

## Final Checklist

Do not package the entity until every relevant answer is `yes`:

- [ ] The working file is a copy and the original source files are untouched.
- [ ] The target is the correct GOH/GFA arm family.
- [ ] The target armature came from a verified matching MDL/reference.
- [ ] Target bone hierarchy and rest matrices are unchanged.
- [ ] `basis` and original `skin` attachment semantics are preserved.
- [ ] The source was aligned to the target with rotation, translation, and uniform scale only.
- [ ] The source was not mirrored twice.
- [ ] The final mesh has exactly one target Armature modifier.
- [ ] Every used triangle vertex has at least one positive valid target weight.
- [ ] Target group names match the intended target deform bones exactly.
- [ ] Head, hand, and foot groups occupy the correct anatomical sides.
- [ ] Target pose tests work for arms, legs, head, and palms.
- [ ] Material slots are actually assigned to faces.
- [ ] UV seams and the intended UV map are preserved.
- [ ] Exactly one V flip is applied by the chosen exporter.
- [ ] Source images contain coherent pixels and supported alpha data.
- [ ] Every MTL and texture reference exists beside the generated entity.
- [ ] Final PLY records are at or below `65,535`, or are losslessly split.
- [ ] PLY palette slots and `SKIN` names use the same mapping.
- [ ] Every simultaneous PLY is a direct `VolumeView` under original `skin`.
- [ ] No carrier bone or simultaneous `LODView` wrapper was introduced.
- [ ] The generated MDL references the files that actually exist.
- [ ] Neutral and representative GOH animations were tested in a separate mod.

A clean result is one where the Blender scene, target rest skeleton, weights, PLY records, MDL hierarchy, materials, textures, and game registration all describe the same character in the same coordinate frame.
