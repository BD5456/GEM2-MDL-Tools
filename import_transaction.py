"""Shared Blender datablock/selection rollback for GEM2 resource imports."""

import bpy


def snapshot_datablocks():
    return {
        name: {block.as_pointer() for block in getattr(bpy.data, name)}
        for name in ("objects", "meshes", "armatures", "materials", "images", "collections")
    }


def remove_new_datablocks(snapshot):
    for name in ("objects", "meshes", "armatures", "materials", "images", "collections"):
        collection = getattr(bpy.data, name)
        for block in list(collection):
            if block.as_pointer() in snapshot[name]:
                continue
            try:
                if name in ("objects", "collections"):
                    collection.remove(block, do_unlink=True)
                elif block.users == 0:
                    collection.remove(block)
            except (ReferenceError, RuntimeError):
                pass


def restore_selection(selected, active, mode=None):
    # A preflight rejection may leave the user's Edit/Pose session untouched.
    # Leaving and re-entering that mode just to restore an identical selection
    # destroys the live BMesh/edit session and can commit unrelated edits.
    try:
        current = bpy.context.view_layer.objects.active
        if (current is active
                and (mode is None or current is None or current.mode == mode)
                and {obj.as_pointer() for obj in bpy.context.selected_objects}
                == {obj.as_pointer() for obj in selected}):
            return
    except (AttributeError, ReferenceError):
        pass
    if (mode is not None and bpy.context.view_layer.objects.active is not None
            and bpy.context.view_layer.objects.active.mode != "OBJECT"):
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in bpy.context.view_layer.objects:
        try:
            obj.select_set(False)
        except (AttributeError, ReferenceError):
            pass
    for obj in selected:
        if obj and obj.name in bpy.context.view_layer.objects:
            obj.select_set(True)
    if active and active.name in bpy.context.view_layer.objects:
        bpy.context.view_layer.objects.active = active
        if mode is not None and mode != "OBJECT" and active.mode != mode:
            result = bpy.ops.object.mode_set(mode=mode)
            if "FINISHED" not in result:
                raise RuntimeError("Blender could not restore import mode " + mode)
    elif active is None:
        # An empty original active slot is state too. A failed import may have
        # activated a surviving, pre-existing object rather than a new one.
        bpy.context.view_layer.objects.active = None
