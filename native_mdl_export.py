"""Write a native model definition without generating mesh or texture files."""
import os

import bpy
from bpy_extras.io_utils import ExportHelper

from .i18n import _, _rna


def model_for_context(context):
    from .equipment_weights import source_rig
    from .native_binding_contract import resolve_root_armature
    from .native_parts import root_for_context
    root = root_for_context(context)
    active = context.active_object
    rig = resolve_root_armature(root) if root is not None else source_rig(active)
    source = (root.get('gem2_vehicle_mdl_file') if root is not None else None) or (
        rig.get('gem2_mdl_path') if rig is not None else None)
    if root is not None and source and not os.path.isabs(source):
        source = os.path.join(root.get('gem2_vehicle_dir', ''), source)
    # A raw imported rig can be deliberately detached from its original root.
    if active is not None and active.type == 'ARMATURE' and active.get('gem2_mdl_path'):
        rig, source = active, active['gem2_mdl_path']
        if root is not None and resolve_root_armature(root) is not rig:
            root = None
        elif active.parent is None:
            root = None
    return root, rig, source


def export_mdl_only(context, filepath):
    from .export_files import filesystem_path
    from .mdl_resources import read_resource_document
    from .native_binding_contract import model_meshes
    from .native_preview import merge_preview
    from .native_rig_contract import rewrite_mdl, rewrite_mesh_attachments, rewrite_primitive_transforms
    root, rig, source = model_for_context(context)
    if not source:
        raise ValueError(_('mdl_only.choose_model'))
    filepath = os.path.abspath(bpy.path.abspath(os.fspath(filepath)))
    source_text, source_encoding = read_resource_document(source)
    # A preceding full export may have authored LODs and allocated resource
    # names. Use that definition when updating it, preserving those references.
    if os.path.isfile(filesystem_path(filepath)):
        text, encoding = read_resource_document(filepath)
    else:
        text, encoding = source_text, source_encoding
    meshes = model_meshes(root) if root is not None else []
    recoveries = []
    text = rewrite_mdl(rig, text, meshes=meshes if root is not None else None, recoveries=recoveries)
    text = rewrite_mesh_attachments(rig, text, meshes, source_text=source_text, root=root, current_template=True)
    text = rewrite_primitive_transforms(rig, text, meshes, output_dir=os.path.dirname(filepath),
                                      source_text=source_text, write_geometry=False)
    text = merge_preview(text, root or rig)
    os.makedirs(filesystem_path(os.path.dirname(filepath)), exist_ok=True)
    with open(filesystem_path(filepath), 'wb') as handle:
        handle.write(text.encode(encoding))
    return {'mdl_path': filepath, 'source_mdl': source, 'export_recovery': recoveries}


class GEM2_OT_ExportOnlyMDL(bpy.types.Operator, ExportHelper):
    bl_idname = 'gem2.export_vehicle_only_mdl'
    bl_label = _rna('mdl_only.export')
    bl_description = _rna('mdl_only.desc')
    filename_ext = '.mdl'
    filter_glob: bpy.props.StringProperty(default='*.mdl', options={'HIDDEN'})

    def invoke(self, context, event):
        _root, _rig, source = model_for_context(context)
        if not self.filepath and source:
            self.filepath = source
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        try:
            summary = export_mdl_only(context, self.filepath)
            from .export_recovery import report_recovery
            report_recovery(self, summary['export_recovery'])
        except (ValueError, RuntimeError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES = (GEM2_OT_ExportOnlyMDL,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
