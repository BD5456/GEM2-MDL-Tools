"""Editable collision fits using evaluated rest geometry and the native binder."""
import math

import bmesh
import bpy
from mathutils import Vector


def _rings(points, mode, axis, segments):
    low = min(point[axis] for point in points)
    high = max(point[axis] for point in points)
    if high - low < 1e-6:
        raise ValueError('flat fit axis')
    radial = [i for i in range(3) if i != axis]
    count = max(2, int(segments))
    slabs = [[] for _ in range(count)]
    for point in points:
        index = min(count - 1, int((point[axis] - low) / (high - low) * count))
        slabs[index].append(point)
    vertices = []
    sides = 16 if mode == 'BARREL' else 4
    for index in range(count + 1):
        nearby = [point for slab in slabs[max(0, index - 1):min(count, index + 1)] for point in slab]
        if not nearby:
            nearby = min((slab for slab in slabs if slab), key=lambda slab: abs(slab[0][axis] - (low + (high - low) * index / count)))
        mins = [min(point[i] for point in nearby) for i in radial]
        maxs = [max(point[i] for point in nearby) for i in radial]
        if mode == 'BARREL':
            # Fixed center keeps every slab inside a circumscribed polygon.
            center = [(min(point[i] for point in points) + max(point[i] for point in points)) * .5 for i in radial]
            radius = max(math.hypot(point[radial[0]] - center[0], point[radial[1]] - center[1]) for point in nearby)
            radius = max(radius, 1e-5) / math.cos(math.pi / sides)
            ring = [(center[0] + radius * math.cos(j * math.tau / sides),
                     center[1] + radius * math.sin(j * math.tau / sides)) for j in range(sides)]
        else:
            ring = [(mins[0], mins[1]), (maxs[0], mins[1]), (maxs[0], maxs[1]), (mins[0], maxs[1])]
        for first, second in ring:
            point = [0., 0., 0.]
            point[axis], point[radial[0]], point[radial[1]] = low + (high - low) * index / count, first, second
            vertices.append(point)
    faces = [tuple(reversed(range(sides))), tuple(count * sides + i for i in range(sides))]
    for ring in range(count):
        for side in range(sides):
            other = (side + 1) % sides
            faces.append((ring * sides + side, ring * sides + other,
                          (ring + 1) * sides + other, (ring + 1) * sides + side))
    return vertices, faces


def create_fitted_collision(context, root, sources, *, mode='HULL', axis='X', segments=6, name='body', bone_name=''):
    from .native_parts import create_box_collision
    from .native_binding_contract import resolve_root_armature
    from .vehicle_template import evaluated_collision_mesh
    from .export_options import object_mode
    sources = list(sources)
    obj = create_box_collision(context, root, sources, name=name, bone_name=bone_name)
    if mode == 'BOX':
        return obj, []
    rig = resolve_root_armature(root)
    old_pose = rig.data.pose_position
    points = []
    try:
        with object_mode(context):
            rig.data.pose_position = 'REST'
            context.view_layer.update()
            for source in sources:
                with evaluated_collision_mesh(source) as current:
                    transform = obj.matrix_world.inverted() @ current.matrix_world
                    points.extend(transform @ vertex.co for vertex in current.data.vertices)
    finally:
        rig.data.pose_position = old_pose
        context.view_layer.update()
    mesh, cage = bpy.data.meshes.new(obj.name + '_fit'), bmesh.new()
    try:
        if mode == 'HULL':
            for point in points:
                cage.verts.new(point)
            result = bmesh.ops.convex_hull(cage, input=list(cage.verts), use_existing_faces=False)
            bmesh.ops.delete(cage, geom=result.get('geom_interior', []) + result.get('geom_unused', []), context='VERTS')
        else:
            vertices, faces = _rings(points, mode, 'XYZ'.index(axis), segments)
            mesh.from_pydata(vertices, [], faces)
            cage.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(cage, faces=list(cage.faces))
        if not cage.faces or not all(edge.is_manifold for edge in cage.edges) or abs(cage.calc_volume()) < 1e-9:
            raise ValueError('degenerate fitted collision')
        cage.to_mesh(mesh)
        old = obj.data
        obj.data = mesh
        # Keep the Box declaration's binding. Its changed geometry hash makes
        # the existing native writer emit a Polyhedron automatically.
        if old.users == 0:
            bpy.data.meshes.remove(old)
        return obj, []
    except (ValueError, RuntimeError) as error:
        bpy.data.meshes.remove(mesh)
        return obj, [{'route_recovery': 'collision_box', 'object': obj.name + ': ' + str(error)}]
    finally:
        cage.free()
