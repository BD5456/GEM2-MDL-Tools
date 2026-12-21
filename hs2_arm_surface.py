"""Continuous HS2 radial field; no bone/rest changes and no weight thresholds.

HS2 corrective groups contain small arm shares inside the shoulder. Dividing
by that small share then accepting/rejecting it at 0.18 made the old field
jump from zero to the full shaft expansion across adjacent shoulder vertices.
Keep the absolute anatomical mass, and make every spatial boundary C1.
"""
import numpy as np


def _smooth(a, b, value):
    t = np.clip((value-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def thicken(mesh, segments, masses, sides, arm_factor, hand_factor, upper_factor):
    points = np.array([mesh.matrix_world@v.co for v in mesh.data.vertices])
    masses = np.clip(np.asarray(masses, dtype=float), 0., 1.)
    sides = np.asarray(sides)

    def field(positions):
        delta = np.zeros_like(positions)
        for side, sign in (('l',1.), ('r',-1.)):
            selected = sides == sign
            seg = segments[side]
            for index, kind in enumerate(('upper','fore','palm')):
                origin,axis,length = [seg[kind+suffix] for suffix in ('_o','_a','_l')]
                axis,origin = np.asarray(axis),np.asarray(origin)
                relative = positions-origin
                along = relative@axis
                t = along/max(float(length),1e-8)
                radial = relative-along[:,None]*axis
                radius = np.linalg.norm(radial,axis=1)
                if kind == 'upper':
                    fade = _smooth(-.12,.22,t)*(1.-_smooth(1.,1.2,t))
                    extra = _smooth(0.,.2,t)*(1.-_smooth(.75,1.,t))
                    factor = arm_factor*(1.+(upper_factor-1.)*extra)
                elif kind == 'fore':
                    fade = _smooth(-.15,.05,t)*(1.-_smooth(1.06,1.2,t))
                    factor = arm_factor
                else:
                    fade = _smooth(-.2,0.,t)*(1.-_smooth(1.08,1.4,t))
                    factor = hand_factor
                # The shaft/palm interior remains exactly the requested scale.
                # Tiny corrective residue in the torso tends to zero, not 1.
                influence = masses[:,index]*selected*fade*(1.-_smooth(3.,3.5,radius))
                gain = (factor-1.)*influence
                delta += radial*gain[:,None]
        return positions+delta

    fitted = field(points)
    changed = np.linalg.norm(fitted-points,axis=1)>1e-9
    # Transport authored split normals; never discard the source normals.
    jacobian = np.empty((len(points),3,3))
    h=.001
    for axis in range(3):
        step=np.zeros(3);step[axis]=h
        jacobian[:,:,axis]=(field(points+step)-field(points-step))/(2*h)
    active=np.flatnonzero(changed)
    loops=np.array([l.vertex_index for l in mesh.data.loops])
    loop_mask=changed[loops]
    normals=np.array([n.vector[:] for n in mesh.data.corner_normals])
    matrix=np.array(mesh.matrix_world.to_3x3())
    world_normals=normals@np.linalg.inv(matrix)
    moved=np.einsum('ni,nij->nj',world_normals,np.linalg.inv(jacobian)[loops])@matrix
    moved/=np.maximum(np.linalg.norm(moved,axis=1)[:,None],1e-20)
    normals[loop_mask]=moved[loop_mask]
    local=np.linalg.inv(np.array(mesh.matrix_world))
    fitted_local=np.column_stack((fitted,np.ones(len(fitted))))@local.T
    for index in active:
        mesh.data.vertices[int(index)].co=fitted_local[index,:3]
    mesh.data.update()
    mesh.data.normals_split_custom_set(normals.tolist())
    return set(map(int,active)),float(np.linalg.norm(fitted-points,axis=1).max())
