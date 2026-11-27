"""Place axis-aligned, cell-edge-aligned material on each electric Yee component.

Input voxels represent volume cells centered at (i+.5,j+.5,k+.5).
Ex is at (i+.5,j,k), Ey at (i,j+.5,k), Ez at (i,j,k+.5).
Average epsilon over the two transverse dual-cell directions. With interfaces
on cell edges those are tangential interface averages; normal-direction cells
are pure material. This is not a general rotated-interface subpixel method.
xy is periodic; z neighbors extend boundary material, never wrap across PML.
"""
import numpy as np

def staggered_inverse_permittivity(inv):
    a=np.asarray(inv)
    if a.ndim!=4 or a.shape[0]!=1 or not np.isfinite(a).all() or np.any(a<=0):
        raise ValueError('Expected positive finite scalar inverse epsilon with shape (1,nx,ny,nz)')
    eps=1/a[0]
    def previous(v,axis):
        if axis<2:return np.roll(v,1,axis=axis)
        return np.concatenate([v[:,:,:1],v[:,:,:-1]],axis=2)
    values=[]
    for component in range(3):
        average=eps
        for axis in range(3):
            if axis!=component:average=(average+previous(average,axis))*.5
        values.append(1/average)
    return np.stack(values).astype(a.dtype)
