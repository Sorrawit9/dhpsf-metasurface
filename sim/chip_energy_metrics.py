"""Defined spatial energy metrics; all norms are scalar-model quantities."""
import numpy as np

def disk_union(x,y,centres,radius):
    X,Y=np.meshgrid(x,y);mask=np.zeros(X.shape,bool)
    for cx,cy in centres:mask|=(X-cx)**2+(Y-cy)**2<=radius**2
    return mask

def pixel_disk_weights(x,y,centres,radius,subpixels=32):
    """Area fraction of disk union per camera pixel, uniform subpixel intensity."""
    dx=float(x[1]-x[0]);dy=float(y[1]-y[0]);u=(np.arange(subpixels)+.5)/subpixels-.5
    X,Y=np.meshgrid(x,y);sx=X[:,:,None,None]+u[None,None,:,None]*dx
    sy=Y[:,:,None,None]+u[None,None,None,:]*dy
    mask=np.zeros((*X.shape,subpixels,subpixels),bool)
    for cx,cy in centres:mask|=(sx-cx)**2+(sy-cy)**2<=radius**2
    return mask.mean(axis=(-2,-1))

def energy_partition(cross_total,co_total,useful,incident):
    assert incident>0 and min(cross_total,co_total,useful)>=0
    assert useful<=cross_total+incident*1e-7
    return dict(useful_cross=useful/incident,other_cross=(cross_total-useful)/incident,
                co_leakage=co_total/incident,unaccounted_scalar_norm=1-(cross_total+co_total)/incident)

def memory_light_intensity(pupil,H,workers=4):
    # For even N, the original fftshift-IFFT-FFT-ifftshift chain is equivalent
    # to the translation-invariant FFT propagation below. No physical change.
    from scipy import fft
    n=H.shape[0];ny,nx=pupil.shape
    assert n%2==0 and ny%2==0 and nx%2==0
    field=np.zeros((n,n),np.complex64)
    field[n//2-ny//2:n//2+ny//2,n//2-nx//2:n//2+nx//2]=pupil
    field=fft.fft2(field,workers=workers,overwrite_x=True);field*=H
    field=fft.ifft2(field,workers=workers,overwrite_x=True)
    intensity=np.empty((n,n),np.float32);np.abs(field,out=intensity);np.square(intensity,out=intensity)
    return intensity
