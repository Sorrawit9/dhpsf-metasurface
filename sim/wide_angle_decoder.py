"""Plane-wave decoder using finite-array registration then local PSF readout.

Only calibration images/layout and a declared search bound enter the decoder.
Finite chip edges break repeated-array shift aliases. This is a common-tilt
decoder, not blind assignment for arbitrary independent aperture slopes.
"""
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import map_coordinates,maximum_filter
from scipy.optimize import least_squares

def global_translation(reference,image,pixel,max_shift_um=90.):
    ref=np.asarray(reference,dtype=np.float64);img=np.asarray(image,dtype=np.float64)
    ref=ref-ref.mean();img=img-img.mean()
    corr=fftconvolve(img,ref[::-1,::-1],mode='full')
    yy,xx=np.indices(corr.shape);sx=(xx-(ref.shape[1]-1))*pixel;sy=(yy-(ref.shape[0]-1))*pixel
    valid=(abs(sx)<=max_shift_um)&(abs(sy)<=max_shift_um)
    corr[~valid]=-np.inf;j,i=np.unravel_index(np.argmax(corr),corr.shape)
    def parabola(a,b,c):
        denominator=a-2*b+c
        if not np.isfinite(denominator) or abs(denominator)<1e-20:return 0.
        return float(np.clip(.5*(a-c)/denominator,-.5,.5))
    offx=parabola(corr[j,i-1],corr[j,i],corr[j,i+1]);offy=parabola(corr[j-1,i],corr[j,i],corr[j+1,i])
    peaks=(corr==maximum_filter(corr,size=7))&valid
    # A distinct competing registration must be at least 10 um away.
    peaks&=(sx-sx[j,i])**2+(sy-sy[j,i])**2>10**2
    second=float(np.max(corr[peaks])) if peaks.any() else 0.
    return dict(shift_um=[float(sx[j,i]+offx*pixel),float(sy[j,i]+offy*pixel)],
        competing_peak_ratio=second/float(corr[j,i]),
        at_bound=bool(abs(sx[j,i])>max_shift_um-pixel or abs(sy[j,i])>max_shift_um-pixel))

def local_translation(reference,image,rx,ry,x=None,y=None):
    if x is None:x=rx
    if y is None:y=ry
    ref=np.array(reference,dtype=float,copy=True);ref/=ref.max()
    img=np.array(image,dtype=float,copy=True);img/=img.max()
    X,Y=np.meshgrid(x,y);valid=(abs(X)<19)&(abs(Y)<19)
    def residual(p):
        coords=[(Y-p[1]-ry[0])/(ry[1]-ry[0]),(X-p[0]-rx[0])/(rx[1]-rx[0])]
        model=map_coordinates(ref,coords,order=3,mode='constant',cval=0.)
        return (p[2]*model+p[3]-img)[valid]
    fit=least_squares(residual,[0,0,1,0],bounds=([-5,-5,.05,-.3],[5,5,3,.3]),
                      max_nfev=150,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    return dict(residual_shift_um=fit.x[:2].tolist(),converged=bool(fit.success),
                at_bound=bool(max(abs(fit.x[:2]))>4.99),rmse=float(np.sqrt(np.mean(residual(fit.x)**2))))

def decode_frame(reference,image,axis):
    pixel=float(axis[1]-axis[0]);global_fit=global_translation(reference,image,pixel)
    shift=np.array(global_fit['shift_um']);rows=[]
    def cut(frame,cx,cy):
        ix=abs(axis-cx)<30;iy=abs(axis-cy)<30
        return frame[np.ix_(iy,ix)],axis[ix]-cx,axis[iy]-cy
    for ch in ['LCP','RCP']:
        coords=np.arange(-680,681,80) if ch=='LCP' else np.arange(-640,641,80)
        for cy in coords:
            for cx in coords:
                ref,rx,ry=cut(reference,cx,cy)
                img,x,y=cut(image,cx+shift[0],cy+shift[1])
                fit=local_translation(ref,img,rx,ry,x,y)
                total=shift+np.array(fit['residual_shift_um'])
                # Express the recovered direction vector without using the imposed angle.
                slope=total/470.;direction=slope/np.sqrt(1+np.sum(slope**2))
                rows.append(dict(channel=ch,centre_um=[int(cx),int(cy)],shift_um=total.tolist(),
                                 recovered_direction=direction.tolist(),**fit))
    return dict(global_registration=global_fit,apertures=rows)
