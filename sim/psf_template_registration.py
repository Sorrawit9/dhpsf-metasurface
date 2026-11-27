"""Operational rigid PSF registration against a supplied intensity template.

Rotation is an image-domain differential descriptor. It is NOT equivalent to
rotating the posts or changing incident wavefront tilt. Area integration acts
on a piecewise-constant fine-grid image after bilinear rigid resampling.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

def overlap_weights(source,target):
    dx=float(source[1]-source[0]);pixel=float(target[1]-target[0])
    assert np.allclose(np.diff(source),dx) and np.allclose(np.diff(target),pixel)
    left=np.maximum(target[:,None]-pixel/2,source[None,:]-dx/2)
    right=np.minimum(target[:,None]+pixel/2,source[None,:]+dx/2)
    W=np.maximum(right-left,0)/pixel
    assert np.allclose(W.sum(axis=1),1,atol=1e-9),'Target pixels extend beyond template grid'
    return W

def register_template(template,tx,ty,image,x,y,return_images=False,tolerance=1e-9):
    T=np.asarray(template,dtype=float);T=T/T.max();I=np.asarray(image,dtype=float);I=I/I.max()
    X,Y=np.meshgrid(tx,ty);wx=overlap_weights(tx,x);wy=overlap_weights(ty,y)
    def render(p):
        th=np.deg2rad(p[0]);xx=X-p[1];yy=Y-p[2]
        u=np.cos(th)*xx+np.sin(th)*yy;v=-np.sin(th)*xx+np.cos(th)*yy
        coords=[(v-ty[0])/(ty[1]-ty[0]),(u-tx[0])/(tx[1]-tx[0])]
        rotated=map_coordinates(T,coords,order=1,mode='constant',cval=0,prefilter=False)
        return p[3]*(wy@rotated@wx.T)+p[4]
    p0=np.array([0.,0.,0.,1.,0.]);before=render(p0)
    # Fit intensity scale/background at zero rigid displacement for a fair baseline.
    design=np.column_stack([before.ravel(),np.ones(I.size)])
    scale,bg=np.linalg.lstsq(design,I.ravel(),rcond=None)[0]
    p0[3:]=[np.clip(scale,.05,2.95),np.clip(bg,-.19,.19)]
    baseline=render(p0)
    result=least_squares(lambda p:(render(p)-I).ravel(),p0,
                         bounds=([-5,-2,-2,.01,-.2],[5,2,2,3,.2]),max_nfev=400,
                         ftol=tolerance,xtol=tolerance,gtol=tolerance)
    p=result.x;pred=render(p);res=pred-I
    row=dict(rotation_deg=float(p[0]),shift_x_um=float(p[1]),shift_y_um=float(p[2]),
             intensity_scale=float(p[3]),background_offset=float(p[4]),converged=bool(result.success),
             normalized_rmse_before=float(np.sqrt(np.mean((baseline-I)**2))),
             normalized_rmse_after=float(np.sqrt(np.mean(res**2))),nfev=int(result.nfev),
             optimizer_tolerance=tolerance,
             fit_at_rigid_bound=bool(abs(p[0])>4.99 or max(abs(p[1]),abs(p[2]))>1.99))
    if return_images:return row,baseline,pred,res
    return row
