"""Reference-calibrated translation readout and least-squares gradient integration.

This uses known subaperture identities and separate circular-input exposures.
It is not the paper's blind orientation/spacing classification decoder.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr

def measure_shift(reference,image,x,y):
    ref=np.asarray(reference,float);ref/=ref.max()
    img=np.asarray(image,float);img/=img.max()
    yy,xx=np.indices(img.shape,dtype=float);dx=float(x[1]-x[0]);dy=float(y[1]-y[0])
    # Fit the central region, with a surrounding template margin for translation.
    valid=(abs(x[None,:])<19)&(abs(y[:,None])<19)
    def render(p):
        shifted=map_coordinates(ref,[yy-p[1]/dy,xx-p[0]/dx],order=3,mode='constant',cval=0.)
        return p[2]*shifted+p[3]
    def residual(p):return (render(p)-img)[valid]
    # Global pixel correlation initializes translation without knowing input phase.
    # Sparse 5-um seeds can align just one lobe and trap a local optimizer.
    corr=fftconvolve(img-img.mean(),(ref-ref.mean())[::-1,::-1],mode='full')
    cy,cx=np.indices(corr.shape);sx=(cx-(ref.shape[1]-1))*dx;sy=(cy-(ref.shape[0]-1))*dy
    corr[(abs(sx)>8)|(abs(sy)>8)]=-np.inf
    j,i=np.unravel_index(np.argmax(corr),corr.shape)
    p=np.array([sx[j,i],sy[j,i],1.,0.])
    fit=least_squares(residual,p,bounds=([-8,-8,.1,-.2],[8,8,3,.2]),max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    return dict(shift_um=fit.x[:2].tolist(),rmse=float(np.sqrt(np.mean(residual(fit.x)**2))),
                converged=bool(fit.success),at_bound=bool(max(abs(fit.x[:2]))>7.99))

def recover_phase(gx,gy,spacing):
    """Minimize edge phase-difference errors, using trapezoidal gradients.

    Gradients are rad/um, spacing in um. Piston is fixed by zero mean only;
    tilt and curvature are retained. No truth values enter the solver.
    """
    ny,nx=gx.shape;rows=[];cols=[];data=[];rhs=[]
    for j in range(ny):
        for i in range(nx):
            for jj,ii,val in [(j,i+1,(gx[j,i]+gx[j,min(i+1,nx-1)])*spacing/2),
                              (j+1,i,(gy[j,i]+gy[min(j+1,ny-1),i])*spacing/2)]:
                if jj>=ny or ii>=nx:continue
                r=len(rhs);rows.extend([r,r]);cols.extend([j*nx+i,jj*nx+ii]);data.extend([-1.,1.]);rhs.append(val)
    r=len(rhs);rows.append(r);cols.append(0);data.append(1.);rhs.append(0.)
    A=coo_matrix((data,(rows,cols)),shape=(len(rhs),ny*nx)).tocsr()
    fit=lsmr(A,rhs,atol=1e-12,btol=1e-12,maxiter=5000)
    assert fit[1] in [0,1,2],fit[1]  # 0: exact zero RHS, flat reference control.
    phase=fit[0].reshape(ny,nx);return phase-phase.mean()
