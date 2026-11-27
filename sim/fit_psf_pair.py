"""Fit two elliptical Gaussian lobes with explicit finite-pixel integration.

This is a defined spot-localization estimator, not a physical PSF replacement.
Fit residuals must be retained for non-Gaussian optical data.
"""
import numpy as np
from scipy.optimize import least_squares
from diagnose_chip_orientation import pair

def fit_pair(I,x,y):
    I=np.asarray(I,dtype=float);I=I/I.max();dx=float(x[1]-x[0]);dy=float(y[1]-y[0])
    seed=pair(I,x,y,4.5);points=np.array(seed['points_um']).ravel()
    X,Y=np.meshgrid(x,y);nodes,weights=np.polynomial.legendre.leggauss(3)
    xx=np.array([X+u*dx/2 for v in nodes for u in nodes]);yy=np.array([Y+v*dy/2 for v in nodes for u in nodes])
    ww=np.array([a*b/4 for b in weights for a in weights])[:,None,None]
    def model(p):
        sx,sy=np.exp(p[6:8]);rho=.8*np.tanh(p[8]);value=np.zeros_like(xx)
        for k in [0,1]:
            u=(xx-p[k*2])/sx;v=(yy-p[k*2+1])/sy
            value+=np.exp(p[4+k])*np.exp(-.5*(u*u+v*v-2*rho*u*v)/(1-rho*rho))
        return (value*ww).sum(axis=0)+p[9]
    p0=np.r_[points,[0,0],np.log([2,2]),0,0]
    lower=np.r_[points-3,[-5,-5],np.log([.4,.4]),-3,-.1]
    upper=np.r_[points+3,[3,3],np.log([5.,5.]),3,.4]
    result=least_squares(lambda p:(model(p)-I).ravel(),p0,bounds=(lower,upper),max_nfev=120,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    p=result.x;d=p[2:4]-p[:2];pred=model(p)
    return dict(angle_deg=float(np.degrees(np.arctan2(d[1],d[0]))%180),separation_um=float(np.linalg.norm(d)),
                points_um=[p[:2].tolist(),p[2:4].tolist()],converged=bool(result.success),
                normalized_rmse=float(np.sqrt(np.mean((pred-I)**2))),nfev=int(result.nfev),
                note='Shared elliptical Gaussian pair fit with 3x3 Gauss-Legendre pixel-area quadrature; non-Gaussian shape remains in residual.')
