"""Joint Jones mapping with an explicit co-polarization power penalty."""
import numpy as np

def choose_penalized(phi_l,phi_r,coeff,co_coeff,weight=0.):
    assert weight>=0
    b=coeff[:,None]*np.exp(-1j*phi_l)[None,:]+coeff.conj()[:,None]*np.exp(1j*phi_r)[None,:]
    cost=2+2*abs(coeff[:,None])**2-2*abs(b)+weight*abs(co_coeff[:,None])**2
    idx=np.argmin(cost,axis=0);u=-np.angle(b[idx,np.arange(len(phi_l))])
    return idx,u/2
