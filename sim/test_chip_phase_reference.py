"""Regression: chip target phase must match the published vortex product.

This tests the direct product in global local-aperture coordinates, independently
of the rotated-coordinate implementation. Vortex centres have undefined phase.
"""
import numpy as np
import sim_full_chip as chip

def check():
    errors={}
    for axis in [np.linspace(-78.31,79.27,29),np.linspace(-718.37,719.11,53)]:
        x=axis[None,:];y=axis[:,None]
        for ch in ['LCP','RCP']:
            if ch=='LCP':
                ix=np.floor((x+720)/80).astype(int);iy=np.floor((y+720)/80).astype(int);cx=-680+80*ix;cy=-680+80*iy;d,M=30.,8
            else:
                ix=np.floor((x+40)/80).astype(int);iy=np.floor((y+40)/80).astype(int);cx=80*ix;cy=80*iy;d,M=15.,10
            angle=chip.PATTERN[iy%2,ix%2];z=(x-cx)+1j*(y-cy);product=np.ones(z.shape,complex);defined=np.ones(z.shape,bool)
            for j in range(-M,M+1):
                term=z-j*d*np.exp(1j*angle);product*=term;defined &= abs(term)>1e-7
            expected=np.angle(product)-np.pi*abs(z)**2/(chip.WL*chip.F)
            actual=chip.channel_phase(axis,ch,slice(None));error=np.angle(np.exp(1j*(actual-expected)))
            maximum=float(abs(error[defined]).max());errors[ch]=max(errors.get(ch,0),maximum)
    print('Direct vortex-product max error radians:',errors)
    assert max(errors.values())<2e-5, 'Rotated targets disagree with the published global-coordinate vortex product.'
    return errors
if __name__=='__main__':check()
