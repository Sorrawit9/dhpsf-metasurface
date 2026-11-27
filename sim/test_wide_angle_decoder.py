import numpy as np
from scipy.ndimage import shift
from wide_angle_decoder import global_translation,local_translation

def main():
    rng=np.random.default_rng(48)
    ref=np.zeros((160,160))
    for j in range(25,136,20):
        for i in range(25,136,20):
            # Repeated patterns plus finite aperture border, not random per-cell IDs.
            ref[j,i-2]=1.;ref[j,i+2]=1.
    from scipy.ndimage import gaussian_filter
    ref=gaussian_filter(ref,.8)
    for dx,dy in [(23.4,-15.2),(-23.4,15.2)]:
        image=shift(ref,(dy,dx),order=3,mode='constant')
        fit=global_translation(ref,image,1.,max_shift_um=30.)
        assert np.linalg.norm(np.array(fit['shift_um'])-[dx,dy])<.25,fit
    a=np.arange(-20,21)*1.67;x,y=np.meshgrid(a,a)
    f=lambda dx,dy:np.exp(-((x-dx-4)**2+(y-dy)**2)/4)+np.exp(-((x-dx+4)**2+(y-dy)**2)/4)
    fit=local_translation(f(0,0),f(1.8,-2.1),a,a)
    assert np.linalg.norm(np.array(fit['residual_shift_um'])-[1.8,-2.1])<.15,fit
    assert not fit['at_bound']
    print('PASS: signed shifts beyond one repeated cell, finite-border disambiguation and subpixel local shifts')
if __name__=='__main__':main()
