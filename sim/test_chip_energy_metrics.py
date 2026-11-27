"""Independent area and accounting controls for fixed useful-spot disks."""
import numpy as np

def check():
    from chip_energy_metrics import disk_union, energy_partition, pixel_disk_weights, memory_light_intensity
    axis=(np.arange(600)-299.5)*.1;I=np.ones((600,600))
    for centres,area in [([[-6,0],[6,0]],2*np.pi*3**2),([[0,0],[0,0]],np.pi*3**2)]:
        mask=disk_union(axis,axis,centres,3)
        measured=float(I[mask].sum()*.1**2)
        assert abs(measured/area-1)<.01,(measured,area)
    p=energy_partition(60,30,40,100)
    assert np.allclose([p[k] for k in ['useful_cross','other_cross','co_leakage','unaccounted_scalar_norm']],[.4,.2,.3,.1])
    assert abs(sum(p.values())-1)<1e-12
    camera=(np.arange(36)-17.5)*1.67
    for centres,area in [([[-6,0],[6,0]],2*np.pi*3**2),([[0,0],[0,0]],np.pi*3**2)]:
        weights=pixel_disk_weights(camera,camera,centres,3)
        assert abs(weights.sum()*1.67**2/area-1)<.003
    from scipy import fft
    rng=np.random.default_rng(31);pupil=(rng.normal(size=(12,12))+1j*rng.normal(size=(12,12))).astype(np.complex64)
    H=np.exp(1j*rng.normal(size=(32,32))).astype(np.complex64)
    canvas=np.zeros((32,32),np.complex64);canvas[10:22,10:22]=pupil
    original=fft.fftshift(fft.ifft2(fft.fft2(fft.ifftshift(canvas))*H))
    assert np.allclose(memory_light_intensity(pupil,H),abs(original)**2,rtol=2e-5,atol=1e-6)
    print('PASS: independent disk areas, fractional camera weights, overlap once, accounting, and equivalent FFT propagation')

if __name__=='__main__':check()
