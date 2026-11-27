import numpy as np
from noisy_wavefront_recovery import add_camera_noise

def main():
    image=np.full((600,600),100.,dtype=np.float32);original=image.copy()
    a,meta=add_camera_noise(image,255.,.01,123)
    b,_=add_camera_noise(image,255.,.01,123)
    assert np.array_equal(a,b) and np.array_equal(image,original)
    assert abs(np.std(a-image)-2.55)<.02
    zero,_=add_camera_noise(image,255.,0.,123)
    assert np.array_equal(zero,image)
    clipped,_=add_camera_noise(np.array([[0.,300.]],np.float32),255.,0.,123)
    assert np.array_equal(clipped,[[0.,255.]])
    print('PASS: reproducible Gaussian noise, fixed scale, clipping, no input mutation')
if __name__=='__main__':main()
