import unittest
import numpy as np
from yee_material import staggered_inverse_permittivity

class MaterialTests(unittest.TestCase):
    def test_constant_material_is_unchanged(self):
        inv=np.full((1,12,12,16),1/2.2**2,np.float32)
        result=staggered_inverse_permittivity(inv)
        self.assertEqual(result.shape,(3,12,12,16))
        np.testing.assert_allclose(result,np.broadcast_to(inv,result.shape),rtol=1e-6)

    def test_transverse_mirrors_use_component_positions(self):
        eps=np.ones((12,12,16),np.float32);eps[:,:,0:4]=1.46**2;eps[4:8,3:9,4:12]=2.2**2
        original=np.repeat((1/eps)[None],3,axis=0)
        result=staggered_inverse_permittivity((1/eps)[None])
        self.assertGreater(float(np.max(abs(original[1]-np.roll(np.flip(original[1],axis=0),1,axis=0)))),.1)
        for component in range(3):
            for axis in [0,1]:
                mirrored=np.flip(result[component],axis=axis)
                if component!=axis:mirrored=np.roll(mirrored,1,axis=axis)
                np.testing.assert_allclose(result[component],mirrored,rtol=1e-6,atol=1e-7)

    def test_does_not_wrap_z_boundaries(self):
        eps=np.ones((4,4,10),np.float32);eps[:,:,:5]=4
        result=1/staggered_inverse_permittivity((1/eps)[None])
        np.testing.assert_allclose(result[:,:, :,0],4)
        np.testing.assert_allclose(result[:,:, :,-1],1)
        self.assertAlmostEqual(float(result[0,0,0,5]),2.5,places=6)
        self.assertAlmostEqual(float(result[2,0,0,5]),1,places=6)

if __name__=='__main__':unittest.main()
