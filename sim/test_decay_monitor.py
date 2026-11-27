import unittest
import numpy as np
from decay_monitor import summarize_decay, field_metrics

class DecayTests(unittest.TestCase):
    def test_window_max_does_not_mistake_zero_crossing_for_decay(self):
        t=np.arange(2000)*.01
        energy=np.exp(-t/3)*(0.05+np.sin(2*np.pi*t)**2)
        result=summarize_decay(t,energy,window_ps=1.)
        self.assertLess(result['last_window_over_peak'],.01)
        self.assertGreater(result['window_max'][-1],energy[-1])
        self.assertTrue(result['finite_nonnegative'])

    def test_uniform_field_energy_and_regions(self):
        e=np.ones((3,8,10,16),np.float32)
        h=np.zeros_like(e);inv=np.full((1,8,10,16),.25,np.float32)
        m=np.asarray(field_metrics(e,h,inv,(slice(2,6),slice(2,8),slice(4,12)),2))
        self.assertAlmostEqual(float(m[3]),6*8*10*12,places=2)
        self.assertAlmostEqual(float(m[4]),6*4*6*8,places=2)
        np.testing.assert_allclose(m[:3],1)

if __name__=='__main__':unittest.main()
