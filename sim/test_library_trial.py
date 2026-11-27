import unittest
import numpy as np
from library_trial_metrics import extract, compare

def plane(ex,ey,back=False):
    return np.array([ex,ey,ey if back else -ey,-ex if back else ex],dtype=np.complex64).reshape(1,1,4,1,1,1)

class LibraryTests(unittest.TestCase):
    def test_recovers_diagonal_jones_and_separate_energy(self):
        tx=.8*np.exp(1j*np.deg2rad(30));ty=.5*np.exp(-1j*np.deg2rad(40))
        uniform=plane(1,1j);bare_e=np.array([np.sqrt(.8),1j*np.sqrt(.8)])
        up=uniform+plane(.6,1j*np.sqrt(.75),True)
        row=extract(up,plane(tx,1j*ty),uniform,bare_e)
        self.assertAlmostEqual(row['power_x'],.64,places=6)
        self.assertAlmostEqual(row['power_y'],.25,places=6)
        self.assertAlmostEqual(row['phase_x_deg'],30,places=4)
        self.assertAlmostEqual(row['phase_y_deg'],-40,places=4)
        self.assertLess(row['max_axis_energy_error'],1e-6)
        self.assertAlmostEqual(row['cross_power'],abs((tx-ty)/2)**2,places=6)

    def test_wrapped_phase_and_axis_energy_gate(self):
        a=dict(power_x=.9,power_y=.8,cross_power=.7,co_power=.15,phase_x_deg=179,phase_y_deg=0,max_axis_energy_error=0)
        b=dict(a,phase_x_deg=-179,max_axis_energy_error=.01)
        result=compare(a,b)
        self.assertEqual(result['max_axis_phase_change_deg'],2)
        self.assertFalse(result['passed'])

if __name__=='__main__':unittest.main()
