import unittest
import numpy as np
from full_jones_metrics import extract_full,compare_full

def plane(ex,ey,back=False):
    return np.array([ex,ey,ey if back else -ey,-ex if back else ex],np.complex64).reshape(1,1,4,1,1,1)

class FullJonesTests(unittest.TestCase):
    def test_full_matrix_keeps_off_diagonal_response(self):
        J=np.array([[.8*np.exp(.2j),.02j],[.03j,.5*np.exp(-.3j)]])
        refs=[];runs=[]
        for k in range(2):
            incident=plane(1 if k==0 else 0,1 if k==1 else 0)
            T=float(np.sum(abs(J[:,k])**2))
            reflected=plane(np.sqrt(1-T) if k==0 else 0,np.sqrt(1-T) if k==1 else 0,True)
            refs.append(dict(upstream=incident,incident_flux=.5,bare_e=1+0j,bare_T=1.))
            runs.append(dict(upstream=incident+reflected,transmitted=plane(*J[:,k])))
        row=extract_full(runs,refs)
        reconstructed=np.array(row['jones_real'])+1j*np.array(row['jones_imag'])
        np.testing.assert_allclose(reconstructed,J,atol=1e-6)
        self.assertLess(row['max_axis_energy_error'],1e-6)
        self.assertGreater(row['off_diagonal_power_max'],0)
        U=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
        self.assertAlmostEqual(row['cross_plus_to_minus'],abs((U.conj().T@J@U)[1,0])**2,places=6)

    def test_axis_cancellation_does_not_hide_energy_error(self):
        row=dict(transmission_x=1,transmission_y=1,cross_plus_to_minus=.8,cross_minus_to_plus=.8,
            phase_x_deg=0,phase_y_deg=0,max_axis_energy_error=.01)
        self.assertFalse(compare_full(row,row)['passed'])

if __name__=='__main__':unittest.main()
