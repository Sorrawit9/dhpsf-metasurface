import unittest
import numpy as np
from rotated_material_trial import rotated_mask,rotate_jones
class RotationTests(unittest.TestCase):
 def test_zero_and_quarter_turn_match_integer_library_placement(self):
  for dx,N in [(12.5,28),(6.25,56)]:
   for angle,w,l in [(0,75,212.5),(90,212.5,75)]:
    expected=np.zeros((N,N),bool);wx,ly=round(w/dx),round(l/dx)
    expected[(N-wx)//2:(N-wx)//2+wx,(N-ly)//2:(N-ly)//2+ly]=True
    np.testing.assert_array_equal(rotated_mask((N,N),dx,75,212.5,angle),expected)
 def test_half_turn_same_mask(self):
  np.testing.assert_array_equal(rotated_mask((56,56),6.25,75,212.5,45),rotated_mask((56,56),6.25,75,212.5,225))
 def test_circle_basis_rotation_has_opposite_double_angle_phase(self):
  U=np.array([[1,1],[1j,-1j]])/np.sqrt(2);J=np.array([[.8+.1j,.03j],[.02,.6-.4j]])
  C=U.conj().T@J@U
  for angle in [0,30,45,90]:
   got=U.conj().T@rotate_jones(J,angle)@U;t=np.deg2rad(angle)
   self.assertAlmostEqual(abs(got[1,0]-C[1,0]*np.exp(2j*t)),0,places=12)
   self.assertAlmostEqual(abs(got[0,1]-C[0,1]*np.exp(-2j*t)),0,places=12)
if __name__=='__main__':unittest.main()
