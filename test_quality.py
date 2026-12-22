import unittest
import numpy as np
from train import dataset, inject, clean, expert, rollout, LIMIT, fk

class QualityTests(unittest.TestCase):
    def test_forward_kinematics(self):
        np.testing.assert_allclose(fk(np.array([0.,0.])), [1.8,0.])
    def test_audit(self):
        x,y=dataset(1000,3)
        a,b,qc=clean(*inject(x,y,4))
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue((np.abs(b)<=LIMIT).all())
        self.assertEqual(qc["nonfinite_rows"],50)
        self.assertEqual(qc["out_of_bounds_rows"],50)
        self.assertEqual(qc["duplicate_rows"],50)
        self.assertEqual(qc["retained_rows"],900)
    def test_expert(self):
        self.assertGreater(rollout(expert,100,7)["success_rate"],0.9)

if __name__=="__main__":
    unittest.main()
