import unittest
import numpy as np
from src.modules.step_chart.step_chart import _fit_oecf
from src.report.quality import assess
class StepOrientationTests(unittest.TestCase):
 def test_descending_wedge_uses_reverse_exposure(self):
  pixels=np.array([.08,.18,.31,.45,.58,.7,.8,.87,.92,.96,.98])
  ascending=_fit_oecf(pixels); descending=_fit_oecf(pixels[::-1])
  self.assertAlmostEqual(ascending['r_squared'],descending['r_squared'],places=8)
  np.testing.assert_allclose(ascending['fitted_pixel'],descending['fitted_pixel'][::-1])
  self.assertEqual(descending['exposure_levels'][0],len(pixels)-1)
 def test_boundary_gamma_is_flagged(self):
  q=assess('step_chart',{'success':True,'metrics':{'num_steps':8,'gamma':0.1,'gamma_r2':.96}})
  self.assertTrue(any('参数边界' in s for s in q['reasons']))
if __name__=='__main__': unittest.main()
