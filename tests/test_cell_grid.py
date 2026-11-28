import unittest
from pathlib import Path
import numpy as np
from test_distortion_synthetic import make_grid
from src.core.image_io import read_image
from src.modules.distortion.cell_grid import measure_cells
from src.modules.distortion.distortion_cal import measure_distortion
ROOT=Path(__file__).resolve().parents[3]/'reference'/'Matlab程序'/'图片'
class CellGridTests(unittest.TestCase):
 def test_different_distortions_sizes_and_illumination(self):
  for size in (800,1200):
   for k in (-.12,-.06,0,.06,.12):
    with self.subTest(size=size,k=k):
     im=make_grid(k,size=size,spacing=size//16)
     y,x=np.mgrid[:size,:size]
     illumination=.4+.6*(x/size)*(.6+.4*y/size)
     image=np.clip(im*illumination[...,None]+8,0,255).astype('uint8')
     r=measure_cells(image)
     self.assertIsNotNone(r)
     self.assertAlmostEqual(r['metrics']['k1'],k,delta=.02)
     self.assertGreater(r['metrics']['grid_coverage_fraction'],.7)
 def test_blank_and_unrelated_images_are_rejected(self):
  self.assertIsNone(measure_cells(np.full((600,800,3),200,dtype='uint8')))
  if ROOT.is_dir(): self.assertIsNone(measure_cells(read_image(str(ROOT/'stepchartT.bmp'))))
 @unittest.skipUnless(ROOT.is_dir(),'standard images not present')
 def test_standard_images_are_processed_without_cropping(self):
  for name in ['DIS180R1.jpg','DISUKR1.bmp','DIS680R1.bmp','DIS680R2.bmp']:
   with self.subTest(image=name):
    r=measure_distortion(read_image(str(ROOT/name)))
    self.assertTrue(r['success'],r['message'])
    if name in ('DIS180R1.jpg','DISUKR1.bmp'):
     self.assertEqual(r['metrics']['grid_method'],'cell_centers')
     self.assertGreater(r['metrics']['grid_coverage_fraction'],.5)
    self.assertLess(r['metrics']['reprojection_rms'],3)
if __name__=='__main__':unittest.main()
