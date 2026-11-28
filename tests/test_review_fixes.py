import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.auto_roi.edge_detector import _has_single_dominant_edge,find_slanted_edges
from src.core.image_io import read_image
from src.modules.step_chart.step_chart_analyze import analyze
from src.report.generator import generate_report_with_metadata
ROOT=Path(__file__).resolve().parents[3]/'reference'/'Matlab程序'/'图片'
class ReviewFixesTests(unittest.TestCase):
 def test_single_edge_and_line_pattern(self):
  edge=np.zeros((120,120),dtype=np.uint8);edge[:,60:]=220
  lines=np.tile(np.where((np.arange(120)//5)%2,220,0).astype(np.uint8),(120,1))
  self.assertTrue(_has_single_dominant_edge(edge));self.assertFalse(_has_single_dominant_edge(lines))
 @unittest.skipUnless(ROOT.is_dir(),'standard images not present')
 def test_ring_does_not_produce_fake_strips(self):
  r=analyze(read_image(str(ROOT/'Stepchart3.bmp')))
  self.assertFalse(r['success']);self.assertIn('环形',r['message']);self.assertFalse(r['plots'])
  self.assertTrue(analyze(read_image(str(ROOT/'stepchartT.bmp')))['success'])
 @unittest.skipUnless(ROOT.is_dir(),'standard images not present')
 def test_bad_roi_removed_without_losing_other_chart(self):
  a=find_slanted_edges(read_image(str(ROOT/'sfr180T.bmp')))
  b=find_slanted_edges(read_image(str(ROOT/'sfr680T.bmp')))
  self.assertGreaterEqual(len(a),3);self.assertGreaterEqual(len(b),4)
  self.assertNotIn((1032,1236,1200,1404),a)
 @unittest.skipUnless(ROOT.is_dir(),'standard images not present')
 def test_low_contrast_sfr_roi_excluded_from_valid_count(self):
  from src.modules.sfr.sfr_analyze import analyze as analyze_sfr
  r=analyze_sfr(read_image(str(ROOT/'sfr680T.bmp')))
  self.assertEqual(r['metrics']['rois_detected'],6)
  self.assertEqual(r['metrics']['rois_valid'],5)
  self.assertNotIn(2,[item['roi_index'] for item in r['per_roi']])
  self.assertIn('Best ROI (#4)',r['message'])
 def test_llm_interpretation_is_used_and_numbers_stay_measured(self):
  data={'results':{'distortion':{'success':True,'metrics':{'k1':0,'smia_tv_pct':0,'reprojection_rms':1,'n_points':100,'n_horizontal_lines':10,'n_vertical_lines':10}}}}
  with patch('src.report.generator.is_llm_available',return_value=True),patch('src.report.generator.ask_llm',return_value='网格结果可用于观察几何变形，建议结合采样图复核。'):
   text,method,_=generate_report_with_metadata(data)
  self.assertEqual(method,'llm');self.assertIn('网格结果',text);self.assertNotIn('指标说明',text)
 def test_llm_can_explain_measured_number_but_not_invent_one(self):
  data={'results':{'sfr':{'success':True,'metrics':{'rois_valid':2,'mtf50_lum':.137},'per_roi':[{'mtf50':[.1,.1,.1,.137]},{'mtf50':[.1,.1,.1,.08]}]}}}
  with patch('src.report.generator.is_llm_available',return_value=True),patch('src.report.generator.ask_llm',return_value='本次 MTF50 为 0.137，高于另一选区的 0.08，可在相同条件下比较。'):
   text,method,_=generate_report_with_metadata(data)
  self.assertEqual(method,'llm');self.assertIn('0.137',text)
  with patch('src.report.generator.is_llm_available',return_value=True),patch('src.report.generator.ask_llm',return_value='本次得分为 99。'):
   text,method,_=generate_report_with_metadata(data)
  self.assertEqual(method,'template');self.assertNotIn('99',text)
  with patch('src.report.generator.is_llm_available',return_value=True),patch('src.report.generator.ask_llm',return_value='一组条纹约占 7 个像素，对比度降为一半。'):
   text,method,_=generate_report_with_metadata(data)
  self.assertEqual(method,'llm');self.assertIn('7 个像素',text)
  with patch('src.report.generator.is_llm_available',return_value=True),patch('src.report.generator.ask_llm',return_value='这个频率接近像素极限。'):
   text,method,_=generate_report_with_metadata(data)
  self.assertEqual(method,'template')
  with patch('src.report.generator.is_llm_available',return_value=True),patch('src.report.generator.ask_llm',return_value='这个数值是多个区域的综合表现。'):
   text,method,_=generate_report_with_metadata(data)
  self.assertEqual(method,'template')
  for response in ('两个选区全部参与汇总。', 'MTF50 数值越小，条纹越细。'):
   with patch('src.report.generator.is_llm_available',return_value=True),patch('src.report.generator.ask_llm',return_value=response):
    text,method,_=generate_report_with_metadata(data)
   self.assertEqual(method,'template')
if __name__=='__main__':unittest.main()
