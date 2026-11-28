import unittest
from unittest.mock import patch
from src.report.generator import generate_report_with_metadata


class ReportStructureTests(unittest.TestCase):
    def test_every_tool_uses_same_layout_for_online_and_fallback(self):
        examples = {
            'sfr': {'rois_valid': 1, 'mtf50_lum': .2},
            'color': {'delta_e_mean': 2, 'delta_e_max': 3},
            'distortion': {'k1': 0, 'smia_tv_pct': 0, 'reprojection_rms': 1,
                           'n_points': 100, 'n_vertical_lines': 10, 'n_horizontal_lines': 10},
            'step_chart': {'num_steps': 8, 'gamma': 2, 'gamma_r2': .95},
            'white_balance': {'wb_errors': [1, 2, 3]},
            'calibrate': {'used_images': 5, 'rms_error': .5, 'fx': 1000, 'fy': 1000},
        }
        for tool, metrics in examples.items():
            data = {'results': {tool: {'success': True, 'metrics': metrics}}}
            for online in (False, True):
                with self.subTest(tool=tool, online=online), \
                     patch('src.report.generator.is_llm_available', return_value=True), \
                     patch('src.report.generator.ask_llm', return_value='## 关键指标\n\n| 指标 | 数值 |\n|---|---|\n| 测量 | 1 |\n\n## 结论\n\n已获得测量结果。\n\n## 教学解读\n\n请结合图像理解指标。'):
                    report, method, _ = generate_report_with_metadata(data, use_llm=online)
                self.assertEqual(method, 'llm' if online else 'template')
                self.assertEqual([line for line in report.splitlines() if line.startswith('## ')],
                                 ['## 关键指标', '## 结论', '## 教学解读'])
                self.assertIn('| 指标 | 数值 |', report)

    def test_model_failure_falls_back_to_same_layout(self):
        data = {'results': {'sfr': {'success': True, 'metrics': {'rois_valid': 1, 'mtf50_lum': .2}}}}
        with patch('src.report.generator.is_llm_available', return_value=True), \
             patch('src.report.generator.ask_llm', side_effect=TimeoutError):
            report, method, _ = generate_report_with_metadata(data)
        self.assertEqual(method, 'template')
        self.assertEqual([line for line in report.splitlines() if line.startswith('## ')],
                         ['## 关键指标', '## 结论', '## 教学解读'])

    def test_unvalidated_step_range_not_sent_as_measurement(self):
        data = {'results': {'step_chart': {'success': True, 'metrics': {
            'num_steps': 8, 'gamma': 2, 'gamma_r2': .88,
            'contrast_ratio': .896, 'dynamic_range_db': 119.1}}}}
        with patch('src.report.generator.is_llm_available', return_value=True), \
             patch('src.report.generator.ask_llm', return_value='灰阶数据已获得。') as model:
            generate_report_with_metadata(data)
        prompt = model.call_args.args[0][1]['content']
        self.assertNotIn('119.1', prompt)
        self.assertNotIn('0.896', prompt)

    def test_defensive_closing_removed_but_concrete_problem_kept(self):
        data = {'results': {'step_chart': {'success': True, 'metrics': {
            'num_steps': 8, 'gamma': 2, 'gamma_r2': .88}}}}
        generated = ('伽马拟合触及参数边界。'
                     '因此，在解读本次结果时，应把重点放在灰阶数据，而不是推断图像反差。'
                     '若要获得可靠的结论，需要在更多灰阶采样条件下重新测量。')
        with patch('src.report.generator.is_llm_available', return_value=True), \
             patch('src.report.generator.ask_llm', return_value=generated):
            report, method, _ = generate_report_with_metadata(data)
        self.assertEqual(method, 'llm')
        self.assertIn('伽马拟合触及参数边界', report)
        self.assertNotIn('重点', report)
        self.assertNotIn('重新测量', report)
