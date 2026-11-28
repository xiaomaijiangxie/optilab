import unittest
from unittest.mock import patch

from src.report.generator import generate_report, generate_report_with_metadata


class ReportQualityTests(unittest.TestCase):
    def test_historical_wrong_root_is_rejected(self):
        data = {"results": {"distortion": {"success": True, "metrics": {
            "k1": -0.00001, "smia_tv_pct": -29, "reprojection_rms": 0.1,
            "n_points": 100, "n_horizontal_lines": 10, "n_vertical_lines": 10}}}}
        report = generate_report(data, use_llm=False)
        self.assertIn("重新测量", report)
        self.assertNotIn("-29", report)

    def test_weak_fit_and_untrusted_model_text(self):
        data = {"results": {"step_chart": {"success": True, "metrics": {
            "num_steps": 12, "gamma": 0.373, "gamma_r2": 0.24}}}}
        with patch("src.report.generator.is_llm_available", return_value=True), patch(
                "src.report.generator.ask_llm", return_value="镜头存在严重畸变"):
            report, method, _ = generate_report_with_metadata(data)
        self.assertEqual(method, "template")
        self.assertIn("0.24", report)
        self.assertNotIn("0.373", report)
        self.assertNotIn("严重畸变", report)
