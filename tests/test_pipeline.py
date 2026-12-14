"""只检查流程边界，不以模拟输入估计模型性能。"""

import unittest
from pathlib import Path
from unittest.mock import Mock

from src.pipeline import FaceGuard, summarize


class DecisionTest(unittest.TestCase):
    """验证不同证据组合下的告警归属、拒判条件及双分支调用顺序。"""
    def test_other_person(self):
        got = summarize(False, [{"state": "TARGET_REAL"}, {"state": "NON_TARGET_FORGERY"}], True)
        self.assertEqual(got["target_status"], "no_local_alert")
        self.assertTrue(got["local_alert"])

    def test_abstention(self):
        for rows in ([], [{"state": "LOW_QUALITY_SKIP"}]):
            self.assertEqual(summarize(False, rows, True)["video_status"], "insufficient_evidence")

    def test_no_reference(self):
        self.assertEqual(
            summarize(False, [{"state": "TARGET_FORGERY_ALERT"}], False)["target_status"], "no_reference"
        )

    def test_global_alert_still_runs_local(self):
        engine = FaceGuard.__new__(FaceGuard)
        engine.global_model = Mock()
        engine.global_model.predict.return_value = {"score_fake": 0.99}
        engine.settings = Mock(threshold=0.5)
        engine.local = Mock()
        engine.local.references.return_value = None
        engine.local.extract_tracks_from_video.return_value = ([], {"total_frames": 10})
        engine.local.decide_on_tracklets.return_value = []
        got = engine.analyze(Path(__file__))
        engine.local.decide_on_tracklets.assert_called_once()
        self.assertEqual(got["video_status"], "suspicious")
        self.assertEqual(got["target_status"], "no_reference")
