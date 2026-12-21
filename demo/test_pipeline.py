import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from pipeline import Model, analyze


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).resolve().parents[1] / "m1/training/results_m1/model.pt"

    def test_recording_threshold(self):
        self.assertEqual(Model.load(self.path).threshold, 0.67)
        self.assertEqual(Model.load(self.path, 0.8).threshold, 0.8)
        for invalid in [0, -0.5, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                Model.load(self.path, invalid)

    def test_mean_score_and_single_chunk(self):
        model = Model.load(self.path)
        data = io.BytesIO()
        sf.write(data, np.zeros(64000), 16000, format="WAV")
        cases = [([], None), ([0.67], True), ([0.669], False),
                 ([0.5, 0.9], True), ([0.9, 0.1], False)]
        for scores, expected in cases:
            chunks = [(i * 32000, (i + 1) * 32000, 1.0) for i in range(len(scores))]
            with (
                self.subTest(scores=scores),
                patch("pipeline.find_chunks", return_value=(chunks, [])),
                patch.object(model, "scores", return_value=scores),
            ):
                result = analyze(model, data.getvalue(), "input.wav")
                self.assertIs(result["allowed"], expected)
