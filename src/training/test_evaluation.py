"""Synthetic tests; run python -m unittest test_evaluation from this directory."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from metrics import (accuracy_per_recording, aggregate_recording_predictions,
                     recording_level_metrics)
from evaluation import save_evaluation, compare_runs, ordered_predictions


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.y = [1, 0, 1, 1, 0, 0]
        self.s = [.9, .1, .2, .8, .8, .9]
        self.ids = ['a', 'b', 'a', 'a', 'c', 'c']

    def test_accuracy(self):
        result = accuracy_per_recording(self.y, self.s, self.ids, .5)
        self.assertAlmostEqual(result['a'], 2/3)
        self.assertEqual(result['b'], 1)
        self.assertEqual(result['c'], 0)

    def test_aggregation(self):
        ids, y, scores = aggregate_recording_predictions(self.y, self.s, self.ids)
        self.assertEqual(ids, ['a', 'b', 'c'])
        np.testing.assert_array_equal(y, [1, 0, 0])
        np.testing.assert_allclose(scores, [1.9/3, .1, .85])

    def test_recording_metrics(self):
        m = recording_level_metrics(self.y, self.s, self.ids, .5)
        self.assertAlmostEqual(m['accuracy'], 2/3)
        self.assertEqual(m['FAR'], .5)
        self.assertEqual(m['FRR'], 0)
        self.assertEqual(m['n_recordings'], 3)

    def test_inconsistent_group(self):
        with self.assertRaises(ValueError):
            aggregate_recording_predictions([0, 1], [.2, .8], ['x', 'x'])

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            aggregate_recording_predictions([0, 1], [.2, .8], ['x'])
        with self.assertRaises(ValueError):
            ordered_predictions([0, 1], [.2, .8], [{'label': 1}, {'label': 0}])

    def test_outputs(self):
        splits = ('train', 'val', 'test')
        rows = {s: [dict(label=y, group_id=s + g) for y, g in zip(self.y, self.ids)] for s in splits}
        predictions = {s: (self.y, self.s, .1) for s in splits}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for run in ['model_a', 'model_b']:
                result = save_evaluation(predictions, rows, .5, path / run, 1)
                self.assertEqual(result['recording_splits']['test']['n_recordings'], 3)
                self.assertTrue((path / run / 'confusion_recordings_test.png').is_file())
                self.assertTrue((path / run / 'recordings_test.csv').is_file())
            compare_runs([path / 'model_a', path / 'model_b'], path / 'comparison')
            self.assertTrue((path / 'comparison' / 'models_recordings_val.png').is_file())
            self.assertTrue((path / 'comparison' / 'models_val.csv').is_file())


if __name__ == '__main__':
    unittest.main()
