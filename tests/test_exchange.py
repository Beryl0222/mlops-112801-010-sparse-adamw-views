import json
from pathlib import Path
import unittest

import numpy as np


class ExchangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "fixtures" / "sparse_training.json"
        cls.data = json.loads(source.read_text(encoding="utf-8"))

    def test_shared_line_and_duplicates_are_independent_dimensions(self):
        tensors = self.data["tensors"]
        self.assertEqual(tensors["wide"]["physical_ids"][2], tensors["freq"]["physical_ids"][0])
        batches = self.data["steps"][0]["batches"]
        self.assertEqual(batches[0], batches[2])
        self.assertEqual(batches[0]["rows"], [2, 2])
        combined = np.asarray(batches[0]["vals"]).sum(axis=0) + np.asarray(batches[1]["vals"])[0]
        self.assertLess(np.linalg.norm(combined), np.linalg.norm(batches[0]["vals"]))

    def test_late_read_survives_skipped_step_and_nonzero_decay(self):
        steps = {step["step"]: step for step in self.data["steps"]}
        self.assertIn("Inf", steps["b"]["batches"][0]["vals"][0])
        self.assertNotIn(2, steps["d"]["batches"][0]["rows"])
        self.assertGreater(steps["d"]["wd"], 0)
        reads = self.data["read_events"]
        self.assertEqual([event["after"] for event in reads if event.get("read") == "second"], ["d", "e"])
        self.assertTrue(any(event.get("release") == "first" for event in reads))

    def test_storage_cannot_duplicate_a_master_tensor(self):
        load = self.data["load"]
        self.assertGreater(load["rows"] * load["width"] * np.dtype("float64").itemsize, load["workspace_bytes"])
