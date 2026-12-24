import csv
import tempfile
import unittest
from pathlib import Path

import paper_benchmark as bench


class PaperBenchmark(unittest.TestCase):
    def test_integrity(self):
        report = bench.evaluate()
        items = report["predictions"]
        self.assertEqual({r["model"] for r in items}, set(bench.MODEL_SPECS))
        self.assertEqual(len({r["source"] for r in items}), 121)
        labels = {}
        for r in items:
            key = r["source"], r["model"], r["text"]
            self.assertEqual(labels.setdefault(key, r["expected"]), r["expected"])
        self.assertEqual(len(labels), 191)
        self.assertEqual(len(report["chat"]), 20)
        self.assertTrue(all(r["passed"] for r in report["chat"] if r["split"] == "missing"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "review.csv"
            bench.blind_sheet(report, path)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 211)
            self.assertTrue(all(not r["reviewer_label"] for r in rows))
            with self.assertRaises(FileExistsError):
                bench.blind_sheet(report, path)
