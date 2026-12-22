"""Check treatment identity, pairing, and rejection contracts without a VM."""
import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import repack_ablation as a


def row(i, duration):
    return {"case": f"wikitext-{i}", "scored": 4, "decode_steps": 4, "prefix": 2,
            "token_fingerprint": str(i), "decode_us": duration * 4,
            "steps": [{"decode_us": duration}] * 4, "nll": 8.,
            "prefill_us": 1000, "peak_rss_bytes": 2**20}


class RepackTest(unittest.TestCase):
    def test_counterbalanced_pairs_and_known_ratio(self):
        self.assertEqual(a.order_for(1, 5), list(reversed(a.order_for(0, 5))))
        sessions = [{"trial": trial, "mode": mode, "cases": [row(i, duration) for i in range(2)]}
                    for trial in range(2) for mode, duration in (("repack-on", 1000.), ("repack-off", 2000.))]
        report = a.summarize(sessions, 5)
        self.assertEqual(report["repack_speedup"], 2.)
        self.assertEqual(report["session_pair_speedups"], [2., 2.])
        self.assertEqual(report["max_window_nll_difference"], 0.)

    def test_coverage_and_treatment_logs(self):
        rows = [{"case": a.WARMUP}, row(0, 1000.), row(1, 1000.)]
        self.assertEqual(len(a.check_cases(rows, [], 2, 4, 2)), 2)
        with self.assertRaisesRegex(ValueError, "stock graph"):
            a.check_cases(rows, [{}], 2, 4, 2)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text("NeuroMinds stock repack ablation: enabled\nrepack: repack tensor one\n")
            self.assertEqual(a.check_repack_log(log, "repack-on"), 1)
            with self.assertRaisesRegex(RuntimeError, "mode marker"):
                a.check_repack_log(log, "repack-off")
            log.write_text("NeuroMinds stock repack ablation: disabled\nrepack: repack tensor one\n")
            with self.assertRaisesRegex(RuntimeError, "did not match"):
                a.check_repack_log(log, "repack-off")


if __name__ == "__main__":
    unittest.main()
