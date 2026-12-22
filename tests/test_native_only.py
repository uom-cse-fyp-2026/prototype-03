"""Regression tests for six-path GGML integer-dot experiment isolation."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
from array import array

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import multi_precision as m


def registry_text(names=m.NATIVE_ONLY):
    return "\n".join(f"{name}\ttype\tA8\t" + ("MLIR FP32 dot" if name == m.REFERENCE else "GGML integer dot")
                     for name in names)


class NativeOnlyTests(unittest.TestCase):
    def test_exact_order_and_kernels_required(self):
        with patch.object(m.subprocess, "check_output", return_value=registry_text()) as run:
            self.assertEqual(tuple(m.configurations("ggml", True)), m.NATIVE_ONLY)
            self.assertEqual(run.call_args.args[0][-2:], ["--native-only", "1"])
        with patch.object(m.subprocess, "check_output", return_value=registry_text(reversed(m.NATIVE_ONLY))):
            with self.assertRaisesRegex(ValueError, "registry"):
                m.configurations("ggml", True)
        with self.assertRaisesRegex(ValueError, "requires"):
            m.configurations("anyprec", True)

    def test_policy_and_invocation_identity(self):
        self.assertTrue(m.policy_text("key", [], 1, "peak_rms", .1, "ggml", True).startswith("nm-multi-v3-ggml-dot "))
        self.assertTrue(m.policy_text("key", [], 1, "peak_rms", .1).startswith("nm-multi-v3 "))
        args = SimpleNamespace(model="qwen3-0.6b", weight_backend="ggml", variants="fixture", variant_id="id",
                               variant_memory_mib=1536, native_only=True)
        self.assertIn("--native-only", m.native_options(args, "w4-a8"))
        args.native_only = False
        self.assertNotIn("--native-only", m.native_options(args, "w4-a8"))

    def test_replay_serializes_exact_six_paths_per_projection(self):
        args = SimpleNamespace(model="qwen3-0.6b", configurations=dict.fromkeys(m.NATIVE_ONLY),
                               policy_key="key", combined_error_budget=.1, weight_backend="ggml", native_only=True)
        keys = [("test", 0, 0, projection) for projection in (0, 1)]
        errors = {name: (array("d", [float(i), float(i)]), array("d", [1., 1.]))
                  for i, name in enumerate(m.NATIVE_ONLY)}
        dataset = (keys, {"peak_rms": array("d", [1., 1.])}, errors)
        mock_output = "\n".join(f"search\t{k}\t2\t1\t0\t0\t0\t0\t0" for k in m.KS)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m.subprocess, "check_output", return_value=mock_output) as run:
            m.replay_search(args, "peak_rms", [], {(0, "clean"): dataset}, Path(tmp))
            self.assertIn("--native-only", run.call_args.args[0])
            row = (Path(tmp) / "replay-peak_rms.tsv").read_text().split()
            self.assertEqual(len(row), 4 + 2 * 2 * len(m.NATIVE_ONLY))
            self.assertEqual([float(x) for x in row[4::2]], list(range(6)) * 2)

    def test_cli_is_explicit_opt_in(self):
        self.assertFalse(m.parser().parse_args(["quick"]).native_only)
        self.assertTrue(m.parser().parse_args(["quick", "--native-only"]).native_only)


if __name__ == "__main__":
    unittest.main()
