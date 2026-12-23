"""Offline quality gate: references, fingerprints and fail-closed selection."""
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
import multi_precision as m
import framework as f

class QualityGate(unittest.TestCase):
    def cases(self, nll=4., fingerprint="same"):
        return [dict(case="validation-1", scored=2, prefix=8,
                     token_fingerprint=fingerprint, nll=nll)]

    def test_selected_reference_is_stock(self):
        args=SimpleNamespace(max_relative_perplexity_increase=0., quality_reference="stock",
                             deployment="stock.gguf", reference="bf16.gguf")
        with patch.object(m,"measure",return_value=(self.cases(), [])) as measure:
            reference=m.validation_reference(args,"dir","idle",["validation-only"])
            self.assertEqual(measure.call_args.args[:5],(args,"dir","quality-reference-stock-idle","stock",["validation-only"]))
            self.assertEqual(measure.call_args.kwargs["target"],"stock.gguf")
        self.assertEqual(m.relative_quality(self.cases(),reference),0.)
        self.assertGreater(m.relative_quality(self.cases(4.1),reference),0.)
        self.assertLess(m.relative_quality(self.cases(3.9),reference),0.)
        with self.assertRaisesRegex(ValueError,"Mismatched"):
            m.relative_quality(self.cases(fingerprint="different"),reference)

    def test_bf16_backward_compat_and_disabled(self):
        args=SimpleNamespace(max_relative_perplexity_increase=.1, quality_reference="bf16",
                             deployment="stock.gguf", reference="bf16.gguf")
        with patch.object(m,"measure",return_value=(self.cases(),[])) as measure:
            m.validation_reference(args,"dir","idle",[])
            self.assertEqual(measure.call_args.kwargs["target"],"bf16.gguf")
            args.max_relative_perplexity_increase=None
            self.assertIsNone(m.validation_reference(args,"dir","idle",[]))
            self.assertEqual(measure.call_count,1)

    def test_stock_cli_forwarded_to_calibration(self):
        args=f.parser().parse_args(["--results","out","--quality-reference","stock"])
        flags=f.calibration_args(args,pathlib.Path("out"))
        self.assertEqual(flags[flags.index("--quality-reference")+1],"stock")
        self.assertEqual(m.parser().parse_args(["quick","--quality-reference","stock"]).quality_reference,"stock")

    def test_strict_stock_tolerance_eligibility(self):
        args=SimpleNamespace(max_relative_perplexity_increase=0.,peak_memory_mib=None)
        timing={"resident_variant_memory_ok": True}
        audit={"error_budget_violations":0}
        self.assertTrue(m.eligibility(args,timing,audit,audit,0.)[0])
        self.assertFalse(m.eligibility(args,timing,audit,audit,.01)[0])
        self.assertIsNone(m.eligibility(args,timing,audit,audit,None)[0])

if __name__=="__main__":
    unittest.main()
