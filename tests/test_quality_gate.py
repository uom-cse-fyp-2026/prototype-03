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

    def test_qep_stock_control_is_untouched(self):
        args=SimpleNamespace(max_relative_perplexity_increase=0.,quality_reference="stock",
                             deployment="qep.gguf",stock_deployment="original.gguf",reference="bf16.gguf")
        with patch.object(m,"measure",return_value=(self.cases(),[])) as measure:
            m.validation_reference(args,"dir","idle",[])
            self.assertEqual(measure.call_args.kwargs["target"],"original.gguf")
        # Explicitly exercise default targets for timing and audit comparisons.
        case={**self.cases()[0],"decode_steps":2}
        with patch.object(m,"native",return_value=([case],[])) as native,              patch.object(m,"verify_coverage"),patch.object(m,"check_phase_durations"):
            m.measure(args,"dir","control","stock",[])
            self.assertEqual(native.call_args.args[3],"original.gguf")
            m.measure(args,"dir","adaptive","multi-scored",[])
            self.assertEqual(native.call_args.args[3],"qep.gguf")
        cli=f.parser().parse_args(["--results","out","--stock-optimized","--quality-reference","stock",
                                  "--qep-package","package"])
        flags=f.calibration_args(cli,pathlib.Path("out"))
        self.assertEqual(flags[flags.index("--qep-package")+1],pathlib.Path("package"))

    def test_stock_fp32_probe_preserves_independent_reference(self):
        args=SimpleNamespace(model="qwen3-0.6b",results=pathlib.Path("unused"),
                             deployment="qep.gguf",weight_backend="ggml",
                             variants="variants",variant_id="qep-fixture",variant_memory_mib=1536,
                             native_only=True,stock_optimized=True,
                             splits={"fit":[{"id":"validation-1","text":"test"}]})
        cases=[{"case":"validation-1","decode_steps":1}]
        rows=[{"case":"validation-1","token":0,"layer":layer,"projection":projection,
               "precision":m.REFERENCE,"weight_error":0.,"activation_error":0.,
               "joint_error":2e-7} for layer in range(28) for projection in (0,1)]
        def run(trace):
            with patch.object(m,"native",return_value=(cases,trace)):
                return m.probe(args,"correctness",m.REFERENCE,m.REFERENCE,args.splits["fit"],1)
        # Valid stock F32 SIMD roundoff is preserved, not rounded down to zero.
        self.assertEqual(run(rows)[1][0]["joint_error"],2e-7)
        for key,val in (("joint_error",1e-3),("weight_error",1e-8),("activation_error",1e-8)):
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"stock FP32 reference mismatch"):
                run([{**rows[0],key:val},*rows[1:]])
        with self.assertRaisesRegex(ValueError,"invalid numerical observation"):
            run([{**rows[0],"joint_error":float("nan")},*rows[1:]])
        # Legacy raw MLIR path still requires exact equality.
        args.stock_optimized=False
        with self.assertRaisesRegex(ValueError,"FP32 activation reference disagrees"):
            run(rows)
        self.assertEqual(run([{**row,"joint_error":0.} for row in rows])[1][0]["joint_error"],0.)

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
