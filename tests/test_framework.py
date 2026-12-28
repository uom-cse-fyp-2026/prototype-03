import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
import framework as f
import framework_ablation as a
from compile_policy import compile_policy, NATIVE_ONLY
from multi_precision import policy_text, experiment_key
from llm_assets import sha_file

class Framework(unittest.TestCase):
    def test_aot_and_pruning_flags_are_independent(self):
        self.assertEqual(a.mode_flags("stock"),[])
        self.assertEqual(a.mode_flags("interpreted"),[])
        self.assertEqual(a.mode_flags("aot"),[("--compiled-policy",1)])
        self.assertEqual(a.mode_flags("interpreted-pruned"),[("--prune-unused-weights",1)])
        self.assertEqual(a.mode_flags("aot-pruned"),[("--compiled-policy",1),("--prune-unused-weights",1)])
        self.assertEqual(set(a.order_for(0,5)),set(a.MODES))
        self.assertNotEqual(a.order_for(0,5),a.order_for(1,5))

    def test_treatment_must_be_proven_by_log(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/"log"
            p.write_text("Verified and enabled AOT policy: key\nNeuroMinds policy-pruned sidecar: w2\n")
            a.check_treatment(p,"aot-pruned",["w2"])
            for mode in ("interpreted","aot","stock"):
                with self.assertRaises(ValueError):
                    a.check_treatment(p,mode,["w2"])

    def test_policy_manifest_and_global_weight_plan(self):
        with tempfile.TemporaryDirectory() as td:
            r=pathlib.Path(td)
            manifest={"identity":{"precision_profile":"ggml-dot"},"combined_error_budget":.1}
            (r/"manifest.json").write_text(json.dumps(manifest))
            rows=[]
            for p in (0,1):
                for n in NATIVE_ONLY:
                    rows.append(dict(layer=0,projection=p,precision=n,hardware=0,samples=16,low=0.,high=5.,
                        models={"weight_error":[0,0],"activation_error":[0,0],
                                "joint_error":[0,0 if n in ("wfp32-afp32","w6-a8") else .5]},
                        margin=0,cost_us=10,inspection_us=0,prepare_us=0,fallback_inspection_us=0))
            policy=r/"multi-policy.txt"
            policy.write_text(policy_text("validkey",rows,1,"peak_rms",.1,"ggml",True))
            search=r/"k-search.json";search.write_text("{}")
            metadata={"key":experiment_key(manifest),"native_key":"validkey","rows":rows,
                      "selected_k":1,"feature":"peak_rms","native_policy_sha256":sha_file(policy),
                      "search_sha256":sha_file(search)}
            (r/"multi-policy.json").write_text(json.dumps(metadata))
            self.assertEqual(a.validate_calibration(r)[2],policy)
            compiled=r/"compiled_policy.json"
            compile_policy(policy,r/"generated_policy.hpp",compiled,mlir_output=r/"guards.mlir")
            plan=json.loads(compiled.read_text())["memory_plan"]
            self.assertEqual(plan["retained_weight_families"],["w4","w6","wfp32"])
            self.assertEqual(plan["prunable_weight_families"],["w2","w3","w8"])
            with patch.object(a,"BUILD",r):
                self.assertEqual(a.frozen(r)[3]["key"],"validkey")
                policy.write_text(policy.read_text()+"\n")
                with self.assertRaises(ValueError):
                    a.frozen(r)

    def test_old_q4_only_calibration_is_not_reused(self):
        with tempfile.TemporaryDirectory() as td:
            r=pathlib.Path(td)
            (r/"manifest.json").write_text(json.dumps({"identity":{"precision_profile":"ggml-dot","stock_optimized":True}}))
            (r/"multi-policy.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Previous stock executor"):
                a.validate_calibration(r)

    def test_paired_summary_measures_memory_and_respects_pairing(self):
        args=SimpleNamespace(variant_memory_mib=1536,seed=4533)
        sessions=[]
        for m in a.MODES:
            duration=20 if m.startswith("aot") else 40
            resident=100 if m.endswith("-pruned") else 200
            for trial in range(2):
                cases=[dict(case=f"wikitext-{i}",decode_steps=2,scored=2,decode_us=duration,
                            steps=[{"decode_us":duration/2},{"decode_us":duration/2}],
                            prefill_us=5,ttft_us=15,end_to_end_us=50,nll=4,
                            peak_rss_bytes=resident+50,resident_variant_bytes=resident,
                            activation_buffer_bytes=0,monitor_us=0) for i in range(2)]
                sessions.append(dict(mode=m,trial=trial,cases=cases))
        result=a.summarize(args,sessions,{},{"prunable_weight_families":["w2"]})
        self.assertEqual(result["comparisons"]["aot_vs_interpreted"]["speedup"],2.0)
        self.assertEqual(result["comparisons"]["aot-pruned_vs_aot"]["resident_variant_bytes_saved"],100)
        self.assertEqual(result["metrics"]["aot"]["perplexity"],result["metrics"]["interpreted"]["perplexity"])
    def test_baseline_build_clears_old_generated_policy(self):
        args=SimpleNamespace(jobs=4,cmake_option=["-DUSE_FOO=ON"])
        self.assertIn("--cmake-option=-DNM_COMPILED_POLICY_FILE=", f.build_args(args,""))
        args.cmake_option=["-DNM_COMPILED_POLICY_FILE=other.txt"]
        with self.assertRaises(ValueError):
            f.build_args(args,"")
if __name__=="__main__":
    unittest.main()
