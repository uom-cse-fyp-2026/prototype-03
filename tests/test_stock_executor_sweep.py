import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
from llm_experiment import verify_stock_optimized_log
from stock_executor_sweep import MODES, summarize, validation_requests, checked_validation, parser, treatments
from multi_precision import PROFILES, prompt_splits, batch, WARMUP


class StockSweep(unittest.TestCase):
    def test_dispatch_precision_and_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            log=pathlib.Path(td)/"log"
            names=["blk.0.ffn_up.weight","blk.0.ffn_gate.weight"]
            layout="\n".join("NeuroMinds stock GEMV: "+name for name in names)
            dispatch="\n".join("NeuroMinds stock MUL_MAT: "+name+" w6-a8" for name in names)
            log.write_text(layout+"\n"+dispatch)
            self.assertEqual(verify_stock_optimized_log(log,[0],"w6-a8"),2)
            with self.assertRaises(RuntimeError):
                verify_stock_optimized_log(log,[0],"w4-a8")
            log.write_text(layout)
            with self.assertRaises(RuntimeError):
                verify_stock_optimized_log(log,[0])

    def test_validation_sweep_matches_adaptive_gate(self):
        args=parser().parse_args(["--results","unused","--validation-prompts"])
        r, ids, tokens=validation_requests(args)
        splits=prompt_splits(PROFILES["quick"],args.seed)
        self.assertEqual(r,batch(splits["validation"],8,"idle",warmup=splits["fit"][0],warmup_tokens=16))
        self.assertEqual(tokens,8)
        self.assertEqual(ids,[p["id"] for p in splits["validation"]])
        cases=[dict(case=WARMUP)]+[dict(case=id,scored=tokens,decode_steps=tokens,
                                 prefix=i+2,token_fingerprint=f"test-{i}") for i,id in enumerate(ids)]
        filtered, ops, expected=checked_validation(cases,[],None,ids,tokens)
        self.assertEqual(len(filtered),4)
        self.assertEqual(checked_validation(cases,[],expected,ids,tokens),(filtered,ops,expected))
        with self.assertRaisesRegex(ValueError,"different validation tokens"):
            checked_validation([*cases[:-1],{**cases[-1],"token_fingerprint":"changed"}],[],expected,ids,tokens)
        with self.assertRaisesRegex(ValueError,"prompt coverage"):
            checked_validation(cases[:-1],[],None,ids,tokens)
        with self.assertRaisesRegex(ValueError,"prompt coverage"):
            checked_validation(cases,[{"case":ids[0]}],None,ids,tokens)

    def test_layer_sensitivity_plan_disjoint_fit_only(self):
        args=parser().parse_args(["--results","unused","--layer-sensitivity"])
        plan=treatments(args)
        self.assertEqual(len(plan),9)
        self.assertEqual(plan["stock"]["layers"],list(range(28)))
        self.assertEqual(plan["w4-subset-control"]["layers"],[0,1,2,3])
        groups=[row["layers"] for name,row in plan.items() if name.startswith("w6-a8-L")]
        self.assertEqual([x for group in groups for x in group],list(range(28)))
        _, fit, _=validation_requests(args,"fit")
        _, validation, _=validation_requests(args,"validation")
        self.assertTrue(set(fit).isdisjoint(validation))
        args.validation_prompts=True
        with self.assertRaisesRegex(ValueError,"calibration-fit"):
            treatments(args)
        args=parser().parse_args(["--results","unused","--validation-prompts","--layers","4,5,6,7",
                                 "--only-precision","w6-a8"])
        self.assertEqual(set(treatments(args)),{"stock","w6-a8"})
        self.assertEqual(treatments(args)["w6-a8"]["layers"],[4,5,6,7])
        args.layers="4,4"
        with self.assertRaisesRegex(ValueError,"sorted unique"):
            treatments(args)

    def test_matched_window_summary(self):
        args=SimpleNamespace(seed=4,variant_memory_mib=1536)
        sessions=[]
        for mode in MODES:
            for trial in range(2):
                duration=20 if mode=="stock" else 25
                cases=[dict(case=f"wikitext-{i}",decode_steps=2,scored=2,decode_us=duration,
                            steps=[{"decode_us":duration/2},{"decode_us":duration/2}],
                            prefill_us=5,ttft_us=15,end_to_end_us=50,nll=4,
                            peak_rss_bytes=100,monitor_us=0) for i in range(4)]
                sessions.append(dict(mode=mode,trial=trial,cases=cases))
        report=summarize(args,sessions)
        self.assertAlmostEqual(report["w6-a8"]["throughput_ratio"],.8)
        self.assertEqual(report["w4-a8"]["relative_ppl_change"],0)
        with self.assertRaises(ValueError):
            summarize(args,sessions+sessions[:1])


if __name__=="__main__":
    unittest.main()
