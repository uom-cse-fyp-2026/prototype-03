import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
from llm_experiment import verify_stock_optimized_log
from stock_executor_sweep import MODES, summarize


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
