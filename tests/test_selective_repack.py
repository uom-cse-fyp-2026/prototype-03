import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
import llm_experiment
import multi_precision as m

class SelectiveRepack(unittest.TestCase):
    def test_layout_logs_must_prove_raw_and_repacked(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/"log"
            base="NeuroMinds raw FFN buffer: blk.0.ffn_up.weight\nNeuroMinds raw FFN buffer: blk.0.ffn_gate.weight\n"
            repack="repack: repack tensor blk.0.attn_q.weight with q4_K_8x8\n"
            p.write_text(base+repack)
            self.assertEqual(llm_experiment.verify_selective_repack_log(p,[0]),(2,1))
            for invalid in (base, repack, base+repack+"repack: repack tensor blk.0.ffn_up.weight with q4_K_8x8\n"):
                p.write_text(invalid)
                with self.assertRaises(RuntimeError):
                    llm_experiment.verify_selective_repack_log(p,[0])
    def test_flag_is_opt_in(self):
        args=SimpleNamespace(model="qwen3-0.6b",weight_backend="ggml",variants="variants",variant_id="id",variant_memory_mib=1536,native_only=True)
        self.assertNotIn("--selective-repack",m.native_options(args,"w4-a8"))
        args.selective_repack=True
        self.assertIn("--selective-repack",m.native_options(args,"w4-a8"))
if __name__=="__main__":
    unittest.main()
