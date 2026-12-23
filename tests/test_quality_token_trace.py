import tempfile
import unittest
from pathlib import Path
from llm_experiment import read_traces

class QualityTokenTrace(unittest.TestCase):
    def test_parse_and_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"trace"
            body="case\twikitext-0\tidle\t256\n"
            end="result\twikitext-0\t10\t12\t1\t2\t2\t2\t4096\t1\t1\t2.5\t\n"
            p.write_text(body+end)
            self.assertNotIn("quality_tokens", read_traces(p)[0][0])
            p.write_text(body+"quality-token\t0\t42\t2.5\t7\t-3.0\t-1.0\n"+end)
            q=read_traces(p)[0][0]["quality_tokens"]
            self.assertEqual(q,[dict(token=0,expected=42,nll=2.5,argmax=7,expected_logit=-3.0,max_logit=-1.0)])
    def test_bad_trace(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"trace"
            base="case\twikitext-0\tidle\t256\n"
            end="result\twikitext-0\t10\t12\t1\t2\t2\t2\t4096\t1\t1\t2.5\t\n"
            for bad in ("quality-token\t0\t42\t1.5\t7\t-3.0\t-1.0\n",
                        "quality-token\t1\t42\t2.5\t7\t-3.0\t-1.0\n",
                        "quality-token\t0\t42\tnan\t7\t-3.0\t-1.0\n"):
                p.write_text(base+bad+end)
                with self.assertRaises(ValueError): read_traces(p)
