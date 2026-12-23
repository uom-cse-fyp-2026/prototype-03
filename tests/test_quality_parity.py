import copy
import math
import unittest
from types import SimpleNamespace
from quality_parity import MODES, checked_cases, order_for, summarize


def row(i, nll=1.0):
    return {"case":f"wikitext-{i}","scored":2,"decode_steps":2,"prefix":256,
            "token_fingerprint":str(i),"nll":2*nll,
            "quality_tokens":[dict(token=k,nll=nll,expected=4+k,argmax=4+k,
                                  expected_logit=2.,max_logit=2.) for k in range(2)]}


def sessions():
    return [dict(mode=m,trial=t,cases=[row(i,1+.1*k) for i in range(4)])
            for k,m in enumerate(MODES) for t in range(2)]


class TestQualityParity(unittest.TestCase):
    def test_summary(self):
        j=summarize(sessions())
        self.assertAlmostEqual(j["metrics"]["forced-w4-a8"]["ppl"],math.exp(1.2))
        c=j["comparisons"]["forced-w4-a8_vs_stock-raw"]
        self.assertAlmostEqual(c["relative_ppl_change"],math.exp(.1)-1)
        self.assertEqual(c["argmax_agreement"],1)
        self.assertEqual(len(c["focus"]),2)
        self.assertAlmostEqual(c["focus"][0]["tokens"][0]["nll_delta"],.1)

    def test_mismatched_expected_token_rejected(self):
        s=sessions()
        s[-1]["cases"][-1]["quality_tokens"][-1]["expected"]=100
        with self.assertRaisesRegex(ValueError,"different expected"):
            summarize(s)

    def test_mismatched_fingerprint_rejected(self):
        s=sessions()
        s[-1]["cases"][0]["token_fingerprint"]="changed"
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            summarize(s)

    def test_missing_trace_rejected(self):
        cases=[row(i) for i in range(4)]
        cases[0]["quality_tokens"].pop()
        with self.assertRaisesRegex(ValueError,"Incomplete quality-token"):
            checked_cases(cases,[],MODES[0],4,2,256,SimpleNamespace())

    def test_nll_sum_checked(self):
        cases=[row(i) for i in range(4)]
        cases[0]["quality_tokens"][0]["nll"]+=1
        with self.assertRaisesRegex(ValueError,"aggregate NLL"):
            checked_cases(cases,[],MODES[0],4,2,256,SimpleNamespace())

    def test_order(self):
        orders=[order_for(i,4533) for i in range(3)]
        self.assertEqual(len(set(order[0] for order in orders)),3)
        self.assertTrue(all(set(order)==set(MODES) for order in orders))
