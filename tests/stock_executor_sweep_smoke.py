#!/usr/bin/env python3
"""Run the executor-sweep orchestration with a real tiny decoder.

Only asset provisioning and CPU interference monitoring are replaced for this
synthetic test. All seven native treatments, trace parsing, coverage, pairing,
manifest and summary calculations execute through the production sweep.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from test_llm_native import WIDTH, FFN, write_fixture
import llm_experiment as experiment
import stock_executor_sweep as sweep


def run(build):
    binary=build/"bin/nm-llm"
    quantizer=build/"bin/llama-quantize"
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        source, deployment, variants=root/"source.gguf",root/"deployment.gguf",root/"variants"
        write_fixture(source,"qwen3")
        subprocess.run([quantizer,"--tensor-type",r"^blk\.0\.ffn_(gate|up)\.weight$=q4_k",
                        source,deployment,"Q4_K_M","1"],check=True,capture_output=True)
        subprocess.run([binary,"--pack-variants",source,"--width",str(WIDTH),"--ffn-width",str(FFN),
                        "--layers","0","--variant-dir",variants,"--variant-id","sweep-fixture"],
                       check=True,capture_output=True)
        identity=dict(id="sweep-fixture",assets={p.name:{} for p in variants.glob("*.gguf")})
        model={**sweep.MODELS["qwen3-0.6b"],"layers":1,"projections":[0],"hidden":WIDTH,"intermediate":FFN}
        args=sweep.parser().parse_args(["--results",str(root/"results"),"--threads",
                                       str(min(2,len(os.sched_getaffinity(0)))),"--context","512",
                                       "--windows","3","--tokens","4","--prefix","32"])
        def actual_native(args,*a,**kw):
            return experiment.native(SimpleNamespace(**{**vars(args),"cpu_settings":None}),*a,**kw)
        with patch.dict(sweep.MODELS,{"qwen3-0.6b":model}), \
             patch.object(sweep,"BINARY",binary),patch.object(experiment,"BINARY",binary), \
             patch.object(sweep,"prepare",return_value=(source,deployment,{})), \
             patch.object(sweep,"prepare_variants",return_value=(variants,identity)), \
             patch.object(sweep,"corpus",return_value="A sufficiently long synthetic text for matched window comparisons. "*20), \
             patch.object(sweep,"inventory",return_value={"synthetic_test":True}), \
             patch.object(sweep,"initial_allocation",return_value=(sorted(os.sched_getaffinity(0))[:args.threads],{})), \
             patch.object(sweep,"native",side_effect=actual_native):
            sweep.run(args)
        result=json.loads((args.results/"summary.json").read_text())
        assert set(result["metrics"])==set(sweep.MODES)
        assert result["metrics"]["stock"]["perplexity"]==result["metrics"]["w4-a8"]["perplexity"]
        assert all(m["decode_tokens"]==24 for m in result["metrics"].values())
        print("PASS: seven quiet treatments, matched fingerprints, summary and W4 parity (synthetic only)")


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
