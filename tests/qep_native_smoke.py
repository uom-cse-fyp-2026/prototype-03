#!/usr/bin/env python3
"""Tiny genuine GGUF decode, QEP activation capture, correction, repack and sweep.
Asset provisioning/CPU interference checks are mocked for development only.
No synthetic throughput/PPL is evidence about a trained model.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from test_llm_native import WIDTH,FFN,write_fixture
import llm_experiment as experiment
import qep
import stock_executor_sweep as sweep
from qep_assets import load_qep_package
from llm_assets import sha_file


def run(build, gguf_source, sequential=False):
    sys.path.insert(0,str(gguf_source/"gguf-py"))
    import numpy as np
    from gguf import GGUFReader
    binary=build/"bin/nm-llm"
    quantizer=build/"bin/llama-quantize"
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        reference,stock,variants=root/"original-fp32.gguf",root/"original-q4.gguf",root/"original-variants"
        depth=2
        write_fixture(reference,"qwen3",depth)
        subprocess.run([quantizer,"--tensor-type",r"^blk\.[01]\.ffn_(gate|up)\.weight$=q4_k",
                        reference,stock,"Q4_K_M","1"],check=True,capture_output=True)
        subprocess.run([binary,"--pack-variants",reference,"--width",str(WIDTH),"--ffn-width",str(FFN),
                        "--layers","0,1","--variant-dir",variants,"--variant-id","original-fixture"],check=True)
        original_stock_hash,original_fp32_hash=sha_file(stock),sha_file(variants/"wfp32.gguf")
        model={**qep.MODELS["qwen3-0.6b"],"layers":depth,"projections":list(range(depth)),
               "hidden":WIDTH,"intermediate":FFN}
        package=root/"qep"
        cpus=sorted(os.sched_getaffinity(0))[:2]
        args=qep.parser().parse_args(["--results",str(package),"--threads",str(len(cpus)),"--context","512",
                                      "--fit-windows","2","--check-windows","1","--tokens","8","--prefix","16",
                                      *(["--sequential"] if sequential else [])])
        def actual_native(a,*x,**kw):
            return experiment.native(SimpleNamespace(**{**vars(a),"cpu_settings":None}),*x,**kw)
        with patch.dict(qep.MODELS,{"qwen3-0.6b":model}),patch.object(qep,"BINARY",binary), \
             patch.object(experiment,"BINARY",binary),patch.object(qep,"source_tree",return_value=gguf_source), \
             patch.object(qep,"prepare",return_value=(reference,stock,{})), \
             patch.object(qep,"prepare_variants",return_value=(variants,{})), \
             patch.object(qep,"training_text",return_value=("Pairing reference and quantized activations. "*30)+"\n"+("Independent calibration diagnostic subset. "*30)), \
             patch.object(qep,"inventory",return_value={"synthetic_test":True}), \
             patch.object(qep,"initial_allocation",return_value=(cpus,{})), \
             patch.object(qep,"native",side_effect=actual_native):
            qep.fit(args)
        deployment,_,manifest=load_qep_package(package,"qwen3-0.6b",stock,reference)
        assert sha_file(stock)==original_stock_hash and sha_file(variants/"wfp32.gguf")==original_fp32_hash
        assert sha_file(deployment)!=original_stock_hash
        assert manifest["manifest"]["sequential"]==sequential
        raw=GGUFReader(variants/"wfp32.gguf")
        final=GGUFReader(package/"wfp32.gguf")
        for a,b in zip(raw.tensors,final.tensors):
            assert a.name==b.name
            np.testing.assert_array_equal(a.data,b.data)
        data=json.loads((package/"reconstruction.json").read_text())["projections"]
        assert len(data)==4 and all(x["fit_after"]<=x["fit_before"]+1e-6 for x in data)
        # Now exercise original stock, QEP stock and the six corrected forced
        # decode paths on a different synthetic corpus with actual runner.
        args=sweep.parser().parse_args(["--results",str(root/"sweep"),"--threads",str(len(cpus)),
                                        "--context","512","--windows","3","--tokens","4","--prefix","32",
                                        "--qep-package",str(package)])
        with patch.dict(sweep.MODELS,{"qwen3-0.6b":model}),patch.object(sweep,"BINARY",binary), \
             patch.object(experiment,"BINARY",binary),patch.object(sweep,"prepare",return_value=(reference,stock,{})), \
             patch.object(sweep,"corpus",return_value="New synthetic held out corpus for evaluation only. "*20), \
             patch.object(sweep,"inventory",return_value={"synthetic_test":True}), \
             patch.object(sweep,"initial_allocation",return_value=(cpus,{})), \
             patch.object(sweep,"native",side_effect=actual_native):
            sweep.run(args)
        result=json.loads((args.results/"summary.json").read_text())
        assert set(result["metrics"])=={"qep-stock",*sweep.MODES}
        assert result["metrics"]["qep-stock"]["perplexity"]==result["metrics"]["w4-a8"]["perplexity"]
        assert result["manifest"]["original_stock_sha256"]==original_stock_hash
        print("PASS: paired activations, Eq.10 correction, original FP32 preserved, QEP/native sweep with 8 arms and exact corrected-W4 stock parity")


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),"--sequential" in sys.argv[3:])
