#!/usr/bin/env python3
"""Native selective-layer regression on a two-block synthetic Qwen model.

This is a functional test, not a performance or trained-model result.
"""
import argparse
import math
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from test_llm_native import WIDTH, FFN, write_fixture
from llm_experiment import read_traces, verify_stock_optimized_log
import llm_experiment as experiment
import stock_executor_sweep as sweep


def run(build):
    binary, quantizer = build/"bin/nm-llm", build/"bin/llama-quantize"
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        source,model=root/"fixture.gguf",root/"stock.gguf"
        variants=root/"variants"
        write_fixture(source,"qwen3",2)
        subprocess.run([quantizer,"--tensor-type",r"^blk\.[01]\.ffn_(gate|up)\.weight$=q4_k",
                        source,model,"Q4_K_M","1"],check=True,capture_output=True)
        shapes=["--width",str(WIDTH),"--ffn-width",str(FFN)]
        sidecar=["--variant-dir",variants,"--variant-id","subset-fixture"]
        subprocess.run([binary,"--pack-variants",source,*shapes,*sidecar,"--layers","0,1"],
                       check=True,capture_output=True)
        requests=root/"requests.tsv"
        text="Selective precision changes only one block. Check shared stock teacher forcing."
        requests.write_text("fixture\tscore\tidle\t16\t8\t"+text.encode().hex()+"\n")
        common=[binary,"--model",model,"--requests",requests,"--threads",str(min(2,len(os.sched_getaffinity(0)))),
                "--context","128","--stress","clean","--arch","qwen3","--depth","2",*shapes,
                "--detailed-trace","1","--quality-token-trace","1"]
        forced=["--mode","multi-forced","--native-only","1",*sidecar,"--stock-optimized","1","--observe-error","1"]

        def execute(label, flags, layers, precision=None):
            p=subprocess.run(common+flags,capture_output=True,text=True,check=True)
            trace=root/(label+".tsv")
            trace.write_text(p.stdout)
            log=root/(label+".log")
            log.write_text(p.stderr)
            cases,ops=read_traces(trace)
            assert len(cases)==1 and cases[0]["scored"]==8 and math.isfinite(cases[0]["nll"])
            if precision:
                assert verify_stock_optimized_log(log,layers,precision)==len(layers)*2
                assert len(ops)==len(layers)*16
                assert {o["layer"] for o in ops}==set(layers)
                assert all(o["precision"]==precision for o in ops)
            else:
                assert not ops
            return cases[0],ops

        baseline,_=execute("stock",["--mode","stock","--stock-repack","1","--all-layers","1","--layers","0,1"],[])
        w4,_=execute("w4-subset",forced+["--layers","1","--precision","w4-a8"],[1],"w4-a8")
        assert abs(w4["nll"]-baseline["nll"])<1e-4, (w4["nll"],baseline["nll"])
        w6,subset=execute("w6-subset",forced+["--layers","1","--precision","w6-a8"],[1],"w6-a8")
        full,all_ops=execute("w6-full",forced+["--layers","0,1","--all-layers","1","--precision","w6-a8"],[0,1],"w6-a8")
        assert baseline["token_fingerprint"]==w4["token_fingerprint"]==w6["token_fingerprint"]==full["token_fingerprint"]
        assert 2*subset[0]["resident_variant_bytes"]==all_ops[0]["resident_variant_bytes"]
        for bad in ("1,1","2","1,0"):
            p=subprocess.run(common+forced+["--layers",bad,"--precision","w6-a8"],capture_output=True,text=True)
            assert p.returncode and "proper sorted forced Qwen3 layer subset" in p.stderr
        # Exercise the actual Python entry point too, replacing only the
        # model provisioning/CPU observation for this tiny fixture.
        model_config={**sweep.MODELS["qwen3-0.6b"],"layers":2,"projections":[0,1],
                      "hidden":WIDTH,"intermediate":FFN}
        variant_info={"id":"subset-fixture","assets":{v.name:{} for v in variants.glob("*.gguf")}}
        args=sweep.parser().parse_args(["--results",str(root/"sweep"),"--threads",str(min(2,len(os.sched_getaffinity(0)))),
                                      "--context","512","--layer-sensitivity","--group-size","1"])
        def actual_native(a,*x,**kw):
            return experiment.native(SimpleNamespace(**{**vars(a),"cpu_settings":None}),*x,**kw)
        with patch.dict(sweep.MODELS,{"qwen3-0.6b":model_config}),patch.object(sweep,"BINARY",binary), \
             patch.object(experiment,"BINARY",binary),patch.object(sweep,"prepare",return_value=(source,model,{})), \
             patch.object(sweep,"prepare_variants",return_value=(variants,variant_info)), \
             patch.object(sweep,"inventory",return_value={"synthetic_test":True}), \
             patch.object(sweep,"initial_allocation",return_value=(sorted(os.sched_getaffinity(0))[:args.threads],{})), \
             patch.object(sweep,"native",side_effect=actual_native):
            sweep.run(args)
        result=json.loads((args.results/"summary.json").read_text())
        assert set(result["metrics"])=={"stock","w4-subset-control","w6-a8-L00-00","w6-a8-L01-01"}
        assert result["manifest"]["treatments"]["w6-a8-L01-01"]["layers"]==[1]
        assert abs(result["metrics"]["w4-subset-control"]["relative_ppl_change"])<1e-6
        print("PASS: exact subset dispatch, stock W4 parity, half resident sidecar payload, rejected invalid subsets, and complete layer sensitivity sweep")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("build",type=Path)
    run(p.parse_args().build.resolve())
