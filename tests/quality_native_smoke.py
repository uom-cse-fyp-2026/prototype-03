#!/usr/bin/env python3
"""Exercise the native quality-trace protocol on a synthetic Qwen decoder."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from test_llm_native import WIDTH, FFN, write_fixture
from llm_experiment import read_traces

def run(build):
    binary=build/"bin"/"nm-llm"
    quantizer=build/"bin"/"llama-quantize"
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        source=root/"fixture.gguf"
        model=root/"fixture.q4.gguf"
        write_fixture(source,"qwen3")
        subprocess.run([quantizer,"--tensor-type",r"^blk\.0\.ffn_(gate|up)\.weight$=q4_k",
                        source,model,"Q4_K_M","1"],check=True,capture_output=True)
        shapes=["--width",str(WIDTH),"--ffn-width",str(FFN),"--layers","0"]
        variants=["--variant-dir",root,"--variant-id","quality-fixture"]
        subprocess.run([binary,"--pack-variants",source,*shapes,*variants],check=True,capture_output=True)
        requests=root/"requests.tsv"
        text="This compact synthetic teacher forced prompt exercises multiple tokens and the quality trace protocol."
        requests.write_text("fixture\tscore\tidle\t16\t8\t"+text.encode().hex()+"\n")
        common=[binary,"--model",model,"--requests",requests,"--threads",str(min(2,len(os.sched_getaffinity(0)))),
                "--context","128","--stress","clean","--arch","qwen3","--depth","1",*shapes,
                "--all-layers","1","--detailed-trace","1","--quality-token-trace","1"]
        modes={"stock-repacked":["--mode","stock","--stock-repack","1"],
               "stock-raw":["--mode","stock","--stock-repack","0"],
               "forced-w4-a8":["--mode","multi-forced","--native-only","1",*variants,
                               "--precision","w4-a8","--observe-error","1"]}
        if os.uname().machine == "x86_64":
            modes["forced-w4-a8-stock-optimized"]=["--mode","multi-forced","--native-only","1",*variants,
                "--precision","w4-a8","--observe-error","1","--stock-optimized","1"]
        comparison={}
        expected=None
        for mode,options in modes.items():
            p=subprocess.run(common+options,capture_output=True,text=True)
            if p.returncode: raise RuntimeError(p.stderr)
            trace=root/(mode+".tsv");trace.write_text(p.stdout)
            if mode.endswith("stock-optimized"):
                from llm_experiment import verify_stock_optimized_log
                logfile=root/(mode+".log");logfile.write_text(p.stderr)
                assert verify_stock_optimized_log(logfile,[0]) == 2
            cases,ops=read_traces(trace)
            assert len(cases)==1
            case=cases[0]
            assert len(case["quality_tokens"])==case["scored"]==8
            targets=[q["expected"] for q in case["quality_tokens"]]
            current=(case["token_fingerprint"],targets)
            if expected is not None: assert current==expected
            expected=current
            assert len(ops)==(16 if mode.startswith("forced") else 0)
            comparison[mode]={"nll":case["nll"],"fingerprint":case["token_fingerprint"],"scored":8,
                              "first_token":case["quality_tokens"][0],"projection_count":len(ops)}
        if "forced-w4-a8-stock-optimized" in comparison:
            from llm_experiment import verify_stock_optimized_log
            assert abs(comparison["forced-w4-a8-stock-optimized"]["nll"]-
                       comparison["stock-repacked"]["nll"]) < 1e-4, comparison
        print(json.dumps({"synthetic_only":True,"modes":comparison},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("build",type=Path)
    run(p.parse_args().build.resolve())
