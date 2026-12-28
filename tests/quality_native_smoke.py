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
            for precision in ("w2-a8","w3-a8","w4-a8","w6-a8","w8-a8","wfp32-afp32"):
                modes[f"forced-{precision}-stock-optimized"]=["--mode","multi-forced","--native-only","1",*variants,
                    "--precision",precision,"--observe-error","1","--stock-optimized","1"]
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
                precision=mode.removeprefix("forced-").removesuffix("-stock-optimized")
                assert f"NeuroMinds stock MUL_MAT: blk.0.ffn_up.weight {precision}" in p.stderr
                # Audit must not change the forwarded candidate trajectory.
                quiet_options=list(options)
                quiet_options[quiet_options.index("--observe-error")+1]="0"
                quiet=subprocess.run(common+quiet_options,capture_output=True,text=True,check=True)
                quiet_trace=root/(mode+"-quiet.tsv");quiet_trace.write_text(quiet.stdout)
                quiet_cases,_=read_traces(quiet_trace)
            cases,ops=read_traces(trace)
            assert len(cases)==1
            case=cases[0]
            if mode.endswith("stock-optimized"):
                assert quiet_cases[0]["token_fingerprint"]==case["token_fingerprint"]
                assert abs(quiet_cases[0]["nll"]-case["nll"]) < 1e-5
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
        if os.uname().machine == "x86_64":
            baseline=comparison["stock-repacked"]
            for precision in ("w2-a8","w3-a8","w4-a8","w6-a8","w8-a8","wfp32-afp32"):
                opts=["--mode","multi-probe","--native-only","1",*variants,"--precision",precision,
                      "--stock-optimized","1"]
                p=subprocess.run(common+opts,capture_output=True,text=True,check=True)
                trace=root/("probe-"+precision+".tsv");trace.write_text(p.stdout)
                cases,ops=read_traces(trace)
                assert len(ops)==16 and all(o["precision"]==precision for o in ops)
                assert all(o["joint_error"]>=0 for o in ops)
                assert cases[0]["token_fingerprint"]==baseline["fingerprint"]
                assert abs(cases[0]["nll"]-baseline["nll"]) < 1e-4
            # With no fitted policy, the scored runtime must take the real
            # stock FP32 fallback at every gate/up operation.
            opts=["--mode","multi-scored","--native-only","1",*variants,"--stock-optimized","1",
                  "--observe-error","1"]
            p=subprocess.run(common+opts,capture_output=True,text=True,check=True)
            trace=root/"scored-fallback.tsv";trace.write_text(p.stdout)
            cases,ops=read_traces(trace)
            assert len(ops)==16 and all(o["precision"]=="wfp32-afp32" and o["fallback"] for o in ops)
            assert abs(cases[0]["nll"]-comparison["forced-wfp32-afp32-stock-optimized"]["nll"]) < 1e-5
            # Use an intentionally artificial policy with different eligible
            # winners for up and gate. Any unprofiled hardware sample may
            # fall back, but never choose a different low-precision path.
            policy=root/"policy.txt"
            policy.write_text("nm-multi-v3-ggml-dot stock-fixture 1 peak_rms 0.1\n"+"".join(
                f"0 {proj} {name} {hw} 16 0 999 0 0 0 0 0 {err} 0 {cost} 0 0 0\n"
                for proj,target in ((0,"w4-a8"),(1,"w6-a8")) for hw in (0,1)
                for name,err,cost in (("wfp32-afp32",0,100),(target,.01,1))))
            p=subprocess.run(common+opts+["--multi-policy",policy,"--multi-policy-key","stock-fixture",
                                         "--combined-error-budget",".1"],capture_output=True,text=True,check=True)
            trace=root/"scored-mixed.tsv";trace.write_text(p.stdout)
            cases,ops=read_traces(trace)
            assert len(ops)==16
            assert all(o["precision"]==("w4-a8" if o["projection"]==0 else "w6-a8")
                       if o["hardware"] in (0,1) else o["precision"]=="wfp32-afp32" for o in ops)
            comparison["scored-mixed-stock-optimized"]={"nll":cases[0]["nll"],
                "selections":sorted(set(o["precision"] for o in ops)),"projection_count":len(ops)}
        print(json.dumps({"synthetic_only":True,"modes":comparison},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("build",type=Path)
    run(p.parse_args().build.resolve())
