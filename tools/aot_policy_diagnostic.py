#!/usr/bin/env python3
"""Reproduce selector-only parity from an archived policy; never a deployment calibration."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from compile_policy import NATIVE_ONLY, compile_policy, read_policy

def run(source, results, native_subset, compiler):
    results.mkdir(parents=True, exist_ok=True)
    policy = source
    if native_subset:
        schema, key, k, feature, budget, names, regions = read_policy(source)
        if schema != "nm-multi-v3":
            raise ValueError("Native subset diagnostic requires a previous full GGML policy")
        policy = results / "diagnostic-policy.txt"
        lines = source.read_text().splitlines()
        # Do not reuse a valid deployment identity: calibration has not been re-run.
        diagnostic_key = hashlib.sha256(b"aot-diagnostic-not-for-deployment\0"+source.read_bytes()).hexdigest()
        header = f"nm-multi-v3-ggml-dot {diagnostic_key} {k} {feature} {budget}"
        policy.write_text(header+"\n"+"\n".join(l for l in lines[1:] if l.split()[2] in NATIVE_ONLY)+"\n")
    generated = results / "generated_policy.hpp"
    compile_policy(policy, generated, results / "manifest.json")
    root = Path(__file__).resolve().parents[1]
    exe = results / "parity"
    subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
         "-I"+str(root/"llm"), "-I"+str(results.resolve()), str(root/"tests/aot_policy_parity.cpp"),
         "-o", str(exe)], check=True)
    result = subprocess.check_output([str(exe.resolve()),str(policy.resolve())],text=True)
    (results/"parity.txt").write_text(result)
    print(result,end="")
    print("Selector-only diagnostic. Not a Qwen benchmark or evidence of an end-to-end speedup.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy",type=Path)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--native-subset",action="store_true",help="derive diagnostic-only six-path rows from an older full GGML policy")
    p.add_argument("--compiler",default="g++")
    args=p.parse_args()
    run(args.policy,args.results,args.native_subset,args.compiler)
