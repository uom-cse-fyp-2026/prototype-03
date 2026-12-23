#!/usr/bin/env python3
"""Reproduce selector-only parity from an archived policy; never a deployment calibration."""
import argparse
import hashlib
import os
import platform
import shutil
from pathlib import Path
import subprocess
from compile_policy import NATIVE_ONLY, compile_policy, read_policy

def tool(name):
    llvm_bin=os.environ.get("NM_LLVM_BIN")
    for candidate in (name,*[f"{name}-{v}" for v in (22,21,20)]):
        location=shutil.which(candidate,path=llvm_bin if llvm_bin else None)
        if location: return location
    raise FileNotFoundError(f"Missing MLIR/LLVM tool {name}; activate the target toolchain")

def run(source, results, native_subset, compiler, mlir=False):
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
    guards=results/"guards.mlir" if mlir else None
    compile_policy(policy, generated, results / "manifest.json", mlir_output=guards)
    root = Path(__file__).resolve().parents[1]
    exe = results / "parity"
    flags=[]
    if mlir:
        lowered=results/"guards.llvm.mlir"; llvm=results/"guards.ll"; obj=results/"guards.o"
        subprocess.run([tool("mlir-opt"), str(guards), "--canonicalize","--cse","--convert-arith-to-llvm",
                        "--convert-func-to-llvm","--reconcile-unrealized-casts","-o",str(lowered)],check=True)
        subprocess.run([tool("mlir-translate"),"--mlir-to-llvmir",str(lowered),"-o",str(llvm)],check=True)
        machine=platform.machine().lower()
        if machine not in ("x86_64","amd64","aarch64","arm64"):
            raise ValueError("Only x86-64 and AArch64 MLIR targets are currently supported")
        triple,features=("aarch64-unknown-linux-gnu","+neon") if machine in ("aarch64","arm64") else ("x86_64-unknown-linux-gnu","+avx2,+fma")
        subprocess.run([tool("llc"),"-O=3",f"-mtriple={triple}",f"-mattr={features}","-filetype=obj",
                        "-relocation-model=pic",str(llvm),"-o",str(obj)],check=True)
        flags=["-DNM_COMPILED_MLIR_GUARD=1",str(obj)]
    subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
         "-I"+str(root/"llm"), "-I"+str(results.resolve()), str(root/"tests/aot_policy_parity.cpp"),
         *flags,"-o", str(exe)], check=True)
    result = subprocess.check_output([str(exe.resolve()),str(policy.resolve())],text=True)
    (results/"parity.txt").write_text(result)
    print(result,end="")
    print("Selector-only diagnostic. Not a Qwen benchmark or evidence of an end-to-end speedup.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy",type=Path)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--native-subset",action="store_true",help="derive diagnostic-only six-path rows from an older full GGML policy")
    p.add_argument("--compiler",default=os.environ.get("CXX") or "g++")
    p.add_argument("--mlir",action="store_true",help="lower and link the actual generated MLIR guard functions")
    args=p.parse_args()
    run(args.policy,args.results,args.native_subset,args.compiler,args.mlir)
