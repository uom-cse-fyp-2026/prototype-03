#!/usr/bin/env python3
"""Native CPU framework: measure, specialize, and evaluate an isolated deployment.

Run the target-specific calibration and held-out static/adaptive baseline, compile
the frozen policy into a native deployment, and compare AOT and weight-residency
treatments on the same target. Each stage has independent artifacts and never
rewrites earlier experimental results.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from llm_assets import ROOT, MODELS, sha_file
from framework_ablation import validate_calibration

def execute(script, arguments):
    command=[sys.executable, str(ROOT/"tools"/script), *map(str,arguments)]
    print("+", " ".join(command),flush=True)
    subprocess.run(command,check=True)

def build_args(args, policy):
    # Explicitly clear the CMake cache for the baseline build.
    if any("NM_COMPILED_POLICY_FILE" in opt for opt in args.cmake_option):
        raise ValueError("The framework sets NM_COMPILED_POLICY_FILE itself")
    return ["build","--jobs",args.jobs,
            *[f"--cmake-option={opt}" for opt in args.cmake_option],
            f"--cmake-option=-DNM_COMPILED_POLICY_FILE={policy}"]

def calibration_args(args, result):
    flags=["--native-only","--weight-backend","ggml","--model",args.model,
           "--threads",args.threads,"--context",args.context,"--profile",args.profile,"--results",result,
           "--variant-memory-mib",args.variant_memory_mib,"--combined-error-budget",args.combined_error_budget,
           "--cpu-recovery-seconds",args.cpu_recovery_seconds]
    for name in ("cpu_list","wikitext","quality_reference","max_relative_perplexity_increase","peak_memory_mib","quality_windows","quality_tokens","numa_node","qep_package"):
        value=getattr(args,name,None)
        if value is not None:
            flags.extend(("--"+name.replace("_","-"),value))
    for name in ("selective_repack","stock_optimized","allow_busy_cpus","include_contention","include_transition"):
        if getattr(args,name):
            flags.append("--"+name.replace("_","-"))
    return [args.profile,*flags]

def run(args):
    if args.quality_reference == "stock" and args.max_relative_perplexity_increase is None:
        args.max_relative_perplexity_increase = 0.0
    if args.qep_package and (not args.stock_optimized or args.quality_reference!="stock"):
        raise ValueError("QEP needs --stock-optimized --quality-reference stock")
    calibration=args.results/"calibration"
    deployment=args.results/"deployment-ablation"
    args.results.mkdir(parents=True,exist_ok=True)
    if args.stage in ("all","calibrate"):
        if (calibration/"summary.md").exists():
            m,_,_=validate_calibration(calibration)
            old=m["identity"]
            expected=(args.model,args.threads,args.context,args.profile,args.selective_repack,args.stock_optimized,args.variant_memory_mib,
                      args.combined_error_budget,args.max_relative_perplexity_increase,args.allow_busy_cpus,
                      args.include_transition,args.include_contention or args.include_transition)
            actual=(old["model"],old["threads"],old["context"],m["profile"],old.get("selective_repack",False),old.get("stock_optimized",False),
                    m["variant_memory_mib"],m["combined_error_budget"],m["quality_relative_limit"],
                    m["cpu_settings"]["allow_busy"],"transition" in m["profile_settings"]["conditions"],
                    "contended" in m["profile_settings"]["conditions"])
            if (actual!=expected or m.get("quality_reference","bf16")!=args.quality_reference or m.get("peak_memory_mib")!=args.peak_memory_mib or
                m["cpu_settings"].get("numa_node")!=args.numa_node or
                any(getattr(args,name) is not None and m["profile_settings"][name]!=getattr(args,name)
                    for name in ("quality_windows","quality_tokens"))):
                raise ValueError("Existing calibration has different settings; choose a new result directory")
            expected_qep=str(args.qep_package.resolve()) if args.qep_package else None
            if (old.get("qep_package")!=expected_qep or expected_qep and
                old.get("qep_package_sha256")!=sha_file(args.qep_package/"qep-package.json")):
                raise ValueError("Existing calibration has different QEP package; choose a new result directory")
            if args.cpu_list is not None:
                from experiment_cpu import cpu_list
                if old["affinity"]!=cpu_list(args.cpu_list):
                    raise ValueError("Existing calibration uses a different CPU mask")
            print("Reusing completed frozen calibration:",calibration)
        else:
            execute("llm_assets.py",build_args(args,""))
            execute("multi_precision.py",calibration_args(args,calibration))
    if args.stage in ("all","compile","evaluate"):
        m,_,policy=validate_calibration(calibration)
        if args.qep_package and (m["identity"].get("qep_package")!=str(args.qep_package.resolve()) or
                m["identity"].get("qep_package_sha256")!=sha_file(args.qep_package/"qep-package.json")):
            raise ValueError("Requested QEP package differs from frozen calibration")
        if args.stage in ("all","compile"):
            execute("aot_policy_diagnostic.py",[policy,"--results",args.results/"policy-parity","--mlir"])
            execute("llm_assets.py",build_args(args,policy.resolve()))
        if args.stage in ("all","evaluate"):
            flags=["--calibration",calibration,"--results",deployment,
                   "--repetitions",args.repetitions,"--cpu-recovery-seconds",args.cpu_recovery_seconds]
            if args.wikitext: flags.extend(("--wikitext",args.wikitext))
            execute("framework_ablation.py",flags)
            result=json.loads((deployment/"summary.json").read_text())
            package={"quality_reference":result.get("quality_reference"),
                     "recommended_mode":result.get("recommended_mode"),
                     "model":m["identity"]["model"],"target":m["identity"]["machine"],
                     "baseline_and_calibration":str(calibration/"summary.md"),
                     "compiler_diagnostic":str(args.results/"policy-parity"/"parity.txt"),
                     "deployment_ablation":str(deployment/"summary.md"),
                     "cpu_timing":result["cpu_timing"],"separate_physical_target_measurement_required":True}
            (args.results/"framework-result.json").write_text(json.dumps(package,indent=2)+"\n")
            print(json.dumps(package,indent=2))

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--stage",choices=("all","calibrate","compile","evaluate"),default="all")
    p.add_argument("--model",choices=MODELS,default="qwen3-0.6b")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--profile",choices=("quick","full"),default="quick")
    p.add_argument("--selective-repack",action="store_true")
    p.add_argument("--stock-optimized",action="store_true")
    p.add_argument("--qep-package",type=Path)
    p.add_argument("--include-contention",action="store_true")
    p.add_argument("--include-transition",action="store_true")
    p.add_argument("--allow-busy-cpus",action="store_true")
    p.add_argument("--cpu-list")
    p.add_argument("--cpu-recovery-seconds",type=float,default=600)
    p.add_argument("--variant-memory-mib",type=int,default=1536)
    p.add_argument("--combined-error-budget",type=float,default=.10)
    p.add_argument("--max-relative-perplexity-increase",type=float)
    p.add_argument("--quality-reference",choices=("bf16","stock"),default="bf16")
    p.add_argument("--wikitext",type=Path)
    p.add_argument("--peak-memory-mib",type=int)
    p.add_argument("--quality-windows",type=int)
    p.add_argument("--quality-tokens",type=int)
    p.add_argument("--numa-node",type=int)
    p.add_argument("--repetitions",type=int,default=2)
    p.add_argument("--cmake-option",action="append",default=[])
    return p

if __name__=="__main__":
    try:
        run(parser().parse_args())
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.CalledProcessError) as e:
        print(f"Framework stopped at current stage: {e}",file=sys.stderr)
        raise SystemExit(1)
