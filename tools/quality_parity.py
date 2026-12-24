#!/usr/bin/env python3
"""Compare teacher-forced quality on the stock and forced W4/A8 execution paths.

Stock repack on/off isolates layout; the same raw weight layout in stock off
and forced W4/A8 isolates the custom route (including graph/kernel differences).
This is an instrumented quality diagnosis, not a timing benchmark.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

from experiment_cpu import cpu_list, initial_allocation, inventory
from llm_assets import BINARY, DEPS, MODELS, ROOT, atomic_json, locked, prepare, prepare_variants, sha_file
from llm_experiment import corpus, identity, native, prompts, request, verify_selective_repack_log, verify_stock_optimized_log
from multi_precision import WARMUP, token_fingerprint, verify_coverage
from repack_ablation import check_repack_log

MODES = ("stock-repacked", "stock-raw", "forced-w4-a8")


def order_for(trial, seed, modes=MODES):
    order = list(modes)
    random.Random(seed).shuffle(order)
    shift = trial % len(order)
    return order[shift:] + order[:shift]


def checked_cases(cases, ops, mode, windows, tokens, prefix, args):
    cases = [row for row in cases if row["case"] != WARMUP]
    ops = [row for row in ops if row["case"] != WARMUP]
    if len(cases) != windows or {row["case"] for row in cases} != {f"wikitext-{i}" for i in range(windows)}:
        raise ValueError("Incomplete quality windows")
    for row in cases:
        details = row.get("quality_tokens", [])
        if row["scored"] != tokens or row["decode_steps"] != tokens or row["prefix"] != prefix or not row["token_fingerprint"]:
            raise ValueError("Token window mismatch")
        if len(details) != tokens or [t["token"] for t in details] != list(range(tokens)):
            raise ValueError("Incomplete quality-token trace; rebuild the updated runner")
        if any(t["expected"] < 0 or t["argmax"] < 0 or
               any(not math.isfinite(t[k]) for k in ("nll", "expected_logit", "max_logit")) or
               t["nll"] < 0 or t["max_logit"] < t["expected_logit"] for t in details):
            raise ValueError("Invalid per-token quality measurements")
        if not math.isclose(math.fsum(t["nll"] for t in details), row["nll"], abs_tol=1e-6, rel_tol=1e-7):
            raise ValueError("Per-token and aggregate NLL disagree")
    if mode.startswith("stock"):
        if ops:
            raise ValueError("Stock arm unexpectedly contains custom projection traces")
    else:
        verify_coverage(args, mode, cases, ops)
        if any(r["precision"] != "w4-a8" or not math.isfinite(r["joint_error"]) or r["joint_error"] < 0 for r in ops):
            raise ValueError("Invalid forced projection audit")
    return cases, ops


def summarize(sessions, modes=MODES, focus="wikitext-2"):
    groups = defaultdict(dict)
    for session in sessions:
        for row in session["cases"]:
            key = (session["trial"], row["case"])
            if key in groups[session["mode"]]:
                raise ValueError("Duplicate comparison window")
            groups[session["mode"]][key] = row
    if set(groups) != set(modes):
        raise ValueError("Missing treatment")
    keys = groups[modes[0]].keys()
    if not keys or any(g.keys() != keys for g in groups.values()):
        raise ValueError("Unpaired quality comparisons")
    metrics = {}
    for m, group in groups.items():
        total = math.fsum(r["nll"] for r in group.values())
        count = sum(r["scored"] for r in group.values())
        metrics[m] = {"ppl": math.exp(total/count), "nll": total, "scored_tokens_including_repetitions": count}
    comparisons = {}
    for m,b in [("stock-raw","stock-repacked"),("forced-w4-a8","stock-raw"),("forced-w4-a8","stock-repacked")] + (
            [("forced-w4-a8-selective","forced-w4-a8")] if "forced-w4-a8-selective" in modes else []) + (
            [("forced-w4-a8-stock-optimized","stock-repacked"),("forced-w4-a8-stock-optimized","forced-w4-a8")] if "forced-w4-a8-stock-optimized" in modes else []):
        windows = []
        for trial, name in sorted(keys):
            a,c = groups[m][trial,name],groups[b][trial,name]
            if (a["token_fingerprint"] != c["token_fingerprint"] or
                    a["scored"] != c["scored"] or a["prefix"] != c["prefix"]):
                raise ValueError("Token fingerprint mismatch")
            if len(a["quality_tokens"]) != len(c["quality_tokens"]) or len(a["quality_tokens"]) != a["scored"]:
                raise ValueError("Unpaired quality-token count")
            tokens=[]
            for x,y in zip(a["quality_tokens"], c["quality_tokens"]):
                if x["token"] != y["token"] or x["expected"] != y["expected"]:
                    raise ValueError("Compared different expected tokens")
                tokens.append({"token":x["token"],"expected":x["expected"],
                               "nll_delta":x["nll"]-y["nll"],
                               "candidate_nll":x["nll"],"baseline_nll":y["nll"],
                               "candidate_argmax":x["argmax"],"baseline_argmax":y["argmax"],
                               "target_logit_delta":x["expected_logit"]-y["expected_logit"],
                               "target_margin_delta":(x["expected_logit"]-x["max_logit"])-(y["expected_logit"]-y["max_logit"])})
            windows.append({"trial":trial,"window":name,"nll_delta":a["nll"]-c["nll"],
                            "argmax_matches":sum(t["candidate_argmax"]==t["baseline_argmax"] for t in tokens),
                            "tokens":tokens})
        comparisons[f"{m}_vs_{b}"]={"relative_ppl_change":metrics[m]["ppl"]/metrics[b]["ppl"]-1,
             "mean_nll_delta":(metrics[m]["nll"]-metrics[b]["nll"])/metrics[m]["scored_tokens_including_repetitions"],
             "windows":windows,"focus": [w for w in windows if w["window"]==focus],
             "argmax_agreement":sum(w["argmax_matches"] for w in windows)/sum(len(w["tokens"]) for w in windows)}
    return dict(metrics=metrics,comparisons=comparisons,
                caution="Teacher-forced NLL and target/max-logit diagnostics; not full-vocabulary logit parity. "
                        "Per-projection traces compare forced outputs against local FP32 reference, not stock activations. "
                        "No performance conclusion from instrumented runs.")


def run(args):
    if args.windows < 3 or args.tokens < 1 or args.prefix < 2 or args.context < 256 or args.prefix+args.tokens > args.context or args.repetitions < 2 or not 1 <= args.threads <= min(64, len(os.sched_getaffinity(0))):
        raise ValueError("Invalid matched experiment settings")
    if args.focus not in {f"wikitext-{i}" for i in range(args.windows)}:
        raise ValueError("Focus must be an evaluated WikiText window")
    if (args.include_selective or getattr(args,"include_stock_optimized",False)) and not MODELS[args.model].get("all_layers"):
        raise ValueError("Selective repack requires an all-layer model")
    if not math.isfinite(args.cpu_recovery_seconds) or args.cpu_recovery_seconds<0:
        raise ValueError("Invalid CPU recovery")
    if not BINARY.is_file():
        raise FileNotFoundError("Rebuild patched runner with bash ./nm llm-build")
    modes=MODES+(("forced-w4-a8-selective",) if args.include_selective else ())+(("forced-w4-a8-stock-optimized",) if getattr(args,"include_stock_optimized",False) else ())
    with locked(DEPS / "llm-run.lock"):
        _,depl,assets=prepare(args.model)
        variants,v=prepare_variants(args.model,assets)
        heldout=corpus(args)
        args.cpu_information=inventory()
        args.cpu_settings={"samples":4,"wait_seconds":120,"max_idle_busy":.20,"max_external":.10,
                           "max_steal":.05,"min_memory_mib":1024,"bad_intervals":3,"retries":2,
                           "interval":.5,"numa_node":None,"allow_busy":args.allow_busy_cpus}
        args.results.mkdir(parents=True,exist_ok=True)
        manifest_path=args.results/"manifest.json"
        previous=json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
        if previous is None and any(args.results.iterdir()):
            raise ValueError("Use a fresh results directory")
        requested=cpu_list(args.cpu_list) if args.cpu_list else None
        if previous:
            frozen=previous["identity"]["affinity"]
            if requested is not None and requested!=frozen:
                raise ValueError("CPU list differs from frozen experiment")
            requested=frozen
        args.cpus,preflight=initial_allocation(args,requested)
        ident=identity(args,assets)
        ident["affinity"]=args.cpus
        manifest={"schema":1,"identity":ident,"model_sha256":sha_file(depl),
                  "variant_id":v["id"],"variant_hashes":{n:sha_file(variants/n) for n in v["assets"]},"dataset_sha256":hashlib.sha256(heldout.encode()).hexdigest(),
                  "driver_sha256":sha_file(Path(__file__)),"native_driver_sha256":sha_file(ROOT/"tools/llm_experiment.py"),
                  "cpu_settings":args.cpu_settings,"windows":args.windows,"tokens":args.tokens,"prefix":args.prefix,
                  "repetitions":args.repetitions,"seed":args.seed,"focus":args.focus,
                  "orders":[order_for(i,args.seed,modes) for i in range(args.repetitions)]}
        if previous is not None and previous!=manifest:
            raise ValueError("Quality inputs changed; use fresh directory")
        args.policy_key=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        atomic_json(manifest_path,manifest)
        atomic_json(args.results/"cpu-allocation.json",{"preflight":preflight,"inventory":args.cpu_information})
        req=[request(WARMUP,prompts()["calibration"][0]["text"],"generation-timing",tokens=16),
             request("wikitext",heldout,f"corpus-{args.windows}",prefix=args.prefix,tokens=args.tokens)]
        sessions=[]; expected=None; directory=args.results/"runs"
        for trial,order in enumerate(manifest["orders"]):
            for mode in order:
                label=f"{trial:02d}-{mode}"
                flags=["--detailed-trace",1,"--quality-token-trace",1]
                stock=mode.startswith("stock")
                if stock:
                    flags.extend(("--stock-repack",int(mode=="stock-repacked"),"--quiet-projections",1))
                else:
                    flags.extend(("--weight-backend","ggml","--native-only",1,"--variant-dir",variants,
                                  "--variant-id",v["id"],"--ffn-width",MODELS[args.model]["intermediate"],
                                  "--variant-memory-mib",1536,"--precision","w4-a8","--observe-error",1))
                    if mode.endswith("selective"):
                        flags.extend(("--selective-repack",1))
                    if mode.endswith("stock-optimized"):
                        flags.extend(("--stock-optimized",1))
                cases,ops=native(args,directory,label,depl,"stock" if stock else "multi-forced",req,extra=flags)
                cases,ops=checked_cases(cases,ops,mode,args.windows,args.tokens,args.prefix,args)
                fingerprint=token_fingerprint(cases)
                if expected is not None and fingerprint!=expected:
                    raise ValueError("Compared runs scored different token windows")
                expected=fingerprint
                log=directory/f"{label}.log"
                if stock:
                    check_repack_log(log,"repack-on" if mode=="stock-repacked" else "repack-off")
                elif mode.endswith("selective"):
                    verify_selective_repack_log(log,MODELS[args.model]["projections"])
                elif mode.endswith("stock-optimized"):
                    verify_stock_optimized_log(log,MODELS[args.model]["projections"])
                elif "repack: repack tensor " in log.read_text(encoding="utf-8",errors="replace"):
                    raise ValueError("Unexpected repacking in raw forced arm")
                focus_ops=[r for r in ops if r["case"]==args.focus]
                atomic_json(directory/f"{label}-focus-projections.json",focus_ops)
                sessions.append(dict(mode=mode,trial=trial,cases=cases))
        report=summarize(sessions,modes,args.focus)
        report.update(model_sha256=manifest["model_sha256"],binary_sha256=ident["binary_sha256"],
                      unique_scored_tokens=args.windows*args.tokens,token_fingerprints=expected,
                      timing="not reported; instrumented",cpu_mode="best-effort" if args.allow_busy_cpus else "strict")
        atomic_json(args.results/"quality-parity.json", report)
        lines=["# Matched stock and forced-path quality diagnostic","","| Execution | PPL | Total NLL |","|---|---:|---:|"]
        for m,row in report["metrics"].items():
            lines.append(f"| {m} | {row['ppl']:.6f} | {row['nll']:.6f} |")
        lines+=["","| Comparison | Relative PPL change | Argmax agreement |","|---|---:|---:|"]
        for name,c in report["comparisons"].items():
            lines.append(f"| {name} | {100*c['relative_ppl_change']:+.4f}% | {100*c['argmax_agreement']:.2f}% |")
        lines+=["",f"Focused window: {args.focus}. See quality-parity.json for per-token NLL/logits and runs/*-focus-projections.json for local FP32-reference projection errors.","",report["caution"]]
        (args.results/"summary.md").write_text("\n".join(lines)+"\n")
        print("\n".join(lines))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODELS,default="qwen3-0.6b")
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--threads",type=int,default=min(8,len(os.sched_getaffinity(0))))
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--windows",type=int,default=4)
    p.add_argument("--tokens",type=int,default=16)
    p.add_argument("--prefix",type=int,default=256)
    p.add_argument("--repetitions",type=int,default=2)
    p.add_argument("--focus",default="wikitext-2")
    p.add_argument("--seed",type=int,default=4533)
    p.add_argument("--wikitext",type=Path)
    p.add_argument("--cpu-list")
    p.add_argument("--allow-busy-cpus",action="store_true")
    p.add_argument("--cpu-recovery-seconds",type=float,default=600)
    p.add_argument("--include-selective",action="store_true")
    p.add_argument("--include-stock-optimized",action="store_true")
    return p


if __name__=="__main__":
    try:
        run(parser().parse_args())
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.CalledProcessError) as error:
        print(error,file=sys.stderr)
        raise SystemExit(1)
