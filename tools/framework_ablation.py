#!/usr/bin/env python3
"""Paired end-to-end comparison of policy interpretation, AOT codegen and weight liveness.

Uses one rebuilt binary, a fresh frozen native-GGML calibration, the identical
model/variants/corpus and CPU mask. Compares actual quiet decode timing and
resident memory; separate audited runs measure local error/selection statistics.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

from experiment_cpu import initial_allocation, inventory
from llm_assets import BINARY, BUILD, DEPS, MODELS, ROOT, atomic_json, locked, prepare, prepare_variants, sha_file
from llm_experiment import STOCK_EXECUTOR_ABI, corpus, identity, native, paired_interval, prompts, request
from qep_assets import load_qep_package
from multi_precision import (TRACE_OPTIONS, WARMUP, policy_text, experiment_key, verify_coverage,
                             without_warmup, token_fingerprint, timing_metrics, ppl_measurement)

MODES = ("stock", "interpreted", "aot", "interpreted-pruned", "aot-pruned")

def mode_flags(mode):
    if mode not in MODES:
        raise ValueError("Unknown mode")
    return ([("--compiled-policy", 1)] if mode.startswith("aot") else []) + \
           ([("--prune-unused-weights", 1)] if mode.endswith("-pruned") else [])

def order_for(trial, seed):
    # Rotate a seeded order across sessions and reverse alternate groups. Four-way
    # or full Latin-square repetition is recommended for final evaluation.
    order = list(MODES)
    random.Random(seed).shuffle(order)
    at = trial % len(order)
    order = order[at:] + order[:at]
    return order if trial % 2 == 0 else list(reversed(order))

def validate_calibration(calibration):
    manifest = json.loads((calibration / "manifest.json").read_text())
    metadata = json.loads((calibration / "multi-policy.json").read_text())
    policy = calibration / "multi-policy.txt"
    if manifest["identity"].get("precision_profile") != "ggml-dot":
        raise ValueError("A fresh --native-only calibration is required")
    if (manifest["identity"].get("stock_optimized") and
            manifest["identity"].get("stock_executor") != STOCK_EXECUTOR_ABI):
        raise ValueError("Previous stock executor calibration is incompatible; choose a fresh results directory")
    if (metadata["key"] != experiment_key(manifest) or
        metadata["native_policy_sha256"] != sha_file(policy) or
        metadata["search_sha256"] != sha_file(calibration / "k-search.json") or
        policy.read_text(encoding="ascii") != policy_text(
            metadata["native_key"], metadata["rows"], metadata["selected_k"],
            metadata["feature"], manifest["combined_error_budget"], "ggml", True)):
        raise ValueError("Frozen calibration integrity check failed")
    return manifest, metadata, policy

def frozen(calibration):
    manifest, metadata, policy = validate_calibration(calibration)
    compiled = json.loads((BUILD / "compiled_policy.json").read_text())
    if (compiled["native_policy_sha256"] != sha_file(policy) or
        compiled["key"] != metadata["native_key"] or
        compiled["schema"] != "nm-multi-v3-ggml-dot" or not compiled.get("mlir_guard_module")):
        raise ValueError("Native build is not specialized to the selected calibration")
    return manifest, metadata, policy, compiled

def checked_windows(cases, ops, expected, windows, tokens, prefix, quiet):
    cases, ops = without_warmup((cases, ops))
    fingerprint = token_fingerprint(cases)
    if (len(cases) != windows or set(fingerprint) != {f"wikitext-{i}" for i in range(windows)} or
            any(r["scored"] != tokens or r["decode_steps"] != tokens or r["prefix"] != prefix or
                not r["token_fingerprint"] for r in cases) or (quiet and ops)):
        raise ValueError("Incomplete or inconsistent WikiText window coverage")
    if expected is not None and fingerprint != expected:
        raise ValueError("Compared runs evaluated different token positions")
    return cases, ops, fingerprint

def check_treatment(log, mode, expected_pruned):
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    aot = any("Verified and enabled AOT policy:" in line for line in lines)
    pruned = {line.split("NeuroMinds policy-pruned sidecar: ",1)[1].strip()
              for line in lines if "NeuroMinds policy-pruned sidecar: " in line}
    if aot != mode.startswith("aot") or pruned != (set(expected_pruned) if mode.endswith("-pruned") else set()):
        raise ValueError(f"Native treatment evidence differed for {mode}")

def summarize(args, sessions, audits, plan):
    times, grouped = defaultdict(dict), defaultdict(list)
    for session in sessions:
        mode, trial = session["mode"], session["trial"]
        for row in session["cases"]:
            key = row["case"], trial
            if key in times[mode]:
                raise ValueError("Duplicate pairing key")
            times[mode][key] = row["decode_us"]
            grouped[mode].append(row)
    metrics = {mode: timing_metrics(args, cases, []) for mode, cases in grouped.items()}
    comparisons = {}
    for m,b in (("interpreted","stock"),("aot","interpreted"),("interpreted-pruned","interpreted"),
                ("aot-pruned","aot"),("aot-pruned","stock")):
        speed, ci = paired_interval(times[m],times[b],args.seed)
        comparisons[f"{m}_vs_{b}"] = {"speedup":speed,"paired_window_95_ci":ci,
            "resident_variant_bytes_saved":metrics[b]["resident_variant_bytes"]-metrics[m]["resident_variant_bytes"],
            "peak_rss_bytes_saved":metrics[b]["peak_rss_bytes"]-metrics[m]["peak_rss_bytes"]}
    return dict(metrics=metrics, comparisons=comparisons, audited=audits, memory_plan=plan,
                caution="Paired window intervals are descriptive; repeat across sessions and devices for final claims.")

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--wikitext",type=Path)
    p.add_argument("--repetitions",type=int,default=2)
    p.add_argument("--cpu-recovery-seconds",type=float,default=600)
    return p

def run(args):
    if args.repetitions<2 or not math.isfinite(args.cpu_recovery_seconds) or args.cpu_recovery_seconds<0:
        raise ValueError("Invalid repetition/recovery settings")
    source, metadata, policy, compiled = frozen(args.calibration)
    old = source["identity"]
    args.model, args.threads, args.context = old["model"], old["threads"], old["context"]
    args.seed=source["seed"]
    args.variant_memory_mib=source["variant_memory_mib"]
    args.peak_memory_mib=source.get("peak_memory_mib")
    args.configurations=compiled["registry"]
    args.cpu_settings=source["cpu_settings"]
    windows,tokens=source["profile_settings"]["quality_windows"],source["profile_settings"]["quality_tokens"]
    prefix=source["quality_prefix"]
    with locked(DEPS/"llm-run.lock"):
        reference,original_stock,assets=prepare(args.model)
        if old.get("qep_package"):
            deployment,variants,v=load_qep_package(old["qep_package"],args.model,original_stock,reference)
            if (v["package_sha256"]!=old.get("qep_package_sha256") or
                    sha_file(original_stock)!=old["assets"]["original_stock"]):
                raise ValueError("QEP experimental assets differ from calibration")
        else:
            deployment=original_stock
            variants,v=prepare_variants(args.model,assets)
        if (sha_file(deployment)!=old["assets"]["deployment"] or v["id"]!=old["variant_id"] or
                {name:sha_file(variants/name) for name in v["assets"]}!=old["assets"]["variants"]):
            raise ValueError("Model or variant asset identity differs from calibration")
        heldout=corpus(args)
        if hashlib.sha256(heldout.encode()).hexdigest()!=source["corpus_sha256"]:
            raise ValueError("Held-out corpus differs from calibration")
        args.cpu_information=inventory()
        if args.cpu_settings.get("numa_node") is not None:
            node=args.cpu_settings["numa_node"]
            args.cpu_information["allowed"]=[i for i in args.cpu_information["allowed"]
                                              if args.cpu_information["topology"][i]["node"]==node]
        args.cpus, preflight=initial_allocation(args,old["affinity"])
        current=identity(args,old["assets"])
        if (current["machine"]!=old["machine"] or current["cpu"]!=old["cpu"] or
                os.uname().nodename!=old["host"] or args.cpus!=old["affinity"] or
                current["prompt_suite_sha256"]!=old["prompt_suite_sha256"]):
            raise ValueError("AOT comparison must run on the calibrated target, mask and prompt suite")
        args.results.mkdir(parents=True,exist_ok=True)
        plan=compiled["memory_plan"]
        result_manifest={"schema":1,"calibration_key":metadata["key"],"native_policy_sha256":sha_file(policy),
                         "binary_sha256":current["binary_sha256"],"driver_sha256":sha_file(Path(__file__)),
                         "native_driver_sha256":sha_file(ROOT/"tools/llm_experiment.py"),
                         "compiled_manifest_sha256":sha_file(BUILD/"compiled_policy.json"),"cpu_mask":args.cpus,
                         "cpu_settings":args.cpu_settings,"windows":windows,"tokens":tokens,"prefix":prefix,
                         "repetitions":args.repetitions,"orders":[order_for(i,args.seed) for i in range(args.repetitions)]}
        mp=args.results/"manifest.json"
        if mp.is_file() and json.loads(mp.read_text())!=result_manifest:
            raise ValueError("Ablation inputs changed; use a fresh directory")
        if not mp.is_file() and any(args.results.iterdir()):
            raise ValueError("Use an empty result directory")
        args.policy_key=hashlib.sha256(json.dumps(result_manifest,sort_keys=True).encode()).hexdigest()
        atomic_json(mp,result_manifest)
        atomic_json(args.results/"cpu-allocation.json", {"preflight":preflight,"inventory":args.cpu_information})
        config=MODELS[args.model]
        base=["--weight-backend","ggml","--native-only",1,"--variant-dir",variants,"--variant-id",v["id"],
              "--ffn-width",config["intermediate"],"--variant-memory-mib",args.variant_memory_mib,
              "--multi-policy",policy,"--multi-policy-key",metadata["native_key"],
              "--combined-error-budget",source["combined_error_budget"],*TRACE_OPTIONS]
        if old.get("selective_repack"):
            base.extend(("--selective-repack",1))
        if old.get("stock_optimized"):
            base.extend(("--stock-optimized",1))
        fit_id=source["split_ids"]["fit"][0]
        warmup=next(r["text"] for r in prompts()["calibration"] if r["id"]==fit_id)
        requests=[request(WARMUP,warmup,"generation-timing",tokens=16),
                  request("wikitext",heldout,f"corpus-{windows}",prefix=prefix,tokens=tokens)]
        sessions, audits, expected=[],{},None
        directory=args.results/"runs"
        for trial, order in enumerate(result_manifest["orders"]):
            for m in order:
                label=f"{trial:02d}-{m}"
                opts=list(TRACE_OPTIONS) if m=="stock" else base+[x for pair in mode_flags(m) for x in pair]
                cs,ops=native(args,directory,label,original_stock if m=="stock" else deployment,
                              "stock" if m=="stock" else "multi-scored",
                              requests,extra=[*opts,"--quiet-projections",1])
                cs,ops,expected=checked_windows(cs,ops,expected,windows,tokens,prefix,True)
                check_treatment(directory/f"{label}.log",m,plan["prunable_weight_families"])
                sessions.append(dict(mode=m,trial=trial,cases=cs))
        for m in MODES[1:]:
            label=f"audit-{m}"
            opts=base+[x for pair in mode_flags(m) for x in pair]
            cs,ops=native(args,directory,label,deployment,"multi-scored",requests,extra=[*opts,"--observe-error",1])
            cs,ops,_=checked_windows(cs,ops,expected,windows,tokens,prefix,False)
            verify_coverage(args,label,cs,ops)
            check_treatment(directory/f"{label}.log",m,plan["prunable_weight_families"])
            errors=[r["joint_error"] for r in ops]
            if not errors or any(not math.isfinite(e) or e<0 for e in errors):
                raise ValueError("Invalid audited error")
            audits[m]={"projections":len(ops),"violations":sum(e>source["combined_error_budget"] for e in errors),
                       "max_local_error":max(errors),"selections":dict(Counter(r["precision"] for r in ops)),
                       "fallbacks":sum(r["fallback"] for r in ops),"timing":timing_metrics(args,cs,ops)}
        result=summarize(args,sessions,audits,plan)
        # Quality bounds are an independent, held-out full-model comparison.
        # Do not substitute the local calibration threshold for PPL.
        quality_file=args.calibration/"quality.json"
        reference=None
        if quality_file.is_file():
            q=json.loads(quality_file.read_text())
            if q.get("window_fingerprints")!={k:list(v) for k,v in expected.items()}:
                raise ValueError("Reference quality evaluated different tokens")
            reference=next((r.get("perplexity") for r in q["rows"] if
                           r["condition"]=="idle" and r["mode"]=="bf16" and r.get("status")=="measured"),None)
        stock_reference=result["metrics"]["stock"]["perplexity"]
        quality_reference=source.get("quality_reference","bf16")
        for m,row in result["metrics"].items():
            delta=row["perplexity"]/reference-1 if reference and reference>0 else None
            limit=source.get("quality_relative_limit")
            row["relative_ppl_increase_vs_bf16"]=delta
            stock_delta=row["perplexity"]/stock_reference-1
            row["relative_ppl_increase_vs_stock"]=stock_delta
            selected_delta=stock_delta if quality_reference=="stock" else delta
            row["quality_bound_met"]=(selected_delta<=limit if limit is not None and selected_delta is not None else None)
            row["peak_memory_bound_met"]=(row["peak_rss_bytes"]<=args.peak_memory_mib*2**20 if args.peak_memory_mib is not None else None)
        result["bf16_reference_perplexity"]=reference
        result["stock_reference_perplexity"]=stock_reference
        result["quality_reference"]=quality_reference
        if old.get("qep_package"):
            result["qep_package_sha256"]=old["qep_package_sha256"]
            result["stock_control"]="original, uncorrected stock Q4; adaptive arms use QEP weights"
        # This is a deployment check of the predeclared AOT-pruned configuration,
        # never a held-out search over arms. An unmet or absent gate recommends stock.
        quality_eligible = (
            result["metrics"]["aot-pruned"]["quality_bound_met"] is True and
            result["metrics"]["aot-pruned"]["resident_variant_memory_ok"] and
            result["metrics"]["aot-pruned"]["peak_memory_bound_met"] is not False and
            audits.get("aot-pruned",{}).get("violations")==0)
        result["aot_pruned_quality_eligible"] = quality_eligible
        # Predeclared research objective: strict quality improvement and
        # near-stock speed; does not weaken the production recommendation.
        if old.get("stock_optimized"):
            speed_ratio = result["comparisons"]["aot-pruned_vs_stock"]["speedup"]
            ppl_delta = result["metrics"]["aot-pruned"]["relative_ppl_increase_vs_stock"]
            result["research_target"] = {"min_stock_throughput_ratio": .90,
                "relative_ppl_change_vs_stock": ppl_delta, "stock_throughput_ratio": speed_ratio,
                "met": bool(quality_eligible and ppl_delta < 0 and speed_ratio >= .90)}

        result["recommended_mode"] = ("aot-pruned" if quality_eligible and
            result["comparisons"]["aot-pruned_vs_stock"]["speedup"] > 1.0 else "stock")
        result["cpu_timing"]="best-effort" if args.cpu_settings["allow_busy"] else "strict"
        atomic_json(args.results/"summary.json",result)
        lines=["# Native framework AOT and weight-residency ablation","",
               "| Mode | Decode tok/s | PPL | RSS MiB | Variant MiB | Audited local violations |",
               "|---|---:|---:|---:|---:|---:|"]
        for m in MODES:
            v=result["metrics"][m]
            viol=audits[m]["violations"] if m in audits else "n/a"
            lines.append(f"| {m} | {v['decode_tokens_per_s']:.3f} | {v['perplexity']:.4f} | "
                         f"{v['peak_rss_bytes']/2**20:.1f} | {v['resident_variant_bytes']/2**20:.1f} | {viol} |")
        if old.get("qep_package"):
            lines.extend(["",result["stock_control"]])
        lines.extend(["",f"Quality reference: {quality_reference}. Predeclared deployment recommendation: {result['recommended_mode']}.",result["caution"],"CPU timing: "+result["cpu_timing"]])
        if "research_target" in result:
            t = result["research_target"]
            lines.append(f"Research target: lower PPL and ≥90% stock throughput with zero audited local violations: "
                         f"{'met' if t['met'] else 'not met'} "
                         f"(PPL change {100*t['relative_ppl_change_vs_stock']:+.2f}%, speed ratio {t['stock_throughput_ratio']:.3f}).")
        (args.results/"summary.md").write_text("\n".join(lines)+"\n")
        print("\n".join(lines))

if __name__=="__main__":
    try:
        run(parse().parse_args())
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.CalledProcessError) as e:
        print(e,file=sys.stderr)
        raise SystemExit(1)
