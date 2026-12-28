#!/usr/bin/env python3
"""Short quiet fixed-precision sweep using complete stock CPU MUL_MAT dispatch.

The stock control and all six forced treatments keep the same stock Q4
prefill and identical non-adaptive tensors. Only gate/up decode precision
changes. This does not fit a new policy, compile, or audit local error.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from experiment_cpu import initial_allocation, inventory, cpu_list
from llm_assets import BINARY, DEPS, MODELS, ROOT, atomic_json, locked, prepare, prepare_variants, sha_file
from llm_experiment import (STOCK_EXECUTOR_ABI, corpus, identity, native, paired_interval, prompts,
                            request, verify_stock_optimized_log)
from multi_precision import (NATIVE_ONLY, WARMUP, PROFILES, batch, prompt_splits,
                             timing_metrics, token_fingerprint, without_warmup)
from framework_ablation import checked_windows
from quality_parity import order_for
from repack_ablation import check_repack_log
from qep_assets import load_qep_package

MODES = ("stock", *NATIVE_ONLY)


def summarize(args, sessions):
    grouped, times = defaultdict(list), defaultdict(dict)
    for s in sessions:
        mode, trial, cases = s["mode"], s["trial"], s["cases"]
        for case in cases:
            key = case["case"], trial
            if key in times[mode]:
                raise ValueError("Duplicate paired window")
            times[mode][key] = case["decode_us"]
        grouped[mode].extend(cases)
    metrics = {mode: timing_metrics(args, grouped[mode], []) for mode in getattr(args,"sweep_modes",MODES)}
    reference = metrics["stock"]
    for mode in metrics:
        row = metrics[mode]
        row["relative_ppl_change"] = row["perplexity"] / reference["perplexity"] - 1
        ratio, ci = paired_interval(times[mode], times["stock"], args.seed)
        row["throughput_ratio"] = ratio
        row["paired_window_95_ci"] = ci
    return metrics


def validation_requests(args):
    """Match the quick adaptive quality gate exactly; no WikiText sampling."""
    profile = PROFILES["quick"]
    splits = prompt_splits(profile, args.seed)
    rows = splits["validation"]
    tokens = profile["calibration_tokens"]
    requests = batch(rows, tokens, "idle", warmup=splits["fit"][0], warmup_tokens=16)
    return requests, [row["id"] for row in rows], tokens


def checked_validation(cases, ops, expected, ids, tokens):
    cases, ops = without_warmup((cases, ops))
    fingerprint = token_fingerprint(cases)
    if (len(cases) != len(ids) or set(fingerprint) != set(ids) or ops or
            any(r["scored"] != tokens or r["decode_steps"] != tokens or
                not r["token_fingerprint"] for r in cases)):
        raise ValueError("Incomplete or inconsistent validation prompt coverage")
    if expected is not None and fingerprint != expected:
        raise ValueError("Compared runs evaluated different validation tokens")
    return cases, ops, fingerprint


def run(args):
    if (args.windows < 3 or args.tokens < 4 or args.prefix < 2 or args.prefix + args.tokens > args.context
            or args.repetitions < 2 or not 1 <= args.threads <= min(64, len(os.sched_getaffinity(0)))
            or not math.isfinite(args.cpu_recovery_seconds) or args.cpu_recovery_seconds < 0):
        raise ValueError("Invalid sweep settings")
    if not MODELS[args.model].get("all_layers"):
        raise ValueError("Stock executor sweep requires an all-layer model")
    if not BINARY.is_file():
        raise FileNotFoundError("Run bash ./nm llm-build before the sweep")
    with locked(DEPS / "llm-run.lock"):
        reference, original_stock, assets = prepare(args.model)
        qep = None
        if args.qep_package:
            deployment, variants, variant = load_qep_package(args.qep_package,args.model,original_stock,reference)
            qep = variant["package_sha256"]
            args.sweep_modes = ("stock","qep-stock",*NATIVE_ONLY)
        else:
            deployment = original_stock
            variants, variant = prepare_variants(args.model, assets)
            args.sweep_modes = MODES
        if args.validation_prompts:
            if args.wikitext is not None:
                raise ValueError("Validation-prompt sweep cannot take a WikiText override")
            req, validation_ids, tokens = validation_requests(args)
            windows, prefix = len(validation_ids), None
            text = json.dumps(req, sort_keys=True, ensure_ascii=False)
            corpus_source = "Independent quick calibration-validation prompts (diagnostic)"
        else:
            text = corpus(args)
            windows, tokens, prefix = args.windows, args.tokens, args.prefix
            validation_ids = None
            corpus_source = "WikiText-2 raw test" if args.wikitext is None else "user-provided corpus"
            req = [request(WARMUP, prompts()["calibration"][0]["text"], "generation-timing", tokens=16),
                   request("wikitext", text, f"corpus-{windows}", prefix=prefix, tokens=tokens)]
        if qep and hashlib.sha256(text.encode()).hexdigest()==variant["manifest"]["calibration_sha256"]:
            raise ValueError("QEP fitting corpus cannot be used for evaluation")
        args.variant_memory_mib = 1536
        args.cpu_information = inventory()
        args.cpu_settings = dict(samples=4, wait_seconds=120, max_idle_busy=.20, max_external=.10,
                                 max_steal=.05, min_memory_mib=1024, bad_intervals=3, retries=2,
                                 interval=.5, numa_node=None, allow_busy=False)
        args.results.mkdir(parents=True, exist_ok=True)
        mp = args.results / "manifest.json"
        previous = json.loads(mp.read_text()) if mp.is_file() else None
        if previous is None and any(args.results.iterdir()):
            raise ValueError("Use an empty results directory")
        requested = cpu_list(args.cpu_list) if args.cpu_list else None
        if previous:
            frozen = previous["identity"]["affinity"]
            if requested is not None and requested != frozen:
                raise ValueError("CPU list differs from frozen sweep")
            requested = frozen
        args.cpus, preflight = initial_allocation(args, requested)
        ident = identity(args, assets)
        ident["affinity"] = args.cpus
        ident["host"] = os.uname().nodename
        manifest = dict(schema=1, stock_executor=STOCK_EXECUTOR_ABI, identity=ident,
                        model_sha256=sha_file(deployment), original_stock_sha256=sha_file(original_stock),
                        qep_package_sha256=qep, variant_id=variant["id"],
                        variant_hashes={n: sha_file(variants/n) for n in variant["assets"]},
                        dataset_sha256=hashlib.sha256(text.encode()).hexdigest(),
                        driver_sha256=sha_file(Path(__file__)),
                        native_driver_sha256=sha_file(ROOT/"tools/llm_experiment.py"),
                        cpu_settings=args.cpu_settings, variant_memory_mib=args.variant_memory_mib,
                        corpus_source=corpus_source, validation_ids=validation_ids,
                        windows=windows, tokens=tokens,
                        prefix=prefix, repetitions=args.repetitions, seed=args.seed,
                        orders=[order_for(i, args.seed, args.sweep_modes) for i in range(args.repetitions)])
        if previous is not None and previous != manifest:
            raise ValueError("Sweep identity changed; choose a fresh directory")
        args.policy_key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        atomic_json(mp, manifest)
        atomic_json(args.results/"cpu-allocation.json", dict(preflight=preflight, inventory=args.cpu_information))
        sessions, expected = [], None
        directory = args.results / "runs"
        for r, order in enumerate(manifest["orders"]):
            for mode in order:
                label = f"{r:02d}-{mode}"
                flags = ["--detailed-trace", 1, "--quiet-projections", 1]
                is_stock=mode in ("stock","qep-stock")
                target=original_stock if mode=="stock" else deployment
                if is_stock:
                    flags += ["--stock-repack", 1]
                else:
                    flags += ["--native-only", 1, "--weight-backend", "ggml", "--variant-dir", variants,
                              "--variant-id", variant["id"], "--ffn-width", MODELS[args.model]["intermediate"],
                              "--variant-memory-mib", args.variant_memory_mib, "--precision", mode, "--stock-optimized", 1]
                cases, ops = native(args, directory, label, target, "stock" if is_stock else "multi-forced",
                                    req, extra=flags)
                if validation_ids is not None:
                    cases, _, expected = checked_validation(cases, ops, expected, validation_ids, tokens)
                else:
                    cases, _, expected = checked_windows(cases, ops, expected, windows, tokens, prefix, True)
                log = directory / f"{label}.log"
                if is_stock:
                    check_repack_log(log, "repack-on")
                else:
                    verify_stock_optimized_log(log, MODELS[args.model]["projections"], mode)
                sessions.append(dict(mode=mode, trial=r, cases=cases))
        metrics = summarize(args, sessions)
        caution = ("Fixed gate/up decode treatments, not adaptive policy performance or full-model "
                   "W2/W3/W4/W6/W8/FP32 quantization. " +
                   ("Original stock uses untouched Q4; QEP arms use corrected Q4 gate/up prefill. "
                    "qep-stock isolates the offline QEP weight change from adaptation. " if qep
                    else "All arms retain stock Q4 prefill. ") +
                   "Quiet timings only; local error eligibility is not assessed. " +
                   ("These exact calibration-validation prompts are for diagnosis and policy selection, "
                    "not held-out confirmation. " if args.validation_prompts else
                    "The quick corpus is diagnostic, not independent confirmation after tuning."))
        atomic_json(args.results/"summary.json", dict(metrics=metrics, manifest=manifest,
                                                      token_fingerprints=expected, caution=caution))
        lines = ["# Fixed precision stock executor sweep", "",
                 f"{args.model}, {args.threads} threads, {windows*tokens} unique scored tokens, "
                 f"{args.repetitions} repetitions.", f"Workload: {corpus_source}.", "",
                 "| Decode gate/up precision | PPL ↓ | tok/s ↑ | Stock throughput % | RSS MiB ↓ |",
                 "|---|---:|---:|---:|---:|"]
        for mode, row in metrics.items():
            lines.append(f"| {mode} | {row['perplexity']:.6f} | {row['decode_tokens_per_s']:.3f} | "
                         f"{100*row['throughput_ratio']:.2f}% | {row['peak_rss_bytes']/2**20:.1f} |")
        lines += ["", caution]
        (args.results/"summary.md").write_text("\n".join(lines)+"\n")
        print("\n".join(lines))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="qwen3-0.6b")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--threads", type=int, default=min(8,len(os.sched_getaffinity(0))))
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--prefix", type=int, default=256)
    p.add_argument("--repetitions", type=int, default=2)
    p.add_argument("--seed", type=int, default=4533)
    p.add_argument("--wikitext", type=Path)
    p.add_argument("--validation-prompts", action="store_true",
                   help="Use the exact quick adaptive calibration-validation prompts (8 tokens each), not WikiText")
    p.add_argument("--qep-package",type=Path,help="Evaluate original stock plus a verified QEP weight package")
    p.add_argument("--cpu-list")
    p.add_argument("--cpu-recovery-seconds", type=float, default=600)
    return p


if __name__ == "__main__":
    try:
        run(parser().parse_args())
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
