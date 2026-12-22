#!/usr/bin/env python3
"""Matched stock Q4_K_M decode with extra CPU weight buffers on versus off.

No calibration, adaptive execution, or variant packing is needed. Reuse the
existing VM's CPU monitor and pinned deployment. All comparisons are between
runs of the same binary, model, CPU mask, token windows, and settings.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

from experiment_cpu import cpu_list, initial_allocation, inventory
from llm_assets import BINARY, DEPS, MODELS, ROOT, atomic_json, locked, prepare, sha_file
from llm_experiment import corpus, identity, native, paired_interval, prompts, request
from multi_precision import WARMUP, ppl_measurement, token_fingerprint

MODES = ("repack-on", "repack-off")


def order_for(trial, seed):
    order = list(MODES)
    random.Random(seed).shuffle(order)
    return order if trial % 2 == 0 else list(reversed(order))


def check_cases(cases, operations, windows, tokens, prefix):
    cases = [row for row in cases if row["case"] != WARMUP]
    if operations or len(cases) != windows or {row["case"] for row in cases} != {
            f"wikitext-{i}" for i in range(windows)}:
        raise ValueError("Expected stock graph and exactly the requested WikiText windows")
    if any(row["scored"] != tokens or row["decode_steps"] != tokens or row["prefix"] != prefix or
           not row["token_fingerprint"] or not math.isfinite(row["decode_us"]) or row["decode_us"] <= 0 or
           len(row["steps"]) != tokens or not math.isfinite(row["nll"]) or row["nll"] < 0 or
           any(not math.isfinite(step["decode_us"]) or step["decode_us"] <= 0 for step in row["steps"])
           for row in cases):
        raise ValueError("Invalid token coverage, timing, or scoring")
    return cases


def check_repack_log(log_path, mode):
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    expected = "enabled" if mode == "repack-on" else "disabled"
    if f"NeuroMinds stock repack ablation: {expected}" not in lines:
        raise RuntimeError(f"{log_path}: missing explicit mode marker; rebuild the runner")
    actual = [line for line in lines if "repack: repack tensor " in line]
    if bool(actual) != (mode == "repack-on"):
        raise RuntimeError(f"{log_path}: weight repacking did not match the intended treatment. "
                           "Check backend support before interpreting timings.")
    return len(actual)


def summarize(sessions, seed):
    times, groups = defaultdict(dict), defaultdict(list)
    for session in sessions:
        mode, trial, cases = session["mode"], session["trial"], session["cases"]
        groups[mode].extend(cases)
        for row in cases:
            key = row["case"], trial
            if key in times[mode]:
                raise ValueError("Duplicate timing pair")
            times[mode][key] = row["decode_us"]
    if set(groups) != set(MODES):
        raise ValueError("Both stock repack modes are required")
    summary = {}
    for mode, cases in groups.items():
        token_count = sum(row["decode_steps"] for row in cases)
        durations = [step["decode_us"] for row in cases for step in row["steps"]]
        elapsed = math.fsum(row["decode_us"] for row in cases)
        # Pool NLL over the identical repeated teacher-forced windows.
        summary[mode] = {"decode_tokens_per_s": token_count * 1e6 / elapsed,
                         "mean_decode_ms": elapsed / token_count / 1e3,
                         "p95_decode_ms": sorted(durations)[math.ceil(.95 * len(durations)) - 1] / 1e3,
                         "median_prefill_ms": statistics.median(row["prefill_us"] for row in cases) / 1e3,
                         "peak_rss_mib": max(row["peak_rss_bytes"] for row in cases) / 2**20,
                         "perplexity": ppl_measurement(cases)["perplexity"],
                         "scored_tokens_including_repetitions": int(token_count),
                         "session_rates": [sum(r["decode_steps"] for r in s["cases"]) * 1e6 /
                                           math.fsum(r["decode_us"] for r in s["cases"])
                                           for s in sessions if s["mode"] == mode]}
    ratio, interval = paired_interval(times["repack-on"], times["repack-off"], seed)
    pairs = sorted({trial for _, trial in times["repack-on"]})
    per_pair = [sum(v for (_, t), v in times["repack-off"].items() if t == trial) /
                sum(v for (_, t), v in times["repack-on"].items() if t == trial) for trial in pairs]
    nll_delta = max(abs(row["nll"] - counterpart["nll"])
                    for session in sessions if session["mode"] == "repack-on"
                    for row in session["cases"]
                    for other in sessions if other["mode"] == "repack-off" and other["trial"] == session["trial"]
                    for counterpart in other["cases"] if counterpart["case"] == row["case"])
    return {"modes": summary, "repack_speedup": ratio, "paired_window_bootstrap_95_ci": interval,
            "session_pair_speedups": per_pair, "max_window_nll_difference": nll_delta,
            "interpretation": "Isolates CPU weight-buffer choice in stock execution only. "
                              "Does not establish the isolated adaptive executor cost or prove selective repacking safe."}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="qwen3-0.6b")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--prefix", type=int, default=256)
    p.add_argument("--repetitions", type=int, default=4, help="even number of matched sessions")
    p.add_argument("--seed", type=int, default=4533)
    p.add_argument("--wikitext", type=Path, help="override only with the same held-out corpus")
    p.add_argument("--cpu-list")
    p.add_argument("--allow-busy-cpus", action="store_true", help="best-effort only; default rejects external interference")
    p.add_argument("--cpu-recovery-seconds", type=float, default=600)
    return p


def run(args):
    if not BINARY.is_file():
        raise FileNotFoundError("Patched runner missing; rebuild with bash ./nm llm-build")
    if not 1 <= args.threads <= min(64, len(os.sched_getaffinity(0))) or not (
            args.windows >= 2 and args.tokens >= 4 and args.prefix >= 2 and
            args.context >= 256 and args.prefix + args.tokens <= args.context and
            args.repetitions >= 2 and args.repetitions % 2 == 0 and
            math.isfinite(args.cpu_recovery_seconds) and args.cpu_recovery_seconds >= 0):
        raise ValueError("Invalid CPU, context, corpus window, or repetition setting")
    # Guard the shared runner; use precisely the same monitor thresholds as the main experiment.
    with locked(DEPS / "llm-run.lock"):
        _, deployment, assets = prepare(args.model)
        heldout = corpus(args)
        args.cpu_information = inventory()
        args.cpu_settings = {"samples": 4, "wait_seconds": 120, "max_idle_busy": .20,
                             "max_external": .10, "max_steal": .05, "min_memory_mib": 1024,
                             "bad_intervals": 3, "retries": 2, "interval": .5,
                             "numa_node": None, "allow_busy": args.allow_busy_cpus}
        args.results.mkdir(parents=True, exist_ok=True)
        manifest_path = args.results / "manifest.json"
        previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
        if previous is None and any(args.results.iterdir()):
            raise ValueError("Use an empty results directory for a new ablation")
        requested = cpu_list(args.cpu_list) if args.cpu_list else None
        if previous:
            frozen = previous["identity"]["affinity"]
            if requested is not None and requested != frozen:
                raise ValueError("CPU list differs from the frozen experiment")
            requested = frozen
        args.cpus, preflight = initial_allocation(args, requested)
        identification = identity(args, assets)
        identification["affinity"] = args.cpus
        manifest = {"schema": 1, "identity": identification, "model_sha256": sha_file(deployment),
                    "dataset_sha256": hashlib.sha256(heldout.encode()).hexdigest(),
                    "driver_sha256": sha_file(Path(__file__)), "native_driver_sha256": sha_file(ROOT / "tools/llm_experiment.py"),
                    "cpu_settings": args.cpu_settings, "seed": args.seed, "prefix": args.prefix,
                    "windows": args.windows, "tokens": args.tokens, "repetitions": args.repetitions,
                    "orders": [order_for(i, args.seed) for i in range(args.repetitions)]}
        if previous is not None and previous != manifest:
            raise ValueError("Ablation inputs changed. Use a new results directory.")
        args.policy_key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        atomic_json(manifest_path, manifest)
        atomic_json(args.results / "cpu-allocation.json", {"cpus": args.cpus,
                                                           "inventory": args.cpu_information, "preflight": preflight})
        # Warm up each arm of each pair, then evaluate identical teacher-forced windows.
        warmup = prompts()["calibration"][0]["text"]
        requests = [request(WARMUP, warmup, "generation-timing", tokens=16),
                    request("wikitext", heldout, f"corpus-{args.windows}", prefix=args.prefix, tokens=args.tokens)]
        directory = args.results / "runs"
        expected = None
        sessions = []
        for trial, order in enumerate(manifest["orders"]):
            for mode in order:
                label = f"{trial:02d}-{mode}"
                cases, ops = native(args, directory, label, deployment, "stock", requests,
                                    extra=("--stock-repack", int(mode == "repack-on"), "--quiet-projections", 1, "--detailed-trace", 1))
                cases = check_cases(cases, ops, args.windows, args.tokens, args.prefix)
                fingerprint = token_fingerprint(cases)
                if expected is not None and expected != fingerprint:
                    raise ValueError("Compared runs evaluated different token windows")
                expected = fingerprint
                repacked = check_repack_log(directory / f"{label}.log", mode)
                sessions.append({"trial": trial, "mode": mode, "repacked_tensor_log_count": repacked, "cases": cases})
        report = summarize(sessions, args.seed)
        report.update(cpu_timing="best-effort" if args.allow_busy_cpus else "strict",
                      paired_sessions=args.repetitions, unique_scored_tokens=args.windows * args.tokens,
                      model_sha256=manifest["model_sha256"], binary_sha256=identification["binary_sha256"],
                      model_token_fingerprints=expected,
                      repacked_tensor_log_counts=[{"trial": s["trial"], "mode": s["mode"],
                                                   "count": s["repacked_tensor_log_count"]} for s in sessions])
        atomic_json(args.results / "repack-ablation.json", report)
        atomic_json(args.results / "sessions.json", sessions)
        lines = ["# Stock CPU repacking ablation", "", f"CPU timing: {report['cpu_timing']}.",
                 f"Paired sessions: {args.repetitions}; unique teacher-forced tokens: {report['unique_scored_tokens']}.", "",
                 "| Mode | Decode tok/s | P95 ms | RSS MiB | PPL |", "|---|---:|---:|---:|---:|"]
        for mode in MODES:
            row = report["modes"][mode]
            lines.append(f"| {mode} | {row['decode_tokens_per_s']:.3f} | {row['p95_decode_ms']:.3f} | "
                         f"{row['peak_rss_mib']:.1f} | {row['perplexity']:.5f} |")
        interval = report["paired_window_bootstrap_95_ci"]
        lines += ["", f"Repacking speedup: {report['repack_speedup']:.3f}x "
                  f"(paired-window bootstrap 95% interval {interval[0]:.3f}–{interval[1]:.3f}x; "
                  "only corpus windows are resampled).", "", report["interpretation"]]
        (args.results / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    try:
        run(parser().parse_args())
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
