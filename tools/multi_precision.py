#!/usr/bin/env python3
"""Prepare, calibrate and benchmark the multi-precision FFN executor."""

import argparse
from array import array
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from cpu_preflight import main as cpu_preflight, report as report_hardware, verify_hardware

# System Python can run the preflight before it can import the experiment.
if __name__ == "__main__":
    if sys.argv[1:] == ["check-cpu"]:
        raise SystemExit(cpu_preflight())
    if sys.version_info < (3, 11):
        raise SystemExit("Experiments need Python 3.11 or later. Run bash scripts/setup_toolchain.sh, then use bash ./nm.")

from llm_assets import BINARY, BUILD, DEPS, MODELS, ROOT, WEIGHT_VARIANTS, atomic_json, locked, log, prepare, prepare_fp32, prepare_variants, sha_file
from experiment_cpu import cpu_list, initial_allocation, inventory
from llm_experiment import STOCK_EXECUTOR_ABI, atomic_tsv, corpus, group_ops, identity, native, paired_interval, prompts, request
from scored import fit
from qep_assets import load_qep_package

PROFILES = {
    "quick": {"calibration_prompts": 4, "validation_prompts": 4, "evaluation_prompts": 3, "calibration_tokens": 8,
              "decode_tokens": 8, "transition_tokens": 32, "quality_windows": 4, "quality_tokens": 16,
              "repetitions": 2, "conditions": ["idle"]},
    "full": {"calibration_prompts": 36, "validation_prompts": 27, "evaluation_prompts": 45, "calibration_tokens": 24,
             "decode_tokens": 32, "transition_tokens": 128, "quality_windows": 32, "quality_tokens": 128,
             "repetitions": 5, "conditions": ["idle"]},
}
KS = (1, 5, 10, 12, 14, 16, 18, 20, 25, 30, 40, 80, 160)
FEATURES = ("peak_rms", "a8_residual")
STRESSES = ("clean", "spike", "mixed")
FULL_MODEL_BASELINES = ("bf16", "fp32")
MIN_SAMPLES = 16
REFERENCE = "wfp32-afp32"
NATIVE_ONLY = (REFERENCE, "w8-a8", "w4-a8", "w3-a8", "w6-a8", "w2-a8")
ERRORS = ("weight_error", "activation_error", "joint_error")
# Stock F32 MUL_MAT uses its own SIMD accumulation order, while the audit
# independently evaluates the original F32 weights with the MLIR dot kernel.
# Allow only a small relative L2 arithmetic discrepancy (0.01%), not any
# weight/activation quantization error. The measured joint error is retained.
STOCK_FP32_ROUNDOFF_LIMIT = 1e-4
WARMUP = "discarded-warmup"
MIB = 1024 ** 2
TRACE_OPTIONS = ("--detailed-trace", 1, "--transition-phases", 4)


class Progress:
    def __init__(self, label, total):
        self.label, self.total = label, total
        self.started = time.monotonic()
        self.done = self.measured = 0
        self.run_seconds = 0

    def run(self, args, directory, label, *parameters, **options):
        output = directory / f"{label}.tsv"
        before = output.stat().st_mtime_ns if output.is_file() else None
        start = time.monotonic()
        result = native(args, directory, label, *parameters, **options)
        self.done += 1
        cached = before == output.stat().st_mtime_ns
        if not cached:
            self.measured += 1
            self.run_seconds += time.monotonic() - start
        remaining = self.total - self.done
        eta = f", ETA {remaining * self.run_seconds / self.measured / 60:.1f} min" if remaining and self.measured else ""
        elapsed = (time.monotonic() - self.started) / 60
        log(f"{self.label} {self.done}/{self.total}{' (cached)' if cached else ''}, elapsed {elapsed:.1f} min{eta}")
        return result


def weight_layouts():
    result = {}
    for line in subprocess.check_output([BINARY, "--weight-layouts"], text=True).splitlines():
        name, ggml_type, block_size, block_bytes = line.split("\t")
        result[name] = (ggml_type, int(block_size), int(block_bytes))
    if set(result) != {*WEIGHT_VARIANTS, "w4"}:
        raise ValueError("Invalid native weight layout registry")
    return result


def weight_memory(config, layouts):
    projections = 2 * len(config["projections"])
    weights = {}
    for name, (ggml_type, block_size, block_bytes) in layouts.items():
        if config["hidden"] % block_size:
            raise ValueError(f"Hidden size is incompatible with {ggml_type}")
        matrix_bytes = config["hidden"] // block_size * block_bytes * config["intermediate"]
        weights[name] = {"type": ggml_type, "matrix_bytes": matrix_bytes,
                         "payload_bytes": matrix_bytes * projections, "additional": name != "w4"}
    fp32 = weights["wfp32"]
    return {"projections": projections, "formats": weights,
            "additional_payload_bytes": sum(item["payload_bytes"] for item in weights.values() if item["additional"]),
            "packing_peak_tensor_payload_bytes": fp32["payload_bytes"] + fp32["matrix_bytes"],
            "export_peak_temporary_payload_bytes": 2 * fp32["payload_bytes"]}


def anyprec_memory(config):
    width, rows = config["hidden"], config["intermediate"]
    if width % 32:
        raise ValueError("AnyPrecision requires input widths divisible by 32")
    # One byte of plane data per weight plus all six per-row FP16 tables.
    table_bytes = sum(2 * (1 << bits) for bits in range(3, 9))
    memory = weight_memory(config, {"wfp32": ("f32", 1, 4), "parent": ("snu-w3-w8", width, width + table_bytes)})
    memory["prefix_bytes_per_matrix"] = {
        f"w{bits}": rows * (bits * width // 8 + 2 * (1 << bits)) for bits in range(3, 9)}
    # The offline CPU model and gradients are measured by GNU time when available.
    memory["packing_peak_tensor_payload_bytes"] = None
    memory["export_peak_temporary_payload_bytes"] = None
    return memory


def configurations(backend="ggml", native_only=False):
    if native_only and backend != "ggml":
        raise ValueError("--native-only requires --weight-backend ggml")
    flags = ["--native-only", "1"] if native_only else []
    rows = subprocess.check_output([BINARY, "--list-precisions", "--weight-backend", backend, *flags],
                                   text=True).splitlines()
    fields = ("weight_format", "activation_representation", "arithmetic")
    result = {}
    for row in rows:
        name, *description = row.split("\t")
        if name in result or len(description) != len(fields):
            raise ValueError("Invalid native precision registry")
        result[name] = dict(zip(fields, description))
    if native_only:
        if tuple(result) != NATIVE_ONLY or any(result[name]["arithmetic"] != "GGML integer dot"
                                               for name in NATIVE_ONLY[1:]):
            raise ValueError("Invalid native-only precision registry or executor")
        return result
    if len(result) != (29 if backend == "anyprec" else 21) or REFERENCE not in result:
        raise ValueError(f"Incomplete native precision registry for {backend}")
    return result


def selected_prompts(split, count):
    by_category = defaultdict(list)
    for row in prompts()[split]:
        by_category[row["category"]].append(row)
    ordered = [group[i] for i in range(max(map(len, by_category.values())))
               for _, group in sorted(by_category.items()) if i < len(group)]
    return ordered[:count]


def prompt_splits(profile, seed):
    data = prompts()
    groups = defaultdict(list)
    for row in data["calibration"]:
        groups[row["category"]].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        group.sort(key=lambda row: row["id"])
        rng.shuffle(group)
    ordered = [group[i] for i in range(max(map(len, groups.values())))
               for _, group in sorted(groups.items()) if i < len(group)]
    count = profile["calibration_prompts"]
    splits = {"fit": ordered[:count], "validation": ordered[count:count + profile["validation_prompts"]],
              "evaluation": selected_prompts("evaluation", profile["evaluation_prompts"])}
    if [len(rows) for rows in splits.values()] != [count, profile["validation_prompts"], profile["evaluation_prompts"]]:
        raise ValueError("Prompt suite cannot supply the requested splits")
    all_rows = [row for rows in splits.values() for row in rows]
    for field in ("id", "text"):
        if len({row[field].strip() for row in all_rows}) != len(all_rows):
            raise ValueError(f"Duplicate prompt {field} in experiment splits")
    return splits


def batch(rows, tokens, condition, warmup=None, warmup_tokens=16):
    # Keep dynamic teacher forcing reproducible even for short prompts.
    repeats = math.ceil((tokens + 2) / 24)
    requests = [request(row["id"], "\n\n".join([row["text"]] * repeats), condition=condition, tokens=tokens)
                for row in rows]
    if warmup is not None:
        requests.insert(0, request(WARMUP, warmup["text"], task="generation-timing",
                                   condition=condition, tokens=warmup_tokens))
    return requests


def without_warmup(result):
    return tuple([row for row in rows if row["case"] != WARMUP] for rows in result)


def policy_point(errors, timing, feature="peak_rms", q8k_layout=False, stock_executor=False):
    distinct = {(row["case"], row["token"]) for row in errors}
    if len(distinct) < MIN_SAMPLES or not timing:
        return None
    for row in errors:
        if any(not math.isfinite(row[key]) or row[key] < 0 for key in (feature, *ERRORS)):
            raise ValueError("Invalid numerical calibration observation")
    models = {key: fit([(r[feature], r[key]) for r in errors]) for key in ERRORS}
    slope, intercept = models["joint_error"]
    margin = max(0.0, max(r["joint_error"] - max(0.0, slope * r[feature] + intercept) for r in errors))
    peaks = [row[feature] for row in errors]
    # Probes measure Q8_K packing once, in the residual calculation. A peak/RMS
    # policy pays it in preparation; a residual policy already pays it as inspection.
    if stock_executor:
        # Stock dispatch includes its own activation packing and worker
        # scheduling. Numerical audit copies and residual quantization must
        # not be charged again as projection preparation. The latter is
        # still included in inspection for actual residual-based policies.
        preparations = [0.0 for _ in timing]
        cost = statistics.median(row["projection_wall_us"] for row in timing)
    else:
        preparations = [2 * (row["prepare_us"] + (row["residual_quant_us"]
                              if q8k_layout and feature == "peak_rms" else 0)) for row in timing]
        cost = statistics.median(row["kernel_us"] + row["dispatch_us"] + prep for row, prep in zip(timing, preparations))
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError("Invalid projection calibration timing")
    inspection = statistics.median(max(0, r.get("decision_us", 0) -
                                         (r.get("residual_us", 0) if feature == "peak_rms" else 0))
                                   for r in timing)
    fallback_inspection = statistics.median(max(0, r.get("decision_us", 0) - r.get("feature_us", 0)
                                                   - r.get("score_scan_us", 0)) for r in timing)
    return {"samples": len(distinct), "low": min(peaks), "high": max(peaks), "models": models,
            "margin": margin, "cost_us": cost, "prepare_us": statistics.median(preparations),
            "inspection_us": inspection, "fallback_inspection_us": min(inspection, fallback_inspection)}


def policy_text(key, points, k, feature, budget, backend="ggml", native_only=False):
    if native_only and backend != "ggml":
        raise ValueError("Native-only policy requires GGML")
    schema = ("nm-multi-v3-ggml-dot" if native_only else
              "nm-multi-v3-anyprec" if backend == "anyprec" else "nm-multi-v3")
    lines = [f"{schema} {key} {k} {feature} {budget}"]
    for point in points:
        values = [point[k] for k in ("layer", "projection", "precision", "hardware", "samples", "low", "high")]
        for error in ERRORS:
            values.extend(point["models"][error])
        values.extend(point[field] for field in ("margin", "cost_us", "inspection_us", "prepare_us", "fallback_inspection_us"))
        lines.append(" ".join(map(str, values)))
    return "\n".join(lines) + "\n"


def validate():
    verify_hardware()
    subprocess.run([BINARY, "--check-cpu"], check=True)
    subprocess.run([sys.executable, ROOT / "tests/test_llm_native.py", BUILD], check=True)


def experiment_key(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def check_idle_source(previous, current):
    """Only raw idle probes from the known two-condition workflow are compatible."""
    change = json.loads((ROOT / "configs/idle-probe-compat.json").read_text(encoding="utf-8"))
    old = previous["identity"]
    original = old["workflow_sha256"]
    expected = {**previous,
                "profile_settings": {**previous["profile_settings"], "conditions": ["idle"]},
                "identity": {**old, "workflow_sha256": {**original, **change["after"]},
                             "git_head": current["identity"]["git_head"]}}
    if (old["git_head"] != change["from_commit"] or
            previous["profile_settings"]["conditions"] != ["idle", "contended"] or
            any(original.get(name) != digest for name, digest in change["before"].items()) or
            current != expected):
        raise ValueError("Incompatible idle probe source. Start a separate run without --reuse-idle-from.")


def import_idle_probes(args, previous):
    source_key = experiment_key(previous)
    imported = []
    for phase in ("correctness", "calibration"):
        target = args.results / phase
        target.mkdir(exist_ok=True)
        for precision in args.configurations:
            labels = ([precision] if phase == "correctness" else
                      [f"{stage}-{precision}-idle-{stress}" for stage in ("fit", "validation") for stress in STRESSES])
            for label in labels:
                source = args.reuse_idle_from / phase
                trace, cpu, metadata = (source / f"{label}{suffix}" for suffix in (".tsv", "-cpu.json", ".json"))
                if (target / metadata.name).exists() or not all(p.is_file() for p in (trace, cpu, metadata)):
                    continue
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                activity = json.loads(cpu.read_text(encoding="utf-8"))
                if (saved.get("mode") != "multi-probe" or saved.get("experiment") != source_key or
                        saved.get("cpus") != args.cpus or activity.get("cpus") != args.cpus or
                        not activity.get("attempts") or not activity["attempts"][-1].get("accepted") or
                        saved.get("trace_sha256") != sha_file(trace)):
                    continue
                # native() also verifies the exact request, stress, model and options
                # against the new invocation before consuming the cached measurement.
                shutil.copyfile(trace, target / trace.name)
                shutil.copyfile(cpu, target / cpu.name)
                atomic_json(target / metadata.name, {**saved, "experiment": args.policy_key})
                imported.append(f"{phase}/{label}")
    if imported:
        atomic_json(args.results / "idle-import.json", {"source": str(args.reuse_idle_from),
                    "source_experiment": source_key, "probes": imported})
    count = sum(label.startswith("calibration/") for label in imported)
    log(f"Imported {count} idle calibration and {len(imported) - count} correctness probes. "
        "Verifying requests before reuse.")


def initialize(args):
    hardware = verify_hardware()
    config = MODELS[args.model]
    args.splits = prompt_splits(PROFILES[args.profile], args.seed)
    anyprec = None
    if args.weight_backend == "anyprec":
        anyprec = {"seed": args.seed, "threads": args.threads,
                   "ids": [row["id"] for row in args.splits["fit"]],
                   "texts": [row["text"] for row in args.splits["fit"]]}
        memory = anyprec_memory(config)
    else:
        memory = weight_memory(config, weight_layouts())
    args.configurations = configurations(args.weight_backend, args.native_only)
    if args.command == "force" and args.precision not in args.configurations:
        raise ValueError(f"Unknown precision for {args.weight_backend}: {args.precision}")
    if (config.get("all_layers") and args.command in ("validate-model", "calibrate", "quick", "full", "benchmark") and
            memory["additional_payload_bytes"] > args.variant_memory_mib * MIB):
        needed = math.ceil(memory["additional_payload_bytes"] / MIB)
        raise ValueError(f"All-layer benchmarking needs a variant budget of at least {needed} MiB")
    args.reference, args.stock_deployment, deployment = prepare(args.model)
    args.fp32, baseline = prepare_fp32(args.model, args.reference, deployment)
    qep = getattr(args,"qep_package",None)
    if qep:
        args.deployment,args.variants,variants=load_qep_package(qep,args.model,args.stock_deployment,args.reference)
    else:
        args.deployment=args.stock_deployment
        args.variants, variants = prepare_variants(args.model, deployment, measure_preparation=args.measure_preparation,
                                                   anyprec=anyprec)
    args.variant_id = variants["id"]
    memory["variant_file_bytes"] = sum(item["bytes"] for item in variants["assets"].values())
    memory["packing_peak_staging_payload_bytes"] = (memory["formats"]["wfp32"]["payload_bytes"] +
                                                  memory["variant_file_bytes"])
    if anyprec is not None:
        memory["packing_peak_staging_payload_bytes"] = None
    for filename, item in variants["assets"].items():
        if item["bytes"] < memory["formats"][Path(filename).stem]["payload_bytes"]:
            raise ValueError(f"Packed variant {filename} is smaller than its calculated tensor payload")
    memory["model_file_bytes"] = {path.name: path.stat().st_size for path in (args.reference, args.fp32, args.deployment)}
    memory["baseline_validation"] = baseline
    if qep:
        memory["model_file_bytes"]["original-stock-control.gguf"] = args.stock_deployment.stat().st_size
    memory["model_related_file_bytes"] = (sum(memory["model_file_bytes"].values()) + memory["variant_file_bytes"])
    memory["checkpoint_shard_bytes"] = deployment.get("checkpoint_shard_bytes")
    if memory["checkpoint_shard_bytes"] is not None:
        memory["model_related_file_bytes"] += memory["checkpoint_shard_bytes"]
    memory["offline_preparation_peak_rss_bytes"] = variants.get("offline_preparation_peak_rss_bytes")
    if args.command == "prepare":
        print(args.variants)
        print(json.dumps(memory, indent=2))
        return
    manifest_path = args.results / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    if args.results.is_dir() and previous is None and any(args.results.iterdir()):
        raise ValueError("Results directory already contains files. Use a new --results directory.")
    if previous and previous.get("cpu_settings", {}).get("allow_busy", False) != args.allow_busy_cpus:
        raise ValueError("CPU contention policy differs from this run. Use a new --results directory.")
    args.cpu_information = inventory()
    if args.numa_node is not None:
        if not shutil.which("numactl"):
            raise RuntimeError("--numa-node requires numactl on the VM")
        node = args.numa_node
        cpus = args.cpu_information
        if not cpus["mems_allowed"] or node not in cpu_list(cpus["mems_allowed"]):
            raise ValueError(f"NUMA node {node} is outside the allowed memory mask")
        cpus["allowed"] = [cpu for cpu in cpus["allowed"] if cpus["topology"][cpu]["node"] == node]
        if len(cpus["allowed"]) < args.threads:
            raise ValueError(f"NUMA node {node} has fewer than {args.threads} allowed CPUs")
    source = None
    if args.reuse_idle_from is not None and previous is None:
        source = json.loads((args.reuse_idle_from / "manifest.json").read_text(encoding="utf-8"))
    requested = cpu_list(args.cpu_list) if args.cpu_list else None
    if previous or source:
        saved_cpus = (previous or source)["identity"]["affinity"]
        if requested is not None and requested != saved_cpus:
            raise ValueError("CPU override differs from the frozen allocation. Use a new --results directory.")
        requested = saved_cpus
    args.cpus, preflight = initial_allocation(args, requested)
    if args.allow_busy_cpus:
        log(f"Best-effort CPU timing on CPUs {', '.join(map(str, args.cpus))}. External load will be recorded.")
    args.corpus = corpus(args)
    if qep and hashlib.sha256(args.corpus.encode()).hexdigest()==variants["manifest"]["calibration_sha256"]:
        raise ValueError("QEP fitting corpus cannot be used for held-out evaluation")
    runtime = identity(args, {"deployment": sha_file(args.deployment) if qep else deployment["assets"]["deployment-q4.gguf"]["sha256"],
                              "original_stock": sha_file(args.stock_deployment) if qep else None,
                              "reference": deployment["assets"]["reference-bf16.gguf"]["sha256"],
                              "full_model_fp32": baseline["sha256"],
                              "variants": {name: info["sha256"] for name, info in variants["assets"].items()}})
    workflow_sources = [Path(__file__), *(ROOT / "tools" / name for name in
                         ("llm_assets.py", "anyprec_export.py", "llm_experiment.py", "scored.py", "experiment_cpu.py", "multi_reporting.py",
                          "cpu_preflight.py", "qep_assets.py")),
                        *(path for path in (ROOT / "llm").iterdir() if path.is_file())]
    runtime.update(host=os.uname().nodename, kernel=os.uname().release, variant_id=args.variant_id,
                   affinity=args.cpus, weight_backend=args.weight_backend, policy_schema=3,
                   precision_profile="ggml-dot" if args.native_only else "all",
                   selective_repack=getattr(args,"selective_repack",False), stock_optimized=getattr(args,"stock_optimized",False),
                   stock_executor=STOCK_EXECUTOR_ABI if getattr(args,"stock_optimized",False) else None,
                   qep_package=str(Path(qep).resolve()) if qep else None,
                   qep_package_sha256=variants.get("package_sha256") if qep else None, mems_allowed=args.cpu_information["mems_allowed"],
                   cpu_topology={str(cpu): args.cpu_information["topology"][cpu] for cpu in args.cpus},
                   git_head=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
                   workflow_sha256={path.name: sha_file(path) for path in workflow_sources})
    args.manifest = {"identity": runtime, "profile": args.profile, "profile_settings": args.profile_settings,
                     "combined_error_budget": args.combined_error_budget, "candidate_k": list(KS),
                     "predictors": list(FEATURES), "validation_finalists": args.validation_finalists,
                     "variant_memory_mib": args.variant_memory_mib, "peak_memory_mib": args.peak_memory_mib,
                     "quality_relative_limit": args.max_relative_perplexity_increase,
                     "quality_reference": args.quality_reference,
                     "corpus_sha256": hashlib.sha256(args.corpus.encode()).hexdigest(),
                     "corpus_source": "WikiText-2 raw test" if args.wikitext is None else "user-provided held-out corpus",
                     "quality_prefix": args.quality_prefix, "split_ids": {key: [r["id"] for r in rows]
                                                                       for key, rows in args.splits.items()},
                     "cpu_settings": args.cpu_settings, "min_phase_seconds": args.min_phase_seconds,
                     "seed": args.seed}
    if previous is not None and previous != args.manifest:
        raise ValueError("Results directory has a different experiment identity. Use a new --results directory.")
    args.policy_key = experiment_key(args.manifest)
    args.results.mkdir(parents=True, exist_ok=True)
    if source is not None:
        check_idle_source(source, args.manifest)
    if previous is None:
        atomic_json(manifest_path, args.manifest)
    if source is not None:
        import_idle_probes(args, source)
    # Cooldowns change scheduling only, never the acceptance criteria.
    with (args.results / "cpu-recovery.jsonl").open("a", encoding="utf-8") as history:
        history.write(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                  "command": args.command, "git_head": runtime["git_head"],
                                  "workflow_sha256": runtime["workflow_sha256"],
                                  "experiment": args.policy_key, "recovery_seconds": args.cpu_recovery_seconds}) + "\n")
    cpu_path = args.results / "cpu-selection.json"
    if not cpu_path.exists():
        atomic_json(cpu_path, {"selected": args.cpus, "information": args.cpu_information, "preflight": preflight,
                              "allow_busy": args.allow_busy_cpus})
    (args.results / "lscpu.txt").write_text(hardware, encoding="utf-8")
    atomic_json(args.results / "variants.json", variants)
    atomic_json(args.results / "weight-memory.json", memory)
    atomic_json(args.results / "splits.json", args.manifest["split_ids"])


def native_options(args, precision=None):
    config = MODELS[args.model]
    options = ["--weight-backend", args.weight_backend, "--variant-dir", args.variants, "--variant-id", args.variant_id,
               "--ffn-width", config["intermediate"], "--variant-memory-mib", args.variant_memory_mib, *TRACE_OPTIONS]
    if getattr(args, "native_only", False):
        options += ["--native-only", 1]
    if getattr(args, "selective_repack", False):
        options += ["--selective-repack", 1]
    if getattr(args, "stock_optimized", False):
        options += ["--stock-optimized", 1]
    if precision:
        options += ["--precision", precision]
    return options


def verify_coverage(args, label, cases, operations, stock=False):
    projections = {(layer, projection) for layer in MODELS[args.model]["projections"] for projection in (0, 1)}
    expected = {(case["case"], token): set() for case in cases for token in range(int(case["decode_steps"]))}
    for row in operations:
        key = (row["case"], row["token"])
        projection = (row["layer"], row["projection"])
        if stock or key not in expected or projection not in projections or projection in expected[key]:
            raise ValueError(f"{label}: unexpected or duplicate projection {projection} at {key}")
        expected[key].add(projection)
    if stock:
        return
    for key, found in expected.items():
        if found != projections:
            raise ValueError(f"{label}: expected {len(projections)} projections at {key}, missing {sorted(projections - found)}")


def probe(args, phase, precision, label, rows, tokens, condition="idle", stress="clean", progress=None):
    run = progress.run if progress else native
    cases, operations = without_warmup(run(
        args, args.results / phase, label, args.deployment, "multi-probe",
        batch(rows, tokens, condition, warmup=args.splits["fit"][0], warmup_tokens=8),
        stress=stress, extra=native_options(args, precision)))
    expected = len(rows) * tokens * len(MODELS[args.model]["projections"]) * 2
    if len(operations) != expected or len(cases) != len(rows):
        raise ValueError(f"{label} produced {len(operations)}/{expected} projection observations")
    verify_coverage(args, label, cases, operations)
    for row in operations:
        if row["precision"] != precision or any(not math.isfinite(row[key]) or row[key] < 0 for key in ERRORS):
            raise ValueError(f"{label} returned an invalid numerical observation")
        if precision == REFERENCE and getattr(args, "stock_optimized", False):
            if (row["activation_error"] != 0 or row["weight_error"] != 0 or
                    row["joint_error"] > STOCK_FP32_ROUNDOFF_LIMIT):
                raise ValueError(
                    f"{label} stock FP32 reference mismatch: layer={row['layer']} "
                    f"projection={row['projection']} weight={row['weight_error']:.9g} "
                    f"activation={row['activation_error']:.9g} joint={row['joint_error']:.9g} "
                    f"(maximum arithmetic discrepancy {STOCK_FP32_ROUNDOFF_LIMIT:.9g})")
        elif (precision.endswith("-afp32") and
              (row["activation_error"] != 0 or row["weight_error"] != row["joint_error"])):
            raise ValueError(f"{label} FP32 activation reference disagrees with joint output")
        if precision.startswith("wfp32-") and row["weight_error"] != 0:
            raise ValueError(f"{label} FP32 weight reference disagrees with weight-only output")
    return cases, operations


def validate_model(args):
    rows = args.splits["fit"][:1]
    progress = Progress("Checkpoint validation", len(args.configurations) + 1)
    for precision in args.configurations:
        probe(args, "correctness", precision, precision, rows, 1, progress=progress)
    cases, operations = progress.run(args, args.results / "correctness", "multi-scored-fallback", args.deployment,
        "multi-scored", batch(rows, 1, "idle"), extra=native_options(args))
    verify_coverage(args, "multi-scored fallback", cases, operations)
    expected = 2 * len(MODELS[args.model]["projections"])
    if len(operations) != expected or any(not row["fallback"] or row["precision"] != REFERENCE for row in operations):
        raise ValueError(f"Expected {expected} FP32 fallback projections in the checkpoint smoke test")
    log(f"Checkpoint validation verified {expected} distinct projections on each tested decode step")


def atomic_text(path, content):
    with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", newline="\n", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        stream.write(content)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def prediction_metrics(rows, point, feature, budget):
    slope, intercept = point["models"]["joint_error"]
    measured = [r["joint_error"] for r in rows]
    predictions = [max(0.0, slope * r[feature] + intercept) for r in rows]
    deltas = [actual - predicted for actual, predicted in zip(measured, predictions)]
    in_range = [point["low"] <= r[feature] <= point["high"] for r in rows]
    accepted = [covered and predicted + point["margin"] <= budget
                for covered, predicted in zip(in_range, predictions)]
    count = len(rows)
    return dict(samples=count, mae=statistics.mean(map(abs, deltas)),
                rmse=math.sqrt(statistics.mean(delta * delta for delta in deltas)),
                correlation=statistics.correlation(predictions, measured) if count > 1 and
                min(predictions) != max(predictions) and min(measured) != max(measured) else None,
                underprediction_frequency=sum(delta > 0 for delta in deltas) / count,
                maximum_underprediction=max(0, max(deltas)),
                feature_range_coverage=sum(in_range) / count,
                margin_coverage=sum(delta <= point["margin"] for delta in deltas) / count,
                in_range_margin_coverage=(sum(covered and delta <= point["margin"]
                                              for covered, delta in zip(in_range, deltas)) / sum(in_range)
                                          if any(in_range) else None),
                false_safe=sum(accept and error > budget for accept, error in zip(accepted, measured)),
                false_rejection=sum(not accept and error <= budget for accept, error in zip(accepted, measured)),
                measured_safe=sum(error <= budget for error in measured), accepted=sum(accepted),
                median_feature_us=statistics.median(r["feature_us"] -
                    (r["residual_us"] if feature == "peak_rms" else 0) for r in rows))


def replay_search(args, feature, points, datasets, directory):
    policy = directory / f"replay-{feature}.txt"
    atomic_text(policy, policy_text(args.policy_key, points, KS[0], feature, args.combined_error_budget, args.weight_backend, getattr(args, "native_only", False)))
    observations = directory / f"replay-{feature}.tsv"
    with observations.open("w", encoding="ascii") as stream:
        scenario, previous = -1, None
        for (hardware, stress), dataset in datasets.items():
            keys, values, models = dataset
            for i in range(0, len(keys), 2):
                case, token, layer, projection = keys[i]
                if projection != 0 or keys[i + 1] != (case, token, layer, 1):
                    raise ValueError("Replay requires paired up and gate observations")
                case_group = (hardware, stress, case)
                if case_group != previous:
                    scenario += 1
                    previous = case_group
                if values[feature][i] != values[feature][i + 1]:
                    raise ValueError("Sibling projection inputs differ")
                row = [scenario, layer, hardware, values[feature][i]]
                for p in (i, i + 1):
                    for name in args.configurations:
                        errors, dispatch = models[name]
                        row.extend((errors[p], dispatch[p]))
                stream.write("\t".join(map(str, row)) + "\n")
    layers = ",".join(map(str, MODELS[args.model]["projections"]))
    flags = ["--native-only", 1] if getattr(args, "native_only", False) else []
    output = subprocess.check_output(list(map(str, [BINARY, "--multi-replay", observations, "--layers", layers,
        "--weight-backend", args.weight_backend, *flags, "--multi-policy", policy, "--multi-policy-key", args.policy_key, "--combined-error-budget",
        args.combined_error_budget, "--candidates", ",".join(map(str, KS))])), text=True)
    atomic_text(directory / f"search-{feature}.tsv", output)
    result = []
    for line in output.splitlines():
        record, k, samples, cost, mean, maximum, violations, fallback, switches = line.split("\t")
        if record != "search":
            raise ValueError("Unexpected native replay output")
        result.append(dict(k=int(k), feature=feature, samples=int(samples), estimated_projection_us=float(cost),
                           mean_measured_joint_error=float(mean), max_measured_joint_error=float(maximum),
                           budget_violations=int(violations), fallback_count=int(fallback),
                           transition_count=int(switches), replay_feasible=int(violations) == 0))
    if tuple(row["k"] for row in result) != KS:
        raise ValueError("Incomplete native k search")
    return result


def replay_rank(rows):
    return sorted((r for r in rows if r["replay_feasible"]),
                  key=lambda r: (r["estimated_projection_us"], FEATURES.index(r["feature"]), r["k"]))


def final_rank(rows):
    feasible = [r for r in rows if r.get("native_feasible")]
    return min(feasible, key=lambda r: (r["native_decode_us"], r["estimated_projection_us"],
                                       FEATURES.index(r["feature"]), r["k"])) if feasible else None


def calibrated_options(args, path, key):
    return [*native_options(args), "--multi-policy", path, "--multi-policy-key", key,
            "--combined-error-budget", args.combined_error_budget]


def frozen_policy(args):
    path = args.results / "multi-policy.txt"
    metadata = args.results / "multi-policy.json"
    search = args.results / "k-search.json"
    if not all(p.is_file() for p in (path, metadata, search)):
        return None
    saved = json.loads(metadata.read_text(encoding="utf-8"))
    if (saved["key"] != args.policy_key or sha_file(path) != saved["native_policy_sha256"] or
            sha_file(search) != saved["search_sha256"] or path.read_text(encoding="ascii") !=
            policy_text(saved["native_key"], saved["rows"], saved["selected_k"], saved["feature"],
                        args.combined_error_budget, args.weight_backend, getattr(args, "native_only", False))):
        raise ValueError("Frozen policy identity or contents differ from the calibration artifacts")
    return saved


def calibration_workloads(profile):
    conditions = [condition for condition in profile["conditions"] if condition != "transition"]
    fit = [(hardware, "clean") for hardware in range(len(conditions))]
    fit.extend((0, stress) for stress in STRESSES if stress != "clean")
    return conditions, fit


def calibrate(args):
    saved = frozen_policy(args)
    if saved:
        log(f"Reusing calibrated k={saved['selected_k']} with {saved['feature']}")
        return
    profile = args.profile_settings
    fit_rows, validation = args.splits["fit"], args.splits["validation"]
    tokens = profile["calibration_tokens"]
    directory = args.results / "calibration"
    directory.mkdir(exist_ok=True)
    conditions, fit_work = calibration_workloads(profile)
    expected = 2 * len(conditions) * len(args.configurations) * len(MODELS[args.model]["projections"])
    batches = len(fit_work) + len(conditions) * len(STRESSES)
    progress = Progress("Predictor fitting and validation", batches * len(args.configurations))
    grids, missing, diagnostics, datasets = defaultdict(list), defaultdict(list), defaultdict(list), {}
    for precision in args.configurations:
        fit_data = {}
        for hardware, stress in fit_work:
            condition = conditions[hardware]
            _, operations = probe(args, "calibration", f"{precision}", f"fit-{precision}-{condition}-{stress}",
                                  fit_rows, tokens, condition, stress, progress)
            fit_data[hardware, stress] = group_ops(operations)
        for hardware, condition in enumerate(conditions):
            for stress in STRESSES:
                _, operations = probe(args, "calibration", precision, f"validation-{precision}-{condition}-{stress}",
                                      validation, tokens, condition, stress, progress)
                keys = [projection_key(row) for row in operations]
                dataset = datasets.setdefault((hardware, stress), (keys, {
                    f: array("d", (row[f] for row in operations)) for f in FEATURES}, {}))
                if keys != dataset[0] or any(row[f] != dataset[1][f][i]
                                           for i, row in enumerate(operations) for f in FEATURES):
                    raise ValueError("Candidate did not receive identical calibration-validation inputs")
                dataset[2][precision] = (array("d", (row["joint_error"] for row in operations)),
                                         array("d", (row["dispatch_us"] for row in operations)))
                for cell, observed in sorted(group_ops(operations).items()):
                    context = dict(layer=cell[0], projection=cell[1], precision=precision, hardware=hardware)
                    timing = fit_data[hardware, "clean"][cell]
                    errors = [*timing, *fit_data[0, "spike"][cell], *fit_data[0, "mixed"][cell]]
                    for feature in FEATURES:
                        q8k = args.configurations[precision]["activation_representation"] == "Q8_K"
                        point = policy_point(errors, timing, feature, q8k_layout=q8k,
                                             stock_executor=getattr(args, "stock_optimized", False))
                        if stress == "clean":
                            if point is None:
                                missing[feature].append(context)
                            else:
                                grids[feature].append({**context, **point})
                        if point:
                            diagnostics[feature].append({**context, "stress": stress,
                                **prediction_metrics(observed, point, feature, args.combined_error_budget)})
    for feature in FEATURES:
        if len(grids[feature]) + len(missing[feature]) != expected:
            raise ValueError(f"Incomplete policy grid for {feature}")
    atomic_json(args.results / "prediction-validation.json", dict(diagnostics))
    search = [entry for feature in FEATURES
              for entry in replay_search(args, feature, grids[feature], datasets, directory)]
    del datasets
    ranked = replay_rank(search)
    search_path = args.results / "k-search.json"
    def search_report(selected, status, reason):
        atomic_json(search_path, {"status": status,
                    "candidate_grid": list(KS), "candidates": search,
                    "selected_k": selected["k"] if selected else None,
                    "selected_feature": selected["feature"] if selected else None,
                    "selection_reason": reason,
                    "quality_reference": args.quality_reference,
                    "quality_relative_limit": args.max_relative_perplexity_increase,
                    "quality_validation_source": "independent calibration-validation prompt split",
                    "recommended_mode": "stock" if status == "infeasible" else ("multi-scored" if selected else None)})

    search_report(None, "pending_native_validation", "Replay completed. Native finalist validation is pending.")
    workloads = {}
    for condition in profile["conditions"]:
        count = profile["transition_tokens"] if condition == "transition" else tokens
        requests = batch(validation, count, condition, warmup=fit_rows[0], warmup_tokens=16)
        workloads[condition] = requests, validation_reference(args, directory, condition, requests) if ranked else None
    for index, candidate in enumerate(ranked):
        if index >= args.validation_finalists and final_rank(ranked):
            break
        feature, k = candidate["feature"], candidate["k"]
        label = f"{feature}-k{k}"
        path = directory / f"candidate-{label}.txt"
        atomic_text(path, policy_text(args.policy_key, grids[feature], k, feature, args.combined_error_budget, args.weight_backend, getattr(args, "native_only", False)))
        options = calibrated_options(args, path, args.policy_key)
        audit = {}
        for condition, (requests, reference) in workloads.items():
            cases, ops = measure(args, directory, f"candidate-{label}-{condition}-audit", "multi-scored",
                                 requests, extra=[*options, "--observe-error", 1])
            audits = paired_error_metrics(ops, args.combined_error_budget)
            quality_delta = relative_quality(cases, reference)
            audit[condition] = {"trajectory": audits, "relative_prompt_perplexity_change": quality_delta,
                                "quality_reference": args.quality_reference,
                                "reference_perplexity": reference[1] if reference else None,
                                "audit_perplexity": ppl_measurement(cases)["perplexity"]}
            if (audits["error_budget_violations"] or
                    (quality_delta is not None and quality_delta > args.max_relative_perplexity_increase)):
                continue
            cases, ops = measure(args, directory, f"candidate-{label}-{condition}-timed", "multi-scored",
                                 requests, extra=options)
            timed_delta = relative_quality(cases, reference)
            audit[condition]["timed_relative_prompt_perplexity_change"] = timed_delta
            if reference is not None and (timed_delta is None or timed_delta > args.max_relative_perplexity_increase):
                continue
            audit[condition]["timing"] = timing_metrics(args, cases, ops)
        candidate["native_validation"] = audit
        candidate["native_feasible"] = all("timing" in item and memory_ok(args, item["timing"]) for item in audit.values())
        if candidate["native_feasible"]:
            candidate["native_decode_us"] = sum(r["timing"]["total_decode_us"] for r in audit.values())
        search_report(None, "pending_native_validation", "Replay completed. Native finalist validation is in progress.")

    best = final_rank(ranked)
    if best is None:
        search_report(None, "infeasible", "No tested policy satisfied both replay and native validation constraints.")
        raise RuntimeError(f"Calibration infeasible under the measured local, memory or configured quality constraints. No adaptive policy approved; retain stock execution. See {search_path}")
    search_report(best, "feasible", "Lowest clean validation decode time among replay-ranked and native-eligible finalists.")
    feature, k = best["feature"], best["k"]
    points = grids[feature]
    blocked = []
    for point in points:
        slope, intercept = point["models"]["joint_error"]
        lower = min(max(0.0, slope * point[bound] + intercept) for bound in ("low", "high")) + point["margin"]
        if lower > args.combined_error_budget:
            blocked.append({key: point[key] for key in ("layer", "projection", "precision", "hardware")})
    policy_path = args.results / "multi-policy.txt"
    native_key = hashlib.sha256(policy_text(args.policy_key, points, k, feature, args.combined_error_budget, args.weight_backend, getattr(args, "native_only", False)).encode()).hexdigest()
    atomic_text(policy_path, policy_text(native_key, points, k, feature, args.combined_error_budget, args.weight_backend, getattr(args, "native_only", False)))
    atomic_json(args.results / "multi-policy.json", {"key": args.policy_key, "native_key": native_key,
                "native_policy_sha256": sha_file(policy_path), "search_sha256": sha_file(search_path),
                "selected_k": k, "feature": feature, "expected": expected, "rows": points,
                "uncalibrated": missing[feature], "above_budget_across_calibrated_range": blocked,
                "combined_error_budget": args.combined_error_budget})
    log(f"Calibrated k={k} with {feature} across {len(points)}/{expected} cells")




def paired_error_metrics(operations, budget, detailed=False):
    if not operations:
        return {}
    metrics = {key: statistics.mean(row[key] for row in operations) for key in ERRORS}
    for key in ERRORS:
        values = sorted(row[key] for row in operations)
        if not math.isfinite(values[-1]) or values[0] < 0:
            raise ValueError(f"Invalid audited {key}")
        metrics[f"median_{key}"] = statistics.median(values)
        metrics[f"p95_{key}"] = values[math.ceil(.95 * len(values)) - 1]
        metrics[f"max_{key}"] = values[-1]
    metrics["error_budget_violations"] = sum(row["joint_error"] > budget for row in operations)
    metrics["error_samples"] = len(operations)
    metrics["error_budget_violation_fraction"] = metrics["error_budget_violations"] / len(operations)
    if detailed:
        groups = group_ops(operations)
        metrics["by_layer_projection_precision"] = {}
        for (layer, projection), rows in groups.items():
            by_precision = defaultdict(list)
            for row in rows:
                by_precision[row["precision"]].append(row)
            for precision, selected in by_precision.items():
                metrics["by_layer_projection_precision"][f"{layer}.{projection}.{precision}"] = paired_error_metrics(selected, budget)
        predicted = [r for r in operations if r.get("eligible_mask") and math.isfinite(r["predicted_error"])]
        if predicted:
            metrics["predicted_joint_error"] = statistics.mean(r["predicted_error"] for r in predicted)
            metrics["prediction_mae"] = statistics.mean(abs(r["predicted_error"] - r["joint_error"]) for r in predicted)
            metrics["empirical_margin_misses"] = sum(r["joint_error"] > r["predicted_error"] for r in predicted)
    return metrics


def projection_key(row):
    return tuple(row[field] for field in ("case", "token", "layer", "projection"))


def distribution(values):
    counts = Counter(values)
    total = sum(counts.values())
    return {"counts": dict(counts), "percentages": {key: 100 * count / total for key, count in counts.items()}}


def adaptation_metrics(ops, registry):
    # Native masks follow --list-precisions order.
    states = ("loaded", "calibrated", "eligible", "unloaded", "no_policy", "out_of_range", "error_budget",
              "impossible", "invalid_cost")
    candidates = {state: Counter() for state in states}
    layer_projection, hardware = defaultdict(list), defaultdict(list)
    transitions = {dimension: Counter() for dimension in ("precision", "weight", "activation")}
    considered, eligible = Counter(), Counter()
    for row in ops:
        layer_projection[f"{row['layer']}.{('up', 'gate')[row['projection']]}"].append(row["precision"])
        hardware[str(row["hardware"])].append(row["precision"])
        masks = {state: row.get(f"{state}_mask", 0) for state in states}
        considered[sum(masks[state].bit_count() for state in states[2:])] += 1
        eligible[masks["eligible"].bit_count()] += 1
        for state, mask in masks.items():
            candidates[state].update(name for i, name in enumerate(registry) if mask & (1 << i))
        if row["switched"]:
            previous, current = row["previous_precision"], row["precision"]
            transitions["precision"][f"{previous} -> {current}"] += 1
            for index, dimension in enumerate(("weight", "activation")):
                old, new = previous.split("-")[index], current.split("-")[index]
                if old != new:
                    transitions[dimension][f"{old} -> {new}"] += 1
    frequencies = distribution(row["precision"] for row in ops)
    for name in registry:
        frequencies["counts"].setdefault(name, 0)
        frequencies["percentages"].setdefault(name, 0.0)
    counts = {state: {name: candidates[state][name] for name in registry} for state in states}
    counts["selected"] = {name: frequencies["counts"].get(name, 0) for name in registry}
    counts["lower_score"] = {name: counts["eligible"][name] - counts["selected"][name] for name in registry}
    if REFERENCE in registry:
        counts["lower_score"][REFERENCE] += sum(r["fallback"] for r in ops)
    fallbacks = Counter(row["fallback_reason"] for row in ops if row["fallback"])
    joint = sum(count for pair, count in transitions["precision"].items()
                if all(a != b for a, b in zip(*(name.split("-") for name in pair.split(" -> ")))))
    return {"projection_executions": len(ops), "registered": list(registry),
            "loaded_configurations": [name for name in registry if candidates["loaded"][name]],
            "calibrated_configurations_observed": [name for name in registry if candidates["calibrated"][name]],
            "eligible_configurations_observed": [name for name in registry if candidates["eligible"][name]],
            "selected_configurations": [name for name in registry if frequencies["counts"][name]],
            "candidate_decision_counts": counts,
            "candidates_considered_histogram": {str(count): observations for count, observations in sorted(considered.items())},
            "eligible_candidate_histogram": {str(count): observations for count, observations in sorted(eligible.items())},
            "candidate_rejections": {state: sum(candidates[state].values()) for state in states[3:]},
            "precision": frequencies,
            "weight": distribution(row["precision"].split("-")[0] for row in ops),
            "activation": distribution(row["precision"].split("-")[1] for row in ops),
            "by_layer_projection": {key: distribution(names) for key, names in layer_projection.items()},
            "by_observed_hardware": {key: distribution(names) for key, names in hardware.items()},
            "transitions": {key: dict(value) for key, value in transitions.items()},
            "transition_counts": {key: sum(value.values()) for key, value in transitions.items()},
            "joint_weight_activation_transitions": joint,
            "weight_only_transitions": sum(transitions["weight"].values()) - joint,
            "activation_only_transitions": sum(transitions["activation"].values()) - joint,
            "fallback_reasons": dict(fallbacks), "fallback_percentage": 100 * sum(fallbacks.values()) / len(ops)}


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def timing_metrics(args, cases, ops):
    steps = sum(row["decode_steps"] for row in cases)
    elapsed = sum(row["decode_us"] for row in cases)
    scored = sum(row["scored"] for row in cases)
    latencies = [step["decode_us"] for row in cases for step in row["steps"]]
    if (not steps or not scored or len(latencies) != steps or not math.isfinite(elapsed) or elapsed <= 0
            or any(not math.isfinite(value) or value <= 0 for value in latencies)):
        raise ValueError("Invalid or incomplete timed teacher-forced decode")
    result = {"decode_tokens": int(steps), "decode_tokens_per_s": steps * 1e6 / elapsed,
              "mean_decode_us": elapsed / steps, "median_decode_us": statistics.median(latencies),
              "p95_decode_us": percentile(latencies, .95), "total_decode_us": elapsed,
              "median_prefill_us": statistics.median(row["prefill_us"] for row in cases),
              "p95_prefill_us": percentile([row["prefill_us"] for row in cases], .95),
              "median_ttft_us": statistics.median(row["ttft_us"] for row in cases),
              "median_end_to_end_us": statistics.median(row["end_to_end_us"] for row in cases),
              "peak_rss_bytes": int(max(row["peak_rss_bytes"] for row in cases)),
              "perplexity": ppl_measurement(cases)["perplexity"],
              "resident_variant_bytes": max(max(r.get("resident_variant_bytes", 0) for r in cases),
                                            max((r["resident_variant_bytes"] for r in ops), default=0)),
              "activation_buffer_bytes": max(r.get("activation_buffer_bytes", 0) for r in cases),
              "monitor_background_sample_us": sum(r["monitor_us"] for r in cases)}
    result["resident_variant_memory_ok"] = result["resident_variant_bytes"] <= args.variant_memory_mib * MIB
    if not ops:
        return result
    breakdown = {"activation_prepare": sum(r["prepare_us"] for r in ops),
                 "feature": sum(r["feature_us"] for r in ops),
                 "lookup_and_score": sum(max(0, r["decision_us"] - r["feature_us"]) for r in ops),
                 "exclusive_dispatch": sum(r["exclusive_dispatch_us"] for r in ops)}
    controller = sum(breakdown.values())
    selected = Counter(r["precision"] for r in ops)
    result.update(projection_executions=len(ops),
                  median_kernel_us=statistics.median(r["kernel_us"] for r in ops),
                  median_dispatch_us=statistics.median(r["dispatch_us"] for r in ops),
                  median_projection_us=statistics.median(r["projection_wall_us"] for r in ops),
                  projection_wall_us=sum(r["projection_wall_us"] for r in ops),
                  overhead_breakdown_us=breakdown, controller_us=controller,
                  controller_pct_of_decode=100 * controller / elapsed,
                  inspector_pct_of_decode=100 * (breakdown["feature"] + breakdown["lookup_and_score"]) / elapsed,
                  modeled_transition_penalty_us=sum(r["transition_penalty_us"] for r in ops if r["switched"]),
                  median_switched_dispatch_us=(statistics.median(r["dispatch_us"] for r in ops if r["switched"])
                                               if any(r["switched"] for r in ops) else None),
                  median_steady_dispatch_us=(statistics.median(r["dispatch_us"] for r in ops if not r["switched"])
                                             if any(not r["switched"] for r in ops) else None),
                  transitions=sum(r["switched"] for r in ops), fallback_count=sum(r["fallback"] for r in ops),
                  selection_frequency={name: selected[name] / len(ops) for name in args.configurations},
                  hardware_samples=dict(Counter(str(r["hardware"]) for r in ops)))
    return result


def memory_ok(args, result):
    return result["resident_variant_memory_ok"] and (
        args.peak_memory_mib is None or result["peak_rss_bytes"] <= args.peak_memory_mib * MIB)


def eligibility(args, timing, paired, trajectory, quality_delta):
    criteria = {"paired_local_error": paired["error_budget_violations"] == 0 if paired else None,
                "trajectory_local_error": trajectory["error_budget_violations"] == 0 if trajectory else None,
                "memory": memory_ok(args, timing)}
    limit = args.max_relative_perplexity_increase
    if limit is not None:
        criteria["model_quality"] = quality_delta <= limit if quality_delta is not None else None
    eligible = False if False in criteria.values() else True if None not in criteria.values() else None
    return eligible, criteria


def measure(args, directory, label, mode, requests, *, extra=(), target=None, progress=None, stress="clean"):
    run = progress.run if progress else native
    default_target=getattr(args,"stock_deployment",args.deployment) if mode=="stock" else args.deployment
    cases, operations = without_warmup(run(args, directory, label, target or default_target, mode, requests,
                                           extra=extra, stress=stress))
    verify_coverage(args, label, cases, operations, stock=mode == "stock")
    if any(case["scored"] != case["decode_steps"] for case in cases):
        raise ValueError(f"{label}: teacher forcing did not score every decode step")
    check_phase_durations(args, label, cases)
    return cases, operations


def token_fingerprint(cases):
    return {r["case"]: (r["scored"], r["prefix"], r["token_fingerprint"]) for r in cases}


def ppl_measurement(cases):
    scored = int(sum(row["scored"] for row in cases))
    if not scored:
        raise ValueError("No scored tokens")
    total_nll = math.fsum(row["nll"] for row in cases)
    loss = total_nll / scored
    if not math.isfinite(loss) or loss < 0:
        raise ValueError("Invalid teacher-forced negative log-likelihood")
    return {"scored_tokens": scored, "windows": len(cases), "total_nll": total_nll,
            "mean_nll": loss, "perplexity": math.exp(loss)}


def validation_reference(args, directory, condition, requests):
    if args.max_relative_perplexity_increase is None:
        return None
    name = getattr(args, "quality_reference", "bf16")
    target = getattr(args,"stock_deployment",args.deployment) if name == "stock" else args.reference
    try:
        cases, _ = measure(args, directory, f"quality-reference-{name}-{condition}", "stock", requests,
                           extra=TRACE_OPTIONS, target=target)
    except RuntimeError as error:
        if "Native run" not in str(error) or "failed" not in str(error):
            raise
        raise RuntimeError(f"Calibration quality eligibility is undetermined because {name} reference execution failed: {error}") from error
    return token_fingerprint(cases), ppl_measurement(cases)["perplexity"]


def relative_quality(cases, reference):
    if reference is None:
        return None
    fingerprint, reference_ppl = reference
    if token_fingerprint(cases) != fingerprint:
        raise ValueError("Mismatched scored token positions against quality reference")
    return ppl_measurement(cases)["perplexity"] / reference_ppl - 1


def primary_baselines(args):
    path = args.results / "static-validation.json"
    policy_sha = sha_file(args.results / "multi-policy.txt")
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["policy_sha256"] != policy_sha:
            raise ValueError("Static baseline validation belongs to a different policy")
        return stored["strongest"]
    profile = args.profile_settings
    directory = args.results / "static-validation"
    warmup = args.splits["fit"][0]
    validation = args.splits["validation"]
    rng = random.Random(args.seed)
    rows, strongest = [], {}
    progress = Progress("Static calibration-validation", len(profile["conditions"]) * 3 * len(args.configurations))
    for condition in profile["conditions"]:
        tokens = profile["transition_tokens"] if condition == "transition" else profile["calibration_tokens"]
        requests = batch(validation, tokens, condition, warmup=warmup)
        reference = validation_reference(args, directory, condition, requests)
        modes = list(args.configurations)
        rng.shuffle(modes)
        for name in modes:
            _, paired = probe(args, "static-validation", name, f"{condition}-{name}-paired", validation,
                              tokens, condition, progress=progress)
            options = native_options(args, name)
            cases, audit = measure(args, directory, f"{condition}-{name}-audit", "multi-forced", requests,
                                   extra=[*options, "--observe-error", 1], progress=progress)
            quality_delta = relative_quality(cases, reference)
            paired_metrics = paired_error_metrics(paired, args.combined_error_budget)
            trajectory_metrics = paired_error_metrics(audit, args.combined_error_budget)
            del paired, audit
            cases, ops = measure(args, directory, f"{condition}-{name}-timed", "multi-forced", requests,
                                 extra=options, progress=progress)
            timing = timing_metrics(args, cases, ops)
            eligible, criteria = eligibility(args, timing, paired_metrics, trajectory_metrics, quality_delta)
            rows.append(dict(condition=condition, mode=name, eligible=eligible, criteria=criteria,
                             paired=paired_metrics, trajectory=trajectory_metrics,
                             relative_prompt_perplexity_change=quality_delta, **timing))
        eligible_rows = [r for r in rows if r["condition"] == condition and r["eligible"]]
        strongest[condition] = (min(eligible_rows, key=lambda r: (-r["decode_tokens_per_s"], r["mode"]))["mode"]
                                if eligible_rows else None)
    atomic_json(path, {"policy_sha256": policy_sha, "strongest": strongest, "rows": rows})
    return strongest


def force(args):
    name = args.precision
    if name not in args.configurations:
        raise ValueError("Specify a precision listed by nm-llm --list-precisions")
    profile = args.profile_settings
    rows, condition = args.splits["evaluation"], args.condition
    tokens = profile["transition_tokens"] if condition == "transition" else profile["decode_tokens"]
    _, paired = probe(args, "held-out", name, f"forced-{condition}-{name}", rows, tokens, condition)
    requests = batch(rows, tokens, condition, warmup=args.splits["fit"][0])
    cases, ops = measure(args, args.results / "timing", f"forced-{condition}-{name}", "multi-forced", requests,
                         extra=native_options(args, name))
    path = args.results / f"forced-{condition}-{name}.json"
    atomic_json(path, {"precision": name, "condition": condition, **args.configurations[name],
                      **timing_metrics(args, cases, ops), "paired": paired_error_metrics(paired, args.combined_error_budget)})
    print(f"Wrote {path}")


DATASET_COLUMNS = (
    "condition", "window", "token", "layer", "projection", "precision", "weight_precision",
    "activation_precision", "hardware", "predicted_joint_error", "estimated_cost_us",
    "eligible_candidates", "rejections", "previous_precision", "switched", "fallback_reason",
    "inspector_us", "feature_us", "kernel_us", "dispatch_us", "activation_prepare_us", "projection_wall_us",
)


def dataset_decisions(condition, ops, registry):
    rejections = ("unloaded", "no_policy", "impossible", "out_of_range", "error_budget", "invalid_cost")
    for row in ops:
        weight, activation = row["precision"].split("-")
        reasons = {key: [name for i, name in enumerate(registry) if row[f"{key}_mask"] & (1 << i)]
                   for key in rejections if row[f"{key}_mask"]}
        yield dict(condition=condition, window=row["case"], token=row["token"], layer=row["layer"],
                   projection=("up", "gate")[row["projection"]], precision=row["precision"],
                   weight_precision=weight, activation_precision=activation, hardware=row["hardware"],
                   predicted_joint_error=row["predicted_error"] if not row["fallback"] else None,
                   estimated_cost_us=row["estimated_cost_us"] if row["estimated_cost_us"] >= 0 else None,
                   eligible_candidates=row["eligible_mask"].bit_count(), rejections=json.dumps(reasons),
                   previous_precision=row["previous_precision"], switched=row["switched"],
                   fallback_reason=row["fallback_reason"] if row["fallback"] else "",
                   inspector_us=row["decision_us"], feature_us=row["feature_us"], kernel_us=row["kernel_us"],
                   dispatch_us=row["dispatch_us"], activation_prepare_us=row["prepare_us"],
                   projection_wall_us=row["projection_wall_us"])


def check_dataset_windows(args, label, cases, expected):
    tokens = args.profile_settings["quality_tokens"]
    windows = args.profile_settings["quality_windows"]
    fingerprint = token_fingerprint(cases)
    if (len(cases) != windows or set(fingerprint) != {f"wikitext-{i}" for i in range(windows)} or
            any(r["scored"] != tokens or r["decode_steps"] != tokens or r["prefix"] != args.quality_prefix
                or not r["token_fingerprint"] for r in cases)):
        raise ValueError(f"{label}: incomplete scored token or window coverage")
    if expected is not None and fingerprint != expected:
        raise ValueError(f"{label}: WikiText scored token positions differ")
    check_phase_durations(args, label, cases)
    return fingerprint


def quality(args, modes, adaptive_options):
    profile = args.profile_settings
    windows, tokens = profile["quality_windows"], profile["quality_tokens"]
    results, performance, adaptation, comparisons = [], [], {}, {}
    fingerprints = None
    directory = args.results / "quality"
    selection_path = args.results / "dataset-selections.csv"
    selection_pending = selection_path.with_suffix(".partial")
    with selection_pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, DATASET_COLUMNS)
        writer.writeheader()
        for condition in profile["conditions"]:
            names = [*FULL_MODEL_BASELINES, *modes]
            random.Random(f"{args.seed}:{condition}:quality").shuffle(names)
            requests = [request(WARMUP, args.splits["fit"][0]["text"], "generation-timing", condition, tokens=16),
                        request("wikitext", args.corpus, f"corpus-{windows}", condition,
                                prefix=args.quality_prefix, tokens=tokens)]
            group, times = {}, {}
            for name in names:
                label = f"{condition}-{name}"
                target = {"bf16": args.reference, "fp32": args.fp32,
                          "stock":getattr(args,"stock_deployment",args.deployment)}.get(name, args.deployment)
                options = mode_options(args, name, adaptive_options)
                identity = {"condition": condition, "mode": name, "trace": f"quality/{label}.tsv"}
                try:
                    cases, ops = without_warmup(native(args, directory, label, target, native_mode(name), requests,
                                                      extra=[*options, "--quiet-projections", 1]))
                except RuntimeError as error:
                    if name not in FULL_MODEL_BASELINES or f"Native run {label} failed" not in str(error):
                        raise
                    failure = {**identity, "status": "failed", "trace": None, "reason": str(error)}
                    group[name] = failure
                    performance.append(failure)
                    continue
                fingerprints = check_dataset_windows(args, label, cases, fingerprints)
                verify_coverage(args, label, cases, ops, stock=True)
                times[name] = {(r["case"], 0): r["decode_us"] for r in cases}
                measured = {**identity, "status": "measured"}
                group[name] = {**measured, **ppl_measurement(cases)}
                timing = timing_metrics(args, cases, ops)
                performance.append({**measured, **timing, "peak_memory_within_limit": memory_ok(args, timing)})
                if name != "multi-scored":
                    continue
                trace_label = f"{label}-selection"
                traced, decisions = without_warmup(native(args, directory, trace_label, target, native_mode(name),
                                                           requests, extra=options))
                check_dataset_windows(args, trace_label, traced, fingerprints)
                verify_coverage(args, trace_label, traced, decisions)
                selected = adaptation_metrics(decisions, args.configurations)
                writer.writerows(dataset_decisions(condition, decisions, args.configurations))
                adaptation[condition] = {"trace": f"quality/{trace_label}.tsv",
                                         "timing": timing_metrics(args, traced, decisions),
                                         "token_window_fingerprints": fingerprints, **selected}
                group[name]["checked_adaptive_projections_per_token"] = 2 * len(MODELS[args.model]["projections"])
                del decisions
            for value in group.values():
                if value["status"] == "measured":
                    for name in (*FULL_MODEL_BASELINES, "stock"):
                        reference = group[name].get("perplexity")
                        value[f"delta_ppl_vs_{name}"] = value["perplexity"] - reference if reference else None
                        value[f"relative_ppl_change_vs_{name}"] = value["perplexity"] / reference - 1 if reference else None
                    value["relative_ppl_change"] = value[f"relative_ppl_change_vs_{args.quality_reference}"]
                results.append(value)
            comparisons[condition] = {}
            for name, value in times.items():
                ratio, interval = paired_interval(times["multi-scored"], value, args.seed)
                comparisons[condition][name] = {"adaptive_speedup": ratio, "paired_window_95_ci": interval}
    selection_pending.replace(selection_path)
    atomic_json(args.results / "quality.json", {"windows": windows, "prefix_tokens": args.quality_prefix,
                "scored_tokens_per_window": tokens, "corpus_sha256": args.manifest["corpus_sha256"],
                "window_fingerprints": fingerprints, "rows": results})
    atomic_json(args.results / "dataset-adaptation.json", {
        "conditions": adaptation, "selections": selection_path.name,
        "observed_hardware_codes": {-1: "unknown_or_stale", 0: "normal", 1: "contended", 2: "low_memory"},
    })
    atomic_json(args.results / "dataset-performance.json", {"rows": performance, "comparisons": comparisons})
    return {(r["condition"], r["mode"]): r for r in results}


def native_mode(name):
    return "stock" if name in ("stock", *FULL_MODEL_BASELINES) else name if name == "multi-scored" else "multi-forced"


def mode_options(args, name, adaptive_options):
    if name == "multi-scored":
        return adaptive_options
    return native_options(args, name) if name in args.configurations else list(TRACE_OPTIONS)


def check_phase_durations(args, label, cases):
    if not args.min_phase_seconds:
        return
    for case in cases:
        if case["condition"] != "transition":
            continue
        for phase in range(4):
            steps = [r for r in case["steps"] if r["phase"] == phase]
            duration = (steps[-1]["monotonic_s"] + steps[-1]["decode_us"] / 1e6 - steps[0]["monotonic_s"]
                        if steps else 0)
            if duration < args.min_phase_seconds:
                raise RuntimeError(f"{label}: phase {phase} lasted {duration:.3f}s. "
                                   "Increase --transition-tokens and --quality-tokens in a new results directory.")


def benchmark(args):
    from multi_reporting import merge_adaptation, phase_metrics
    policy = frozen_policy(args)
    if policy is None:
        raise ValueError("Calibrate this exact experiment configuration before benchmarking")
    if (args.results / "measurements.json").is_file():
        if json.loads((args.results / "measurements.json").read_text(encoding="utf-8"))["policy_sha256"] != policy["native_policy_sha256"]:
            raise ValueError("Measurements belong to a different frozen policy")
        analyze(args.results)
        return
    profile = args.profile_settings
    evaluation, warmup = args.splits["evaluation"], args.splits["fit"][0]
    budget = args.combined_error_budget
    adaptive_options = calibrated_options(args, args.results / "multi-policy.txt", policy["native_key"])
    modes = ["stock", *args.configurations, "multi-scored"]
    primary = primary_baselines(args)
    quality_results = quality(args, modes, adaptive_options)
    rng = random.Random(args.seed)
    metrics, comparisons, dynamic = [], {}, []
    for condition in profile["conditions"]:
        tokens = profile["transition_tokens"] if condition == "transition" else profile["decode_tokens"]
        requests = batch(evaluation, tokens, condition, warmup=warmup)
        timing = {mode: {"cases": [], "runs": [], "times": {}, "phases": [], "adaptation_runs": []} for mode in modes}
        audits, paired = {}, {}
        total = (profile["repetitions"] + 2) * len(modes) - 2
        progress = Progress(f"{condition.capitalize()} timing and audits", total)
        for trial in range(profile["repetitions"]):
            order = list(modes)
            rng.shuffle(order)
            shuffled = list(evaluation)
            rng.shuffle(shuffled)
            trial_requests = batch(shuffled, tokens, condition, warmup=warmup)
            fingerprints = None
            for name in order:
                label = f"{condition}-{trial}-{name}"
                cases, ops = measure(args, args.results / "timing", label, native_mode(name), trial_requests,
                                     extra=mode_options(args, name, adaptive_options), progress=progress)
                if fingerprints is None:
                    fingerprints = token_fingerprint(cases)
                elif token_fingerprint(cases) != fingerprints:
                    raise ValueError("Benchmark scored positions differ between modes")
                aggregate = timing[name]
                aggregate["cases"].extend(cases)
                aggregate["runs"].append(timing_metrics(args, cases, ops))
                aggregate["times"].update({(r["case"], trial): r["decode_us"] for r in cases})
                if name == "multi-scored":
                    aggregate["adaptation_runs"].append(adaptation_metrics(ops, args.configurations))
                if condition == "transition":
                    phases, trace = phase_metrics(cases, ops, trial, name, name == "multi-scored")
                    aggregate["phases"].extend(phases)
                    dynamic.extend(trace)
        reference_inputs = None
        for name in (*args.configurations, "multi-scored"):
            options = mode_options(args, name, adaptive_options)
            cases, ops = measure(args, args.results / "held-out", f"{condition}-{name}-audit", native_mode(name),
                                 requests, extra=[*options, "--observe-error", 1], progress=progress)
            audits[name] = paired_error_metrics(ops, budget, detailed=True)
            if name == "multi-scored":
                audits[name]["selection_behavior"] = adaptation_metrics(ops, args.configurations)
                cases, ops = measure(args, args.results / "held-out", f"{condition}-{name}-paired", native_mode(name),
                                     requests, extra=[*options, "--observe-error", 1, "--paired-audit", 1], progress=progress)
            else:
                cases, ops = probe(args, "held-out", name, f"{condition}-{name}-paired", evaluation,
                                   tokens, condition, progress=progress)
            digest = hashlib.sha256()
            for row in ops:
                digest.update(repr((projection_key(row), row["peak_rms"])).encode("ascii"))
            fingerprint = ({r["case"]: (r["token_fingerprint"], r["nll"]) for r in cases}, digest.hexdigest())
            if reference_inputs is None:
                reference_inputs = fingerprint
            elif fingerprint != reference_inputs:
                raise ValueError("Paired candidate did not forward the common W4/AFP32 trajectory")
            paired[name] = paired_error_metrics(ops, budget, detailed=True)

        condition_rows = []
        for name in modes:
            aggregate = timing[name]
            all_steps = [s["decode_us"] for case in aggregate["cases"] for s in case["steps"]]
            runs = aggregate["runs"]
            total_decode = sum(r["total_decode_us"] for r in runs)
            total_steps = len(all_steps)
            rate = total_steps * 1e6 / total_decode
            row = {"condition": condition, "mode": name, "decode_tokens": total_steps,
                   "decode_tokens_per_s": rate, "median_decode_us": statistics.median(all_steps),
                   "mean_decode_us": total_decode / total_steps, "p95_decode_us": percentile(all_steps, .95),
                   "median_prefill_us": statistics.median(r["prefill_us"] for r in aggregate["cases"]),
                   "median_end_to_end_us": statistics.median(r["end_to_end_us"] for r in aggregate["cases"]),
                   "median_ttft_us": statistics.median(r["ttft_us"] for r in aggregate["cases"]),
                   "peak_rss_bytes": max(r["peak_rss_bytes"] for r in runs),
                   "resident_variant_bytes": max(r["resident_variant_bytes"] for r in runs),
                   "resident_variant_memory_ok": all(r["resident_variant_memory_ok"] for r in runs),
                   "session_tok_s": [r["decode_tokens_per_s"] for r in runs],
                   "session_tok_s_stdev": statistics.stdev(r["decode_tokens_per_s"] for r in runs),
                   "sessions": runs, "phase_performance": aggregate["phases"],
                   "paired": paired.get(name), "trajectory": audits.get(name), "quality": quality_results[condition, name]}
            if name == "multi-scored":
                row["adaptation"] = merge_adaptation(aggregate["adaptation_runs"])
                row["inspector_pct_of_decode"] = sum(
                    r["inspector_pct_of_decode"] * r["total_decode_us"] for r in runs) / total_decode
                row["controller_pct_of_decode"] = 100 * sum(r["controller_us"] for r in runs) / total_decode
                row["controller_under_5_pct"] = row["controller_pct_of_decode"] < 5
            row["eligible"], row["eligibility"] = eligibility(
                args, row, row["paired"], row["trajectory"], row["quality"].get("relative_ppl_change"))
            condition_rows.append(row)
        adaptive = condition_rows[-1]
        eligible = [r for r in condition_rows if r["mode"] in args.configurations and r["eligible"]]
        observed = min(eligible, key=lambda r: (-r["decode_tokens_per_s"], r["mode"]))["mode"] if eligible else None
        comparisons[condition] = {"validation_selected_static": primary[condition], "held_out_observed_static": observed,
                                  "adaptive_eligible": adaptive["eligible"], "baselines": {}}
        for name in dict.fromkeys(("stock", primary[condition], observed)):
            if name is None:
                continue
            baseline = next(r for r in condition_rows if r["mode"] == name)
            ratio, interval = paired_interval(timing["multi-scored"]["times"], timing[name]["times"], args.seed)
            comparisons[condition]["baselines"][name] = {
                "held_out_eligible": baseline["eligible"], "adaptive_speedup": ratio, "paired_prompt_95_ci": interval,
                "median_decode_delta_us": adaptive["median_decode_us"] - baseline["median_decode_us"],
                "ppl_difference": adaptive["quality"]["perplexity"] - baseline["quality"]["perplexity"],
                "max_trajectory_joint_error_delta": (adaptive["trajectory"]["max_joint_error"] -
                                                     baseline["trajectory"]["max_joint_error"]
                                                     if baseline["trajectory"] else None),
                "peak_rss_delta_bytes": adaptive["peak_rss_bytes"] - baseline["peak_rss_bytes"]}
        metrics.extend(condition_rows)
    if args.profile == "full":
        stress = {}
        for kind in ("spike", "mixed"):
            stress[kind] = {}
            for name in args.configurations:
                _, ops = probe(args, "held-out", name, f"stress-{kind}-{name}", evaluation,
                               profile["decode_tokens"], stress=kind)
                stress[kind][name] = paired_error_metrics(ops, budget, detailed=True)
            requests = batch(evaluation, profile["decode_tokens"], "idle", warmup=warmup)
            _, ops = measure(args, args.results / "held-out", f"stress-{kind}-multi-scored-paired", "multi-scored",
                             requests, extra=[*adaptive_options, "--observe-error", 1, "--paired-audit", 1], stress=kind)
            stress[kind]["multi-scored"] = paired_error_metrics(ops, budget, detailed=True)
        atomic_json(args.results / "held-out-stress.json", stress)
    atomic_json(args.results / "dynamic-selections.json", dynamic)
    atomic_json(args.results / "measurements.json", {"configuration": args.configurations, "rows": metrics,
                "comparison": comparisons, "policy_sha256": policy["native_policy_sha256"]})
    analyze(args.results)


def analyze(directory):
    from multi_reporting import analyze_experiment
    analyze_experiment(directory)




def print_plan(args):
    profile = args.profile_settings
    fit, valid, evaluation = (profile[f"{key}_prompts"] for key in ("calibration", "validation", "evaluation"))
    tokens = profile["calibration_tokens"]
    configurations = len(NATIVE_ONLY) if args.native_only else 29 if args.weight_backend == "anyprec" else 21
    calibration_conditions, fit_work = calibration_workloads(profile)
    calibration_decode = configurations * (len(fit_work) * fit + len(calibration_conditions) * len(STRESSES) * valid) * tokens
    conditions = profile["conditions"]
    quality_decode = (configurations + 5) * len(conditions) * profile["quality_windows"] * profile["quality_tokens"]
    static_validation_decode, adaptive_validation_decode, timing_decode, audit_decode = 0, 0, 0, 0
    for condition in conditions:
        dynamic = condition == "transition"
        validation_tokens = profile["transition_tokens"] if dynamic else tokens
        static_validation_decode += 3 * configurations * valid * validation_tokens
        adaptive_validation_decode += 2 * args.validation_finalists * valid * validation_tokens
        evaluation_tokens = profile["transition_tokens"] if dynamic else profile["decode_tokens"]
        timing_decode += (configurations + 2) * profile["repetitions"] * evaluation * evaluation_tokens
        audit_decode += 2 * (configurations + 1) * evaluation * evaluation_tokens
    if args.profile == "full":
        audit_decode += 2 * (configurations + 1) * evaluation * profile["decode_tokens"]
    total = calibration_decode + static_validation_decode + adaptive_validation_decode + quality_decode + timing_decode + audit_decode
    projection_count = 2 * len(MODELS[args.model]["projections"])
    trace_gib = (total - quality_decode) * projection_count * 260 / 1024 ** 3
    log(f"{args.profile} plan ({', '.join(conditions)}): {total:,} scored tokens across the core stages at the initial shortlist size. "
        f"At {args.estimated_decode_tps:g} scored tokens/s this is {total / args.estimated_decode_tps / 3600:.1f} decode hours. "
        f"Raw projection traces are on the order of {trace_gib:.1f} GiB at 260 bytes per row. "
        "Reference audits, prefill, model loading, CPU observation, longer shortlists and repeated runs can extend the wall time.")


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("command", choices=("check-cpu", "validate", "validate-model", "prepare", "force", "calibrate", "benchmark",
                                             "analyze", "plan", "quick", "full"))
    command.add_argument("--model", choices=MODELS, default="qwen3-0.6b")
    command.add_argument("--profile", choices=PROFILES, default="quick")
    command.add_argument("--results", type=Path)
    command.add_argument("--reuse-idle-from", type=Path, help="import verified idle probes from a previous two-condition run")
    default_threads = min(8, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 8
    command.add_argument("--threads", type=int, default=default_threads)
    command.add_argument("--context", type=int, default=2048)
    command.add_argument("--weight-backend", choices=("ggml", "anyprec"), default="ggml",
                         help="GGML variants or a shared AnyPrecision W3–W8 parent")
    command.add_argument("--native-only", action="store_true",
                         help="restrict to five GGML integer dots (W8/W6/W4/W3/W2-A8) plus FP32 fallback")
    command.add_argument("--qep-package",type=Path,help="Use a frozen QEP gate/up package and original stock control")
    command.add_argument("--stock-optimized", action="store_true", help="Use full stock CPU MUL_MAT dispatch for all six native gate/up precisions and preserve stock prefill.")
    command.add_argument("--selective-repack", action="store_true",
                         help="experimental: preserve extra buffer repacking outside raw gate/up matrices")
    command.add_argument("--precision", help="candidate to run with the force command")
    command.add_argument("--condition", choices=("idle", "contended", "transition"), default="idle")
    command.add_argument("--combined-error-budget", type=float, default=.10)
    command.add_argument("--variant-memory-mib", type=int, default=1536)
    command.add_argument("--measure-preparation", action="store_true",
                         help="backfill missing RSS measurements for cached variants using temporary files")
    command.add_argument("--peak-memory-mib", type=int)
    command.add_argument("--max-relative-perplexity-increase", type=float,
                         help="agreed model-quality ceiling vs selected reference, as a fraction")
    command.add_argument("--quality-reference", choices=("bf16", "stock"), default="bf16",
                         help="stock opts into a stock-relative gate; defaults to zero allowed PPL regression")
    command.add_argument("--validation-finalists", type=int, default=3)
    command.add_argument("--wikitext", type=Path, help="override with an independent held-out corpus")
    command.add_argument("--quality-windows", type=int)
    command.add_argument("--quality-tokens", type=int)
    command.add_argument("--quality-prefix", type=int, default=256)
    command.add_argument("--transition-tokens", type=int)
    command.add_argument("--include-contention", action="store_true",
                         help="explicitly enable artificial CPU contention during fitting and evaluation")
    command.add_argument("--include-transition", action="store_true",
                         help="also benchmark the four-phase transitioning workload")
    command.add_argument("--min-phase-seconds", type=float, default=.75)
    command.add_argument("--cpu-list", help="explicit CPU list such as 2,4,8-11")
    command.add_argument("--numa-node", type=int, help="allocate model and runtime memory on a selected NUMA node")
    command.add_argument("--allow-busy-cpus", action="store_true",
                         help="run with best-effort CPU timing and record contention without rejecting batches for it")
    command.add_argument("--cpu-sample-interval", type=float, default=.5)
    command.add_argument("--cpu-samples", type=int, default=4)
    command.add_argument("--cpu-wait-seconds", type=float, default=120)
    command.add_argument("--cpu-max-idle-busy", type=float, default=.20)
    command.add_argument("--cpu-max-external", type=float, default=.10)
    command.add_argument("--cpu-max-steal", type=float, default=.05)
    command.add_argument("--cpu-min-memory-mib", type=int, default=1024)
    command.add_argument("--cpu-bad-intervals", type=int, default=3)
    command.add_argument("--cpu-retries", type=int, default=2)
    command.add_argument("--cpu-recovery-seconds", type=int, default=7200,
                         help="extra time per batch for cooldown and strict CPU rechecks, 0 disables recovery")
    command.add_argument("--estimated-decode-tps", type=float, default=10,
                         help="planning assumption for the plan command")
    command.add_argument("--seed", type=int, default=4533)
    return command


def main():
    args = parser().parse_args()
    if args.stock_optimized and (args.selective_repack or not args.native_only):
        raise ValueError("--stock-optimized requires native-only without selective repack")
    if args.qep_package and (not args.stock_optimized or not args.native_only or args.quality_reference!="stock"):
        raise ValueError("QEP requires --stock-optimized --native-only --quality-reference stock")
    if args.selective_repack and not args.native_only:
        raise ValueError("--selective-repack requires --native-only and a fresh results directory")
    if args.native_only and args.weight_backend != "ggml":
        raise ValueError("--native-only is incompatible with AnyPrecision")
    if args.native_only and args.reuse_idle_from is not None:
        raise ValueError("--native-only requires a fresh independent calibration; idle import is not supported")
    if args.command in PROFILES:
        args.profile = args.command
    if args.command == "analyze":
        if args.results is None:
            raise ValueError("analyze requires --results")
        analyze(args.results)
        return
    if args.command == "check-cpu":
        report_hardware()
        return
    if args.command == "validate":
        validate()
        return
    args.profile_settings = dict(PROFILES[args.profile])
    for key in ("quality_windows", "quality_tokens", "transition_tokens"):
        value = getattr(args, key)
        if value is not None:
            args.profile_settings[key] = value
    profile = args.profile_settings
    if args.include_contention or args.include_transition:
        profile["conditions"] = [*profile["conditions"], "contended"]
    if args.include_transition:
        profile["conditions"] = [*profile["conditions"], "transition"]
    args.cpu_settings = {key: getattr(args, f"cpu_{key}") for key in (
        "samples", "wait_seconds", "max_idle_busy", "max_external", "max_steal", "min_memory_mib",
        "bad_intervals", "retries")}
    args.cpu_settings["numa_node"] = args.numa_node
    args.cpu_settings["interval"] = args.cpu_sample_interval
    args.cpu_settings["allow_busy"] = args.allow_busy_cpus
    if args.quality_reference == "stock" and args.max_relative_perplexity_increase is None:
        args.max_relative_perplexity_increase = 0.0
    limit = args.max_relative_perplexity_increase
    max_threads = min(64, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 64
    if (not 1 <= args.threads <= max_threads or args.context < 256 or
            not 0 <= args.combined_error_budget <= 1 or not 1 <= args.validation_finalists <= len(KS) * len(FEATURES) or
            args.variant_memory_mib < 0 or (args.peak_memory_mib is not None and args.peak_memory_mib <= 0) or
            (limit is not None and (not math.isfinite(limit) or limit < 0)) or
            args.quality_prefix < 2 or profile["quality_windows"] < 1 or profile["quality_tokens"] < 4 or
            (("transition" in profile["conditions"] or args.condition == "transition") and
             not 4 <= profile["transition_tokens"] <= args.context - 128) or
            args.quality_prefix + profile["quality_tokens"] > args.context or
            not math.isfinite(args.min_phase_seconds) or args.min_phase_seconds < 0 or
            not math.isfinite(args.cpu_sample_interval) or args.cpu_sample_interval <= 0 or
            not math.isfinite(args.cpu_wait_seconds) or args.cpu_wait_seconds < 0 or args.cpu_samples < 2 or
            args.cpu_bad_intervals < 1 or args.cpu_retries < 0 or args.cpu_recovery_seconds < 0 or args.cpu_min_memory_mib < 1 or
            any(not 0 <= args.cpu_settings[key] <= 1 for key in ("max_idle_busy", "max_external", "max_steal")) or
            not math.isfinite(args.estimated_decode_tps) or args.estimated_decode_tps <= 0):
        raise ValueError("Invalid experiment, scoring, memory, quality or CPU monitoring configuration")
    if args.command == "plan":
        print_plan(args)
        return
    if args.results is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.results = ROOT / "results" / "llm-multi" / args.model / f"{args.profile}-{timestamp}"
    with locked(DEPS / "llm-run.lock"):
        if args.command in ("calibrate", "quick", "full", "benchmark"):
            print_plan(args)
        initialize(args)
        if args.command == "prepare":
            return
        if args.command in ("validate-model", "quick"):
            validate_model(args)
        if args.command == "force":
            force(args)
        if args.command in ("calibrate", "quick", "full"):
            calibrate(args)
        if args.command in ("benchmark", "quick", "full"):
            benchmark(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        log(str(error))
        raise SystemExit(1)
