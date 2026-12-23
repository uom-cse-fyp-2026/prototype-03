#!/usr/bin/env python3
"""Deterministic, projection-level edge CPU cost *simulation* from a frozen GGML policy.

This is not inference, a cycle-accurate emulator, a device benchmark, or a
prediction of whole-model latency/PPL/energy. No actual held-out numerical
errors are measured. The only input measurements are previously archived
calibration coefficients/costs; synthetic feature trajectories and explicit
compute/memory multipliers expose policy behavior under hypothetical shifts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import csv

from compile_policy import read_policy, NATIVE_ONLY, Row

REFERENCE = NATIVE_ONLY[0]
DEPLOYMENT = "w4-a8"
# Pinned GGML block sizes from ggml-common.h (includes scales and metadata).
LAYOUTS = {REFERENCE: (1, 4), "w8-a8": (32, 34), DEPLOYMENT: (256, 144),
           "w3-a8": (256, 110), "w6-a8": (256, 210), "w2-a8": (256, 84)}
MIB = 1024 ** 2
OPTIONAL = tuple(p for p in NATIVE_ONLY if p not in (REFERENCE, DEPLOYMENT))


@dataclass(frozen=True)
class Phase:
    name: str
    hardware: int
    compute: float
    bandwidth: float


# These are dimensionless what-if multipliers, NOT specific edge boards/clocks.
PROFILES = {
    "archive": (Phase("idle", 0, 1, 1), Phase("contended", 1, 1, 1),
                Phase("idle-return", 0, 1, 1), Phase("unknown-hardware", -1, 1, 1)),
    "edge-compute": (Phase("balanced", 0, 1, 1), Phase("compute-pressure", 1, 4, 1.5),
                     Phase("recovering", 0, 1.5, 1), Phase("unknown-hardware", -1, 2, 2)),
    "edge-bandwidth": (Phase("balanced", 0, 1, 1), Phase("bandwidth-pressure", 1, 1.5, 4),
                       Phase("recovering", 0, 1, 1.5), Phase("unknown-hardware", -1, 2, 2)),
}


@dataclass(frozen=True)
class Observation:
    token: int
    layer: int
    feature: float
    phase: Phase


def sidecar_bytes(paths, layers: int, width: int, rows: int):
    """Resident additional gate/up payload only (mandatory FP32; Q4 reused)."""
    total = 0
    for name in set(paths):
        block, block_bytes = LAYOUTS[name]
        if width % block:
            raise ValueError(f"Width {width} not divisible by {name} block {block}")
        if name != DEPLOYMENT:
            total += 2 * layers * width // block * rows * block_bytes
    return total


def region_candidates(regions, layer, projection, hardware):
    return regions.get(layer * 4 + projection * 2 + hardware, {}) if hardware in (0, 1) else {}


def load(policy: Path):
    schema, key, k, feature, budget, names, regions = read_policy(policy)
    if schema not in ("nm-multi-v3", "nm-multi-v3-ggml-dot"):
        raise ValueError("Simulator requires a GGML policy, not an AnyPrecision policy")
    layers = sorted(set(r // 4 for r in regions))
    for layer in layers:
        for projection in (0, 1):
            if REFERENCE not in region_candidates(regions, layer, projection, 0):
                raise ValueError("Every simulated projection needs idle FP32 fallback calibration")
    return key, k, feature, budget, layers, regions


def trajectory(regions, layers, phases, tokens, seed, ood_rate):
    """One shared synthetic feature per gate/up pair; equal-length ordered phases."""
    rng = random.Random(seed)
    for token in range(tokens):
        phase = phases[min(len(phases) - 1, token * len(phases) // tokens)]
        for layer in layers:
            # Sample the common reference fitted range; if an archive has no
            # contended rows, that state's guarded policy correctly abstains.
            points = [region_candidates(regions, layer, p, phase.hardware).get(REFERENCE)
                      or region_candidates(regions, layer, p, 0)[REFERENCE] for p in (0, 1)]
            lo = max(r.values[0] for r in points)
            hi = min(r.values[1] for r in points)
            if hi < lo:
                raise ValueError(f"Reference feature ranges do not intersect for layer {layer}")
            if rng.random() < ood_rate:
                # Above the larger upper bound of *every* fitted candidate, not
                # merely the reference. Exercises truly uncalibrated inputs.
                relevant_h = phase.hardware if phase.hardware in (0, 1) else 0
                bounds = [r.values[1] for p in (0, 1)
                          for r in region_candidates(regions, layer, p, relevant_h).values()]
                high = max(bounds or [hi])
                feature = high + max(high - lo, abs(high) * .1, 1e-9)
            else:
                feature = lo + (hi - lo) * rng.random()
            yield Observation(token, layer, feature, phase)


def cost_coordinate(regions, obs, projection, name, memory_share, direct):
    """Return cost proxy and calibrated row; use idle costs only for edge models.

    Archive mode uses archived hardware-condition cost_us verbatim when present.
    Edge mode interpolates archive idle total costs (compute proxy) and assumed
    weight-traffic cost normalized to W4 idle cost (not a measured decomposition).
    """
    idle = region_candidates(regions, obs.layer, projection, 0)
    point = region_candidates(regions, obs.layer, projection, obs.phase.hardware).get(name)
    if direct:
        r = point or idle.get(name)
        if r is None:
            return math.inf
        return r.values[9]
    r = idle.get(name)
    w4 = idle.get(DEPLOYMENT)
    if r is None or w4 is None:
        return math.inf
    block, size = LAYOUTS[name]
    wb, ws = LAYOUTS[DEPLOYMENT]
    traffic_ratio = (size / block) / (ws / wb)
    return ((1 - memory_share) * r.values[9] * obs.phase.compute +
            memory_share * w4.values[9] * traffic_ratio * obs.phase.bandwidth)


def admissible(row: Row | None, feature, budget):
    return (row is not None and row.samples >= 16 and math.isfinite(feature)
            and row.values[0] <= feature <= row.values[1]
            and math.isfinite(row.endpoint(feature)) and row.endpoint(feature) <= budget)


def decision(regions, obs, projection, resident, strategy, previous, budget, k,
             memory_share, direct, switch_fraction):
    """Same ordered score formula, fitted domain and fallback as native selector.

    Guarded static is deliberately conservative: it tries exactly one quantized
    path, and falls back to FP32 if its local empirical bound is inapplicable.
    No real error guarantee is asserted: empirical bounds can be wrong.
    """
    rows = region_candidates(regions, obs.layer, projection, obs.phase.hardware)
    ref = rows.get(REFERENCE) or region_candidates(regions, obs.layer, projection, 0)[REFERENCE]
    # Estimate inspection once per projection using its reference-policy cost;
    # do not model shared activation-prep savings, so results are conservative.
    inspection_scale = 1 if direct else obs.phase.compute
    # Both gate/up share one feature input. The native runtime inspects if
    # either has a viable quantized candidate. Apply the same rule to guarded
    # static controls so we don't charge inspection for impossible paths.
    relevant = resident if strategy == "adaptive" else (strategy,)
    inspect = any(n != REFERENCE and n in sibling
                  and sibling[n].classification(budget) != "impossible"
                  for p in (0, 1)
                  for sibling in (region_candidates(regions, obs.layer, p, obs.phase.hardware),)
                  for n in relevant)
    inspection = (ref.values[10] if inspect else ref.values[12]) * inspection_scale
    switch_base = cost_coordinate(regions, obs, projection, REFERENCE, memory_share, direct)
    def price(name):
        base = cost_coordinate(regions, obs, projection, name, memory_share, direct)
        switched = previous is not None and previous != name
        transition = switch_fraction * switch_base if switched else 0
        return base + inspection + transition
    def eligible(name):
        return name in resident and admissible(rows.get(name), obs.feature, budget)
    # A static FP32 comparison always uses the designated reference.
    if strategy == REFERENCE:
        return REFERENCE, 0.0, price(REFERENCE), False
    if strategy != "adaptive":
        if eligible(strategy):
            return strategy, rows[strategy].endpoint(obs.feature), price(strategy), False
        return REFERENCE, 0.0, price(REFERENCE), True
    choices = [n for n in NATIVE_ONLY if eligible(n)]
    if not inspect or not choices:
        return REFERENCE, 0.0, price(REFERENCE), True
    # Registry order determines tie-break exactly like native select().
    selected = max(choices, key=lambda name: (1 - rows[name].endpoint(obs.feature)) ** k / price(name))
    return selected, rows[selected].endpoint(obs.feature) if selected != REFERENCE else 0.0, price(selected), False


def execute(regions, observations, resident, strategy, budget, k, memory_share, direct, switch_fraction):
    previous = {}
    selections, phase_selections, phase_costs, phase_fallbacks = (Counter(), {}, Counter(), Counter())
    totals = Counter()
    token_costs = Counter()
    max_error = 0.
    for obs in observations:
        for projection in (0, 1):
            key = (obs.layer, projection)
            name, error, cost, fallback = decision(regions, obs, projection, resident, strategy,
                                                    previous.get(key), budget, k, memory_share, direct,
                                                    switch_fraction)
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError(f"Invalid cost for {name}; missing idle calibration?")
            if name not in resident:
                raise AssertionError("Selected nonresident path")
            if error > budget:
                raise AssertionError("Selected predicted-unsafe path")
            totals["cost"] += cost
            totals["error"] += error
            totals["count"] += 1
            totals["fallback"] += fallback
            totals["switch"] += key in previous and previous[key] != name
            totals["reference"] += name == REFERENCE
            max_error = max(max_error, error)
            selections[name] += 1
            phase_selections.setdefault(obs.phase.name, Counter())[name] += 1
            phase_costs[obs.phase.name] += cost
            phase_fallbacks[obs.phase.name] += fallback
            token_costs[obs.token] += cost
            previous[key] = name
    count = totals["count"]
    if not count:
        raise ValueError("Empty observation trajectory")
    return dict(total_cost_coordinate=totals["cost"], mean_projection_cost=totals["cost"] / count,
                mean_token_projection_cost=statistics.mean(token_costs.values()), projections=count,
                max_predicted_local_error=max_error, mean_predicted_local_error=totals["error"] / count,
                predicted_bound_violations=0, forced_fallback_fraction=totals["fallback"] / count,
                fp32_fraction=totals["reference"] / count, switch_fraction=totals["switch"] / count,
                selections=dict(selections), phase_selections={p: dict(c) for p, c in phase_selections.items()},
                phase_total_cost_coordinate=dict(phase_costs), phase_fallbacks=dict(phase_fallbacks))


def resident_subsets(regions, budget, cap, n_layers, width, rows):
    # Eliminate only globally impossible candidates (no fitted-domain evidence).
    # A candidate's availability does NOT imply the predictor bounds true error.
    usable = [n for n in OPTIONAL if any(n in r and r[n].classification(budget) != "impossible"
                                         for r in regions.values())]
    mandatory = (REFERENCE, DEPLOYMENT)
    if sidecar_bytes(mandatory, n_layers, width, rows) > cap:
        raise ValueError("Sidecar cap cannot accommodate the required FP32 fallback; fail closed")
    for i in range(len(usable) + 1):
        for extra in combinations(usable, i):
            resident = tuple(n for n in NATIVE_ONLY if n in (*mandatory, *extra))
            if sidecar_bytes(resident, n_layers, width, rows) <= cap:
                yield resident


def experiment(regions, layers, phases, tokens, tune_tokens, seed, ood, cap, width, rows,
               budget, k, memory_share, direct, switch_fraction):
    train = list(trajectory(regions, layers, phases, tune_tokens, seed, ood))
    heldout = list(trajectory(regions, layers, phases, tokens, seed + 1, ood))
    def run(samples, resident, strategy):
        return execute(regions, samples, resident, strategy, budget, k, memory_share,
                       direct, switch_fraction)
    plans = list(resident_subsets(regions, budget, cap, len(layers), width, rows))
    # Plan memory on the tuning sequence, not the candidate evaluation sequence.
    evaluated = [(run(train, r, "adaptive")["total_cost_coordinate"],
                  sidecar_bytes(r, len(layers), width, rows), r) for r in plans]
    _, extra, plan = min(evaluated)
    adaptive = dict(run(heldout, plan, "adaptive"), resident=list(plan), sidecar_bytes=extra)
    statics = {}
    for candidate in NATIVE_ONLY:
        resident = tuple(n for n in NATIVE_ONLY if n in (REFERENCE, DEPLOYMENT, candidate))
        size = sidecar_bytes(resident, len(layers), width, rows)
        if size > cap:
            continue
        statics[candidate] = dict(run(heldout, resident, candidate), resident=list(resident),
                                  sidecar_bytes=size, tune_cost=run(train, resident, candidate)["total_cost_coordinate"])
    comparator = min(statics, key=lambda n: statics[n]["tune_cost"])
    baseline = statics[comparator]
    # Lower cost coordinates are better. This is a modeled projection work
    # ratio, never report as token/s or physical latency.
    return dict(adaptive=adaptive, guarded_static=statics, tuning_selected_static=comparator,
                modeled_projection_cost_ratio_static_over_adaptive=
                    baseline["total_cost_coordinate"] / adaptive["total_cost_coordinate"],
                tuning_plans=len(plans))


def report(result, path):
    lines = ["# Simulated edge CPU policy replay", "",
             "**Simulation, not physical device or whole-model benchmark.**",
             "", "All ratios below are modeled projection-cost ratios, NOT throughput.",
             f"Policy key: `{result['policy_key']}`; source SHA256: `{result['policy_sha256']}`.",
             f"Layers: {result['layers']}; evaluation tokens: {result['tokens']}, tuning tokens: {result['tune_tokens']}.",
             f"Feature: {result['feature']}; synthetic out-of-domain injection rate: {result['ood_rate']}.",
             "", "| Profile | Sidecar cap (MiB) | Budget | Memory share | Switch penalty | k | Resident paths | Guarded static | Modeled cost ratio | Forced FP32 fallback | Max predicted local error |",
             "|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|"]
    for c in result["cases"]:
        a = c["adaptive"]
        lines.append(f"| {c['profile']} | {c['sidecar_cap_mib']:g} | {c['budget']:.3f} | {c['memory_share']:.2f} | "
                     f"{c['switch_fraction']:.3f} | {c['k']} | {', '.join(a['resident'])} | "
                     f"{c['tuning_selected_static']} | {c['modeled_projection_cost_ratio_static_over_adaptive']:.4f} | "
                     f"{a['forced_fallback_fraction']:.2%} | {a['max_predicted_local_error']:.4f} |")
    if result.get("infeasible_caps"):
        lines += ["", "## Infeasible memory limits", "",
                  "A cap below the mandatory FP32 payload has no valid deployment policy. "
                  "The simulator records infeasibility rather than pretending the fallback fits.", ""]
    lines += ["", "## Interpretation / limitations", "",
              "- A ratio above 1 means the simulated adaptive path has lower modeled projection cost than the guarded static comparator. A ratio below 1 is worse.",
              "- Comparison is on identical synthetic features and hardware phases. The static precision and adaptive residency plan are picked on a separate seeded tuning trace.",
              "- Sidecar capacities count only additional gate/up payloads (FP32 reference plus optional quantized variants). Deployment Q4 weights, other model layers, KV cache, graph, allocator overhead and peak RSS are not included. No dynamic reload is simulated.",
              "- Local error is the archived affine fit plus margin, not observed inference error, model-level quality or a rigorous upper bound. Zero *predicted* violations are guaranteed by the simulated guard, not a measured safety result.",
              "- The unknown-hardware phase intentionally occupies one quarter of the stress trajectory and forces FP32 fallback; it is not an estimate of field failure frequency. A cap below required FP32 storage is infeasible.",
              "- Archive mode uses archived idle/contended costs. Edge modes deliberately assume a cost blend: archived idle costs treated as compute proxy; relative GGML block bytes times W4 idle cost treated as traffic proxy; dimensionless multipliers stress them. No claimed hardware mapping.",
              "- Switch penalties are assumed percentages of the simulated FP32 projection cost. No live timing history or shared-activation preparation savings are modeled.",
              "- The simulation excludes all other model operators, actual kernel execution, thermal sensors, power and token-generation timing; measurements on real devices remain required.", ""]
    path.write_text("\n".join(lines))


def parse_csv(text, kind=float):
    values = [kind(v) for v in text.split(",")]
    if not values or any(not math.isfinite(v) for v in values):
        raise argparse.ArgumentTypeError("Expected finite comma-separated values")
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profiles", default="archive,edge-compute,edge-bandwidth")
    p.add_argument("--sidecar-caps-mib", default="672,850,1000")
    p.add_argument("--budget", default=None, help="Comma-separated local predicted-error budgets; default archived budget")
    p.add_argument("--memory-shares", default="0.25,0.75", help="Hypothetical edge traffic weighting; archive always 0")
    p.add_argument("--switch-fractions", default="0,0.02", help="Switch penalty fractions of FP32 projection cost")
    p.add_argument("--k", default=None, help="Comma-separated risk exponents; default archived k")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--tune-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=4533)
    p.add_argument("--ood-rate", type=float, default=.05)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--rows", type=int, default=3072)
    args = p.parse_args()
    profiles = args.profiles.split(",")
    caps = parse_csv(args.sidecar_caps_mib)
    shares = parse_csv(args.memory_shares)
    switches = parse_csv(args.switch_fractions)
    key, archived_k, feature, archived_budget, layers, regions = load(args.policy)
    budgets = parse_csv(args.budget) if args.budget else [archived_budget]
    ks = parse_csv(args.k, int) if args.k else [archived_k]
    if (any(x not in PROFILES for x in profiles) or not 4 <= args.tokens or not 4 <= args.tune_tokens
        or not 0 <= args.ood_rate <= 1 or args.width % 256 or args.width <= 0 or args.rows <= 0
        or any(x < 0 for x in caps) or any(not 0 <= x < 1 for x in budgets)
        or any(not 0 <= x <= 1 for x in shares) or any(x < 0 for x in switches)
        or any(not 1 <= k <= 1024 for k in ks)):
        raise ValueError("Invalid simulation configuration")
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(kind="hypothetical-projection-cost-simulation", policy_key=key,
                  policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
                  layers=layers, feature=feature, tokens=args.tokens, tune_tokens=args.tune_tokens,
                  width=args.width, rows=args.rows, seed=args.seed, ood_rate=args.ood_rate,
                  phases={name: [vars(phase) for phase in PROFILES[name]] for name in profiles}, cases=[])
    for profile in profiles:
        direct = profile == "archive"
        for cap in caps:
            for budget in budgets:
                for share in ([0] if direct else shares):
                    for switch in switches:
                        for k in ks:
                            if sidecar_bytes((REFERENCE, DEPLOYMENT), len(layers), args.width, args.rows) > cap * MIB:
                                # Continue with other valid scenarios. Record an
                                # infeasible configuration explicitly, not fabricated output.
                                result.setdefault("infeasible_caps", []).append(dict(profile=profile, cap_mib=cap,
                                    required_fallback_mib=sidecar_bytes((REFERENCE, DEPLOYMENT), len(layers), args.width, args.rows) / MIB))
                                continue
                            experiment_result = experiment(regions, layers, PROFILES[profile], args.tokens,
                                args.tune_tokens, args.seed, args.ood_rate, int(cap * MIB), args.width, args.rows,
                                budget, k, share, direct, switch)
                            result["cases"].append(dict(profile=profile, sidecar_cap_mib=cap, budget=budget,
                                memory_share=share, switch_fraction=switch, k=k, **experiment_result))
    (args.out / "simulation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    report(result, args.out / "summary.md")
    fields = ["profile", "sidecar_cap_mib", "budget", "memory_share", "switch_fraction", "k",
              "tuning_selected_static", "modeled_projection_cost_ratio_static_over_adaptive",
              "adaptive_sidecar_mib", "forced_fallback_fraction", "max_predicted_local_error",
              "predicted_bound_violations", "fp32_fraction", "adaptive_switch_fraction"]
    with (args.out / "sensitivity.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in result["cases"]:
            row = {key: case[key] for key in fields if key in case}
            a = case["adaptive"]
            row.update(adaptive_sidecar_mib=a["sidecar_bytes"] / MIB,
                       forced_fallback_fraction=a["forced_fallback_fraction"],
                       max_predicted_local_error=a["max_predicted_local_error"],
                       predicted_bound_violations=a["predicted_bound_violations"],
                       fp32_fraction=a["fp32_fraction"], adaptive_switch_fraction=a["switch_fraction"])
            writer.writerow(row)
    print(f"{len(result['cases'])} simulated sensitivity cases; {len(result.get('infeasible_caps', []))} infeasible configurations. Output: {args.out}")
    return 0 if result["cases"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, argparse.ArgumentTypeError) as error:
        print(f"Simulation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
