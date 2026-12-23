#!/usr/bin/env python3
"""Synthetic GGUF correctness smoke test for AArch64 via QEMU user-mode.

No timing/throughput is exported. Quantize the fixture with the already-built
host llama-quantize; pack and execute adaptive projections on emulated ARM.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

from test_llm_native import WIDTH, FFN, write_fixture, experiment


PATHS = ("wfp32-afp32", "w8-a8", "w4-a8", "w3-a8", "w6-a8", "w2-a8")


def fixture_policy():
    # Fixture policy selects W4 where hardware is known, rejecting all other
    # nonreference candidates. Not a real Qwen3 calibration.
    return "nm-multi-v3-ggml-dot armfixture 1 peak_rms 0.1\n" + "".join(
        f"0 {p} {name} {h} 16 0 999 0 0 0 0 0 {error} 0 {cost} 0 0 0\n"
        for p in (0, 1) for h in (0, 1) for name in PATHS
        for error, cost in [(0, 10) if name == "wfp32-afp32" else
                            (.01, 1) if name == "w4-a8" else (.2, 1)])


def checked(command):
    result = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command}\n{result.stderr[-6000:]}")
    return result.stdout


def smoke(args):
    arm = [args.qemu, "-L", args.sysroot, "-cpu", args.cpu, args.runner]
    profile = checked([*arm, "--check-cpu"]).strip()
    assert "armv8-neon" in profile, profile
    checked([*arm, "--self-test"])
    listing = checked([*arm, "--list-precisions", "--weight-backend", "ggml", "--native-only", "1"])
    assert tuple(line.split("\t")[0] for line in listing.splitlines()) == PATHS
    report = {"kind": "QEMU functional smoke (not performance)", "emulated_cpu": args.cpu,
              "profile": profile, "kernel_self_test": "passed", "forced_paths": [], "paired_probes": []}
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        ref, deck = directory / "reference.gguf", directory / "deployment.gguf"
        write_fixture(ref, "qwen3")
        checked([args.quantizer, "--tensor-type", r"^blk\.0\.ffn_(gate|up)\.weight$=q4_k",
                 ref, deck, "Q4_K_M", "1"])
        shapes = ["--width", WIDTH, "--ffn-width", FFN, "--layers", "0"]
        variants = ["--variant-dir", directory, "--variant-id", "arm-fixture"]
        checked([*arm, "--pack-variants", ref, *shapes, *variants])
        requests = directory / "requests.tsv"
        requests.write_text("arm-fixture\ttrace\tidle\t0\t3\t" +
                            "Synthetic Qwen3 graph on emulated ARM NEON.".encode().hex() + "\n")
        base = [*arm, "--model", deck, "--requests", requests, "--threads", "1", "--context", "128",
                "--stress", "clean", "--arch", "qwen3", "--depth", "1", *shapes]
        native = [*variants, "--native-only", "1"]

        def run(mode, flags):
            log = directory / "trace.tsv"
            log.write_text(checked([*base, "--mode", mode, *flags]))
            cases, rows = experiment.read_traces(log)
            assert len(cases) == 1 and cases[0]["scored"] == 3 and len(rows) == 6
            assert math.isfinite(cases[0]["nll"])
            return rows

        for name in PATHS:
            rows = run("multi-forced", [*native, "--precision", name])
            assert all(r["precision"] == name and not r["fallback"] for r in rows), name
            report["forced_paths"].append(name)
            rows = run("multi-probe", [*native, "--precision", name])
            assert all(math.isfinite(r[k]) and r[k] >= 0
                       for r in rows for k in ("weight_error", "activation_error", "joint_error")), name
            report["paired_probes"].append(name)
        rows = run("multi-scored", native)
        assert all(r["precision"] == "wfp32-afp32" and r["fallback"] for r in rows)
        report["fallback"] = "passed (all 6 synthetic projection decisions)"
        policy = directory / "policy.txt"
        policy.write_text(fixture_policy())
        policy_flags = ["--multi-policy", policy, "--multi-policy-key", "armfixture", "--combined-error-budget", ".1"]
        rows = run("multi-scored", [*native, *policy_flags])
        for row in rows:
            if row["hardware"] in (0, 1):
                assert row["precision"] == "w4-a8"
            else:
                assert row["precision"] == "wfp32-afp32" and row["fallback"]
        report["runtime_selection"] = {"status": "passed", "choices": [r["precision"] for r in rows],
                                       "hardware": [r["hardware"] for r in rows]}
        obs = directory / "replay.tsv"
        obs.write_text("0 0 0 3 " + "0 1 " * (2 * len(PATHS)) + "\n")
        replay = checked([*arm, "--layers", "0", "--multi-replay", obs, *policy_flags,
                          "--native-only", "1", "--candidates", "1,40", "--replay-decisions", "1"])
        choices = [line.split("\t") for line in replay.splitlines() if line.startswith("choice\t")]
        assert choices and {r[5] for r in choices} == {"w4-a8"}, choices
        report["replay"] = {"status": "passed", "decisions": len(choices)}
        if args.compiled:
            # The caller must build with exactly fixture_policy() as its
            # NM_COMPILED_POLICY_FILE, not an archived model calibration.
            control = run("multi-scored", [*native, *policy_flags, "--all-layers", "1"])
            compiled = run("multi-scored", [*native, *policy_flags, "--all-layers", "1",
                                              "--compiled-policy", "1", "--prune-unused-weights", "1"])
            original_bytes = {r["resident_variant_bytes"] for r in control}
            pruned_bytes = {r["resident_variant_bytes"] for r in compiled}
            assert len(original_bytes) == len(pruned_bytes) == 1
            original_bytes, pruned_bytes = next(iter(original_bytes)), next(iter(pruned_bytes))
            assert original_bytes > pruned_bytes == WIDTH * FFN * 2 * 4
            for row in compiled:
                expected = "w4-a8" if row["hardware"] in (0, 1) else "wfp32-afp32"
                assert row["precision"] == expected
            report["compiled_and_pruned"] = {"status": "passed",
                "control_sidecar_bytes": original_bytes, "pruned_sidecar_bytes": pruned_bytes,
                "choices": [r["precision"] for r in compiled],
                "hardware": [r["hardware"] for r in compiled]}

    if args.all_layers:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            ref, deck = directory / "reference.gguf", directory / "deployment.gguf"
            depth = 28
            write_fixture(ref, "qwen3", depth)
            checked([args.quantizer, "--tensor-type", r"^blk\.[0-9]+\.ffn_(gate|up)\.weight$=q4_k",
                     ref, deck, "Q4_K_M", "1"])
            shapes = ["--width", WIDTH, "--ffn-width", FFN,
                      "--layers", ",".join(map(str, range(depth)))]
            variants = ["--variant-dir", directory, "--variant-id", "arm-all-layer-fixture"]
            checked([*arm, "--pack-variants", ref, *shapes, *variants])
            requests = directory / "requests.tsv"
            requests.write_text("all-layers\ttrace\tidle\t0\t1\t" +
                                "Synthetic 28 block all-layer Qwen3 graph.".encode().hex() + "\n")
            base = [*arm, "--model", deck, "--requests", requests, "--threads", "1", "--context", "128",
                    "--stress", "clean", "--arch", "qwen3", "--depth", depth, "--all-layers", "1",
                    *shapes, *variants, "--native-only", "1"]
            required = {(layer, p) for layer in range(depth) for p in (0, 1)}
            coverage = {}
            for mode, flags, expected in (("multi-forced", ["--precision", "w4-a8"], "w4-a8"),
                                           ("multi-scored", [], "wfp32-afp32")):
                log = directory / "trace.tsv"
                log.write_text(checked([*base, "--mode", mode, *flags]))
                cases, rows = experiment.read_traces(log)
                assert len(cases) == 1 and cases[0]["scored"] == 1 and len(rows) == 2 * depth
                assert {(r["layer"], r["projection"]) for r in rows} == required
                assert all(r["precision"] == expected and bool(r["fallback"]) == (mode == "multi-scored")
                           for r in rows)
                coverage[mode] = len(rows)
            report["all_layers"] = {"status": "passed", "depth": depth, "projection_coverage": coverage}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--quantizer", type=Path, required=True,
                        help="Host-native pinned llama-quantize built from the same source revision")
    parser.add_argument("--qemu", default="qemu-aarch64")
    parser.add_argument("--sysroot", default="/usr/aarch64-linux-gnu")
    parser.add_argument("--cpu", default="cortex-a53")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compiled", action="store_true",
                        help="also test a runner compiled with the exact fixture_policy() and sidecar liveness")
    parser.add_argument("--all-layers", action="store_true",
                        help="add synthetic 28-block coverage checks for forced and fallback modes")
    args = parser.parse_args()
    report = smoke(args)
    output = json.dumps(report, indent=2) + "\n"
    print(output, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
