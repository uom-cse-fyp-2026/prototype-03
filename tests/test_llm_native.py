#!/usr/bin/env python3
"""Exercise both complete decoder graphs with tiny generated GGUF fixtures."""

import argparse
from array import array
from collections import defaultdict
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import llm_experiment as experiment

WIDTH = 256
FFN = 512
TOKENS = ["<unk>", "<s>", "</s>", "▁"] + [f"<0x{i:02X}>" for i in range(256)]


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def value(kind, v):
    if kind == 8:
        return string(v)
    if kind == 9:
        subtype, data = v
        return struct.pack("<IQ", subtype, len(data)) + b"".join(value(subtype, item) for item in data)
    return struct.pack({4: "<I", 5: "<i", 6: "<f", 7: "<?"}[kind], v)


def metadata(arch, depth):
    return [
        ("general.architecture", 8, arch),
        ("general.name", 8, f"NeuroMinds synthetic {arch} graph"),
        ("general.file_type", 4, 0),
        (f"{arch}.context_length", 4, 512),
        (f"{arch}.embedding_length", 4, WIDTH),
        (f"{arch}.block_count", 4, depth),
        (f"{arch}.feed_forward_length", 4, FFN),
        (f"{arch}.attention.head_count", 4, 4),
        (f"{arch}.attention.head_count_kv", 4, 4),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-5),
        (f"{arch}.rope.dimension_count", 4, 64),
        ("tokenizer.ggml.model", 8, "llama"),
        ("tokenizer.ggml.tokens", 9, (8, TOKENS)),
        ("tokenizer.ggml.scores", 9, (6, [0.0] * len(TOKENS))),
        ("tokenizer.ggml.token_type", 9, (5, [2, 3, 3, 1] + [6] * 256)),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.unknown_token_id", 4, 0),
        ("tokenizer.ggml.add_bos_token", 7, True),
    ]


def tensor_shapes(arch, depth):
    dims = {
        "token_embd.weight": (WIDTH, len(TOKENS)),
        "output_norm.weight": (WIDTH,),
        "output.weight": (WIDTH, len(TOKENS)),
    }
    block = {
        "attn_norm.weight": (WIDTH,),
        "attn_q.weight": (WIDTH, WIDTH),
        "attn_k.weight": (WIDTH, WIDTH),
        "attn_v.weight": (WIDTH, WIDTH),
        "attn_output.weight": (WIDTH, WIDTH),
        "ffn_norm.weight": (WIDTH,),
        "ffn_gate.weight": (WIDTH, FFN),
        "ffn_up.weight": (WIDTH, FFN),
        "ffn_down.weight": (FFN, WIDTH),
    }
    if arch == "qwen3":
        block["attn_q_norm.weight"] = (64,)
        block["attn_k_norm.weight"] = (64,)
    dims.update({f"blk.{layer}.{name}": shape for layer in range(depth) for name, shape in block.items()})
    return dims


def write_fixture(path, arch, depth=1):
    rng = random.Random(41)
    info, weights = {}, bytearray()
    for name, dims in tensor_shapes(arch, depth).items():
        count = dims[0] * (dims[1] if len(dims) == 2 else 1)
        data = array("f", ((1.0 if len(dims) == 1 else rng.uniform(-.08, .08)) for _ in range(count)))
        info[name] = (dims, 0, len(weights))
        weights += data.tobytes()
        weights += bytes(-len(weights) % 32)
    write_gguf(path, metadata(arch, depth), info, weights)


def write_gguf(path, attrs, info, weights):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(info), len(attrs)))
    for name, kind, item in attrs:
        header += string(name) + struct.pack("<I", kind) + value(kind, item)
    for name, (dims, dtype, offset) in info.items():
        header += string(name) + struct.pack("<I", len(dims))
        header += struct.pack(f"<{len(dims)}Q", *dims)
        header += struct.pack("<IQ", dtype, offset)
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(bytes(-len(header) % 32))
        stream.write(weights)


def verify(binary, quantizer, arch):
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / f"{arch}.gguf"
        output = Path(folder) / f"{arch}.q4.gguf"
        request = Path(folder) / "requests.txt"
        policy = Path(folder) / "policy.txt"
        scored = Path(folder) / "scored.txt"
        write_fixture(source, arch)
        subprocess.run([quantizer, "--tensor-type", r"^blk\.0\.ffn_(gate|up)\.weight$=q4_k",
                        str(source), str(output), "Q4_K_M", "1"], check=True, capture_output=True)
        text = "Small fixtures exercise the complete transformer graph."
        request.write_text("fixture\tgeneration-timing\tidle\t0\t3\t" + text.encode().hex() + "\n")
        policy.write_text("0 0 100 1 .5 0 1\n0 1 100 1 .5 0 0\n")
        scored.write_text("0 0 1 0 8 2 1 2 1\n0 1 1 0 8 2 1 2 1\n")
        for mode in ("stock", "fp32", "a8", "probe", "parallel-probe", "activation", "adaptive", "scored"):
            args = [binary, "--model", str(output), "--mode", mode, "--requests", str(request),
                    "--threads", str(min(2, len(os.sched_getaffinity(0)))), "--context", "512",
                    "--stress", "clean", "--arch", arch, "--width", str(WIDTH), "--depth", "1",
                    "--layers", "0"]
            if mode in ("activation", "adaptive"):
                args += ["--policy", str(policy)]
            if mode == "scored":
                args += ["--scored-policy", str(scored)]
            result = subprocess.run(args, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"{arch}/{mode}: {result.stderr}")
            rows = [line.split("\t") for line in result.stdout.splitlines()]
            operations = [row for row in rows if row[0] == "op"]
            if len(operations) != (0 if mode == "stock" else 6):
                raise AssertionError(f"{arch}/{mode}: incorrect number of executed projections")
            if mode == "activation" and {int(row[4]) for row in operations} != {0, 1}:
                raise AssertionError(f"{arch}: adaptive siblings failed to select two different paths")
            if not any(row[0] == "result" and row[4] == "3" for row in rows):
                raise AssertionError(f"{arch}/{mode}: no completed decode")
        alias = "qwen3-4b" if arch == "qwen3" else "mistral-7b-v0.3"
        fixture = {**experiment.MODELS[alias], "hidden": WIDTH, "layers": 1, "projections": [0]}
        args = SimpleNamespace(model=alias, threads=1, context=512)
        with patch.object(experiment, "BINARY", Path(binary)), patch.dict(experiment.MODELS, {alias: fixture}):
            cases, projections = experiment.native(
                args, Path(folder), "driver", output, "probe",
                [experiment.request("wrapper", text, task="generation-timing", tokens=3)],
            )
        if len(cases) != 1 or cases[0]["decode_steps"] != 3 or len(projections) != 6:
            raise AssertionError(f"{arch}: Python/native experiment protocol mismatch")
        if arch == "qwen3":
            verify_multi(binary, source, output, Path(folder), arch)
    print(f"{arch}: eight legacy native modes completed a full synthetic decode")


def verify_multi(binary, source, deployment, folder, arch):
    shapes = ["--width", str(WIDTH), "--ffn-width", str(FFN), "--layers", "0"]
    variant_options = ["--variant-dir", str(folder), "--variant-id", "fixture-v1"]
    subprocess.run([binary, "--pack-variants", str(source), *shapes, *variant_options],
                   check=True, capture_output=True)
    listed = subprocess.check_output([binary, "--list-precisions"], text=True).splitlines()
    configs = {row.split("\t")[0]: row.split("\t")[1:] for row in listed}
    expected = ({f"{weight}-{activation}" for weight in ("wfp32", "w8", "w4", "w3")
                 for activation in ("afp32", "abf16", "a8", "a4")} |
                {"w6-afp32", "w6-abf16", "w6-a8", "w2-a8", "w4-a6"})
    assert set(configs) == expected and len(listed) == len(expected)
    assert configs["w8-a8"][1] == "Q8_0" and configs["w4-a8"][1] == "Q8_K"
    request = folder / "multi-requests.tsv"
    text = "The same identified teacher forced prompts exercise the decoder and projections."
    request.write_text(f"fixture\ttrace\tidle\t0\t3\t{text.encode().hex()}\n")
    out = folder / "multi-log.tsv"
    base = [binary, "--model", str(deployment), "--requests", str(request),
            "--threads", str(min(2, len(os.sched_getaffinity(0)))), "--context", "512",
            "--stress", "clean", "--arch", arch, "--depth", "1", *shapes]

    def native(mode, options, error=None):
        result = subprocess.run([*base, "--mode", mode, *options], capture_output=True, text=True)
        if error:
            assert result.returncode and error in result.stderr, result.stderr
            return None
        if result.returncode:
            raise RuntimeError(f"fixture {mode} {options}: {result.stderr}")
        out.write_text(result.stdout)
        cases, traces = experiment.read_traces(out)
        assert len(cases) == 1 and cases[0]["scored"] == 3 and len(traces) == 6
        return cases[0]["nll"], traces

    legacy_a8, _ = native("a8", [])
    legacy_fp, _ = native("fp32", [])
    for name in sorted(configs):
        score, traces = native("multi-forced", [*variant_options, "--precision", name])
        assert {row["precision"] for row in traces} == {name}
        assert {row["fallback"] for row in traces} == {0}
        assert {row["joint_error"] for row in traces} == {-1}
        if name == "w4-a8":
            assert score == legacy_a8
        if name == "w4-afp32":
            assert score == legacy_fp
        score, traces = native("multi-probe", [*variant_options, "--precision", name])
        assert score == legacy_fp
        for row in traces:
            for key in ("weight_error", "activation_error", "joint_error"):
                assert math.isfinite(row[key]) and row[key] >= 0
            if name.endswith("-afp32"):
                assert row["activation_error"] == 0 and row["weight_error"] == row["joint_error"]
            if name.startswith("wfp32-"):
                assert row["weight_error"] == 0 and row["activation_error"] == row["joint_error"]

    policy = folder / "multi-policy.txt"
    header = "nm-multi-v3 fixture-machine 40 peak_rms 0.1\n"
    policy_rows = "".join(
        f"0 {projection} {precision} {hardware} 16 0 999 0 0 0 0 0 {prediction} 0 {cost} 0 0 0\n"
        for projection in (0, 1) for hardware in (0, 1)
        for precision, prediction, cost in (("wfp32-afp32", 0, 10), ("w4-a4", .05, 5), ("w4-a8", .2, 1))
    )
    policy.write_text(header + policy_rows)
    flags = ["--multi-policy", str(policy)]
    _, default = native("multi-scored", variant_options)
    native("multi-scored", [*variant_options, *flags, "--multi-policy-key", "stale"], "calibration identity")
    native("multi-scored", [*variant_options, "--multi-policy", str(folder / "missing.txt")], "Cannot read")
    assert all(row["fallback"] and row["precision"] == "wfp32-afp32" for row in default)
    assert all(row["feature_us"] == 0 and row["a8_residual"] == -1 for row in default)
    for up, gate in zip(default[::2], default[1::2]):
        assert up["hardware"] == gate["hardware"]
    assert {row["resident_variant_bytes"] for row in default} == {WIDTH * FFN * 2 * 4}
    key = ["--multi-policy-key", "fixture-machine"]
    _, runtime = native("multi-scored", [*variant_options, *flags, *key])
    assert {row["precision"] for row in runtime} == {"wfp32-afp32"}
    checked = subprocess.run([*base, "--mode", "multi-scored", *variant_options, *flags, *key],
                             capture_output=True, text=True, check=True)
    assert "calibrated k=40" in checked.stderr
    measurements = folder / "replay-input.tsv"
    # Two observations in one prompt followed by the first observation in another prompt.
    packet = " ".join(["0 1"] * (2 * len(configs)))
    measurements.write_text(f"0 0 0 3 {packet}\n0 0 1 3 {packet}\n1 0 0 3 {packet}\n")
    replay_command = [binary, "--layers", "0", "--multi-replay", str(measurements), *flags, *key,
                      "--combined-error-budget", "0.1", "--candidates", "1,40", "--replay-decisions", "1"]
    replay = subprocess.check_output(replay_command, text=True)
    assert replay == subprocess.check_output(replay_command, text=True)
    choices = [line.split("\t") for line in replay.splitlines() if line.startswith("choice\t")]
    for k, precision in (("1", "w4-a4"), ("40", "wfp32-afp32")):
        selected = [row for row in choices if row[1] == k]
        assert [row[5] for row in selected] == [precision] * 6
        assert [row[8] for row in selected] == ["-", "-", precision, precision, "-", "-"]
        assert all(int(row[7]).bit_count() == 2 for row in selected)
    assert {row[5] for row in choices if row[1] == "40"} == {row["precision"] for row in runtime}
    native("multi-scored", [*variant_options, "--variant-memory-mib", "0"], "memory budget")
    native("multi-forced", ["--variant-dir", str(folder), "--variant-id", "other", "--precision", "w3-a4"],
           "variant identity")
    native("multi-forced", ["--precision", "w5-a4"], "Unknown precision configuration")
    policy.write_text(header + policy_rows + policy_rows.splitlines(keepends=True)[0])
    native("multi-scored", [*variant_options, *flags, "--multi-policy-key", "fixture-machine"], "Duplicate")
    # The registry, policy schema, replay row width, and emitted masks must
    # agree on the restricted six paths. The legacy 21/29-path modes are unchanged.
    native_flags = ["--native-only", "1"]
    restricted = [line.split("\t")[0] for line in subprocess.check_output(
        [binary, "--list-precisions", "--weight-backend", "ggml", *native_flags], text=True).splitlines()]
    expected = ["wfp32-afp32", "w8-a8", "w4-a8", "w3-a8", "w6-a8", "w2-a8"]
    assert restricted == expected
    bad = subprocess.run([binary, "--list-precisions", "--weight-backend", "anyprec", *native_flags],
                         capture_output=True, text=True)
    assert bad.returncode and "incompatible" in bad.stderr
    for name in restricted:
        score, traces = native("multi-forced", [*variant_options, *native_flags, "--precision", name])
        full_score, _ = native("multi-forced", [*variant_options, "--precision", name])
        assert score == full_score
        assert {row["precision"] for row in traces} == {name}
    native("multi-forced", [*variant_options, *native_flags, "--precision", "w4-a4"],
           "Unknown precision configuration")
    # Provide the full six paths at every projection/hardware location, but
    # make W4/A8 competitive and all nonreference rivals exceed the local budget.
    restricted_policy = "nm-multi-v3-ggml-dot fixture-machine 1 peak_rms 0.1\n" + "".join(
        f"0 {projection} {name} {hardware} 16 0 999 0 0 0 0 0 {error} 0 {cost} 0 0 0\n"
        for projection in (0, 1) for hardware in (0, 1)
        for name in restricted for error, cost in [
            (0, 10) if name == "wfp32-afp32" else (.01, 1) if name == "w4-a8" else (.2, 1)])
    policy.write_text(restricted_policy)
    native("multi-scored", [*variant_options, *flags, *key], "calibration identity")
    _, narrowed = native("multi-scored", [*variant_options, *native_flags, *flags, *key])
    assert {r["precision"] for r in narrowed} <= set(restricted)
    assert all(r["eligible_mask"] < 2**len(restricted) for r in narrowed)
    packet = " ".join(["0 1"] * (2 * len(restricted)))
    measurements.write_text(f"0 0 0 3 {packet}\n")
    replay = subprocess.check_output([*replay_command, *native_flags], text=True)
    assert {row.split("\t")[5] for row in replay.splitlines() if row.startswith("choice\t")} == {"w4-a8"}
    print("Native-only six-path registry, forced-path parity, policy isolation, fallback and replay verified")
    print("qwen3: all 21 forced and paired-probe paths, legacy equality, variant loading and fallback verified")
    verify_anyprec(binary, folder, native, legacy_fp, replay_command, measurements, policy, flags, key)


def write_parent(folder, identity, depth=1):
    # Independent MSB-first fixture. Each lane holds four bytes in reverse order.
    assert WIDTH == 256
    payload, info = bytearray(), {}
    dense = {bits: bytearray() for bits in range(3, 9)}
    references = {bits: {} for bits in dense}

    def tensor(name, dims, dtype, data):
        info[name] = (dims, dtype, len(payload))
        payload.extend(data)
        payload.extend(bytes(-len(payload) % 32))

    for projection, kind in enumerate(("up", "gate")):
        name = f"blk.0.ffn_{kind}.weight"
        codes = bytearray()
        labels = [bytes((i * 73 + r * 37 + projection * 57) % 256 for i in range(WIDTH)) for r in range(FFN)]
        for shift in reversed(range(8)):
            for row in labels:
                plane = bytes(sum(((v >> shift) & 1) << (7 - j) for j, v in enumerate(row[i:i+8]))
                              for i in range(0, WIDTH, 8))
                for lane in range(8):
                    codes.extend(plane[lane::8][::-1])
        tensor(name + ".qweight", (WIDTH // 32, 8 * FFN), 26, codes)  # GGML I32
        for bits, values in dense.items():
            lut = bytearray()
            references[bits][name] = ((WIDTH, FFN), 0, len(values))
            for r, row in enumerate(labels):
                table = [(i - (1 << (bits - 1)) + r % 7) / (16 << bits) for i in range(1 << bits)]
                lut.extend(struct.pack(f"<{len(table)}e", *table))
                values.extend(array("f", (table[label >> (8 - bits)] for label in row)).tobytes())
            tensor(f"{name}.lut{bits}", (1 << bits, FFN), 1, lut)

    for layer in range(1, depth):
        for name, (dims, dtype, offset) in list(info.items())[:14]:
            info[name.replace("blk.0.", f"blk.{layer}.")] = (dims, dtype, offset + layer * len(payload))
    attrs = [("nm.variant.source", 8, identity)]
    write_gguf(folder / "parent.gguf", attrs + [("nm.variant.precision", 8, "parent")], info, payload * depth)
    if depth == 1:
        for bits in dense:
            write_gguf(folder / f"ref{bits}.gguf", attrs + [("nm.variant.precision", 8, "wfp32")],
                       references[bits], dense[bits])


def verify_anyprec(binary, folder, native, legacy_fp, replay_command, measurements, policy, flags, key):
    backend = ["--weight-backend", "anyprec"]
    options = [*backend, "--variant-dir", str(folder), "--variant-id", "fixture-v1"]
    listed = subprocess.check_output([binary, "--list-precisions", *backend], text=True).splitlines()
    names = [row.split("\t")[0] for row in listed]
    assert set(names) == ({f"w{w}-{a}" for w in ("fp32", *range(3, 9))
                           for a in ("afp32", "abf16", "a8", "a4")} | {"w4-a6"})
    native("multi-forced", [*options, "--precision", "w2-a8"], "Unknown precision")
    native("multi-forced", [*options, "--precision", "w4-afp32"], "missing")
    native("multi-scored", [*options, *flags, *key], "calibration identity")
    write_parent(folder, "fixture-v1")
    size = 2 * FFN * (WIDTH + 1008)
    for bits in range(3, 9):
        (folder / f"ref{bits}.gguf").replace(folder / "wfp32.gguf")
        for name in (item for item in names if item.startswith(f"w{bits}-")):
            precision = [*options, "--precision", name]
            _, forced = native("multi-forced", precision)
            assert all(row["precision"] == name and row["resident_variant_bytes"] == size for row in forced)
            score, rows = native("multi-probe", precision)
            assert score == legacy_fp
            for row in rows:
                assert row["weight_error"] < 2e-6, (name, row)
                assert abs(row["activation_error"] - row["joint_error"]) < 2e-6
    native("multi-forced", [*options, "--precision", "w5-a8", "--variant-memory-mib", "1"], "memory budget")
    policy.write_text("nm-multi-v3-anyprec fixture-machine 1 peak_rms 0.1\n" + "".join(
        f"0 {p} {name} {h} 16 0 999 0 0 0 0 0 0 0 {cost} 0 0 0\n"
        for h in (0, 1) for p in (0, 1)
        for name, cost in (("wfp32-afp32", 10), (("w5-a8", "w7-a4")[p], 1))))
    _, adaptive = native("multi-scored", [*options, *flags, *key])
    # Short requests may finish before the monitor has collected two samples.
    for row in adaptive:
        expected = ("w5-a8", "w7-a4")[row["projection"]] if row["hardware"] in (0, 1) else "wfp32-afp32"
        assert row["precision"] == expected and row["resident_variant_bytes"] == size + 2 * FFN * WIDTH * 4
    measurements.write_text("0 0 0 3 " + "0 1 " * (2 * len(names)) + "\n")
    replay = subprocess.check_output([*replay_command, *backend], text=True)
    assert [row.split("\t")[5] for row in replay.splitlines() if row.startswith("choice\t")] == ["w5-a8", "w7-a4"] * 2
    with (folder / "parent.gguf").open("r+b") as stream:
        stream.truncate(4096)
    native("multi-forced", [*options, "--precision", "w6-afp32"], "tensor")
    print("qwen3: AnyPrecision W3–W8 matched dense references, mixed gate/up selection and replay verified")


def verify_all_layers(binary, quantizer):
    config = experiment.MODELS["qwen3-0.6b"]
    depth, layers = config["layers"], config["projections"]
    assert layers == list(range(28))
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        source, deployment = folder / "reference.gguf", folder / "deployment.gguf"
        input_path, output = folder / "requests.tsv", folder / "output.tsv"
        write_fixture(source, "qwen3", depth)
        subprocess.run([quantizer, "--tensor-type", r"^blk\.[0-9]+\.ffn_(gate|up)\.weight$=q4_k",
                        source, deployment, "Q4_K_M", "1"], check=True, capture_output=True)
        layer_args = ["--layers", ",".join(map(str, layers))]
        shapes = ["--width", str(WIDTH), "--ffn-width", str(FFN)]
        variants = ["--variant-dir", str(folder), "--variant-id", "all-layer-fixture"]
        subprocess.run([binary, "--pack-variants", str(source), *shapes, *layer_args, *variants],
                       check=True, capture_output=True)
        request = experiment.request("all-layers", "The complete synthetic decoder exercises every gate and up projection.",
                                     tokens=2)
        input_path.write_text("\t".join(map(str, request)) + "\n")
        base = [binary, "--model", str(deployment), "--requests", str(input_path),
                "--threads", str(min(2, len(os.sched_getaffinity(0)))), "--context", "512", "--stress", "clean",
                "--arch", "qwen3", "--depth", str(depth), "--all-layers", "1", *shapes]
        required = {(layer, projection) for layer in layers for projection in range(2)}
        registry = subprocess.check_output([binary, "--list-precisions"], text=True).splitlines()
        modes = [("stock", []), ("multi-scored", [*variants, "--variant-memory-mib", "1536"])]
        modes.extend(("multi-forced", [*variants, "--precision", row.split("\t")[0]]) for row in registry)
        write_parent(folder, "all-layer-fixture", depth)
        modes.append(("multi-scored", [*variants, "--weight-backend", "anyprec"]))
        for mode, options in modes:
            result = subprocess.run([*base, *layer_args, "--mode", mode, *options], capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            output.write_text(result.stdout)
            cases, operations = experiment.read_traces(output)
            assert len(cases) == 1 and cases[0]["decode_steps"] == 2
            seen = defaultdict(set)
            for row in operations:
                key = (row["layer"], row["projection"])
                assert key not in seen[row["token"]]
                seen[row["token"]].add(key)
            assert seen == ({} if mode == "stock" else {0: required, 1: required})
            if mode == "multi-scored":
                assert {row["loaded_mask"].bit_count() for row in operations} == {29 if "anyprec" in options else 21}
                assert all(row["precision"] == "wfp32-afp32" and row["fallback"] for row in operations)
        insufficient = subprocess.run([*base, *layer_args, "--mode", "multi-scored", *variants,
                                       "--variant-memory-mib", "30"], capture_output=True, text=True)
        assert insufficient.returncode and "memory budget" in insufficient.stderr
        incomplete = subprocess.run([*base, "--layers", ",".join(map(str, layers[:-1])), "--mode", "stock"],
                                    capture_output=True, text=True)
        assert incomplete.returncode and "requires every layer" in incomplete.stderr
    print("qwen3 28-block fixture: 56 projections per token across all 21 forced precisions and multi-scored mode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    binary, quantizer = (str((args.build / "bin" / name).resolve()) for name in ("nm-llm", "llama-quantize"))
    subprocess.run([binary, "--self-test"], check=True)
    for arch in ("qwen3", "llama"):
        verify(binary, quantizer, arch)
    verify_all_layers(binary, quantizer)
