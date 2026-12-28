#!/usr/bin/env python3
"""Build the model-independent native runner and prepare its pinned assets."""

import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "configs/llm-models.json").read_text(encoding="utf-8"))
MODELS = {
    alias: {**model, "all_layers": model["projections"] == "all",
            "projections": list(range(model["layers"])) if model["projections"] == "all" else model["projections"]}
    for alias, model in CATALOG["models"].items()
}
DEPS = ROOT / ".deps"
BUILD = ROOT / os.environ.get("NM_LLM_BUILD_DIR", "build/llm")
BINARY = BUILD / "bin/nm-llm"
WEIGHT_VARIANTS = ("wfp32", "w8", "w6", "w3", "w2")


def projection_names(model):
    for layer in model["projections"]:
        for projection in ("up", "gate"):
            yield f"model.layers.{layer}.mlp.{projection}_proj.weight", f"blk.{layer}.ffn_{projection}.weight"


def validate_safetensors(path, model):
    remaining = {name for name, _ in projection_names(model)}
    for name in weight_files(path):
        file = path / name
        with file.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            payload_size = file.stat().st_size - 8 - length
            if not 0 < length <= 100_000_000 or payload_size <= 0:
                raise ValueError(f"Invalid Safetensors header length in {name}")
            headers = json.loads(stream.read(length))
        spans = []
        for tensor, info in headers.items():
            if tensor == "__metadata__":
                continue
            first, last = info["data_offsets"]
            if not 0 <= first <= last <= payload_size:
                raise ValueError(f"Invalid Safetensors offset for {tensor} in {name}")
            spans.append((first, last))
            if tensor in remaining:
                shape = [model["intermediate"], model["hidden"]]
                if info["shape"] != shape or info["dtype"] != "BF16" or last - first != 2 * shape[0] * shape[1]:
                    raise ValueError(f"Incompatible checkpoint projection {tensor}")
                remaining.remove(tensor)
        end = 0
        for first, last in sorted(spans):
            if first != end:
                raise ValueError(f"Noncontiguous tensor data in {name}")
            end = last
        if end != payload_size:
            raise ValueError(f"Incomplete Safetensors payload in {name}")
    if remaining:
        raise ValueError(f"Missing checkpoint projections: {', '.join(sorted(remaining))}")


def log(message):
    print(message, file=sys.stderr, flush=True)


def run(args, **kwargs):
    argv = list(map(str, args))
    log("+ " + " ".join(argv))
    return subprocess.run(argv, check=True, **kwargs)


def sha_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def locked(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
        json.dump(value, fp, indent=2, allow_nan=False)
        fp.write("\n")
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def install_hook(source):
    path = source / "src/llama-graph.cpp"
    text = path.read_text(encoding="utf-8")
    ffn = text.index("ggml_tensor * llm_graph_context::build_ffn(")
    before, after = text[:ffn], text[ffn:]
    up = "    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;"
    gate = "                    cur = build_lora_mm(gate, cur);"
    if after.count(up) != 1 or after.count(gate) != 1:
        raise RuntimeError("Pinned llama.cpp FFN hook contract changed")
    after = after.replace(up, """    ggml_tensor * tmp = nullptr;
    ggml_tensor * nm_gate = nullptr;
    if (n_tokens == 1 && type_gate == LLM_FFN_PAR && type_op == LLM_FFN_SILU &&
            !up_b && !gate_b && !act_scales && (!loras || loras->empty())) {
        nm_llm::append_ffn(ctx0, cur, up, gate, il, tmp, nm_gate);
    }
    if (!tmp) {
        tmp = up ? build_lora_mm(up, cur) : cur;
    }""", 1).replace(gate, "                    cur = nm_gate ? nm_gate : build_lora_mm(gate, cur);", 1)
    path.write_text('#include "inspector.hpp"\n' + before + after, encoding="utf-8")
    # CPU overrides in this pinned upstream version normally *still* consider
    # extra (repacked) CPU buffers. Reserve one explicit regex for our custom
    # FFN graph so only these weights are forced to ordinary CPU storage.
    loader = source / "src/llama-model-loader.cpp"
    text = loader.read_text(encoding="utf-8")
    old = "if (overrides->buft == ggml_backend_cpu_buffer_type()) {"
    replacement = r'''if (overrides->buft == ggml_backend_cpu_buffer_type() &&
                        std::string(overrides->pattern) == R"nm((?:^blk\.[0-9]+\.ffn_(?:up|gate)\.weight$))nm") {
                        buft = overrides->buft;
                        LLAMA_LOG_INFO("NeuroMinds raw FFN buffer: %s\n", tensor_name.c_str());
                    } else if (overrides->buft == ggml_backend_cpu_buffer_type()) {'''
    if text.count(old) != 1:
        raise RuntimeError("Pinned llama.cpp tensor buffer override contract changed")
    loader.write_text(text.replace(old, replacement, 1), encoding="utf-8")
    # Reuse the *entire* pinned CPU MUL_MAT dispatcher on the active GGML
    # graph workers. The custom op supplies the selected immutable weights,
    # but neither implements matrix arithmetic nor opens another threadpool.
    cpu = source / "ggml/src/ggml-cpu/ggml-cpu.c"
    text = cpu.read_text(encoding="utf-8")
    dispatch = "static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {"
    bridge = r"""
// The callback ABI only exposes ith/nth. Capture the real scheduler params
// while a GGML_OP_CUSTOM callback is executing, independently on each worker.
static _Thread_local struct ggml_compute_params * nm_custom_params;
static void ggml_compute_forward(struct ggml_compute_params *, struct ggml_tensor *);

void nm_stock_mul_mat(const struct ggml_tensor * weight, const struct ggml_tensor * input,
                      struct ggml_tensor * output, int ith, int nth) {
    struct ggml_compute_params * p = nm_custom_params;
    GGML_ASSERT(p && p->ith == ith && p->nth == nth && p->threadpool);
    GGML_ASSERT(weight && input && output && input->type == GGML_TYPE_F32 &&
                output->type == GGML_TYPE_F32 && ggml_is_contiguous(input) &&
                ggml_is_contiguous(output) && ggml_nrows(input) == 1 &&
                ggml_nrows(output) == 1 && ggml_n_dims(weight) == 2 &&
                weight->ne[0] == input->ne[0] && weight->ne[1] == output->ne[0]);
    struct ggml_tensor op = *output;
    op.op = GGML_OP_MUL_MAT;
    memset(op.op_params, 0, sizeof(op.op_params));
    memset(op.src, 0, sizeof(op.src));
    op.src[0] = (struct ggml_tensor *) weight;
    op.src[1] = (struct ggml_tensor *) input;
    // Original dispatcher chooses extra-buffer repack, tiled / llamafile
    // where supported, or standard CPU mul_mat (packing + chunk scheduling).
    ggml_compute_forward(p, &op);
}

// The normal upstream graph planner reserves the maximum MUL_MAT workspace.
// Custom ops cannot reveal the runtime-selected dtype in their graph node,
// so reserve the same worst-case workspace for the six possible types.
static size_t nm_stock_custom_work_size(int n_tasks, struct ggml_tensor * node) {
    if (!node->src[0] || node->type != GGML_TYPE_F32 ||
        node->src[0]->type != GGML_TYPE_F32 || ggml_nrows(node->src[0]) != 1 ||
        ggml_nrows(node) != 1) {
        return 0;
    }
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K,
                                    GGML_TYPE_Q4_K, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K };
    struct ggml_tensor weight = {0};
    weight.ne[0] = node->src[0]->ne[0];
    weight.ne[1] = node->ne[0];
    weight.ne[2] = weight.ne[3] = 1;
    struct ggml_tensor op = *node;
    op.op = GGML_OP_MUL_MAT;
    memset(op.src, 0, sizeof(op.src));
    op.src[0] = &weight;
    op.src[1] = node->src[0];
    size_t result = 0;
    for (size_t i = 0; i < sizeof(types)/sizeof(types[0]); ++i) {
        weight.type = types[i];
        if (weight.ne[0] % ggml_blck_size(weight.type)) continue;
        weight.nb[0] = ggml_type_size(weight.type);
        weight.nb[1] = ggml_row_size(weight.type, weight.ne[0]);
        weight.nb[2] = weight.nb[1] * weight.ne[1];
        weight.nb[3] = weight.nb[2];
        const enum ggml_type dot_type = type_traits_cpu[weight.type].vec_dot_type;
        size_t cur = dot_type == GGML_TYPE_F32 ? 0 : ggml_row_size(dot_type, weight.ne[0]);
        // Same formula as upstream GGML_OP_MUL_MAT below, conservatively
        // including Q4_K activation scratch for the extra-buffer path.
        cur = GGML_PAD(cur, 64) + ggml_tiled_wdata_size(n_tasks, &op);
        result = MAX(result, cur);
    }
    return result;
}
"""
    custom = "                ggml_compute_forward_custom(params, tensor);"
    custom_new = """                struct ggml_compute_params * previous = nm_custom_params;
                nm_custom_params = params;
                ggml_compute_forward_custom(params, tensor);
                nm_custom_params = previous;"""
    planner = """                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;"""
    planner_new = """                case GGML_OP_CUSTOM:
                    {
                        cur = nm_stock_custom_work_size(n_tasks, node);
                    } break;
""" + planner
    for old, new in ((dispatch, bridge + "\n" + dispatch), (custom, custom_new), (planner, planner_new)):
        if text.count(old) != 1:
            raise RuntimeError("Pinned GGML CPU dispatcher contract changed")
        text = text.replace(old, new, 1)
    cpu.write_text(text, encoding="utf-8")
    # Keep the stock repack implementation in its upstream translation unit.
    repack = source / 'ggml/src/ggml-cpu/repack.cpp'
    with repack.open('a', encoding='utf-8') as out:
        out.write(r'''
// NeuroMinds single-token adapter to the exact upstream Xeon Q4_K 8x8
// repacked GEMV. No additional quantized matrix copy or nested threadpool.
extern "C" bool nm_q4_repack_supported(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_Q4_K && t->buffer && t->extra &&
           ggml_cpu_has_avx2() && t->ne[1] % 8 == 0 &&
           ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cpu_repack_buffer_type() &&
           t->extra == ggml_repack_get_optimal_repack_type(t);
}
extern "C" void nm_q4_repack_gemv(const ggml_tensor * t, const void * q8, float * out,
                                  int worker, int workers) {
    GGML_ASSERT(nm_q4_repack_supported(t));
    const int64_t first = (t->ne[1] / 8 * worker / workers) * 8;
    const int64_t last = (t->ne[1] / 8 * (worker + 1) / workers) * 8;
    if (last > first) {
        ggml_gemv_q4_K_8x8_q8_K(t->ne[0], out + first, t->ne[1],
            static_cast<const char *>(t->data) + first * t->nb[1], q8, 1, last - first);
    }
}
// Recover one original row only for numerical audit. Inverse of
// make_block_q4_Kx8: no extra resident copy of the base model.
extern "C" void nm_q4_repack_raw_row(const ggml_tensor * t, int64_t row, void * raw_out) {
    GGML_ASSERT(nm_q4_repack_supported(t) && row >= 0 && row < t->ne[1]);
    const int blocks = t->ne[0] / QK_K;
    const int lane = row % 8;
    const auto * src = reinterpret_cast<const block_q4_Kx8 *>(
        static_cast<const char *>(t->data) + (row / 8) * 8 * t->nb[1]);
    auto * dst = static_cast<block_q4_K *>(raw_out);
    for (int b = 0; b < blocks; ++b) {
        auto & v = dst[b];
        const auto & p = src[b];
        v.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d = p.d[lane];
        v.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin = p.dmin[lane];
        for (int q = 0; q < QK_K/2; ++q)
            v.qs[q] = p.qs[(q / 8 * 8 + lane) * 8 + q % 8];
        for (int g = 0; g < 8; ++g) {
            const auto * z = p.scales + 12*g;
            const int r = lane % 4;
            const int s = lane < 4 ? z[r]&63 : ((z[r]&192)>>2)|(z[8+r]&15);
            const int m = lane < 4 ? z[4+r]&63 : ((z[4+r]&192)>>2)|(z[8+r]>>4);
            if (g < 4) {
                v.scales[g] = s;
                v.scales[g+4] = m;
            } else {
                v.scales[g-4] |= (s&48)<<2;
                v.scales[g] |= (m&48)<<2;
                v.scales[g+4] = (s&15)|((m&15)<<4);
            }
        }
    }
}
''')




def source_tree():
    revision = CATALOG["llama_cpp"]
    patch = hashlib.sha256(inspect.getsource(install_hook).encode()).hexdigest()[:16]
    target = DEPS / f"llama-patched-{revision}-{patch}"
    archive = DEPS / "llama-upstream.tar.gz"
    with locked(DEPS / "llama-source.lock"):
        if (target / ".nm-ready").is_file():
            return target
        if not archive.is_file() or sha_file(archive) != CATALOG["llama_archive_sha256"]:
            with tempfile.TemporaryDirectory(dir=DEPS) as directory:
                pending = Path(directory) / "llama.tar.gz"
                url = f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{revision}"
                log(f"Downloading llama.cpp {revision}")
                with urllib.request.urlopen(url, timeout=60) as response, pending.open("wb") as output:
                    shutil.copyfileobj(response, output)
                if sha_file(pending) != CATALOG["llama_archive_sha256"]:
                    raise RuntimeError("llama.cpp archive digest mismatch")
                pending.replace(archive)
        with tempfile.TemporaryDirectory(dir=DEPS) as directory:
            with tarfile.open(archive, "r:gz") as bundle:
                bundle.extractall(directory, filter="data")
            clean = Path(directory) / f"llama.cpp-{revision}"
            install_hook(clean)
            (clean / ".nm-ready").touch()
            clean.rename(target)
    return target


def install_packages(python, *requirements):
    command = list(map(str, [python, "-m", "pip", "install", "--disable-pip-version-check", *requirements]))
    transient_errors = ("BrokenPipeError", "ProtocolError:", "ReadTimeoutError", "ConnectionResetError",
                        "ConnectionAbortedError", "RemoteDisconnected")
    for attempt in range(1, 4):
        log("+ " + " ".join(command))
        interrupted = False
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as installer:
            for line in installer.stdout:
                sys.stderr.write(line)
                interrupted |= any(error in line for error in transient_errors)
            status = installer.wait()
        if status == 0:
            return
        if not interrupted or attempt == 3:
            raise subprocess.CalledProcessError(status, command)
        log(f"Package download interrupted. Retrying install ({attempt + 1}/3) using the existing pip cache.")
        time.sleep(attempt)


def model_python(convert=False):
    flavor = "convert" if convert else "fetch"
    requirements_key = CATALOG["llama_cpp"][:12] if convert else "hub036"
    suffix = "-aarch64" if os.uname().machine.lower() in {"aarch64", "arm64"} else ""
    environment = DEPS / "llm-envs" / f"{flavor}-{requirements_key}-py{sys.version_info.major}.{sys.version_info.minor}{suffix}"
    python = environment / "bin/python"
    with locked(environment / "install.lock"):
        if not (environment / ".nm-ready").is_file() or not python.is_file():
            run([sys.executable, "-m", "venv", environment])
            requirements = ["huggingface-hub==0.36.0"]
            if convert:
                source = source_tree()
                torch = "torch==2.11.0" if sys.version_info < (3, 15) else "torch==2.15.0"
                install_packages(python, "--index-url", "https://download.pytorch.org/whl/cpu", torch)
                requirements.extend(["-r", source / "requirements/requirements-convert_hf_to_gguf.txt",
                                     "safetensors==0.7.0", "pyyaml==6.0.3", "tqdm==4.67.3"])
            install_packages(python, *requirements)
            (environment / ".nm-ready").touch()
    return python


def fetch_model(alias):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    model = MODELS[alias]
    options = dict(repo_id=model["repo"], revision=model["revision"], cache_dir=DEPS / "huggingface/hub",
                   token=False)
    with locked(DEPS / "llm-assets" / alias / "fetch.lock"):
        try:
            path = Path(snapshot_download(**options, local_files_only=True))
            validate_snapshot(path, alias)
            return path
        except (LocalEntryNotFoundError, FileNotFoundError):
            log(f"Downloading {alias} at {model['revision']}")
        workers = int(os.environ.get("NM_MODEL_DOWNLOAD_WORKERS", "5"))
        if workers < 1:
            raise ValueError("NM_MODEL_DOWNLOAD_WORKERS must be positive")
        metadata = ["*.json", "tokenizer.model*", "merges.txt", "vocab.txt", "LICENSE*"]
        path = Path(snapshot_download(**options, allow_patterns=metadata, max_workers=workers))
        path = Path(snapshot_download(**options, allow_patterns=[*metadata, *weight_files(path)], max_workers=workers))
        validate_snapshot(path, alias)
        return path


def weight_files(path):
    index = path / "model.safetensors.index.json"
    return (sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
            if index.is_file() else ["model.safetensors"])


def validate_snapshot(path, alias):
    model = MODELS[alias]
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if (model["architecture"] not in config["architectures"] or
            (config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"]) !=
            (model["hidden"], model["intermediate"], model["layers"])):
        raise ValueError(f"{alias} model configuration does not match the catalog")
    for name in (*model["tokenizer"], *weight_files(path)):
        file = path / name
        if not file.is_file() or file.stat().st_size == 0:
            raise FileNotFoundError(f"Missing {alias} asset: {name}")
    if "checkpoint" in model:
        differences = [key for key, expected in model["checkpoint"].items() if config.get(key) != expected]
        if differences:
            raise ValueError(f"{alias} checkpoint disagrees with catalog: {', '.join(differences)}")
        validate_safetensors(path, model)


def request_snapshot(alias):
    python = model_python()
    return Path(subprocess.check_output([python, __file__, "_fetch", alias], text=True).strip())


def build(args):
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    models = list(dict.fromkeys(args.model))
    downloader = (subprocess.Popen([model_python(), __file__, "_prefetch", *models])
                  if models else None)
    try:
        with locked(DEPS / "llm-build.lock"):
            source = source_tree()
            equivalents = [*args.cmake_option]
            if args.llvm_bin:
                equivalents.append(f"-DNM_LLVM_BIN={args.llvm_bin}")
            run(["cmake", "-S", ROOT / "llm", "-B", BUILD, "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", f"-DNM_LLAMA_SOURCE={source}", *equivalents])
            run(["cmake", "--build", BUILD, "--parallel", args.jobs,
                 "--target", "nm-llm", "llama-quantize"])
    finally:
        if downloader is not None:
            returncode = downloader.wait()
            if returncode:
                log("Checkpoint prefetch failed. Completed downloads and native objects are retained.")
    if downloader is not None and returncode:
        raise RuntimeError("Native build completed but one or more model downloads failed")


def prepare(alias):
    if not BINARY.is_file():
        raise FileNotFoundError(f"Missing native binary {BINARY}. Run just build first.")
    model = MODELS[alias]
    recipe = {"revision": model["revision"], "llama_cpp": CATALOG["llama_cpp"],
              "bf16": True, "quantization": "Q4_K_M", "projection_type": "q4_k",
              "projection_layers": model["projections"]}
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    directory = DEPS / "llm-assets" / alias / key
    reference, deployment = directory / "reference-bf16.gguf", directory / "deployment-q4.gguf"
    manifest_path = directory / "assets.json"
    with locked(directory / "prepare.lock"):
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            def unchanged(path):
                entry = manifest["assets"][path.name]
                return (valid_gguf(path) and path.stat().st_size == entry["bytes"] and
                        path.stat().st_mtime_ns == entry.get("mtime_ns"))
            if (manifest["recipe"] == recipe and "checkpoint_shard_bytes" in manifest and
                    all(map(unchanged, (reference, deployment)))):
                return reference, deployment, manifest
            # Only reuse an altered artifact if its bytes still match the recorded copy.
            for asset in (reference, deployment):
                if not unchanged(asset) and asset.exists():
                    if sha_file(asset) != manifest["assets"][asset.name]["sha256"]:
                        asset.unlink()
                        if asset == reference:
                            deployment.unlink(missing_ok=True)
        snapshot = request_snapshot(alias)
        source = source_tree()
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            pending = Path(staging) / "model.gguf"
            if not valid_gguf(reference):
                run([model_python(convert=True), source / "convert_hf_to_gguf.py", snapshot,
                     "--outfile", pending, "--outtype", "bf16"], stdout=sys.stderr)
                publish_gguf(pending, reference)
            if not valid_gguf(deployment):
                selected = "|".join(map(str, model["projections"]))
                tensor_type = rf"^blk\.({selected})\.ffn_(up|gate)\.weight$=q4_k"
                run([BUILD / "bin/llama-quantize", "--tensor-type", tensor_type,
                     reference, pending, "Q4_K_M"], stdout=sys.stderr)
                publish_gguf(pending, deployment)
        manifest = {"model": alias, "recipe": recipe,
                    "checkpoint_shard_bytes": sum((snapshot / name).stat().st_size for name in weight_files(snapshot)),
                    "assets": {
            path.name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns,
                        "sha256": sha_file(path)}
            for path in (reference, deployment)}}
        atomic_json(manifest_path, manifest)
        return reference, deployment, manifest


def validate_full_model_tensors(reference, fp32, gguf, np, architecture):
    """Check the converted baseline tensors in bounded chunks, including exact BF16 widening."""
    bf = gguf.GGUFReader(reference)
    fp = gguf.GGUFReader(fp32)

    def tensors(reader, file_type):
        fields = reader.fields
        if (fields["general.architecture"].contents() != architecture or
                fields["general.file_type"].contents() != file_type):
            raise ValueError("Baseline GGUF metadata differs from the requested model or precision")
        return {tensor.name: tensor for tensor in reader.tensors}

    original = tensors(bf, gguf.LlamaFileType.MOSTLY_BF16)
    widened = tensors(fp, gguf.LlamaFileType.ALL_F32)
    if not original or original.keys() != widened.keys():
        raise ValueError("BF16 and FP32 GGUF tensor inventories differ")
    types = {"bf16_model": {}, "fp32_model": {}}
    qtype = gguf.GGMLQuantizationType
    for name, a in original.items():
        b = widened[name]
        if (not np.array_equal(a.shape, b.shape) or b.tensor_type != qtype.F32 or
                a.tensor_type not in (qtype.F32, qtype.BF16) or
                (len(a.shape) > 1 and name.endswith(".weight") and a.tensor_type != qtype.BF16)):
            raise ValueError(f"Unexpected baseline tensor format or shape for {name}")
        for label, tensor in (("bf16_model", a), ("fp32_model", b)):
            counts = types[label]
            counts[tensor.tensor_type.name] = counts.get(tensor.tensor_type.name, 0) + 1
        b_bits = b.data.reshape(-1).view(np.uint32)
        a_bits = a.data.reshape(-1).view(np.uint16 if a.tensor_type == qtype.BF16 else np.uint32)
        if a_bits.size != b_bits.size:
            raise ValueError(f"Different element counts for {name}")
        for start in range(0, b_bits.size, 1048576):
            part = slice(start, start + 1048576)
            expected = a_bits[part]
            if a.tensor_type == qtype.BF16:
                expected = expected.astype(np.uint32) << 16
            if not np.array_equal(expected, b_bits[part]):
                raise ValueError(f"FP32 values differ from the original checkpoint conversion for {name}")
    if not types["bf16_model"].get("BF16"):
        raise ValueError("BF16 model contains no BF16 tensors")
    return types


def prepare_fp32(alias, reference, deployment):
    model = MODELS[alias]
    recipe = {"model": alias, "revision": model["revision"], "converter": CATALOG["llama_cpp"],
              "bf16_sha256": deployment["assets"][reference.name]["sha256"],
              "validation": "exact-bf16-widening-v1"}
    path = reference.with_name("reference-fp32.gguf")
    metadata = path.with_suffix(".json")
    with locked(path.with_suffix(".lock")):
        if valid_gguf(path) and metadata.is_file():
            old = json.loads(metadata.read_text(encoding="utf-8"))
            if (old["recipe"] == recipe and path.stat().st_size == old["bytes"] and
                    sha_file(path) == old["sha256"]):
                return path, old
        snapshot = request_snapshot(alias)
        source = source_tree()
        python = model_python(convert=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            pending = Path(staging) / path.name
            run([python, source / "convert_hf_to_gguf.py", snapshot, "--outfile", pending,
                 "--outtype", "f32"], stdout=sys.stderr)
            counts = subprocess.check_output([python, __file__, "_validate-baselines", alias, reference,
                                               pending, source], text=True)
            publish_gguf(pending, path)
            result = {"recipe": recipe, "bytes": path.stat().st_size, "sha256": sha_file(path),
                      "tensor_types": json.loads(counts), "kv_cache": {"key": "F16", "value": "F16"}}
            atomic_json(metadata, result)
            return path, result


def valid_gguf(path):
    if not path.is_file() or path.stat().st_size < 32:
        return False
    with path.open("rb") as data:
        return data.read(4) == b"GGUF"


def publish_gguf(pending, destination):
    if not valid_gguf(pending):
        raise ValueError(f"Invalid converted asset {pending}")
    pending.replace(destination)


def export_projection_reference(alias, snapshot, destination, llama_source):
    """Export original checkpoint matrices as F32, before any GGUF model conversion."""
    from safetensors import safe_open
    import torch

    sys.path.insert(0, str(llama_source / "gguf-py"))
    from gguf import GGUFWriter

    config = MODELS[alias]
    index = snapshot / "model.safetensors.index.json"
    files = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.is_file() else None
    selected = {}
    for name, gguf_name in projection_names(config):
        shard = files[name] if files is not None else "model.safetensors"
        selected.setdefault(shard, []).append((name, gguf_name))
    writer = GGUFWriter(destination, "nm-projections", use_temp_file=True)
    try:
        for shard, tensors in sorted(selected.items()):
            with safe_open(snapshot / shard, framework="pt", device="cpu") as source:
                for name, gguf_name in tensors:
                    weight = source.get_tensor(name)
                    if (tuple(weight.shape) != (config["intermediate"], config["hidden"]) or
                            weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
                        raise ValueError(f"Unsupported original checkpoint tensor {name}")
                    writer.add_tensor(gguf_name, weight.float().contiguous().numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def variant_recipe(alias, deployment_manifest):
    config = MODELS[alias]
    return {"schema": 1, "model": alias, "revision": config["revision"], "llama_cpp": CATALOG["llama_cpp"],
            "deployment_sha256": deployment_manifest["assets"]["deployment-q4.gguf"]["sha256"],
            "layers": config["projections"], "hidden": config["hidden"], "ffn": config["intermediate"]}


ANYPREC_REVISION = "5272c360f719e9b870ba409b2a50e93e840db596"
SNU_REVISION = "a3257d02740cc5757c78673da534b0630ff3a4ea"
ANYPREC_EXPORT = ROOT / "tools/anyprec_export.py"


def anyprec_root():
    local = DEPS / "anyprec-cpu"
    default = local if local.is_dir() else ROOT.parent / "anyprec-cpu"
    return Path(os.environ.get("NM_ANYPREC_ROOT", default)).expanduser().resolve()


def check_anyprec_source(repo):
    for directory, revision in ((repo, ANYPREC_REVISION), (repo / "third_party/any-precision-llm", SNU_REVISION)):
        if subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"], text=True).strip() != revision:
            raise ValueError(f"Expected {directory} at {revision}")


def anyprec_command(source, snapshot, staging, key, alias, calibration):
    repo = anyprec_root()
    python = repo / ".venv/bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"Missing anyprec-cpu pilot environment at {repo}. Run just ap-setup.")
    check_anyprec_source(repo)
    inputs = staging / "calibration.json"
    atomic_json(inputs, calibration)
    return [python, "-B", ANYPREC_EXPORT, repo, source, snapshot, staging, key, alias, inputs]


def prepare_variants(alias, deployment_manifest, *, measure_preparation=False, anyprec=None):
    config = MODELS[alias]
    recipe = variant_recipe(alias, deployment_manifest)
    if anyprec is not None:
        recipe.update(backend="anyprec", anyprec_revision=ANYPREC_REVISION, snu_revision=SNU_REVISION,
                      exporter_sha256=sha_file(ANYPREC_EXPORT), seed=anyprec["seed"], threads=anyprec["threads"],
                      fit_ids=anyprec["ids"], fit_sha256=hashlib.sha256(json.dumps(anyprec["texts"]).encode()).hexdigest())
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    directory = DEPS / "llm-assets" / alias / f"variants-{key[:20]}"
    manifest_path = directory / "variants.json"
    names = [f"{weight}.gguf" for weight in (("wfp32", "parent") if anyprec is not None else WEIGHT_VARIANTS)]
    with locked(directory / "variants.lock"):
        cached = None
        if manifest_path.is_file():
            stored = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (stored["recipe"] == recipe and stored["id"] == key and set(stored["assets"]) == set(names) and
                    all(valid_gguf(directory / name) and
                        (directory / name).stat().st_size == stored["assets"][name]["bytes"] and
                        (directory / name).stat().st_mtime_ns == stored["assets"][name]["mtime_ns"]
                        for name in names)):
                cached = stored
        time_available = Path("/usr/bin/time").is_file()
        if cached and (not measure_preparation or not time_available or
                       all(cached.get("offline_preparation_peak_rss_bytes", {}).get(stage) is not None
                           for stage in (("pack",) if anyprec is not None else ("export", "pack")))):
            return directory, cached
        snapshot = request_snapshot(alias)
        source = source_tree()
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            staging = Path(temporary)
            selected = staging / "original-f32.gguf"
            stages = {"pack": anyprec_command(source, snapshot, staging, key, alias, anyprec)} if anyprec is not None else {
                "export": [model_python(convert=True), __file__, "_export-projections", alias, snapshot, selected, source],
                "pack": [BINARY, "--pack-variants", selected, "--variant-dir", staging,
                         "--variant-id", key, "--layers", ",".join(map(str, config["projections"])),
                         "--width", config["hidden"], "--ffn-width", config["intermediate"]],
            }
            rss = {}
            for stage, command in stages.items():
                peak = staging / f"{stage}.rss"
                if time_available:
                    run(["/usr/bin/time", "-f", "%M", "-o", peak, *command])
                    rss[stage] = int(peak.read_text(encoding="ascii").strip()) * 1024
                else:
                    run(command)
                    rss[stage] = None
            if not cached:
                for name in names:
                    publish_gguf(staging / name, directory / name)
        if cached:
            cached["offline_preparation_peak_rss_bytes"] = rss
            atomic_json(manifest_path, cached)
            return directory, cached
        manifest = {"id": key, "recipe": recipe, "offline_preparation_peak_rss_bytes": rss, "assets": {
            name: {"bytes": (directory / name).stat().st_size, "mtime_ns": (directory / name).stat().st_mtime_ns,
                   "sha256": sha_file(directory / name)}
            for name in names}}
        atomic_json(manifest_path, manifest)
        return directory, manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    native = commands.add_parser("build")
    native.add_argument("--model", action="append", choices=MODELS, default=[])
    native.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", "2")))
    native.add_argument("--llvm-bin", default=os.environ.get("NM_LLVM_BIN"))
    native.add_argument("--cmake-option", action="append", default=[], help=argparse.SUPPRESS)
    for name in ("_fetch", "_prefetch", "fetch"):
        sub = commands.add_parser(name)
        sub.add_argument("model", choices=MODELS, nargs="+" if name == "_prefetch" else None)
    export = commands.add_parser("_export-projections")
    export.add_argument("model", choices=MODELS)
    for name in ("snapshot", "destination", "llama_source"):
        export.add_argument(name, type=Path)
    verify = commands.add_parser("_validate-baselines")
    verify.add_argument("model", choices=MODELS)
    for name in ("reference", "fp32", "llama_source"):
        verify.add_argument(name, type=Path)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    try:
        if args.command == "build":
            build(args)
        elif args.command == "_validate-baselines":
            sys.path.insert(0, str(args.llama_source / "gguf-py"))
            import gguf
            import numpy as np
            print(json.dumps(validate_full_model_tensors(args.reference, args.fp32, gguf, np,
                                                         MODELS[args.model]["gguf_architecture"])))
        elif args.command == "_fetch":
            print(fetch_model(args.model))
        elif args.command == "_export-projections":
            export_projection_reference(args.model, args.snapshot, args.destination, args.llama_source)
        elif args.command == "_prefetch":
            failed = []
            for alias in args.model:
                try:
                    fetch_model(alias)
                except Exception as error:
                    log(f"{alias}: {error}")
                    failed.append(alias)
            if failed:
                sys.exit(1)
        else:
            print(request_snapshot(args.model))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        log(str(error))
        sys.exit(1)
