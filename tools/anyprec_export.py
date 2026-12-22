"""Build a shared W3–W8 parent using anyprec-cpu's native-packed-cpu branch."""

import json
import os
from pathlib import Path
import sys

from llm_assets import MODELS, projection_names


def export(repo: Path, source: Path, snapshot: Path, destination: Path, identity: str,
           alias: str, calibration: dict) -> None:
    # Import the standalone numerical adapter without loading upstream CUDA code.
    sys.path[:0] = [str(repo), str(source / "gguf-py")]
    os.environ["NUMBA_CACHE_DIR"] = str(destination / "numba")
    import numba
    import torch
    from anyprec.checkpoint import write_matrix
    from anyprec.pilot import calibrate
    from anyprec.quantizers import nested
    from gguf import GGUFWriter
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if sys.byteorder != "little" or torch.version.cuda or torch.version.hip:
        raise RuntimeError("Use the little-endian CPU environment of anyprec-cpu")
    set_seed(calibration["seed"])
    torch.set_num_threads(calibration["threads"])
    numba.set_num_threads(min(calibration["threads"], numba.config.NUMBA_NUM_THREADS))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    windows = [tokenizer(text, return_tensors="pt", truncation=True, max_length=128).input_ids
               for text in calibration["texts"]]
    if not windows or any(ids.shape[1] < 2 for ids in windows):
        raise ValueError("AnyPrecision needs nonempty calibration sequences")
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="eager",
    ).eval()
    model.requires_grad_(False)
    config = MODELS[alias]
    layers = {key: model.get_submodule(name.removesuffix(".weight"))
              for name, key in projection_names(config)}
    calibrate(model, layers, windows)

    def writer(name):
        output = GGUFWriter(destination / f"{name}.gguf", "nm-projections", use_temp_file=True)
        output.add_string("nm.variant.source", identity)
        output.add_string("nm.variant.precision", name)
        return output

    fp32, parent = writer("wfp32"), writer("parent")
    try:
        for index, (key, layer) in enumerate(layers.items(), 1):
            weight = layer.weight
            if (tuple(weight.shape) != (config["intermediate"], config["hidden"]) or
                    weight.grad is None or not torch.isfinite(weight.grad).all()):
                raise ValueError(f"Invalid matrix or calibration gradient for {key}")
            values = weight.detach().contiguous().numpy()
            fp32.add_tensor(key, values)
            fitted = nested(values, weight.grad.numpy(), calibration["seed"])
            weight.grad = None
            # write_matrix checks all six LUTs and reconstructs the persisted labels.
            path = destination / "matrix.safetensors"
            write_matrix(path, fitted)
            with safe_open(str(path), framework="np") as matrix:
                codes = matrix.get_tensor("qweight")
                parent.add_tensor(key + ".qweight", codes.reshape(8 * values.shape[0], -1))
                for bits in range(3, 9):
                    parent.add_tensor(f"{key}.lut{bits}", matrix.get_tensor(f"lut{bits}"))
            path.unlink()
            print(f"AnyPrecision {index}/{len(layers)} {key}", file=sys.stderr, flush=True)
        for output in (fp32, parent):
            output.write_header_to_file()
            output.write_kv_data_to_file()
            output.write_tensors_to_file()
    finally:
        fp32.close()
        parent.close()


if __name__ == "__main__":
    repo, source, snapshot, destination, identity, alias, calibration = sys.argv[1:]
    export(Path(repo), Path(source), Path(snapshot), Path(destination), identity, alias,
           json.loads(Path(calibration).read_text(encoding="utf-8")))
