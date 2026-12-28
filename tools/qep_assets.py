"""Validate a frozen QEP experimental asset package without NumPy."""
import json
from pathlib import Path

from llm_assets import WEIGHT_VARIANTS, sha_file

QEP_ABI = "qep-stock-trajectory-v1"


def load_qep_package(path, model, original_stock, original_reference=None):
    root = Path(path).resolve()
    manifest_path = root / "qep-package.json"
    m = json.loads(manifest_path.read_text())
    if (m.get("schema") != QEP_ABI or m.get("model") != model or
            m.get("stock_sha256") != sha_file(original_stock) or
            (original_reference is not None and m.get("reference_sha256") != sha_file(original_reference))):
        raise ValueError("QEP package does not match the frozen original model")
    names = {"deployment-qep.gguf", *(f"{n}.gguf" for n in WEIGHT_VARIANTS)}
    if set(m["assets"]) != names:
        raise ValueError("QEP package has incomplete native weight assets")
    for name, digest in m["assets"].items():
        if sha_file(root/name) != digest:
            raise ValueError(f"QEP asset hash differs: {name}")
    return root/"deployment-qep.gguf", root, {
        "id": m["id"], "assets": {name: {"sha256": m["assets"][name], "bytes": (root/name).stat().st_size}
                                 for name in names if name != "deployment-qep.gguf"},
        "package": str(manifest_path), "package_sha256": sha_file(manifest_path),
        "manifest": m,
    }
