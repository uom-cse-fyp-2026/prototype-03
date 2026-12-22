"""Opt-in offline round trip using the anyprec-cpu pilot dependencies and a tiny Qwen3."""

from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from test_llm_native import WIDTH, FFN, write_fixture
import anyprec_export
import llm_assets as assets
import llm_experiment as experiment


def check(directory: Path, repo: Path, source: Path) -> None:
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(41)
    snapshot = directory / "snapshot"
    vocab = {"<unk>": 0, "one": 1, "two": 2, "three": 3}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(snapshot)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocab), hidden_size=WIDTH, intermediate_size=FFN, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, head_dim=64, max_position_embeddings=128,
        bos_token_id=1, eos_token_id=2,
    ))
    model.save_pretrained(snapshot, safe_serialization=True)
    config = dict(hidden=WIDTH, intermediate=FFN, projections=[0])
    with patch.dict(assets.MODELS, {"tiny": config}):
        anyprec_export.export(repo, source, snapshot, directory, "tiny", "tiny",
                              dict(threads=2, seed=41, texts=["one two three one", "three two one"]))

    # The deployment only supplies the graph and input activations for the local audits.
    original, deployment = directory / "fixture.gguf", directory / "deployment.gguf"
    write_fixture(original, "qwen3")
    subprocess.run([assets.BUILD / "bin/llama-quantize", "--tensor-type",
                    r"^blk\.0\.ffn_(gate|up)\.weight$=q4_k", original, deployment, "Q4_K_M", "1"],
                   capture_output=True, check=True)
    requests = directory / "test.tsv"
    requests.write_text("fixture\ttrace\tidle\t0\t2\t" + b"A small decoder projection test".hex() + "\n")
    trace = directory / "output.tsv"
    errors = {}
    for bits in range(3, 9):
        output = subprocess.check_output([
            assets.BINARY, "--model", deployment, "--mode", "multi-probe", "--requests", requests,
            "--threads", "1", "--context", "512", "--stress", "clean", "--arch", "qwen3",
            "--depth", "1", "--layers", "0", "--width", str(WIDTH), "--ffn-width", str(FFN),
            "--weight-backend", "anyprec", "--variant-dir", directory, "--variant-id", "tiny",
            "--precision", f"w{bits}-afp32",
        ], text=True, stderr=subprocess.PIPE)
        trace.write_text(output)
        _, rows = experiment.read_traces(trace)
        assert len(rows) == 4 and all(row["weight_error"] == row["joint_error"] for row in rows)
        errors[bits] = max(row["weight_error"] for row in rows)
    assert 0 <= errors[8] < errors[3] < 0.5, errors
    print("Maximum local projection errors", errors)


if __name__ == "__main__":
    repo = assets.anyprec_root()
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else assets.source_tree()
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory), repo, source)
