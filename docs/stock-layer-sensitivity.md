# Stock-first layer sensitivity screening

Whole-decoder fixed gate/up substitutions did not improve the short matched
validation perplexity of the untouched Q4 stock control. The fast and
sequential QEP packages also did not generalize to those prompts. This
experiment isolates where a precision upgrade might help instead.

## Run the screen

```bash
bash ./nm llm-build --jobs 4
bash ./nm llm-executor-sweep --layer-sensitivity --results results/xeon-layer-sensitivity --threads 8 --context 512
```

The default screen evaluates untouched stock, a W4 subset parity control, and
seven disjoint groups of four Qwen3-0.6B layers forced to W6/A8 during decode.
All other gate/up matrices, all non-FFN operators and **all prefill** run
unchanged stock Q4. This is a fixed treatment, not adaptive execution.
The native runtime checks the full sidecar identity and count, reads only the
chosen group, and verifies exact projection names and precision dispatch logs.
The parity control must match stock PPL. The same calibration-fit prompts and
token fingerprints are used for every arm, with two paired quiet repetitions.
The screen does not audit the local error constraint and is not a model-quality
confirmation on unseen data.

Use the fit ranking to select a single subset before examining a separate
validation result. For example (illustrative layer indices, not a selected
policy):

```bash
bash ./nm llm-executor-sweep --validation-prompts --layers 4,5,6,7 --only-precision w6-a8 --results results/xeon-layer-validation --threads 8 --context 512
```

The same flag can test a frozen subset on the WikiText workload, but the quick
WikiText windows have already been used diagnostically and cannot serve as
independent confirmation. A later adaptive layer policy requires its own
local-error audit and independent held-out approval. Do not infer combined
group effects from the individual-group fit rankings or declare a mixed
static treatment to be runtime adaptation.

The optional `--sensitivity-precision w8-a8` evaluates W8 on a separate
results directory. `--group-size` adjusts screening granularity. The native
synthetic subset test is:

```bash
source ./env.sh
"$NM_PYTHON" tests/stock_subset_smoke.py build/llm
```
