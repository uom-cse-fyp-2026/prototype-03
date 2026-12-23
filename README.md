# NeuroMinds Prototype 03

Prototype 03 runs the complete Qwen3-0.6B decoder on the CPU and selects among 21 GGML or 29 AnyPrecision weight and activation configurations at 56 FFN gate and up projections per decoded token. The flat inspector uses a shared hardware snapshot and rejects candidates before computing the activation descriptor. The experiment compares 25 modes with GGML or 33 with AnyPrecision on WikiText-2 without launching competing CPU workloads.

Use `--weight-backend anyprec` with `llm-multi` to select W3 through W8 independently for each gate and up projection from one shared packed parent. GGML is the default. See [AnyPrecision setup and commands](docs/multi-precision.md#anyprecision-weights) for the pinned `anyprec-cpu` dependency and offline test.

## Run on the Xeon E7 Linux VM

The guest must expose **AVX2, FMA, F16C and BMI2** to every CPU in the experiment's affinity mask. The preflight checks Linux guest flags, and the native runner checks CPU features before entering the kernels. An unsupported Xeon E7 generation or a VM CPU configuration that masks a required flag will fail the preflight.

### Run both backends with just

On a Debian or Ubuntu VM with `just` on `PATH`, install the system dependencies and check out the feature branch.

The project installs the pinned Python, CMake, Ninja, and LLVM/MLIR toolchain inside the checkout.

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates tar bzip2 tmux build-essential python3 python3-venv util-linux time numactl
git clone --branch feature/anyprecision-ffn-vm https://github.com/uom-cse-fyp-2026/prototype-03.git
cd prototype-03
lscpu
python3 tools/cpu_preflight.py
```

For an existing clean checkout, run `git fetch origin` and `git switch feature/anyprecision-ffn-vm`. From the repository root, one command starts the complete experiment in a detached tmux session.

```bash
just ap-all --threads 8
just status
```

This sets up the toolchain, builds the runner, prepares the pinned AnyPrecision dependency, runs offline tests and prepares the model. It runs the quick profile first and then the full profile. Each profile validates the checkpoint, calibrates and benchmarks AnyPrecision and GGML in sequence, including the stock, BF16 and FP32 controls. The second backend reuses the first backend's CPU IDs. Both run only the idle workload. The `spike` and `mixed` labels describe numerical changes to the activation inputs. They do not start competing CPU workers. The harness still monitors actual interference from other processes.

**Resuming an interrupted run** on the feature branch after the CPU recovery update

```bash
just pull
just ap-resume --threads 8
just status
```

Use the original thread count, suite root and experiment settings. This skips installation and compilation. For a compatible run from `e2da9f9` it copies only accepted idle calibration and correctness probes into a separate `idle-only/` directory. The original results stay intact. Cached requests are checked against the current inputs and marked `(cached)` in the log. Calibration fits a fresh idle-only policy for each backend. The command continues through both quick and full profiles.

After three rejected attempts, the harness waits and checks the same CPUs again. The cooldown grows from 30 seconds to five minutes. By default it allows up to two hours of recovery per batch. Use `--cpu-recovery-seconds 0` to disable these extra attempts. The timing thresholds stay in force.

Use `just logs` to follow progress, `just attach` to reconnect, and `just stop` to interrupt. An error stops the sequence. Repeat the same command to reuse compatible runs. Full comparisons can take days. Use the smaller commands below to check the VM first. Wait for each detached job to finish before starting the next.

| Command | Purpose |
|---|---|
| `just ap-setup` | Install project dependencies, compile, test the decoder and run an offline tiny Qwen3 export |
| `just ap-plan --profile full` | Estimate AnyPrecision decode work and trace volume in the foreground after setup |
| `just ap-quick --threads 8` | Run the quick AnyPrecision experiment |
| `just ap-full --threads 8` | Run the full AnyPrecision experiment |
| `just ap-compare --threads 8` | Compare both backends on the quick profile |
| `just ap-compare --profile full --threads 8` | Compare both backends on the full profile |
| `just ap force --precision w5-a8 --threads 8 --results results/w5` | Audit and time one forced AnyPrecision configuration |
| `just ap analyze --results results/anyprec/qwen3-0.6b/idle-only/full/anyprec` | Regenerate a completed run's report |

The suite writes `results/anyprec/qwen3-0.6b/idle-only/{quick,full}/comparison.csv` for paired runs. Each profile contains `anyprec/` and `ggml/` subdirectories with their own `summary.md`, `summary.csv`, policy, memory report, traces and plots. The combined CSV labels the backend so you can compare identically named modes. Pass `--results results/new-run` to change the suite root when changing settings. The single-stage `just ap <command>` wrapper takes an exact run directory and accepts the other `llm-multi` options.

Setup clones the pinned `anyprec-cpu` commit into `.deps/anyprec-cpu`. It can clone from an existing sibling checkout containing the commit. Otherwise the VM needs GitHub read access to that repository. To reuse a prepared checkout and its pilot environment, export `NM_ANYPREC_ROOT` before starting the job. See [AnyPrecision weights](docs/multi-precision.md#anyprecision-weights) for the exact revisions.

### Manual workflow for individual stages

The commands below use the default GGML backend. To run individual stages with AnyPrecision after `just ap-setup`, add `--weight-backend anyprec` to the `llm-multi` commands.

#### 1. Build

The preflight works with the system Python before setup. It is also available as
`python3 tools/multi_precision.py check-cpu`. Build and experiment commands use
the project Python 3.11 installed by setup.

With `just` installed, use the existing job commands. Wait for each job to report success before starting the next step. `just status`, `just logs`, and `just attach` show progress.

```bash
just setup
just build --model qwen3-0.6b --jobs 4
```

The equivalent foreground commands work without `just`.

```bash
bash scripts/setup_toolchain.sh
bash ./nm llm-build --model qwen3-0.6b --jobs 4
```

#### 2. Validate kernels and prepare the pinned models

```bash
source ./env.sh
"$NM_PYTHON" -m pip --version >/dev/null 2>&1 || "$NM_PYTHON" -m ensurepip
"$NM_PYTHON" -m pip install matplotlib
just test
just test-llm
bash ./nm llm-multi validate
bash ./nm llm-multi prepare --measure-preparation
bash ./nm llm-multi validate-model --threads 8 --results results/checkpoint-validation
```

`llm-multi validate` runs the native suite and its CPU guard, so it can substitute for `just test-llm`. Without `just`, run `"$NM_PYTHON" tests/test_jobs.py` and `"$NM_PYTHON" tests/test_llm_workflow.py` in place of `just test`. The preparation command builds the BF16, full FP32 and Q4_K_M GGUF assets and packs the projection variants. It checks actual tensor types and the exact BF16-to-FP32 widening, and records preparation RSS where GNU time is available.

#### 3. Run the quick profile

```bash
bash ./nm llm-multi plan --profile quick --threads 8
bash ./nm llm-multi quick --threads 8 --results results/quick
```

Inspect `results/quick/k-search.json`, `summary.md`, and the logged CPU activity before starting the full run. An infeasible calibration writes its status to `k-search.json` and stops. Rerun with the same flags and directory to resume compatible work. If a dependency download is interrupted, the installer retries using the local pip cache. Rerunning the command also reuses the existing build, checkpoint cache, and completed assets.

#### 4. Calibrate, evaluate, and report

```bash
bash ./nm llm-multi plan --profile full --threads 8
bash ./nm llm-multi calibrate --profile full --threads 8 --results results/full
bash ./nm llm-multi benchmark --profile full --threads 8 --results results/full
bash ./nm llm-multi analyze --results results/full
```

The full profile uses 32 disjoint windows, 256 unscored prefix tokens and 128 scored decode tokens per window. That yields **4,096 scored tokens per mode and condition** and **229,376 adaptive decisions per condition**. `summary.csv` gives all modes for the chosen backend. The instrumented adaptive run writes per-token decisions to `dataset-selections.csv` and aggregate selection data to `dataset-adaptation.json`. The quiet dataset pass supplies perplexity, throughput, latency and peak RSS in `quality.json` and `dataset-performance.json`.

Use the same flags for calibration and benchmark. A change to the corpus, workload, CPU mask, binary, source, or other frozen settings requires a new results directory.

| Setting | CLI flag |
|---|---|
| Workers and context | `--threads 8 --context 2048` |
| Explicit CPU affinity | `--cpu-list 2-9`, using 8 permitted VM CPU IDs |
| NUMA CPU and memory placement | `--numa-node 0`, using an allowed node and installed `numactl` |
| Shared-VM timing | `--allow-busy-cpus`, labelled best effort in the reports |
| Additional resident variant payload | `--variant-memory-mib 1536` |
| Optional peak process RSS limit | `--peak-memory-mib <MiB>` |
| Local relative L2 budget | `--combined-error-budget 0.10` |
| Optional quality ceiling above BF16 | `--max-relative-perplexity-increase <fraction>` |
| Dataset dimensions | `--quality-windows 32 --quality-prefix 256 --quality-tokens 128` |
| Extra CPU recovery time per batch | `--cpu-recovery-seconds 7200` |

Use `plan --estimated-decode-tps <rate>` with a rate measured on the VM to estimate the full run's decode time and trace volume.

See the [methodology, storage formats, and artifact definitions](docs/multi-precision.md).

## Source revisions

- Primary base `All-layer-adaptation` at `a18a56c651a0f5572d88440b223b9acd9b3ab37c`. It supplies the 21 executors, 28-block graph integration, joint-error policy, calibration datasets, and CPU monitoring. [Source revision](https://github.com/uom-cse-fyp-2026/prototype-01/commit/a18a56c651a0f5572d88440b223b9acd9b3ab37c)
- Inspector design `score-tuning` at `fc6eef5b252282acacf85de6114a6a94b6240c8d`. Prototype 03 applies its flat early-rejection design and whole-input worker handling to the multi-precision path. The stress path still constructs the shadow input even when descriptor extraction is skipped. [Source revision](https://github.com/uom-cse-fyp-2026/prototype-01/commit/fc6eef5b252282acacf85de6114a6a94b6240c8d)

The accuracy and performance figures from earlier prototypes describe those experiments. Prototype 03 needs its own VM calibration and held-out measurements.

## Portable native-only framework

See [general framework and experiment guide](docs/general-framework.md), [ARM portability](docs/arm-portability.md), and [research findings](docs/neuro-minds-research-note.md). The integrated entry point is `bash ./nm llm-framework --results results/framework-quick --threads 4 --profile quick`. It builds, calibrates on the actual target, compiles MLIR guards, and evaluates AOT and weight-residency ablations. `llm-simulate-edge` is a reproducible **hypothetical policy-cost simulation**, not physical performance measurement.
