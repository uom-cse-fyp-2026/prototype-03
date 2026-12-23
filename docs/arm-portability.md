# Native GGML Linux CPU portability

Prototype 03 can use the same six-path adaptive profile on two explicit CPU
baselines. It **recalibrates on each target**; cost and error coefficients
must never be copied from a Xeon benchmark to ARM to claim measured speedup.

| Target | GGML code generation | MLIR FP32 lowering | Required CPU flags |
|---|---|---|---|
| Linux x86-64 | AVX2 + FMA + F16C + BMI2, no AVX512/AMX | x86_64 Linux ABI, AVX2/FMA | avx2 fma f16c bmi2 |
| Linux AArch64 (64-bit OS) | ARMv8-A baseline, NEON/Advanced SIMD | aarch64 Linux ABI, NEON | fp asimd |

Both profiles deliberately disable automatic host tuning and use target-specific
LLVM object generation. This keeps the kernel ISA compatible with the selected
CPU class. The portable ARM baseline does not require dot-product, I8MM, SVE,
SME or SME2; support for faster optional instructions is a separate future
target profile, requiring compatible hardware and fresh calibration. The old
two-path inspector has a portable FP64 measurement loop on ARM; the six-path
native-only adaptive inspector and its eligibility/fallback semantics are
architecture-independent and call pinned GGML architecture-specific kernels.

## Run on physical ARM Linux

An ARM board needs a 64-bit Linux OS, compiler/MLIR tools, and sufficient RAM and
storage for Qwen3-0.6B, all required variant assets, calibration, reference and
baseline models. An 8 GiB or larger host is a practical starting point; check
actual memory requirements with the experiment manifest, not the board's nominal
RAM alone. Start with fewer threads and a smaller context on small boards.

```bash
bash ./nm llm-multi check-cpu
bash scripts/setup_toolchain.sh
source ./env.sh
export NM_LLM_BUILD_DIR=build/llm-arm
bash ./nm llm-build --jobs 2
build/llm-arm/bin/nm-llm --check-cpu
build/llm-arm/bin/nm-llm --list-precisions --weight-backend ggml --native-only 1
bash ./nm llm-multi validate
bash ./nm llm-multi plan --native-only --threads 2 --profile quick
bash ./nm llm-multi quick --native-only --threads 2 --context 512 \
  --results results/arm-native-only-quick
```

For Linux x86-64 on the Xeon VM use the original unmodified setup and
`build/llm` default, then the same `--native-only` experiment command with
the VM's intended thread count. The build automatically recognizes the target.
The environment setup keeps the original x86 paths and uses separate AArch64
toolchain/virtualenv paths. Do not copy compiled binaries or Python virtual
environments between architectures. Model files may be copied, with digest
verification. The experiment binary digest, machine architecture and ARM
per-affinity CPU metadata remain part of the run identity.

Use an explicit quiet core mask on heterogeneous ARM SoCs where appropriate.
The existing Linux affinity, scheduler wait and memory monitors remain active;
an ARM board's thermal throttling/frequency must not be inferred from scheduler
contention alone. This profile does not add direct thermal or power telemetry.
For measurement, collect actual physical-device temperature/power observations
independently. Keep the same CPU mask, workload, thread count, context and
seed across compared arms.

`--selective-repack` is optional and is not the standard ARM experiment.
Pinned llama.cpp's support for repacked weights depends on the target build
and actual kernel availability. The experimental log validator correctly
rejects a run with no compatible unaffected repacking. Do not interpret that as
a failed normal native-only path; do not use emulation to claim the treatment
improves ARM performance. AnyPrecision-specific pilot software is outside this
ARM native-only validation.

## Cross-compile and functional emulation (not a performance experiment)

For an x86 Linux development host with a GCC AArch64 cross compiler, an
AArch64 sysroot, CMake/Ninja, LLVM 20–22 tools including matching MLIR, and
QEMU user-mode, configure using a toolchain file pointing to the cross compilers:

```cmake
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
set(CMAKE_CROSSCOMPILING_EMULATOR qemu-aarch64;-L;/usr/aarch64-linux-gnu;-cpu;cortex-a53)
```

```bash
cmake -S llm -B build/llm-arm-cross -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/arm-toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DNM_LLAMA_SOURCE=/path/to/patched/pinned/llama.cpp \
  -DNM_LLVM_BIN=/path/to/llvm/bin
cmake --build build/llm-arm-cross --parallel 2 --target nm-llm
qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu cortex-a53 \
  build/llm-arm-cross/bin/nm-llm --check-cpu
qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu cortex-a53 \
  build/llm-arm-cross/bin/nm-llm --self-test
```

QEMU user-mode changes the instruction set seen by the executable but exposes
many host kernel properties. Do not pass QEMU wall-clock latency, throughput,
energy, or Linux host CPU topology off as real ARM hardware measurements.
The native benchmark workflow checks the actual Linux CPU inventory on
physical hosts rather than pretending an emulated process has real board
telemetry.

### Reproducible synthetic decoder smoke

Build a host-native `llama-quantize` from the same pinned source. The
following test creates a tiny one-block synthetic Qwen3 GGUF, uses the host
quantizer for the deployment tensor, packs variant sidecars with emulated ARM,
then evaluates all six forced paths and paired probes, FP32 fallback, runtime
scored selection and deterministic replay. The optional 28-block fixture
asserts exactly 56 gate/up projections per token for forced/fallback modes.

```bash
python3 tests/arm_emulated_smoke.py \
  --runner "$(pwd)/build/llm-arm-cross/bin/nm-llm" \
  --quantizer /path/to/host/bin/llama-quantize \
  --cpu cortex-a53 --all-layers --output results/arm-emulated-functional.json
```

For the integrated AOT/pruned test only, generate a synthetic frozen policy
which explicitly rejects four quantized paths, add
`-DNM_COMPILED_POLICY_FILE=/tmp/arm-fixture-policy.txt` to the cross configure
command and rebuild. This tests the deployment path without passing an
archived real-model calibration off as a valid policy for the fixture:

```bash
PYTHONPATH=tests python3 -c 'from arm_emulated_smoke import fixture_policy; from pathlib import Path; Path("/tmp/arm-fixture-policy.txt").write_text(fixture_policy())'
cmake -S llm -B build/llm-arm-cross \
  -DNM_COMPILED_POLICY_FILE=/tmp/arm-fixture-policy.txt
cmake --build build/llm-arm-cross --parallel 2 --target nm-llm
python3 tests/arm_emulated_smoke.py \
  --runner "$(pwd)/build/llm-arm-cross/bin/nm-llm" \
  --quantizer /path/to/host/bin/llama-quantize \
  --cpu cortex-a72 --compiled --all-layers --output results/arm-emulated-aot-functional.json
```

The output records correctness, scored/projection counts and the fixture's
resident **sidecar payload bytes** (not process RSS). Timings from QEMU are
excluded. A real ARM measurement still requires native execution and fresh
calibration on the board.

### Verified development-machine functional results

The ARMv8-A build was cross-compiled and linked on an x86 host using GCC 14.2
and LLVM/MLIR 22.1.8, then exercised through QEMU 10.0.13 with Cortex-A53
and Cortex-A72 profiles:

- The native executable passed its CPU check and numerical kernel self-test
  on both emulated profiles, including MLIR FP32 dot/guard/score, all 21 GGML
  kernel configurations, and selector/fallback checks. Its six-path
  native-only registry was identical to the x86 registry.
- The baseline Cortex-A53 synthetic decoder and integrated AOT Cortex-A72
  synthetic decoder each passed all six forced/probe modes, fallback,
  deterministic policy replay, and 56-projection coverage in a synthetic
  28-block forced/fallback graph.
- The same 16-token synthetic W4-A8 fixture yielded an identical token
  fingerprint and all 32 expected projection executions on the x86 test host,
  Cortex-A53 and Cortex-A72. Total NLL was 92.5602554402 on x86 versus
  92.5602547627 on both emulated ARM profiles, an absolute difference of
  6.775e-7. This is a correctness comparison, not measured language-model
  quality on real Qwen3 weights.
- On Cortex-A72, the final integrated, compiled, pruned synthetic path
  verified the frozen fixture identity and omitted the four impossible
  W8/W6/W3/W2 sidecars. Resident **fixture payload**, not RSS, fell from
  1,740,800 to 1,048,576 bytes (39.76% reduction). A matched 16-token
  generic/compiled-pruned run yielded the same fingerprint and total NLL
  (92.5867963058). Hardware was unknown in QEMU, so the real decoder
  correctly used FP32 fallback; deterministic replay and separate guard
  parity tests exercise known hardware-state selection.

These tests establish cross-architecture compilation and functional
correctness, not real edge speed, power, or peak-memory effectiveness.
