# Stock-optimized adaptive execution (experimental, Xeon AVX2)

The previous matched diagnostic showed a raw W4/A8 execution route matching
stock without repacking exactly, while selective repacking recovered only
part of the gap to stock. This treatment aims to retain **the stock
Q4_K layout and computation for both prefill and adaptive W4/A8 decode**.

## Design

- A separate opt-in `--stock-optimized` treatment (not compatible with
  `--selective-repack`). Load the normal repacked stock model. No second
  physical copy of the deployment weights is allocated.
- For single-token W4/A8, invoke the pinned upstream
  `ggml_gemv_q4_K_8x8_q8_K` on the existing repacked model tensor and the
  already-prepared shared Q8_K input. Each worker receives a disjoint
  eight-row-aligned interval. No nested graph, new worker pool or custom
  matrix arithmetic. Model tensor pointers are immutable and live for
  the whole llama context; they are not scheduler-copy operands of the
  custom callback.
- W6/A8, W8/A8 and other native paths retain the existing pinned GGML
  vector-dot routines; the pinned AVX2 repack registry does **not** offer
  a repacked Q6_K or Q8_0 route on this CPU. FP32 remains the reference and
  fallback. Do not claim all six use repacked GEMV.
- Paired calibration probes forward a clean stock-repacked W4 trajectory
  while evaluating the candidate on the same local input. In audit only,
  invert the upstream interleaved Q4_K layout one row at a time for the
  FP32-weight-error calculation; no permanent raw copy.
- Validate actual repack support and names for all gate/up tensors;
  fail closed if unavailable. Current opt-in is AVX2, not a physical ARM
  performance claim. Existing raw and selective modes remain controls.

## Experiments

Build on the Xeon and run the forced W4 diagnostic first:

```bash
source ./env.sh
bash ./nm llm-build --jobs 4
cmake --build build/llm --target nm-stock-gemv-test nm-stock-runtime-test --parallel 4
build/llm/bin/nm-stock-gemv-test
build/llm/bin/nm-stock-runtime-test
bash ./nm llm-quality-parity --results results/xeon-stock-gemv-parity --threads 8 --context 512 --include-selective --include-stock-optimized
```

The matrix test verifies lossless inverse rows and identical output to the
stock repacked GGML graph across 1, 3, 8 and 64 worker partitions. Its speed
sample is synthetic and single-threaded, not trained-model decode timing.
The numerical diagnostic compares against exactly matched stock windows; it
does not measure quiet throughput.

Calibrate on the new route (not the previous raw/selective policy):

```bash
bash ./nm llm-framework --results results/xeon-stock-optimized --threads 8 --jobs 4 --profile quick --context 512 --quality-reference stock --stock-optimized
```

Keep the strict zero-regression validation gate and evaluate independently.
Aim for **lower held-out PPL than stock and at least 90% of stock throughput**
as an experimental target, not a measured achievement. Also compare with
W6/A8 and report peak RSS, local error violations, and paired intervals.
Do not tune on the WikiText test. Run a larger held-out experiment and
repeat sessions after a quick pass. If a candidate fails, retain stock.

## Initial development evidence (24 Dec 2026)

Built the actual pinned GGML AVX2 CPU libraries on a cloud CPU and executed
`tests/stock_gemv_test.cpp`: six combinations of width 256/1024 and
rows 40/512/3072 passed exact raw-row roundtrip and zero maximum absolute
difference from the stock repacked matrix multiply, across worker partitions
1/3/8/64 (including empty partitions). At shape 3072×1024, an alternating
seven-sample single-thread kernel-only microbenchmark measured 806.428 µs
raw row-dot versus 518.835 µs stock repacked GEMV (1.554×). This is a synthetic
development-machine kernel measurement, not a Xeon end-to-end throughput,
perplexity, or energy measurement.

The adaptive custom prepare/up/gate GGML graph also matched stock outputs
exactly for eight projections (four distinct inputs, 3072×1024 matrices,
four threads), with coverage enforced. This integration test used the actual
stock GGML and adaptive code, linked against a development-only ABI stub for
the unrelated MLIR FP32/reference functions (the quantized forced path does
not call them). The production MLIR runner and trained-model Xeon tests were
not completed on the cloud because the pinned toolchain download was blocked.
The production branch contains no stub; the optional test target links the
normal MLIR runtime when built on the Xeon.
