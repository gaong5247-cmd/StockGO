# StockGO 0.1.1 — NNUE Turbo

This branch optimizes inference while preserving the SGNNUE01 architecture, training targets and on-disk weights. No search reductions or strength changes were intentionally introduced. GTP and the existing 900,552-byte .nnue files remain compatible.

## Stockfish inspiration and licensing

Reference: official Stockfish commit [96b1f64](https://github.com/official-stockfish/Stockfish/tree/96b1f64ec4b4bf725e6e5443fe99d14bac003f81), particularly [nnue_accumulator.cpp](https://github.com/official-stockfish/Stockfish/blob/96b1f64ec4b4bf725e6e5443fe99d14bac003f81/src/nnue/nnue_accumulator.cpp), [clipped_relu.h](https://github.com/official-stockfish/Stockfish/blob/96b1f64ec4b4bf725e6e5443fe99d14bac003f81/src/nnue/layers/clipped_relu.h) and [affine_transform.h](https://github.com/official-stockfish/Stockfish/blob/96b1f64ec4b4bf725e6e5443fe99d14bac003f81/src/nnue/layers/affine_transform.h).

We use analogous register-tiled affine layers, transposed weights, sparse activation handling and accumulator-difference updates. Stockfish's exact source is GPLv3-or-later: no literal Stockfish code was copied into this repository, and its chess-specific HalfKP/threat features, NNUE weights, 16-bit accumulator assumptions and layer quantization were not transplanted. These kernels are purpose-written for the Go feature layout and current float-head compatibility. The project license was not changed.

## Implementation

- AVX2 scans 32 consecutive feature bytes, then processes only changed indices. Converts signed int16 feature weights to int32, fuses remove/add operations and updates the two perspectives. A legal board has at most 361 active stone features, so a signed 32-bit accumulator is sufficient even for full-range int16 coefficients.
- Clamps accumulator sums to [0, 256] in the integer domain, converts to float32 and scales by 1/256. This equals the original clipped activation.
- Transposes the 258×64 hidden weights and 64×362 policy weights when loading a net, padding policy output width to 368. AVX2 lanes are across output neurons. The individual neuron accumulation order is unchanged, with zero activations skipped and FMA contraction disabled.
- Search computes policy only for empty points and pass; entirely occupied blocks can be omitted. This does not alter candidate ordering. The full-policy API remains available.
- Only the specialized translation unit is compiled with AVX2; runtime CPU/OS detection selects the implementation automatically. Scalar fallback can be forced; forcing unavailable AVX2 fails clearly.
- No network format change, no INT8 approximation of previously floating weights, no additional learned layers. No GPU required.

## Validation

Test binary `nnue_test` runs both backends through 543 legal positions across three seeded games with mixed komi, passes, and captures. It checks full vs incremental accumulators, hidden vectors, integer evaluation, full and masked policy values. A synthetic full-range int16 weight fixture checks integer correctness; an optional trusted SGNNUE01 path tests a real net.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release
    ctest --test-dir build -C Release --output-on-failure
    build/nnue_test /path/to/your.nnue --bench

Portable-only build: add `-DSTOCKGO_AVX2=OFF`. Windows executable typically resides in `build/Release/`.

Reference benchmark, Linux x86_64 AMD EPYC 9V74, GCC 14, -O3, single thread, same locally generated experimental SGNNUE01 checkpoint (not shipped). Timings are machine-specific and not the user's GTX 1660 performance. Both backends returned identical checksums and exact per-position results on this sample.

| Kernel | Scalar | AVX2 | Speedup |
|---|---:|---:|---:|
| Incremental update | 448 ns | 141 ns | 3.17x |
| Full refresh | 2184 ns | 1506 ns | 1.45x |
| Static eval | 12274 ns | 1015 ns | 12.09x |
| Candidate policy | 20243 ns | 2020 ns | 10.02x |
| Search, 15,000 nodes | 35,324 NPS | 72,817 NPS | 2.06x |

This is a performance result, not evidence of higher playing strength. The remaining full group/liberty rebuild and move generation dominate much of runtime.

## Run

    stockgo.exe --net "C:\path\your.nnue" --time-ms 1000 --nnue-backend auto

GTP: `stockgo_nnue_backend` reports `avx2` or `scalar`. No cfg file needed.
