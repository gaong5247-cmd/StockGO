# StockGO

Experimental CPU-first Go engine inspired by the **search architecture** of Stockfish, not a port of Stockfish code. First milestone: a legal GTP engine with selective PVS and a compact, incrementally updated neural evaluator trained from original KataGo self-play tensors.

## Status: 0.1.3 Tactical Search (experimental)

- C++20 engine, GTP v2, board sizes 2–19.
- Area scoring, positional superko, no suicide; two passes end the game. Not Japanese scoring.
- Iterative deepening, principal variation search (PVS), aspiration windows, history ordering and history-sensitive transposition table.
- Adaptive tactical preservation: all legal captures, atari escapes and pass survive the quiet candidate cap. A quiet move cap makes this a **selective** search, not full-width minimax.
- Experimental late move reductions behind --lmr; off by default. Null-move pruning, futility pruning, razor and quiescence are intentionally not enabled until Go-specific tests justify them.
- Separate CPU neural evaluation and move-policy heads. Integer feature table and accumulators, float hidden/output heads. No GPU needed to play.
- A hand-written baseline runs without weights. No trained weights or measured playing strength are included yet.
- The neural network currently applies only on 19x19. Smaller boards use the baseline.
- The AVX2 evaluator detects changed features in 32-point chunks, updates both int32 accumulators, and computes transposed sparse affine layers in parallel. Portable scalar fallback remains available. Group/liberty tracking still rebuilds after each accepted move; incremental group updates and multithreading remain future work.

## Separate executables

The dual-profile release contains `bin/stockgo-classic.exe` (classic default) and `bin/stockgo-tactical.exe` (tactical default). Both load identical SGNNUE01/02 weights. The named profiles report distinct GTP names; `--search` still overrides the default.

## Tactical Search

The default experimental tactical PVS uses lazy board generation, policy-aware ordering, bounded capture/escape quiescence, one large-group extension per line, selective LMR with re-search, history/killer ordering, and conservative winning second-pass handling. Use `--search classic` to reproduce the prior search strategy with the same rule-compatible board optimizations. See [technical notes](docs/tactical-search.md). Existing SGNNUE01/02 files are unchanged.

## Relational NNUE

SGNNUE02 adds 12 local tactical flags per intersection (both colors), with an optional learned local policy term. Original SGNNUE01 files remain supported. Incremental local updates preserve the AVX2 evaluator. See [relational notes](docs/relational-nnue.md).

## NNUE Turbo

Existing SGNNUE01 weights (including NNUE v0.6.1 local trainer exports) load unchanged. No retraining required. Runtime AVX2 detection, integer-safe accumulator updates, SIMD clipped activation and packed/sparse float heads preserve the evaluation function. Use `--nnue-backend auto|scalar|avx2`; unsupported forced AVX2 reports an error. GTP `stockgo_nnue_backend` reports the selected backend. See [technical notes and benchmark](docs/nnue-turbo.md).

## Build (Windows / Linux)

    cmake -S . -B build
    cmake --build build --config Release
    ctest --test-dir build -C Release --output-on-failure

On single-config generators (Ninja/Make), configure with -DCMAKE_BUILD_TYPE=Release. Binary on Visual Studio: build/Release/stockgo.exe; on Linux/Ninja: build/stockgo.

    build/Release/stockgo.exe --selftest

Run GTP directly:

    build/Release/stockgo.exe --time-ms 1000 --depth 6 --nodes 50000

Enter:

    name
    version
    boardsize 19
    clear_board
    komi 7.5
    genmove b
    quit

Sabaki: add the compiled executable as an engine. Arguments:

    --time-ms 1000 --depth 6 --nodes 50000

After training, add --net "C:\absolute\path\stockgo-v1.nnue". Initial commands may be left empty. Diagnostic search output goes to stderr, not the GTP response stream. Time handling is a simple per-move cap, not a complete tournament clock manager. final_score uses the board as played and does not adjudicate dead stones; finish captures before passing. The baseline is for development, not competitive play.

## Data: actual KataGo self-play

The official archive includes daily NPZ tensors, not just SGF moves:
https://katagoarchive.org/kata1/trainingdata/

See https://katagoarchive.org/kata1/README.txt and https://katagoarchive.org/kata1/DISCLAIMER.txt.
Data credit: David J. Wu (lightvector) and the KataGo distributed training contributors.
We do not bundle or redistribute the archive. Check the source's terms before redistributing derivatives.

    python -m pip install -r trainer/requirements.txt
    python trainer/download.py --date 2025-05-01 --out data --max-files 4
    python trainer/train.py --data data --out networks/stockgo-v1.nnue --device auto --epochs 3 --batch 256

Choose a date actually listed in the archive index. Daily archives can be large; --max-files streams only the requested number of NPZ members, and 0 means all. More recent v7 data is preferred. You can also put your own unmodified official self-play NPZs under data/.

The loader intentionally filters to 19x19, positional superko, no suicide, area scoring, no tax or encore, no button or asymmetric playout advantage, positive row weights. An archive may have relatively few qualifying rows. Unknown schemas are rejected rather than silently misinterpreted.

CUDA and Intel XPU are supported when the installed PyTorch build provides those devices; use --device cuda, xpu, or cpu to force a choice. Install the appropriate PyTorch wheel for your GPU from https://pytorch.org/ before using the trainer. Resume with --resume networks/stockgo-v1.pt. A quick pipeline run can use --max-steps 100.

## SGNNUE01 model

Feature input: 361 points × 8 color/liberty buckets (own/opponent × 1/2/3/4+ liberties); empty points are inactive. Both perspectives share one sparse feature table. Each accumulator has 128 entries. The two clipped accumulators, relative komi and previous-pass flag feed a 64-unit clipped hidden layer, followed by value, score and 362-way policy heads. Ownership is an auxiliary training-only head.

Weights: int16 feature table/bias scaled by 256, int32 sums, float32 dense heads; little-endian SGNNUE01 format. Exported size about 0.90 MB (decimal). QAT is enabled by default. The format is independent of KataGo model files and cannot load them directly.

Targets from upstream trainingwrite.h: immediate MCTS win-loss C16/C17, lead C21, row/target weights C24–29, first policy channel and first ownership channel. Uses the game hash at C41 for a deterministic held-out split, and random dihedral symmetry augmentation. See:
- https://github.com/lightvector/KataGo/blob/master/cpp/neuralnet/nninputs.cpp
- https://github.com/lightvector/KataGo/blob/master/cpp/dataio/trainingwrite.h

## Verification plan

Run engine self-tests, tests/gtp_smoke.py, numerical export parity, and randomized legal-game differential testing before optimizing. Compare full-width vs selective PVS on small boards; test LMR independently and never use pass as a chess-style null move. Track teacher value/policy error, tactical accuracy and real match win rate with paired colors, equal wall-clock time and confidence intervals.

This is an initial research implementation. No claim of KataGo/Leela Zero-level strength is made.

### Expressive SGNNUE03 (0.1.4 experimental)
The Expressive profiles `stockgo-classic-v3` and `stockgo-tactical-v3` accept SGNNUE01/02/03. The search algorithms and rules are unchanged. SGNNUE03 preserves the original incremental 128+128 accumulator and 64-unit dense core. It adds bounded learned low/high activation tails, a 64→32→64 residual branch, and a 28-feature, state-conditioned local policy correction. The appended float32 coefficients are 25,072 bytes; the total file is 2,034,664 bytes. Zero-initialized correction branches preserve older network predictions. SGNNUE03 is not supported by 0.1.3. The training patch warm-starts from an older trusted .pt checkpoint; model strength must be measured with same-time matches.
