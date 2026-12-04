# StockGO 0.1.3 Tactical Search (experimental)

This iteration retains SGNNUE01 and SGNNUE02; no retraining is required.
It is a new selective PVS search, not a port of upstream source or an MCTS engine.
Default: tactical. Classic available for matches.

## Sources of inspiration
- [Stockfish search](https://github.com/official-stockfish/Stockfish/blob/master/src/search.cpp): incremental move processing, PVS-style re-search and selective depth.
- [Reckless search](https://github.com/codedeliveryservice/Reckless/blob/main/src/search.rs): late move reduction with better move ordering and history feedback.
- [KataGo](https://github.com/lightvector/KataGo/blob/master/docs/GraphSearch.md), [search analysis](https://github.com/lightvector/KataGo/blob/master/cpp/search/analysisdata.h): distinguish policy guidance, evaluation and score utility. The exact Go scoring context matters for endgame.
- [Leela Zero UCTNode](https://github.com/leela-zero/leela-zero/blob/next/src/UCTNode.cpp): order network-policy candidates and allocate tree growth to promising edges.
- [Lc0 AlphaZero primer](https://lczero.org/dev/lc0/search/alphazero/): policy prior-guided search. StockGO uses priors for selective PVS, not PUCT.

The implementation is original Go-specific code, not copied GPL source or a chess rules transplant.
No chess null-move pruning; a pass is a real Go move. No chess SEE or check extension.

## Changes
- Lazy legal child generation, no complete vector of board copies prior to searching.
- Group representatives deduplicate capture/save ordering; cheap parent-liberty test skips impossible enemy captures in Board::play. The old suicide/group/full refresh checks are compared by independent reference implementation.
- Policy rank + bounded capture/save/pressure ordering + history bonus/malus + two killers per ply.
- TT move ordering; deliberately avoid TT-score cutoffs in this mode because selected candidate sets, extensions and LMR are path/order-dependent. Full history key remains.
- At non-PV inner nodes, cap ordinary quiet moves and skip sufficiently low-policy quiet moves after a minimum candidate floor. Captures and atari escapes are protected; two forcing-pressure candidates can exceed quiet cap. Eye fills are ordered late, not illegalized.
- LMR default on in tactical, non-PV late quiet moves only; full-depth re-search on fail-high. No root reductions.
- One extension per variation for capture/save of a group of >=3 stones (at depth >=2).
- Bounded quiescence only over immediate captures/atari escapes, default depth 1 and width 5. Stand-pat is an approximation in Go, not a chess-style guaranteed tactical bound.
- Winning second pass ends the game immediately under StockGO's existing area-as-played rules. Other pass moves remain legal search candidates; early pass/obvious eye-filling ordered late. Does not implement external dead-stone adjudication or guarantee every game ends before 500 moves.
- Preserve a legal fallback under a tight deadline. Main time/node/depth defaults unchanged.
- Diagnostic counters: qnodes (includes qsearch leaf entries), cuts, lmr, re, ext.

## Bench and test
Linux AMD EPYC, GCC -O3, single thread, same experimental SGNNUE02 net and eight seeded positions, 100ms/move, nodes=50000, depth=6:
| Search | Mean nodes | Mean completed depth |
|---|---:|---:|
| Classic | 3831 | 3.375 |
| Tactical | 7341 | 3.5 |

About 1.92x counted nodes in this sample; qsearch and classic nodes are not equivalent work and timing is machine-specific. **No measured strength gain claim**: compare at equal wall time with the trained network, paired colors/openings.
25,280 randomized legal-move differential cases against an independent capture/suicide implementation, plus capture classification, winning second pass, node cap, legal fallback, original NNUE parity and GTP tests.

Run benchmark after building:
    build/tactical_test /path/to/your.nnue

## A/B
    stockgo.exe --net "model.nnue" --search tactical --time-ms 100
    stockgo.exe --net "model.nnue" --search classic --time-ms 100

Optional isolated ablations: `--no-lmr`, `--qdepth 0`, `--no-extensions`.
Default tactical Q depth 1, Q width 5, root width 24, inner width 10; no game move-limit increase.
GTP `stockgo_search_mode` reports selected mode. Use same engine executable and same NNUE in both sides to isolate the search comparison. Incomplete games are not counted as victories.
