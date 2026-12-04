# StockGO 0.1.2 relational NNUE

Experimental architecture SGNNUE02, also accepts SGNNUE01 without conversion.
Original 2,888 feature columns followed by 4,332 new local flags; hidden dimensions
remain 128 per perspective and 64 hidden units. Format uses the original layout
with updated feature count (7,220), magic SGNNUE02 and 12 additional float32
shared local-policy coefficients appended to the end. Size 2,009,592 bytes.
All integers little-endian, quantized feature weights int16 (scale 256).

Features per point per color:
- Empty point adjacent to one or more stones of this color.
- Empty point adjacent to two or more stones of this color (not necessarily distinct groups).
- Empty point adjacent to a stone/group in atari (one liberty).
- Empty point adjacent to a stone/group with exactly two liberties.
- A stone of this color adjacent to another stone of this color.
- A stone of this color adjacent to an opponent stone.

The first four support local move prior features, while the last two encode
stone contact. This is not a ladder reader or exact tactical solver.
Two perspectives swap color halves. Local flags are updated only for changed
stone/liberty feature locations and their orthogonal neighbors. Packed counters
and a 4096-entry-per-side policy lookup table reduce overhead.
The direct local policy term is added to each point logit, pass unchanged.

Tests: scalar/AVX2 exact equality and full/incremental equality on 543 legal
positions for both formats, GTP loader compatibility. Python trainer separately
verified input flags and evaluation vs C++ at 50 positions. Old weights can be
warm-started with zero local weights, retaining original output initially.
A small real-archive training smoke test verified nonzero gradients on new layers.
No measured improvement in playing strength yet.

Measured experimental v2 test net, AMD EPYC 9V74, one thread, GCC -O3:
approximately 49.8k NPS AVX2 versus 34.6k scalar in the benchmark (15k nodes).
Not an apples-to-apples comparison with the v1 net due to different weights
and search paths. V2 local features incur extra update/policy cost, so equal-time
matches are necessary to determine if the extra representation is worthwhile.

GTP stockgo_net_format confirms SGNNUE01 or SGNNUE02.
