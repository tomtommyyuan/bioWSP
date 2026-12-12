# Final model: HCC vs cirrhosis from the serum N-glycome (hand-set, linear)

## What it does
`weights.py` is a linear model (no hidden layer). Each of the 62 composition names is parsed
into Hex / HexNAc / dHex / NeuAc counts and sorted by rule into a structural class. Each class has
one hand-chosen weight, scaled by 0.25 and split as +w/2 on the `hcc` logit and −w/2 on the `lc` logit:

| class (rule) | weight | examples |
|---|---|---|
| non-fucosylated, fully galactosylated, sialylated bi/tri/tetra-antennary (H ≥ N+1, S ≥ 1, F = 0) | **+1.0** | A2G2S2 `Hex5HexNAc4NeuAc2`, A3G3S3, A4G4S4 |
| fucosylated sialylated biantennary (N = 4, F = 1) | −0.5 | `Hex5HexNAc4dHex1NeuAc2` |
| fucosylated sialylated tri/tetra-antennary (F = 1) | −0.4 | `Hex6HexNAc5dHex1NeuAc3` |
| two fucoses (F ≥ 2) | −0.5 | `Hex6HexNAc5dHex2NeuAc3` |
| neutral agalacto / monogalacto / bisected (H ≤ N, S = 0) | −0.3 | G0F `Hex3HexNAc4dHex1`, NGA2FB `Hex3HexNAc5dHex1` |
| bisected / under-galactosylated sialylated | −0.2 | `Hex5HexNAc5dHex1NeuAc1` |
| oligomannose, truncated, hybrid (N ≤ 3); neutral complete G2/G2F | 0 | Man5–Man9 |

A constant bias of +1.5 on the score (HCC minus LC) moves the score > 0 cut-off towards the HCC
majority. It has no effect on AUROC.

## Why I expect it to work
Almost all HCC patients in these cohorts also have chronic liver disease. What separates them from
the cirrhosis-only group is mostly how *severe* the liver disease is: HCC patients are often still
compensated, while the cirrhosis group includes decompensated patients. The model is therefore a
liver-disease severity axis:
- Liver-made serum glycoproteins (transferrin, α1-antitrypsin, haptoglobin, …) carry non-fucosylated,
  fully sialylated bi/tri-antennary glycans. Their share falls as liver synthetic function fails.
- Fucosylation, both core and antennary (fucosylated haptoglobin, AFP-L3-type changes), rises steeply
  in cirrhosis.
- Hypergammaglobulinemia in cirrhosis raises IgG/IgA-type agalactosylated and bisected glycans
  (the GlycoCirrhoTest marker NGA2FB).
Because the features are within-patient relative abundances, the model works as a contrast between
these glycan groups, so it should not depend much on centre-specific intensity scaling. Every weight
comes from a structural rule, not from tuning individual glycans.

## How I got here (dev evaluations, 126 patients, 96 HCC)
| # | model | dev AUROC |
|---|---|---|
| 1 | first hypothesis: branching + fucosylation → HCC, agalacto/bisected → LC | 0.595 |
| 2 | branching/fucosylation part alone | 0.575 |
| 3 | agalacto/bisected (→ LC) part alone | 0.562 |
| 4 | oligomannose → HCC alone | 0.521 |
| 5 | fucosylated − non-fucosylated sialylated → HCC | 0.361 (so the reverse ≈ 0.639: fucosylation goes with **cirrhosis**) |
| 6 | severity axis, strong negative weights | 0.630 |
| 7 | non-fucosylated sialylated complete glycans alone | 0.642 |
| 8 | final blend (weights above), bias 0 | 0.632 |
| 9 | **final model** (same weights, bias +1.5) | **0.632**; accuracy 0.683, sensitivity 0.719, specificity 0.567, predicted HCC 65.1% |

Run 5 changed the model: my original prior that fucosylation marks HCC was wrong for this
comparison against cirrhosis. Runs 6–9 all score between 0.63 and 0.64, a gap well inside the noise
of a dev set with only 30 cirrhosis patients. I kept the blend rather than the single-group model
from run 7 because it rests on three independent biological signals and should transfer better to the
external test cohort. One dev evaluation was left unused. Expect a modest test AUROC (about 0.6–0.65):
HCC and cirrhosis serum glycomes overlap heavily.

`show.py` is a helper that prints each glycan's parsed counts and weight (`python3 run.py show.py`).
