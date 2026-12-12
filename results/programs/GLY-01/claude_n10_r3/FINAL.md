# Final model: HCC vs. cirrhosis from the serum N-glycome

## What the model does
`weights.py` is a **linear model** (W0, b only; no hidden layer). It reads each feature name and parses it into the
counts (Hex, HexNAc, dHex, NeuAc). A few rules then put each glycan into a trait group. Each glycan's weight is its
group weight divided by the total membership in that group, so the score is a weighted sum of group averages:

| group | glycans | sign (toward HCC) | group weight |
|---|---|---|---|
| `a2_fuc`: core/multi-fucosylated galactosylated biantennary | Hex5HexNAc4 with dHex≥1 (A2F: sialylated ×1.0, neutral ×0.6, dHex2 ×1.3) | − | 1.0 |
| `branch`: non-fucosylated sialylated tri-/tetra-antennary | Hex≥6 HexNAc5, Hex≥7 HexNAc6, NeuAc≥1, dHex 0 | + | 0.4 |
| `agal`: agalacto/monogalacto (bisected) IgG-type | Hex3–4 HexNAc4–5, no NeuAc | − | 0.3 |

All other glycans get weight 0, including oligomannose, hybrid/monoantennary, fucosylated branched and
non-fucosylated A2. `score = v·x + 1`; the bias of +1 only moves the 0 cut-off toward the 74% HCC prevalence and does
not change AUROC.

## Why I expect it to work
- **Cirrhosis raises fucosylation of serum glycoproteins.** This is the basis of the GlycoCirrhoTest and of the
  rise in fucosylated haptoglobin and IgG/IgA in cirrhosis. The HCC patients in such cohorts are on average less
  severely cirrhotic (many have HBV without cirrhosis), so patients with less A2F relative to their whole glycome
  are more likely HCC. This is the strongest component.
- **Cirrhosis raises IgG-type agalactosylated and bisected glycans.** Hypogalactosylation plus higher
  immunoglobulin (the NGA2FB arm of the GlycoCirrhoTest) push toward cirrhosis.
- **HCC raises branching.** Tumour and acute-phase glycosylation increase tri- and tetra-antennary sialylated
  glycans (GnT-V), so these push toward HCC.
- The inputs are relative to each patient's own glycome, and the weights are spread over whole groups of related
  compositions rather than single peaks. That should be more robust at a different centre than one-peak markers.

## Dev results and how I used them (7 of 10 evaluations)
I designed the model from prior knowledge, then used dev evaluations to test the direction of each trait group. So
the final choice of groups and signs **was informed by the dev set**. Dev has only 30 cirrhosis patients, so an
AUROC differs by roughly ±0.05 from chance alone. The test cohort, from another centre, may well score lower.

| # | model | dev AUROC |
|---|---|---|
| 1 | first knowledge model: branching (incl. fucosylated sLeX-type) + multi-fucose + mannose (+), IgG agalacto/bisected (−) | 0.582 |
| 2 | branching groups only (+) | 0.592 |
| 3 | IgG agalacto/bisected only (−) | 0.581 |
| 4 | fucosylated sialylated A2 + multi-fucosylated A2, entered as **+** | 0.275 (the sign was wrong: fucosylation marks cirrhosis) |
| 5 | all fucosylated complex (−) vs. non-fucosylated sialylated (+) | 0.640 |
| 6 | A2F (−), non-fucosylated A2 (+), non-fucosylated branching (+), agalacto (−) | 0.668 |
| 7 | **final**: as 6 without the non-fucosylated A2 term | **0.752** (accuracy 0.786, sensitivity 0.844, specificity 0.600, predicted HCC 73.8%) |

The biggest lesson came from run 4. I had expected HCC-associated fucosylation (AFP-L3, Fuc-Hp) to make
fucosylation an HCC marker. At the whole-serum level the effect of cirrhosis dominates instead, and the sign is
reversed. `python3 check.py` passes on the final `weights.py`. (`show.py` is just a helper that prints each glycan's
group and weight.)
