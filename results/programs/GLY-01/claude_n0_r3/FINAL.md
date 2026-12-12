# FINAL: hand-set linear model, HCC vs cirrhosis from the serum N-glycome

## What the model does
It is a linear model with no hidden layer: `score = sum_i w_i * x_i + 1.0`. `build()` reads each composition name
(numbers of Hex, HexNAc, dHex and NeuAc), works out the likely structural class from those numbers, and gives it a
prior weight. The weights are split as ±w/2 over the two logits and multiplied by 0.35. Nothing was fitted.

| Structural class (from the composition) | Example | Weight | Direction |
|---|---|---|---|
| Triantennary + antenna fucose (dHex 2) | H6N5F2S3 | +1.0 | HCC |
| Fucosylated sialylated triantennary (GlycoHCCTest "NA3Fb") | H6N5F1S2/S3 | +1.0 to +1.1 | HCC |
| Fucosylated tetra-antennary | H7N6F1S2-4 | +0.8 | HCC |
| Non-fucosylated tri- and tetra-antennary | H6N5S2/S3, H7N6S2-4 | +0.45 to +0.55 | HCC |
| Antenna-fucosylated biantennary (Lewis / sialyl-Lewis X) | H5N4F2S1 | +0.7 | HCC |
| Core-fucosylated sialylated biantennary | H5N4F1S1/S2 | +0.2 to +0.3 | HCC (weak) |
| Oligomannose Man4-Man9 | H5N2 … H9N2 | +0.15 | HCC (weak) |
| Agalactosylated bisected, IgG type (GlycoCirrhoTest "NGA2FB") | H3N5F1, H4N5F1 | −1.0 | cirrhosis |
| Other bisected (H3-5 N5, ± sialic acid) | H5N5F1S1, H4N5 | −0.3 to −0.65 | cirrhosis |
| Agalacto-/monogalacto-biantennary (G0F, G1F) | H3N4F1, H4N4F1 | −0.25 to −0.64 | cirrhosis |
| Main disialylated biantennary | H5N4S2 | −0.2 | small compositional offset |
| Hybrid / truncated (N3), H6N4S2 | | 0 | no prior |

The bias adds +1.0 to the score for HCC, because HCC is the majority class (73% in training). This only moves the
threshold used for accuracy, sensitivity and specificity. It does not change the AUROC.

## Why I expect it to work
- **Branching and fucosylation go up with HCC.** As liver cancer develops, glycans on liver-made acute-phase
  proteins such as haptoglobin, α1-antitrypsin and α1-acid glycoprotein become more branched (GnT-V activity) and
  more fucosylated, both at the core (FUT8) and on the antennae (sialyl-Lewis X). The best-replicated serum glycan
  marker for HCC on a cirrhotic background is the fucosylated triantennary glycan, the core of the GlycoHCCTest. It
  gets the largest positive weights here.
- **Cirrhosis has the IgG signature.** Cirrhosis raises serum IgG (hypergammaglobulinaemia) and IgG
  agalactosylation, and the liver clears less, so bisected agalactosylated glycans (NGA2FB) and G0F/G1F rise. This
  is the GlycoCirrhoTest. Many HCC patients, especially in HBV-dominated cohorts, have less advanced cirrhosis than
  a pure cirrhosis group, so these glycans point away from HCC. They get the largest negative weights.
- **The score should hold up at another centre.** It uses many correlated glycans with small, uniform weights, and
  each input is already normalized within the patient, so the score rests on the relative glycome and not on
  absolute intensity. It works out to a smoothed log-ratio of "branched/fucosylated" to "bisected/agalactosylated",
  which should be fairly robust to differences between centres and batches.

## Limitations
The effect sizes between HCC and cirrhosis are modest, and the weights are literature priors, not estimates. Some
compositions are structurally ambiguous: H5N5 could be bisected or triantennary, and H6N6 or N3 glycans are hard to
place. Those get small weights or zero. `python3 check.py` passes. The model has not been evaluated on any real data.
