# Final model: hand-set nucleus-type classifier (MoNuSAC, 4 classes)

## What the model does
`weights.py` builds `logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)` with H = 2. Every number is written by hand;
nothing was trained or fitted.

1. **Epithelial vs lymphocyte** is a hand-set diagonal linear discriminant. For each of the 15 inputs I guessed
   a mean for each class, a shared within-class spread and a damping weight, which shrinks inputs that repeat
   size or shape information or whose staining varies a lot between hospitals. Each class row is then
   `alpha*mu/sd^2`, with bias `-alpha*mu^2/(2 sd^2)`. The cytology behind it:
   - Lymphocytes are small (about 19 µm², minor axis about 4.3 µm), round, dark and evenly stained.
   - Epithelial nuclei are larger (about 42 µm²), more elongated and paler, with vesicular chromatin that
     splits into several dark blobs.
   - A +0.3 log-odds bias moves the boundary slightly toward epithelial.
2. **Macrophage** is a rule class. Its logit copies the epithelial logit, minus a margin of 500, plus 1000 times
   a step on area built from two ReLU units (`relu(2(a-100)+1) - relu(2(a-100))`). So any mask over 100 µm² is
   called macrophage, and nothing else is.
   - Why: a macrophage has a large kidney-shaped nucleus inside abundant cytoplasm, and in these annotations its
     outline is far larger than almost any epithelial nucleus.
3. **Neutrophil** is never predicted: its logit is the lymphocyte logit minus 10,000. The reason is under
   "Neutrophils" below.

## Why I expect it to work
- Size and darkness separate lymphocytes from epithelium well in any H&E section.
- Large outlines are mostly macrophages. On dev, 78% of macrophage masks are over 70 µm² and about 59% are over
  100 µm², against roughly 1% of epithelial nuclei (estimated from the recalls and macro F1 of runs 7–10) over 100 µm².
- Every rule is a fixed threshold on a physical size, so it should carry over to new patients and hospitals
  better than staining-based rules, which depend on the stain batch.

## Dev results (all 10 runs used; recall order: epithelial / lymphocyte / neutrophil / macrophage)
| # | change | macro F1 | accuracy | recalls |
|---|---|---|---|---|
| 1 | 4-class diagonal LDA, priors .4/.4/.1/.1 | 0.5155 | 0.7792 | .72 / .86 / .14 / .73 |
| 2 | neutrophil prior .3, more weight on dark blobs | 0.4989 | 0.7167 | .63 / .81 / .24 / .73 |
| 3 | neutrophil profile = large whole cell | 0.4345 | 0.7748 | .65 / .94 / .09 / .06 |
| 4 | epi/lym LDA + rules: mac = area>70; neu = ≥2 blobs & 14–45 µm² | 0.5231 | 0.7173 | .59 / .85 / .08 / .78 |
| 5 | neu = 10–40 µm², dark, ring eosin > ring haematoxylin | 0.5580 | 0.8164 | .79 / .86 / .03 / .78 |
| 6 | neu = area < 13 µm² | 0.5477 | 0.7893 | .83 / .77 / .03 / .78 |
| 7 | no neutrophil rule; epithelial blob mean 1.5; epi bias +0.3 | 0.5679 | 0.8716 | .85 / .92 / .00 / .78 |
| 8 | 7 + neu = 14–40 µm², eccentricity > .8, solidity < .94 | 0.5618 | 0.8435 | .81 / .90 / .00 / .78 |
| 9 | 7 with mac threshold 85 µm² | 0.6035 | 0.8888 | .89 / .92 / .00 / .66 |
| **10** | **7 with mac threshold 100 µm² (final `weights.py`)** | **0.6195** | **0.8944** | **.90 / .92 / .00 / .59** |

What the runs showed:
- **Macrophage masks are large.** In run 3, a large neutrophil profile took nearly every macrophage. Run 4
  showed 78% of them are over 70 µm².
- **Lymphocytes are smaller than I first assumed**: about 17% are under 13 µm² (run 6).
- **Two or more dark blobs marks epithelial, not neutrophil.** That rule took about a quarter of the epithelial
  nuclei (run 4).

The scores improved after I looked at dev results, so the final dev number is optimistic for the test set.
In particular, the macrophage threshold was chosen out of 70, 85 and 100 on dev.

## Neutrophils (the weak point)
None of my neutrophil signatures picked out more than a few percent of dev neutrophils without also taking
hundreds of lymphocytes or epithelial nuclei. I tried:
- small multi-lobed nucleus
- large whole cell with pink cytoplasm
- two or more dark blobs
- an eosin-rich, nucleus-poor ring
- tiny separate lobes
- an elongated, curved outline

With 96 dev neutrophils, any such rule cost more F1 on the two common classes than it earned. So the final
model gives up the neutrophil F1 (0 on dev) and keeps the other three classes clean. The macro F1 ceiling is
therefore about 0.75.

## Files
- `weights.py`: the final model.
- `probe.py`: a sanity check on hand-made inputs, run with `python3 run.py probe.py`.
- `notes_v1.md`: scratch note from the first run.
