# Final model: hand-set detected crossover-event density (sperm, 10 Mb windows)

`weights.py` is a small ReLU network (6 hidden units plus a linear part) whose output is a score on a roughly
log-density scale. Only the ranking matters for Spearman, so the output has no units. Nothing was fitted. All
thresholds are written in raw units (Mb, fractions). They are converted to the standardized inputs using my own
estimates of the training means and SDs (`EST` in `weights.py`), which I guessed from the min/median/max table
and from the chromosome make-up of the training set. If those guesses are off, the hinges move by a few Mb.

## Components and why
1. **Distance to the nearest chromosome end (dominant term).** In male meiosis, crossovers pile up in the
   subtelomeric regions and are scarce in chromosome interiors and around centromeres. The score is about +1.6
   for a terminal window, +0.8 at 10 Mb, +0.1 at 20 Mb and about 0 at 30 Mb. Further in, it keeps falling at
   0.018 per Mb.
2. **Chromosome length.** Every chromosome gets at least one crossover, so short chromosomes have more cM per Mb
   (in males, roughly 0.75 + 50/L cM/Mb). This is a linear decrease with length plus a hinge that lifts
   chromosomes shorter than 130 Mb (on the test set, this matters for chr20).
3. **Sequence composition.** Small positive weights on GC fraction (0.10 per SD), CpG observed/expected (0.05)
   and PRDM9 motif density (0.05). This follows the known broad-scale link between GC richness, PRDM9 motifs and
   recombination. The weights are kept small because the dev set showed no clear gain from them.
4. **Reference quality.** The score drops when unique-mappability falls below 0.985 or the non-gap fraction
   falls below 0.999. Segmental duplications, pericentromeric satellites and gaps both suppress crossovers and
   hide events from the assay. Gaps also make the window's reference-length denominator too large for the
   sequence that can actually be surveyed. PRDM9 max score is not used, since I expect it to be mostly noise.

## Dev results (`eval_dev.py`, 41 windows on chr11/13/14/15)
| run | change | Spearman | Pearson |
|---|---|---|---|
| 1 | first model (interior slope -0.006/Mb, GC 0.20, CpG 0.10) | 0.638 | 0.739 |
| 2 | stronger GC 0.35, CpG 0.15 | 0.624 | 0.718 |
| 3 | GC back to 0.20/0.10, interior slope -0.012 | 0.681 | 0.751 |
| 4 | interior slope -0.018 | 0.707 | 0.757 |
| 5 | GC/CpG set to 0 | 0.714 | 0.748 |
| 6 | **final**: slope -0.018, GC 0.10, CpG 0.05 | **0.710** | **0.759** |

R^2 and MAE are meaningless here, because the output is a log-scale score and not in events/sperm/Mb (R^2 is
about -9000, MAE about 0.66). I used 6 of the 10 dev evaluations. Picking the interior slope by looking at dev
scores is a mild form of selection on the dev set. The change also matches what is known about male
recombination, so I expect it to carry over.

## Expectations for the test set (chr7, 9, 10, 12, 20)
None of the test chromosomes is acrocentric. Acrocentric short arms (dev chr13/14/15) break the link between
"distance to end" and "distance to telomere", so the telomere term should work at least as well on test as on dev.
One weakness is that the model cannot place centromeres within a chromosome: it only sees the distance to the
nearest end, not which arm the window is on. Windows next to the centromere on submetacentric chromosomes
(chr9, 10, 12) are therefore only penalized through the general interior decline and the gap/mappability terms.
