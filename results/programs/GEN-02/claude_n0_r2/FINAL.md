# Final model: hand-set weights for detected crossover-event density in sperm

`weights.py` holds a small model with 8 hidden ReLU units. I set every weight by hand and fitted nothing. Its output is roughly
the **log** of the detected-event density. Only the ordering of windows is scored, so a log scale is fine,
and it lets the separate effects simply add up.

## Converting inputs back to raw units
The bends in the model sit at fixed distances in Mb, so the model first turns the standardized inputs back into
Mb. To get the training mean and SD of `distance_to_nearest_chromosome_end_mb` and `chromosome_length_mb`, I
listed the hg38 10 Mb tiles of the 13 training chromosomes and dropped the centromere and acrocentric windows
I expected the mask to remove (`est_std.py`). This reproduces the figures given in TASK.md: 169 windows, median
distance 30 Mb, maximum 112.2 Mb, median length 181.5 Mb. The results are d: mean 35.7, SD 30.2; L: mean 174.8,
SD 61.2. The other features only enter as straight-line terms, so I used rough guesses for their SDs; those
guesses change only how strong each effect is.

## Terms (log scale)
1. **Closeness to the chromosome end (strongest term).** In males, crossovers pile up in the subtelomeric
   regions. The term is a piecewise-linear decreasing curve in the distance d to the nearest end: +1.10 at d=0,
   +0.50 at 10 Mb, +0.20 at 20 Mb, +0.05 at 30 Mb, −0.10 at 60 Mb, and flat after that. That makes the
   end window about 3× an interior window.
2. **Chromosome size.** Each chromosome gets at least one crossover, so smaller chromosomes have more crossovers
   per Mb. The term is about −0.5·ln(L), built from hinges at 65, 90, 140 and 200 Mb. Among the test
   chromosomes this puts chr20 clearly highest, then chr10, chr12 and chr9, with chr7 lowest.
3. **Sequence content.** GC fraction gets +0.20 per SD, because GC-rich DNA has more crossovers in males and the
   subtelomeric DNA is GC-rich. PRDM9 motif density gets +0.08 per SD and CpG observed/expected gets +0.05 per
   SD. I gave the best PRDM9 motif score a weight of 0, since one strong motif says little about a 10 Mb window.
4. **How detectable events are.** Gaps and poorly mappable sequence (segmental duplications, sequence near
   centromeres) lower the observed density in two ways. They give the sperm reads fewer informative SNPs, so the
   events' location intervals get wider, and the denominator counts physical length that the assay cannot see.
   The model adds 4 × (fraction outside gaps) and 3 × (uniquely mappable fraction), in raw units.

## Why I expect it to work
The large-scale male crossover pattern is well established: a strong increase near telomeres, higher rates per
Mb on small chromosomes, and a positive link with GC content. Telomere distance and chromosome length explain
most of the window-to-window differences at 10 Mb scale. Both inputs are exact, and the model uses them through
smooth curves that do not depend much on the guessed standardization constants. The sequence and mappability
terms are small corrections that mostly reorder interior windows, where the ordering is least certain.

## Known limitations
- The model has no input for distance to the centromere. Interior windows next to a centromere (for example on
  chr7, chr10 and chr12) are only pushed down if they have lower GC or worse mappability.
- No test of this model has been run against any real data. `check.py` passes, and I printed predictions for
  made-up windows along the test chromosomes (`probe.py`) and they look sensible.
