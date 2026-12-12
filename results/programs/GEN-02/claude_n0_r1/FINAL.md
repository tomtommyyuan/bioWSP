# Final model: hand-set scores for detected sperm crossover density

`weights.py` gives each window a score on a log scale: a straight-line part plus 3 ReLU units (H = 3). Every
number was set by hand from prior knowledge. Nothing was fitted to anything.

## The terms (in raw units; the code converts them to the standardized inputs)
1. **Distance to the nearest chromosome end (the main term).** In male meiosis, crossovers cluster near the
   telomeres. Three ReLU kinks, at 10, 20 and 30 Mb, plus a straight-line slope give a piecewise-linear profile.
   Measured from the 30 Mb level, a window touching the chromosome end scores +1.0, one 10 Mb in scores +0.45 and
   one 20 Mb in scores +0.15. Past 30 Mb the score keeps falling slowly, by 0.006 per Mb, toward the middle of the
   chromosome.
2. **Chromosome length: −0.0025 per Mb.** Each chromosome gets at least one crossover, so shorter chromosomes
   have more crossovers per Mb. In the test set this mainly moves chr20 up relative to chr7, chr9, chr10 and chr12.
3. **GC fraction (+5 per unit, about +0.17 per SD), CpG observed/expected (about +0.08 per SD) and PRDM9 motif
   density (about +0.05 per SD).** At the megabase scale, crossovers are more common in GC-rich, gene-dense
   regions. The PRDM9 motif is itself GC-rich, so it gets only a small weight. The single best PRDM9 motif score
   gets a weight of 0.
4. **Fraction outside assembly gaps (+7 per unit) and fraction uniquely mappable (+3 per unit).** Low values
   point to windows next to a centromere, where crossovers are suppressed. They also mean less of the window can
   be surveyed and more segmental duplications, which lowers the detected density directly.

## Converting to standardized inputs
- **Distance and chromosome length:** I took the training mean and SD from hg38 chromosome lengths, cut into
  10 Mb windows, with an approximate centromere and short-arm mask. The result matches the medians and
  maximums in TASK.md (distance: mean 35.5, SD 30.4; length: mean 174.7, SD 61.7). The ReLU kinks therefore
  fall close to their intended raw positions.
- **The other six inputs:** the mean and SD are rough guesses from the ranges in the table. A wrong guess only
  changes how strongly that term counts. It does not flip the term's direction.

## Why I expect it to work
Among windows of about 10 Mb, the biggest known source of variation in male crossover rate is the telomere
effect. The next ones are chromosome size, GC content and closeness to a centromere. The ranking should be
driven mainly by the terminal windows of each test chromosome and by chr20, with gap-heavy or poorly mappable
windows next to centromeres and low-GC interior windows at the bottom.

## Limits
- There is no direct input for distance to the centromere. The gap and mappability fractions only partly stand
  in for it.
- Events whose localization interval crosses a window edge are not counted. That loss varies by position and
  is not modelled.
- Nothing was scored before the hidden test, so how well the model does on real data is unknown.

## Checks run
- `python3 check.py` passes (shapes and values are valid).
- `sanity.py`, run on made-up inputs, gives the intended order. Scores fall with distance from the chromosome
  end. A 64 Mb chromosome scores above a 159 Mb one at the same distance. A window with gaps and low
  mappability scores lowest.
