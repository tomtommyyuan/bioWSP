# Hand-set model of detected sperm crossover density (per 10 Mb window)

`weights.py` builds a one-hidden-layer ReLU model (H = 11) that is in fact an additive model:

    density ≈ base(chromosome length) + telomere(distance to nearest end)
              + 0.0010·z(GC) + 0.0003·z(CpG o/e) + 0.0004·z(PRDM9 motif hits/Mb)
              + 0.0004·z(unique100 fraction) + 0.0002·z(non-gap fraction)

The two nonlinear terms are piecewise-linear curves made of ReLU hinges on the raw feature.
The raw value is rebuilt from the standardized input as `raw = MU + SD·z`. MU and SD are my own
estimates of the training statistics: I listed the hg38 lengths of the 13 training chromosomes
with ceil(L/10) windows each (that rule gives exactly 300 windows over the 22 autosomes), then
dropped the 18 windows I expect the mask to remove (centromeres, chr1q heterochromatin, the
chr21/chr22 short arms). That leaves exactly 169 windows, and they reproduce the medians and
maxima in TASK.md (length median 181.5, distance median 30 and maximum 112.2).

## Why I expect it to work
- **Distance to the chromosome end (the main term).** In male meiosis, crossovers pile up in
  the subtelomeric ~10–20 Mb and are rare in chromosome interiors and around centromeres. The
  curve is +0.009 at the end window, +0.003 at 10 Mb, +0.001 at 20 Mb, 0 at 30 Mb, then falls
  slowly to −0.002 at 115 Mb. So an end window comes out about 2.5× an interior window.
- **Chromosome length.** Each chromosome gets at least about one crossover, so short
  chromosomes have more cM per Mb. I use about 0.18/L + 0.0055. The constant is set lower than
  the raw per-chromosome rate because part of the short-chromosome excess is already carried by
  the telomere term. On the test chromosomes this ranks chr20 above chr9/10/12, which rank above chr7.
- **Sequence.** At this scale GC content, CpG density and the density of the (GC-rich) PRDM9
  motif go together with higher recombination. They get small positive weights because they
  overlap with how close a window is to a telomere. The best single PRDM9 motif score gets weight 0.
- **Detectability.** The target counts *detected* events per reference Mb, so sequence that
  is gapped or not uniquely mappable lowers it. These features also flag segmental-duplication
  blocks near centromeres. They get small positive weights.

## Known limitations
- The model cannot tell a centromere-adjacent window from an arm-interior window at the same
  distance from the end. This matters mostly for the centromere windows of chr10 and chr12,
  which sit about 30–40 Mb from an end.
- Short final partial windows (e.g. chr12 130–133.3) are treated like any other end window.
- No feedback was available. All values come from what is known about male recombination
  maps, not from data.
