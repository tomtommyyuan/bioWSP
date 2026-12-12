# Hand-set model: does a European tag SNP still tag in African haplotypes?

`weights.py` builds a model with one hidden layer of 11 ReLU units. Every weight was set by hand, with no
training or fitting. The output is `score = logit[ld_retained] - logit[ld_not_retained]`, and all of it is put
on the `ld_retained` row.

## Main idea: allele frequencies cap r^2
Take two biallelic variants whose minor-allele frequencies, in the same haplotypes, are p1 and p2. The highest
r^2 they can reach is `exp(-|logit p1 - logit p2|)`, whichever phase the alleles are in. So an African r^2 of at
least 0.8 is impossible unless `L = |logit maf_target_index - logit maf_target_tag| <= -ln 0.8 = 0.223`. The
African marginal MAFs are inputs, so this is a hard condition the model can check directly.

- I turn the standardized target MAFs back into raw values using an assumed mean of 0.265 and SD of 0.136
  (common variants spread roughly evenly over 0.03 to 0.5). This fits the percentiles in TASK.md.
- `|logit difference|` is approximated as `|dmaf| / q(pbar)`, with `q = 0.015 + 0.65 * pbar` as a linear stand-in
  for p(1-p). Pairs of ReLU units (one per sign) compute `relu(+/-dmaf - c * q)` at c = 0, 0.10, 0.23 and 0.32.
  The slopes are gentle inside the feasible band, where closer frequencies mean a higher ceiling and more
  likely a shared haplotype. Just past 0.223 there is a very steep wall, because those pairs cannot be
  positives.
- I use MAFs rather than the given `abs_af_difference_target`. Pairs whose alleles are in repulsion in Europe
  have very different alt-allele frequencies even when their LD is perfect. The MAF difference is never larger
  than either the coupling or the repulsion difference.
- One gated unit also penalizes a large target alt-allele difference, but only for pairs that were in coupling
  in Europe (small `abs_af_difference_source`). The case this adds is two frequencies on opposite sides of 0.5.

## Ranking within the feasible band (all on standardized inputs)
- `source_r2`: +0.7, plus a small extra boost near r^2 = 1. Perfect European LD suggests the two alleles sit on
  one shared haplotype lineage.
- `log1p_distance_bp`: -0.8, plus an extra hinge for long-range pairs. African haplotypes are older and shorter,
  so LD breaks down faster with distance.
- `abs_af_shift_*`: -0.15 each. Variants whose frequencies moved a lot between populations tend to have
  haplotype backgrounds that differ too.
- `maf_target_*`: -0.05 each. Variants that are common in Africa tend to be old and more recombined.
- `is_transition_*`: -0.03 each. Recurrent CpG mutations can break up LD.

## Why I expect it to work
The frequency ceiling is a mathematical bound, not a guess. Assuming the African frequencies come from the same
haplotypes the label's r^2 was measured on, it should rule out a large share of the negatives with almost no
loss of positives. What is left is ranked by the factors that best predict LD carrying over between
populations: how tight the European LD is, the physical distance, and how closely the frequencies match.

## Limitations
- I have not seen any data, so there is no score or AUPRC estimate for this model.
- The raw-scale constants (MAF mean and SD) are my estimates. If they are wrong, the wall moves a little. To
  limit the damage, the steep part starts slightly past the exact bound.

`probe.py` is a small sanity script I ran with `run.py`. It scores hand-built inputs to confirm the shape of the
frequency wall and the distance and r^2 effects.
