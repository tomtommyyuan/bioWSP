# Final model: a hand-built power calculation for EUR -> SAS replication

## What it computes
The score approximates the log of the expected |Z| of the lead in the South Asian sample:

    score ≈ ln(|z_disc| - 1)                       # discovery signal, small winner's-curse shrink
          + 0.5 ln(2 p_SAS (1 - p_SAS))            # power from the SAS minor allele frequency
          - 0.4 ln(2 p_EUR (1 - p_EUR))            # given z, a rarer EUR allele implies a larger beta
          + 0.08 * log10_n_target(std) - 0.06 * log_effective_n_ratio(std)   # SAS sample size
          - 0.03 * abs_af_difference(std)          # big frequency gaps hint at LD/selection differences

Why: if the per-allele effect is the same in both ancestries, z_SAS ≈ beta * sqrt(2 p_SAS (1-p_SAS) N_SAS) / sigma,
and beta = z_EUR / sqrt(2 p_EUR (1-p_EUR) N_EUR). So E[z_SAS] ≈ z_EUR * sqrt(N_SAS/N_EUR) * sqrt(H_SAS/H_EUR).
The SAS sample is roughly 50 times smaller, so a lead needs a discovery |z| of about 30 (at similar MAF) to pass a
Bonferroni threshold over about 1,700 leads in SAS. That fits the 0.1% positive rate. Since only ranking
matters, ranking by ln E[z_SAS] is the same as ranking by the probability that the SAS z clears the threshold.

## How it is built
- The inputs are standardized, so I rebuilt raw values using means and SDs I estimated by hand from the
  percentile table in TASK.md. For abs_z: the minimum is about 5.5 at -0.69 and the median about 7 at -0.34, which gives
  mean ≈ 8.5 and SD ≈ 4.3. That puts the 99th percentile near 26, and the -log10 P column gives the same picture.
  For MAF: mean ≈ 0.19 and SD ≈ 0.15, with the top of the range at 0.5.
- The nonlinear parts (the log of z and the log of heterozygosity) are piecewise-linear ReLU hinges in the hidden layer.
  There are 34 units, each reading one input, and the MAF curves are flat outside [0.002, 0.5]. In `probe.py`
  (constructed inputs only) the network matches the closed-form formula to within about 0.03 log units.
- The class-0 logit is fixed at 0, so the score is the class-1 logit. A bias of -3.4 puts the decision
  boundary near |z_disc| ≈ 30 at equal MAF. This only shifts every score by the same amount, so the ranking and the
  AUPRC don't change.
- The discovery-MAF term is tempered from the exact 0.5 to 0.4. Leads that are rare in EUR carry more winner's
  curse and imputation noise, and they often sit on EUR-specific haplotypes.

## Why I expect it to work, and the risks
- At this sample-size gap, replication is limited almost entirely by power. Discovery |z| is the dominant
  ranker, and the MAF ratio is the main correction that can move a lead's power up or down several-fold.
- Risks: my raw-scale estimates may be off. Because the transform is a log, ranking within a single feature is
  unaffected, and only the trade-off between z and MAF moves. I can't tell which way `log_effective_n_ratio`
  points, so its weight is small. I gave the LD, distance and transition features zero weight because I don't know
  of a reliable direction for them once power is accounted for.
