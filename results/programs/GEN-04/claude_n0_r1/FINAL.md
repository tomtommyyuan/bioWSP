# Model: expected South Asian power (log non-centrality) of each European lead

## What it does
The score is a hand-built estimate of the log of the expected South Asian test statistic. With the true effect
shared across ancestries and phenotypes on a common scale, the expected target Z is

    NCP_target ≈ |z_disc| · sqrt(N_target / N_disc) · sqrt(H_target / H_disc),   H = 2·maf·(1−maf)

A lead replicates when this is large enough to clear a Bonferroni-type threshold (|Z| ≈ 4–4.5) in a
sample about 50 times smaller than the discovery sample. So only the extreme tail of discovery strength
replicates, and only when the variant is not too rare in South Asians. P(replicate) only goes up as NCP
goes up, so ranking by log NCP is the right shape for AUPRC.

The score is built in log units like this:
- **`log(|z_disc| − 2)`**: a concave function of `abs_z_discovery`. Subtracting 2 is a rough winner's-curse
  shrinkage for leads close to the genome-wide threshold.
- **`+0.5·log H_target`**: power from heterozygosity in South Asians (`maf_target_marginal`). Variants that are
  nearly monomorphic in South Asians lose a lot.
- **`−0.4·log H_disc`**: a given discovery Z at low European MAF means a larger per-allele effect. I used 0.4
  rather than the exact 0.5 because rare-variant effect estimates are noisier and more inflated.
- **Small linear terms**:
  - +0.15 for `log10_n_target` (more South Asian participants means more power).
  - −0.10 for `log_effective_n_ratio`. My guess is that it is the discovery/target ratio, since its
    percentiles mirror those of `log10_n_target`.
  - −0.10 for `abs_af_difference` (frequency and LD divergence make the signal transfer less well).
  - +0.03 for `ld_tag_count_r2_80`.
  - I gave no weight to the other context features because I could not say which way they push the score.

Each 1-D log curve is a piecewise-linear interpolation (12 knots for |z|, 10 knots for each MAF), written as
ReLU hinges in the optional hidden layer (H = 31). Every hidden unit reads a single input. To place the knots
on the standardized inputs, I worked out the raw means and SDs from the percentile table in TASK.md
(no fitting):
- `abs_z`: about 9.2 ± 5.5. The 1st percentile is about 5.45, the genome-wide threshold, and the
  `neglog10_pval` percentiles agree with this.
- Both MAFs: about 0.18 ± 0.16. The 1st percentile is about 0 and the 99th about 0.5.

`run.py test_model.py` confirms that the network reproduces the closed-form log-NCP to within a constant offset.

## Why I expect it to work
With 7 positives out of about 6,850 leads, the replicating leads are almost certainly the giant European
signals, such as major LDL, platelet and height loci with |z| in the tens to hundreds. They must also be common in
South Asians. Discovery strength combined with target allele frequency is the textbook power calculation for
replication, and it should put these few leads at the top of the ranking. The concave (log) form means very
large |z| can make up for moderate target MAF, but a variant that is nearly absent in South Asians is pushed
down.

The main uncertainties are:
- My guesses of the raw scales. These only change the trade-off between |z| and MAF; the ordering within each
  is unaffected.
- The direction of `log_effective_n_ratio`, which is why it has only a small weight.
