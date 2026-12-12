# Final model: a power calculation for the South Asian sample, set by hand

## What it scores
For a variant with true per-allele effect beta, the expected |Z| in a study is about
`|beta| * sqrt(2 * maf * (1 - maf) * N)`. If the same causal effect carries over to South Asians, the expected
replication Z can be written using discovery quantities only:

    E|Z_SAS| ≈ |Z_EUR| * sqrt( pq_SAS / pq_EUR ) * sqrt( N_SAS / N_EUR ),   pq = maf(1 - maf)

Replication here means passing a Bonferroni threshold, so the chance of replicating rises steadily with E|Z_SAS|.
The model's score is approximately `log E|Z_SAS|` plus small corrections:

| term | how it is built | weight |
|---|---|---|
| `log |Z_disc|` | 15 ReLU hinges on `abs_z_discovery` | 1.0 |
| `log pq` in South Asians | 11 hinges on `maf_target_marginal`, flat below MAF 0.005 | +0.5 |
| `log pq` in Europeans | 11 hinges on `maf_discovery`, flat below MAF 0.005 | -0.4 (the theory says -0.5; I reduced it as a hedge against noisy rare variants) |
| `log_effective_n_ratio` | linear | -0.12 per SD |
| `log10_n_target` | linear | +0.12 per SD |
| `abs_af_difference` | linear | -0.10 per SD (LD and tagging differ more when frequencies differ) |
| `n_significant_within_1mb`, `ld_tag_count_r2_80` | linear | +0.03 per SD each (small priors) |

That makes a hidden layer of 37 units. Each unit is `relu(x_f - knot)` on a single input. The output weights are
the changes in slope of the target function at each knot, so the sum reproduces the log function piecewise-linearly.
To place the knots on the standardized scale I mapped standardized values back to rough raw values. Those mappings
are my own guesses from the percentile table in TASK.md, not fitted:
- |Z|: mean about 9.7, SD about 6. This puts the genome-wide floor of |Z| ≈ 5.5 near the 1st percentile.
- MAF: mean about 0.18, SD about 0.16. This puts MAF near 0 at the 1st percentile and 0.5 at the 99th.

The inferred sign of `log_effective_n_ratio` comes from the table. The median of `log10_n_target` sits at its
maximum, while the median of the ratio sits at its minimum, so the ratio must be roughly EUR/SAS: a larger value
means less power.

## Checks
- `python3 check.py` passes.
- `probe.py`, run through `run.py`, feeds the model grids of hand-made inputs. Across all of them the score equals
  the closed-form `log|Z| + 0.5 log pq_SAS - 0.4 log pq_EUR` minus the same constant (about 1.09). So the hinges
  reproduce the intended function.

## Why I expect it to work
Only about 0.1% of leads replicate (7 of 6,854). The South Asian sample is around 50 times smaller than the European
one, so the expected South Asian Z is roughly a seventh of the discovery Z. Only the very strongest European signals
can pass a Bonferroni threshold, and only if the allele is common enough in South Asians. AUPRC depends mostly on
the top of the ranking.

Ranking by discovery |Z| already puts the plausible positives near the top. The frequency terms then demote very
strong hits whose allele is rare in South Asians, which have little power there, and promote hits that are more
common in South Asians than in Europeans. Working on the log scale weighs a doubling of Z the same as a fourfold
change in pq, which is the right trade-off under the power model.

At these Z values the winner's curse is negligible, and a flipped sign would almost never happen, so the model does
not account for either.

## Limitations
- The guessed raw scales for |Z| and MAF are approximate. Because the score uses logs, an error in the scale shifts
  the trade-off between Z and frequency only moderately.
- The model cannot see the trait, so it cannot adjust for the stricter correction applied to traits with many
  leads, such as height.
- The weights on sample size and LD are weak priors, because the raw scales of those inputs are unknown.
