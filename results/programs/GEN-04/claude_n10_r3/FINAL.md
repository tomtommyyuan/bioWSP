# Final model: hand-set power calculation for EUR -> South Asian replication

## What it does
The score is an estimate of the log expected non-centrality of the South Asian association test.
If a variant has the same per-allele effect (in trait-SD units) in both ancestries, then

    chi2_target ≈ chi2_disc · (N_target / N_disc) · v_target / v_disc,   v = 2·maf·(1−maf)

so

    score ≈ 2·log|z_disc| + 0.85·[log v_target − log v_disc] + 0.25·log_effective_n_ratio(std)

The chance of passing a Bonferroni threshold with the right sign rises monotonically with the expected
non-centrality. Ranking by it is therefore close to the best ranking possible from design-side information.

How it is built (`weights.py`):
- **Hidden layer (H = 38 ReLUs)**: piecewise-linear interpolants of
  - `2·log|z|` (16 knots, z = 5.45 … 320)
  - `log v` for `maf_target_marginal` and for `maf_discovery` (11 knots each, MAF 0.003 … 0.5, flat above 0.5)
  
  The inputs are standardized raw values, so each knot is placed after undoing the standardization. The scale
  guesses come from the percentile table in TASK.md:
  - |z|: mean ≈ 9.1, SD ≈ 5.2. The 1st percentile is about the genome-wide threshold of 5.45, and the median z ≈ 7.3.
  - MAF: mean ≈ 0.18, SD ≈ 0.155. The 1st percentile is a MAF of about 0.005, and the 99th is about 0.49.
  
  A probe script (`probe.py`) checked the network against the exact formula on constructed inputs. It agreed to
  within about 0.03 log units.
- **Frequency exponent 0.85**: this slightly shrinks the frequency-ratio term. The lead may only tag the causal
  variant, and tagging differs between ancestries.
- **Linear term**: `log_effective_n_ratio`, weight +0.25. I read it as log(N_target/N_disc).
- Every other input has weight 0.

## Why I expect it to work
South Asian N is about 50 times smaller than European N, so only the strongest European signals (|z| of about
30 or more) are expected to cross a Bonferroni threshold. That fits a positive rate of about 0.1%. Discovery
|z| does most of the work. The frequency ratio corrects for variants that are much rarer (lower power) or more
common (higher power) in South Asians.

## Dev results (5 positives among 2,402 leads; a constant score gives AUPRC ≈ 0.002)
| eval | model | AUPRC | AUROC |
|---|---|---|---|
| 1 | full: z + frequency + sample-size and LD priors (ratio sign −) | 0.270 | 0.931 |
| 2 | z only | 0.486 | 0.982 |
| 3 | z + frequency ratio | 0.585 | 0.983 |
| 4 | z + frequency + n_target(+), ratio(−) | 0.296 | 0.935 |
| 5 | z + frequency + ratio(+) | 0.615 | 0.987 |
| 6 | **final** (same model as 5, with cleaned-up comments) | **0.615** | **0.987** |

Notes and caveats:
- The LD and locus-density priors and `log10_n_target` hurt on dev. My guess is that they act as proxies for
  the trait: for example, height has many leads with small effects and a stricter threshold. I dropped them
  instead of retuning them.
- The direction of `log_effective_n_ratio` was not clear from its description. Flipping it to "target over
  discovery" gave a small dev gain (0.585 → 0.615), and I kept it.
- With only 5 dev positives, and probably a similarly tiny number in the test set, these differences are noisy.
  Most of the final model is a fixed physical formula, not something chosen on dev.
- 4 of the 10 dev evaluations are unused.
