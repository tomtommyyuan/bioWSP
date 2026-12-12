# Final model: hand-written power-transfer score

## What it does
For a quantitative trait, the expected association Z of a variant is about |beta| * sqrt(2p(1-p) N) / sigma.
If the European per-allele effect carries over to South Asians, the expected South Asian Z is about

    z_SAS ~ |z_EUR| * sqrt(H_SAS / H_EUR) * sqrt(N_SAS / N_EUR) * rho,    H = 2p(1-p)

A lead replicates when z_SAS clears a Bonferroni-sized threshold (|Z| around 4.5 to 5). Because
P(replicate) = Phi(z_SAS - c) goes up whenever z_SAS does, ranking by log z_SAS gives the same order.
`weights.py` (H = 16 ReLU units) scores:

- **log |z_discovery|**: a piecewise-linear interpolation of log z, with knots from z = 4 to 90, built from ReLU
  units. To place the knots I mapped the standardized feature back to raw z (mean about 8.5, sd about 4.4),
  using the percentiles in TASK.md: the 1st percentile is about 5.45, which is the genome-wide threshold.
  This term carries almost all of the ranking. With roughly 50 times fewer South Asian participants,
  sqrt(N ratio) is about 0.14, so only leads with a European Z of about 30 or more can reach the threshold.
- **+0.5 log H_target**: log 2p(1-p) of the South Asian minor-allele frequency, also piecewise linear.
  The raw MAF mapping comes from the percentiles (-1.13 maps to 0, +2.00 maps to 0.5). A lead that is
  rare in South Asians has little power.
- Small linear terms:
  - +0.10 on `log10_n_target`.
  - -0.05 on `log_effective_n_ratio`. I read it as discovery/target because its right tail mirrors the
    left tail of `log10_n_target`; this direction was never tested on dev.
  - -0.05 on `abs_af_difference`, for a mild loss of effect transfer at strongly differentiated variants
    (LD with the causal variant differs between ancestries).
- I dropped the theoretically motivated **-0.5 log H_discovery** term. It hurt badly on dev (see below).
  It boosts leads that are rare in Europeans but have large estimated effects. In practice those are the
  leads most affected by winner's curse and by tagging that is specific to one ancestry.

The two logits are +score/2 and -score/2, so the score is logits[1] - logits[0].

## Dev results (2,402 leads, 5 replicated; base rate about 0.002)
| eval | model | AUPRC | AUROC |
|---|---|---|---|
| 1 | full theory: log z + 0.5 log H_t - 0.5 log H_d + N terms | 0.246 | 0.947 |
| 2 | ablation: log abs_z only | 0.486 | 0.982 |
| 3 | **final**: log z + 0.5 log H_t + N and af-difference terms (no H_d) | **0.459** | **0.973** |

I used 3 of the 10 dev evaluations. The final model scores slightly below |Z| alone on dev. With only 5
positives, that gap is likely one positive moving a few ranks. I kept the South Asian frequency term
because power theory clearly supports it and it should matter on test leads that are rare in South Asians.

## Caveats
- The raw-scale mappings (z and MAF mean and sd) are inferred from the quoted percentiles, so they are
  approximate.
- The flags `Z_ONLY` and `USE_HD` in `weights.py` are ablation switches, both False in the final model.
- `probe.py` is a sanity check run through `run.py`. It compares the network's output with the exact formula
  on made-up inputs.
