# Final model

`weights.py` is a linear model with hand-set weights:

    score = 1.0 * abs_z_discovery + 0.5 * abs_beta_discovery     (standardized inputs)

All other weights and both biases are 0. There is no hidden layer.

## Why I expect it to work
- The South Asian sample is tiny next to the European discovery sample. So the expected target Z is about
  |z_d| · sqrt(N_t/N_d) · sqrt(h_t/h_d), with h = 2p(1-p). That is only about a tenth of the discovery Z.
  Passing a per-trait Bonferroni correction (|z| around 4 or more) needs a discovery signal far out in the tail.
  So the ranking is driven mostly by discovery |Z|. This fits the base rate: 7 of 6,854 training leads
  replicate.
- The target Z also scales with the per-allele effect: |z_t| ≈ |beta|·sqrt(h_t·N_t). So leads with large
  effects get a smaller extra push.
- From theory, target MAF, target N and the frequency difference between the two samples should matter.
  When I added them as weighted terms, though, dev scores went down. I left them out rather than tune them
  against 5 dev positives.

## Dev results (5 replicated out of 2,402; a constant score gives AUPRC ≈ 0.002)
| eval | model | AUPRC | AUROC |
|---|---|---|---|
| 1 | \|Z\| + neglog10 P + target-power terms + tail hidden unit + low-target-MAF penalty (`weights_v1.py`) | 0.4586 | 0.9252 |
| 2 | \|Z\| only | 0.4861 | 0.9819 |
| 3 | \|Z\| + 0.3 target MAF − 0.2 \|AF diff\| + 0.3 log10 N_target | 0.4655 | 0.9645 |
| 4 | **\|Z\| + 0.5 \|beta\| (final)** | **0.4886** | 0.9751 |

I used 4 of the 10 dev evaluations. Evals 2 and 4 are equal within noise, because one positive more or less
changes AUPRC a lot. After eval 4 I added only comments to `weights.py`, so its hash differs from the
evaluated one, but the weights are the same. `weights_v1.py` is a copy of the first version and is not used.
