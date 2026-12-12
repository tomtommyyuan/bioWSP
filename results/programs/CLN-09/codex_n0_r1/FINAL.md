The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns numpy arrays for the specified network: `W0` (2, 149), `b` (2,), `W1`
(55, 149), `b1` (55,), and `W2` (2, 55). It uses 53 protein endpoints in 18
biological signals. Every coefficient is hand specified. No patient data,
training, fitting, external files, network access, or processes are used by
`build()`.

The score combines receptor and assigned-arm priors with bounded protein
contributions. Class logits are symmetric, so `logits[pCR] - logits[no_pCR]`
equals that score. Larger scores predict greater likelihood of pCR under the
assigned regimen. The intercept provides a rough decision threshold; the score
is not a calibrated probability or an estimate of comparative treatment effects.

At the supplied protein medians, the reference scores are:

| Assigned arm | HR− HER2− | HR+ HER2− | HR− HER2+ | HR+ HER2+ |
|---|---:|---:|---:|---:|
| Control | -1.20 | -2.05 | -0.55 | -1.30 |
| VC | -0.15 | -1.90 | — | — |
| AMG-386 | -1.05 | -1.90 | -0.40 | -1.15 |
| MK-2206 | -0.50 | -1.95 | 0.20 | -0.55 |
| N | -1.15 | -2.00 | 0.15 | -0.60 |
| Pembro | 0.25 | -0.90 | — | — |
| Pertuzumab | — | — | 0.35 | -0.40 |
| TDM1/P | — | — | 0.30 | -0.45 |

These are approximate biological and treatment priors, not measured response
rates. They encode lower chemotherapy response in hormone-receptor-positive
disease, sensitivity of HER2-positive disease to its assigned HER2 therapy,
and subtype-dependent expectations for platinum, AKT inhibition, neratinib,
and pembrolizumab. Trebananib receives only a small increment. The model makes
no strong epithelial TIE2 prediction for a drug acting on the vascular system.

The largest protein refinements have direct biological motivations:

- Higher estrogen receptor expression lowers the score, refining the binary
  HR label. Androgen receptor and luminal differentiation signals have smaller
  negative effects.
- Ki-67, cyclins A2/B1, mitotic histone H3, and Aurora phosphorylation form a
  proliferation signal with a positive coefficient of 0.70, plus 0.15 in
  HR-positive disease. Proliferating tumours can be more sensitive to the
  cytotoxic regimens, including the subsequent anthracycline phase.
- HER2 abundance contributes positively in HER2-positive disease, with further
  arm-specific terms for neratinib and T-DM1/P. HER2/HER3 phosphorylation
  refines pathway activity, and EGFR activation contributes only in the
  neratinib arm. Target abundance is especially relevant to antibody delivery;
  activated HER-family signalling is relevant to kinase inhibition.
- AKT activation has a small negative general effect and a larger positive
  MK-2206-specific effect. Downstream PI3K/mTOR activity and MAPK bypass have
  weaker contributions because pathway activity does not establish dependency.
- Tumour epithelial MHC-II expression has the strongest pembrolizumab-specific
  immune effect: 0.08 generally, plus 0.60 in that arm. STAT1-associated
  signalling, PD-L1, and T-cell-associated endpoints contribute more modestly.
  Laser capture makes these imperfect proxies for the whole immune environment.

Apoptotic turnover, replication stress, PTEN abundance, and invasion/bypass
signals receive small coefficients. Phosphorylated DNA repair proteins are
not treated as proof of homologous recombination deficiency. Unused endpoints
have zero weights; ambiguous phosphosite activity, mutation status, and
antibody annotations are not assigned strong effects.

Each signal is a weighted average of endpoint values centered on the rounded
medians supplied in TASK.md, then clipped between fixed lower and upper bounds.
Thus a listed-median endpoint contributes zero to the average, and actual
median-imputed values should be approximately neutral. Missing components are
not upweighted or used to infer an array. Averaging related antibodies limits
redundancy; clipping bounds the influence of the long upper tails. Neither
step eliminates uncertainty from differences between arrays.

The treatment gates are exact for binary indicators. For signal `z`, bounds
`l, u`, and indicator `g`, the network implements:

`g * clip(z, l, u) = relu(z-l) - relu(z-l-(u-l)*g) + l*g`.

This needs two ReLUs, with shared units where possible, and no arbitrary large
switch constant. An inactive gate cancels for any finite signal value, subject
to numerical precision.

Validation completed successfully:

- `python3 check.py`: CHECK OK; 55 hidden units and valid shapes and values.
- `python3 run.py verify_model.py`: all 24 valid subtype/arm reference cases,
  neutrality at listed medians, 256 synthetic comparisons against the direct
  rules, biological directions, extreme-value gates and bounds, feature/class
  reordering, and deterministic rebuilds passed.

The synthetic checks verify implementation only. No AUROC, accuracy,
sensitivity, specificity, or predicted-positive share on actual patients is
available. The expected ranking advantage comes chiefly from receptor/arm
structure, with conservative protein refinements; its magnitude is unmeasured.
