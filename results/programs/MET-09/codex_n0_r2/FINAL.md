# Hand-written early gastric cancer score

`weights.py` provides `build(features, classes)` and returns the five required
NumPy arrays. It uses 22 ReLU units to implement the bounded additive score

    score = sum_i coefficient[i] * clip(x[i], -2, 2)

The `other` logit is zero. The early-cancer logit is this score, with no added
intercept. Feature and class positions are resolved by name. Every coefficient
and clipping threshold was chosen manually; there is no training, fitting,
randomness, file access, network access, or process creation inside `build()`.

| Metabolite | Coefficient |
|---|---:|
| Taurine | +0.45 |
| Azelaic acid | -0.20 |
| Phenylacetylglutamine | +0.10 |
| Traumatic acid | -0.10 |
| 9,12,13-TODEA | +0.20 |
| 12-HETE | +0.40 |
| Monoethylhexyl phthalic acid | 0.00 |
| Hypoxanthine | -0.25 |
| Sphingosine | -0.40 |
| 5'-Methylthioadenosine | +0.15 |
| Glycyl-Phenylalanine | +0.10 |
| Niacinamide | -0.30 |

## Rationale and limits

The working hypothesis combines altered taurine/redox balance, inflammatory
lipid signaling, sphingolipid turnover, and nucleotide metabolism. Higher
taurine and oxylipins contribute positively. Lower sphingosine is hypothesized
to reflect increased conversion toward sphingosine-1-phosphate; lower
hypoxanthine and niacinamide are hypothesized to reflect increased purine and
NAD salvage demand. These are tentative directions for circulating metabolites,
not established associations in the supplied study.

Smaller contributions encode weaker hypotheses about dicarboxylic-acid
depletion, microbial phenylacetylglutamine, polyamine-associated
5'-methylthioadenosine, and peptide turnover. The phthalate metabolite receives
zero weight because an exposure-related signal has no dependable direction for
early cancer and may transfer poorly between cohorts.

Clipping at two standardized units limits domination by a single extreme
measurement and prevents further increases in that marker from continually
raising its cancer evidence. Combining several pathways could improve ranking
if these directional hypotheses hold in the external cohort.

Advanced cancer and benign gastric disease are negative examples here. Both can
share these metabolic disturbances with early cancer. There is no supplied
evidence identifying an early-specific direction or disease-stage threshold,
so the model does not impose a speculative reversal at high aggregate scores.
Clipping is an outlier-control choice, not an established stage discriminator.
The sign assumptions, their transfer to serum, and early-versus-advanced
separation are substantial uncertainties. The score is not a calibrated
probability, and a zero threshold is only a neutral convention for the nearly
balanced modelling cohort. No AUROC or clinical performance is claimed.

## Validation

Both allowed validation commands passed:

- `python3 run.py verify_model.py`: verified the intended clipped-score formula
  on constructed inputs, including the clipping boundaries, as well as reordered
  feature/class lists, determinism, finite values, and invariance to the ignored
  phthalate input.
- `python3 check.py`: reported `CHECK OK`, with `W0` shape `(2, 12)` and hidden
  layer size 22, and successfully evaluated synthetic inputs in the sandbox.

Neither check uses participant data or estimates predictive performance.
