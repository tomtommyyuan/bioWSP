The final model in `weights.py` is a hand-written, 42-unit ReLU network.
`build(features, classes)` returns deterministic NumPy arrays, resolves columns
and classes by name, and performs no file access, network access, training, or
fitting. Every coefficient and threshold is fixed in the source.

The score emphasizes PLCgamma2, ERK, and S6. BCR and Fc receptor signaling can
activate PLCgamma2 and downstream ERK and S6; these downstream readouts are
useful candidates at the specified 30-minute endpoint. BTK provides supporting
proximal evidence. NFkB and p38 broaden coverage to inflammatory signaling,
including potential Fc receptor responses outside B cells. Akt, Zap70, and
Slp76 have smaller contributions because their activation is less specific to
the requested stimulus. Proximal activity is supportive, never required.

| Marker | Marginal coefficient |
| --- | ---: |
| pPlcg2 | 1.35 |
| pErk | 1.05 |
| pS6 | 0.80 |
| pBtk | 0.55 |
| pNFkB | 0.45 |
| pp38 | 0.35 |
| pAkt | 0.25 |
| pZap70 | 0.20 |
| pSlp76 | 0.10 |

Each marginal coefficient multiplies
`relu(x - 0.10) - 0.70*relu(x - 1.60) - 0.30*relu(x - 4.20)`.
This ignores very low and negative signals, compresses large signals, and
saturates above 4.20. These shared thresholds are rough choices on the supplied
asinh scale, not measured marker-specific activation cutoffs. Compression
limits the influence of isolated extreme measurements and cell-type-dependent
baseline differences, though it cannot remove those differences.

Five additional terms reward coordinated PLCgamma2/ERK, PLCgamma2/S6,
BTK/PLCgamma2, ERK/S6, and p38/NFkB activity, with coefficients 0.55, 0.40,
0.25, 0.35, and 0.20 respectively. Each uses
`relu(x + y - 2.00) - relu(x - 1.70) - relu(y - 1.70)`.
When both inputs are at least 0.30, this term is between zero and 1.40;
one high input with its partner at 0.30 earns no bonus. A partner below 0.30
can produce a discordance penalty. The pair terms are bounded above but not
globally bounded below for arbitrarily extreme, oppositely signed inputs.

pStat1, pStat3, pStat5, pLat, and pSHP2 receive zero weight. Their levels do not
provide sufficiently clear stimulus-specific evidence to justify either a
positive contribution or a blanket penalty without data. The model does not
attempt to assign cell types from the phospho markers.

The score is the sum of these terms minus 3.0. The two logits are respectively
minus and plus half that score. The intercept provides a conservative default
classification threshold and has no effect on AUROC; probabilities and the
zero-score operating point are not calibrated.

The expected ranking advantage comes from placing coordinated receptor-response
signatures above quiet or isolated signals. Cells that did not respond may be
indistinguishable across the two sample conditions, and different PBMC types
can have different resting levels. Neither problem can be resolved reliably
from biological priors alone. No real-data performance or optimality is claimed.

Both validation commands passed: `python3 check.py` for the supplied structural
checks and `python3 run.py verify_weights.py` for fixed synthetic sanity checks of
determinism, feature/class ordering, coordinated activation, saturation, and
invariance to unused markers. Synthetic checks do not evaluate AUROC and are
not used to fit or select weights.
