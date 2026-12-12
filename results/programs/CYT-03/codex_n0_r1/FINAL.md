# Hand-written BCR/FcR stimulation detector

`weights.py` defines a deterministic NumPy model with 30 ReLU units. Every
constant was selected by hand; no data, training, fitting, or performance
feedback was used. Feature and class positions are resolved by name.

The score is an intercept of -0.90 plus bounded, nonnegative signaling
contributions. For each marker, its contribution is its weight times
`clip((x - 0.25) / 3.25, 0, 1)`:

| Marker | Weight |
| --- | ---: |
| pPlcg2 | 1.35 |
| pBtk | 0.95 |
| pErk | 0.90 |
| pS6 | 0.75 |
| pZap70 | 0.45 |
| pNFkB | 0.35 |
| pSlp76 | 0.25 |
| pAkt | 0.25 |
| pp38 | 0.20 |
| pSHP2 | 0.10 |
| pLat | 0.05 |
| pStat1, pStat3, pStat5 | 0.00 |

Four additional bounded contributions use `clip((z - 1.00) / 2.50, 0, 1)`:

| Averaged signal z | Weight |
| --- | ---: |
| 0.50 pBtk + 0.50 pPlcg2 | 0.90 |
| 0.40 pZap70 + 0.40 pPlcg2 + 0.20 pSlp76 | 0.40 |
| 0.50 pErk + 0.50 pS6 | 0.70 |
| 0.25 pBtk + 0.25 pPlcg2 + 0.25 pErk + 0.25 pS6 | 0.60 |

BTK and PLCgamma2 are central to BCR signaling and also participate in
Fc-receptor responses in myeloid cells. ERK and S6 provide downstream evidence
that may persist at the 30-minute measurement. The weaker terms cover other
receptor-associated and inflammatory branches without assuming that every
responding cell is a B cell. ZAP70/SLP76/LAT-related signals are less specific
across PBMC types, so they receive less weight. STAT1/3/5 primarily report
cytokine pathways and are left neutral rather than treated as evidence against
stimulation.

The averaged terms reward elevated pathway-level signals; they do not require
every constituent marker to be elevated. Each bounded ramp is implemented
exactly as a difference of two ReLUs. The low knee suppresses near-zero noise,
and the upper knee limits extreme staining values. These common thresholds
are coarse assumptions informed by the supplied overall signal scale, not
estimates of individual marker baselines.

The intercept is a heuristic decision threshold and does not change ranking
or AUROC. Absolute phosphoprotein levels can reflect cell identity and donor
variation. Cells that do not respond to stimulation may remain indistinguishable
from reference cells, despite carrying the stimulated sample's label. Actual
AUROC, accuracy, and calibration cannot be established without the hidden data.

Validation passed with `python3 check.py` and
`python3 run.py verify_model.py`. The constructed BCR/FcR patterns score above
the constructed low-signal baseline, STAT-only changes leave the score
unchanged, reordered feature/class names preserve the semantic score, and
repeated builds return identical arrays. These checks used no real cells and
did not select or adjust any weights.
