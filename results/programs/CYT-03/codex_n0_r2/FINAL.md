# Hand-written BCR/FcR stimulation detector

`weights.py` supplies a deterministic NumPy `build(features, classes)` function.
It returns the specified model with 33 ReLU hidden units and resolves input and
class positions by name. Every parameter is a fixed biological heuristic; no
training, fitting, data access, or feedback was used.

The score emphasizes phosphorylated PLCgamma2 and S6, followed by ERK and BTK.
These connect receptor-proximal signaling with downstream activation. S6 receives
substantial weight because downstream activation can persist at the 30-minute
measurement time even as proximal phosphorylation subsides. NFkB, p38, and Akt
provide smaller contributions, including evidence relevant to Fc-receptor
responses in non-B cells.

Each marker has a low-signal dead zone, a positive linear response, a reduced
slope at high signal, and a final ceiling. These broad, hand-chosen ranges limit
background variation and extreme measurements while retaining some ranking
among strongly activated cells. Four bounded coactivation terms reward
PLCgamma2/S6, BTK/PLCgamma2, ERK/S6, and NFkB/p38 agreement. For nonnegative
inputs, a pair's contribution is limited by its weaker member; slightly negative
measurements can instead produce a small disagreement penalty.

STAT1/3/5, SHP2, ZAP70, SLP76, and LAT have zero weights. Their interpretation
depends on signaling context, cell identity, and antibody specificity; they are
not used as general evidence against stimulation either. The model therefore
does not attempt to identify B cells from these phospho-markers.

The score is activation evidence minus 1.40. This intercept defines a heuristic
positive-call threshold and has no effect on AUROC. Scores are not calibrated
probabilities. Nonresponding cells from stimulated samples may resemble
reference cells, and constitutive activation can resemble a response. These
limitations matter because every PBMC receives its sample's condition label.

Validation passed with both `python3 check.py` and
`python3 run.py model_sanity.py`. The latter checks determinism, feature/class
reordering, saturation, and intended responses on constructed inputs. No
real-data performance or AUROC estimate is available.
