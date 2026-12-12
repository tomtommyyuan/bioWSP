# Hand-written colorectal cancer score

The final model is in `weights.py`. `build(features, classes)` returns NumPy
arrays for the specified residual ReLU model. It looks up lipid families and
class positions by name, is deterministic, and does not read files, access the
network, launch processes, or estimate parameters. Advanced adenoma remains in
the negative class, `ctrl_or_aa`.

## Final score

Only the eight cholesteryl esters contribute. Their weights in the pooled
abundance `z` are:

| Feature | Weight |
|---|---:|
| CE(18:1) | 0.10 |
| CE(18:2) | 0.20 |
| CE(20:2) | 0.10 |
| CE(20:4) | 0.20 |
| CE(20:5) | 0.10 |
| CE(22:4) | 0.10 |
| CE(22:5) | 0.10 |
| CE(22:6) | 0.10 |

All other features have zero weight. The control/adenoma logit is zero, and the
cancer logit (also the ranking score) is:

```text
z = weighted sum of the eight standardized CE inputs
score = log(37 / 68) + z - relu(z - 1.5) + relu(-z - 1.5)
      = log(37 / 68) + clip(z, -1.5, 1.5)
```

There are two hidden units. Their input vectors are the CE weight vector and
its negative; both biases are -1.5, and their cancer output weights are -1 and
+1. The intercept uses the supplied training class counts. It has no effect on
AUROC. The score is a ranking heuristic, not a calibrated cancer probability.

## Biological rationale and limitations

Altered cholesterol handling, esterification, lipid storage, and shedding of
intestinal cellular material provide a plausible reason for elevated faecal
cholesteryl esters in cancer. Pooling related esters reduces reliance on any one
species. The twofold emphasis on linoleate CE(18:2) and arachidonate CE(20:4) is
a hand-set hypothesis about membrane turnover and inflammatory lipid biology.
The other esters retain positive weights because a broader cholesterol-storage
signal is also plausible. These mechanisms do not establish that the measured
faecal lipids originated in the tumour.

The clipping threshold of 1.5 was chosen manually to bound extreme pathway
contributions. In this final single-pathway model it preserves ordering inside
the bounds and creates ties outside them; it does not otherwise change ranking.
Every coefficient and threshold was manually specified. No participant records,
per-participant predictions, optimization, regression, or gradient updates were
used. Candidate selection used only the permitted aggregate dev feedback.

The final score achieved the best AUROC among the ten manually specified
candidates. Reusing the small dev set for selection can make its result
optimistic; hidden-test performance is unknown. At the fixed zero threshold,
sensitivity is low. The dev result does not establish clinical usefulness or
separate performance against advanced adenoma specifically.

## All dev evaluations

Coefficients below multiply family means clipped to [-1.5, 1.5]. Except for
evaluation 10, each family mean weights its member species equally. Every
candidate uses the same intercept, log(37 / 68). Unlisted families have zero
coefficient. Ether PC and ether PE include their O- and P- species and are
separate from ordinary PC and PE.

| Call | Manually specified candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Cholesterol sulfate 1; CE .70; SM 1.10; GlcCer .45; Cer -.40; PC .65; ether PC .35; PE .35; ether PE .20; DG .20; TG -.20 | 0.5697 | 0.6604 | 0.316 | 0.853 | 20.8% |
| 2 | Cholesterol sulfate 1 | 0.4644 | 0.4528 | 0.211 | 0.588 | 34.0% |
| 3 | CE .70; SM 1.10; GlcCer .45; Cer .40; PC .65; ether PC .35; PE .35; ether PE .20; DG .20 | 0.6563 | 0.6792 | 0.316 | 0.882 | 18.9% |
| 4 | CE 1 | 0.7260 | 0.7170 | 0.263 | 0.971 | 11.3% |
| 5 | SM 1 | 0.5712 | 0.6604 | 0.053 | 1.000 | 1.9% |
| 6 | Cer .75; GlcCer .25 | 0.5898 | 0.5849 | 0.263 | 0.765 | 24.5% |
| 7 | PC .50; PE .25; ether PC .125; ether PE .125 | 0.5991 | 0.6604 | 0.053 | 1.000 | 1.9% |
| 8 | TG .75; DG .25 | 0.4489 | 0.5849 | 0.053 | 0.882 | 9.4% |
| 9 | CE 1; TG -.25 | 0.7183 | 0.7170 | 0.263 | 0.971 | 11.3% |
| **10** | **CE 1, with double weight for CE(18:2) and CE(20:4) before normalization; final model** | **0.7461** | **0.7358** | **0.263** | **1.000** | **9.4%** |

Each evaluation included 53 participants, including 19 with cancer. Exactly ten
dev evaluations were used. The final evaluated `weights.py` SHA-256 prefix is
`b0324913c6f1`. `python3 check.py` also passed for the final model.
