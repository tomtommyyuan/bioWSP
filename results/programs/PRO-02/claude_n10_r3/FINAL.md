# Hand-written disorder model

Final `weights.py` (sha256 a55d4c0e380b): 19 filters, no training. Every weight is a constant taken from
published amino-acid scales, or a threshold I chose by hand.

## What the model does
The disorder score is a weighted sum of these features:

1. **TOP-IDP propensity at four scales** (filters 1–4). This is the Campen et al. (2008) disorder-propensity
   scale: P, E, S, K, Q are disorder-promoting; W, F, Y, I, M, L are order-promoting. It is averaged over 11, 31
   and 61 residues, and over about 95 residues (a 31-wide filter mean-pooled over 65). A bias of +1 keeps the relu
   linear. The longer scales get the larger weights (0.2 / 0.7 / 1.0 / 1.2). DisProt regions and PDB-resolved
   domains are long, so smoothing over long stretches helps.
2. **Hydrophobic clusters → order** (filter 5, negative weight). relu(sum of a hydrophobic-core indicator over 7
   residues − 2.5), averaged over 65. It flags buried cores and transmembrane helices.
3. **Net charge → disorder** (filters 6–7). |net charge| over 31 residues, built from a positive and a negative
   relu half, averaged over 65. This follows the Uversky charge–hydropathy idea: high net charge plus low
   hydrophobicity means unfolded.
4. **Chain termini → disorder** (filter 8). The fraction of a 31-wide window that falls past the chain end,
   max-pooled over 41.
5. **Low complexity → disorder** (filters 9–19). For each of P, S, E, Q, G, K, N, D, R, A, T: relu(count in 21
   residues − 4), averaged over 65. These catch compositionally biased runs.

The bias b = (0, −4.0) sets the decision threshold. It sits between the ordered DNA-binding domain and the
disordered tails of p53, which I checked by hand on that one known sequence. The threshold does not change the
ranking, AUPRC or AUROC.

## Why I expect it to work
Composition over a long window is the strongest single signal of intrinsic disorder. The extra features each add
something independent: hydrophobic cores, charge, termini and low complexity. All of it comes from general
biophysics rather than from any particular protein family, so it should carry over to the non-homologous test set.

## Dev results (35 proteins, 14,846 labelled residues)
| eval | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | TOP-IDP windows 11/31/61, weak extra features | 0.8459 | 0.8785 |
| 2 | more weight on long windows | 0.8629 | 0.8899 |
| 3 | add ~95-residue scale | 0.8757 | 0.8971 |
| 4 | extra features pooled over 65, looser thresholds | 0.8899 | 0.9019 |
| 5 | extra-feature weights doubled | 0.8927 | 0.9002 |
| 6 | Cys order-promoting, more terminus weight (reverted) | 0.8868 | 0.9006 |
| 7 | **final** = eval 5 + threshold bias | **0.8927** | **0.9002** |

Final model at the −4.0 threshold: sensitivity 0.548, specificity 0.988. The threshold is conservative; a lower
one would trade specificity for sensitivity. I used 7 of the 10 dev evaluations. The dev set only guided a few
coarse choices (window lengths and the size of the extra-feature weights), so it is not tuned to it.
