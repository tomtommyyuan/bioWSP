# Final model: BCR/FcR-XL vs Reference from 14 phospho-markers

## Model (`weights.py`)
A linear model with no hidden layer and zero bias:

    score = logits[BCR-XL] - logits[Reference] = pS6 - 1.2 * pBtk - 1.2 * pNFkB

The other 11 markers have weight 0.

## Rationale
- **pS6 goes up.** pS6 is the end point of both the PI3K-Akt-mTOR and the Erk-RSK pathways. It rises strongly in
  cross-linked B cells, and at 30 min it also seems to shift in cells that are not B cells (for example myeloid
  cells with Fc receptors). It was the obvious first marker to use.
- **pBtk and pNFkB go down.** Overall, both are lower in the cross-linked sample than in the reference. For pBtk
  this matches the published differential-state results on this dataset, where pBtk falls in B cells at 30 min. The
  drop in pNFkB went against my first guess, which was that it would rise; the dev set settled it. Subtracting
  these two markers also partly cancels baseline differences between cell types.
- **Leaving markers out.** pPlcg2, pErk, pp38 and pAkt respond mainly in B cells, which are a small share of PBMCs.
  Adding them linearly over every cell brought in more cell-type variation than condition signal, so they are not
  used.

## How I got there (9 of the 10 dev evaluations used, 1 left)
| # | score | dev AUROC |
|---|-------|-----------|
| 1 | pS6 + pPlcg2 + 0.7 pErk + 0.5 (pp38, pAkt, pSlp76, pBtk) + 0.3 (pZap70, pNFkB) | 0.520 |
| 2 | pS6 | 0.636 |
| 3 | pS6 + 0.5 pPlcg2 | 0.628 |
| 4 | pS6 - 0.5 pBtk | 0.716 |
| 5 | pS6 - 0.5 pBtk - 0.5 pNFkB | 0.758 |
| 6 | #5 - 0.1 x each of the other 11 markers | 0.733 |
| 7 | #5 + 0.3 (pp38, pErk, pAkt) | 0.754 |
| 8 | pS6 - 0.8 pBtk - 0.8 pNFkB | 0.772 |
| 9 | **pS6 - 1.2 pBtk - 1.2 pNFkB (final)** | **0.779** |

Full result for the final weights (eval 9): AUROC 0.7793, accuracy 0.689, sensitivity 0.367, specificity 0.920,
share predicted positive 20.0%. Since the bias is 0, the cut-off at score > 0 is conservative. That does not affect
AUROC, which only depends on the ranking. The final `weights.py` computes exactly the same function as eval 9; only
the comments changed.

Caveats: the signs of pBtk and pNFkB and the 1.2 weight were chosen by comparing scores on the one dev donor, so the
result on the test donors may be a little lower. All the weights are round numbers, chosen from a few coarse
comparisons and not fitted, and the model has only three inputs. I expect it to generalise reasonably well, because
these changes are biological effects of the stimulation shared across donors.
