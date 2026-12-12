# Final model: hand-set 5-year all-cause mortality score

`weights.py` is a hand-written model. It has a linear part and 4 hidden ReLU "hinge" units. Only the
`died_within_5y` logit has nonzero weights, so the score is a sum of log-odds contributions I chose myself.
Nothing was fitted.

## What it uses (weights per standardized unit)
- **Age** (linear +0.35, plus hinges): risk rises faster past about 70 years (+0.6 per SD) and again past
  about 80 (+0.6 more). Under about 40 years adds a small amount (+0.5 per SD), because very young patients
  tend to do worse from the cancer itself. The label counts death from any cause, so age matters most.
- **Stage**: positive nodes +0.65, with a hinge (−0.35) so the effect levels off past about 4–5 nodes, roughly
  like log(1+nodes). Tumour size +0.30.
- **Grade** +0.20.
- **Receptor status**: ER+ −0.15, PR+ −0.15, HER2+ +0.15; ESR1/PGR expression −0.08 each; ERBB2/GRB7
  expression +0.08 each.
- **Proliferation genes** (MKI67, AURKA, BIRC5, CCNB1, MYBL2): about +0.08 each, adding up to about +0.4,
  as in Oncotype DX and MammaPrint.
- **Favourable luminal genes**: BCL2 −0.10, SCUBE2 −0.05, BAG1 −0.04, GSTM1 −0.04. **Invasion and
  macrophage genes**: MMP11 +0.04, CD68 +0.05.
- **Missing values**: small positive weights (+0.05 to +0.15).

## Why I expect it to work
Age, node count, tumour size and grade are the strongest known predictors of early death. On top of these,
ER-negative or HER2-positive tumours and high proliferation explain most of the breast-cancer deaths in the
first five years. The gene weights are kept small because the genes overlap heavily with grade and
receptor status.

## Dev results (407 people, 95 deaths)
| version | dev AUROC |
|---|---|
| age linear 0.45 | 0.7852 |
| age linear 0.65 | 0.7717 |
| **age linear 0.35 (final)** | **0.7873** |

I used 3 of the 10 dev evaluations and changed only one weight. The 0.35 version is only slightly better
than the first one, and the gap is within dev noise. I stopped there so the model would not be tuned to the
dev set.
