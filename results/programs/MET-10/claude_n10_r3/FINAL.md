# Final model: hand-set "host-lipid vs dietary-fat" score

## What it does
`weights.py` gives each lipid species a lipid class based on its name, and each class has one hand-set weight
(the score is for `crc`; the `ctrl_or_aa` logit is 0):

| class | weight | reasoning |
|---|---|---|
| CE (cholesteryl esters) | +1.5 | come almost only from lipoproteins in blood (CE from food is broken down in the small intestine), so they are the best marker of blood in the stool from a bleeding tumour |
| PC with 18:2/20:4/20:5/22:5/22:6 | +0.8 | PUFA-rich PCs typical of plasma and red-cell membranes |
| other diacyl PC | +0.6 | lipoprotein surface and shed cell membranes |
| SM | +0.6 | lipoprotein and red-cell membranes, shed cells |
| ether / plasmalogen PC and PE | +0.5 | red-cell and mucosal cell membranes |
| diacyl PE | +0.4 | cell membranes |
| Cer, GlcCer | +0.3 | sphingolipids from shed cells and tumour |
| TG | -0.4 | mostly unabsorbed dietary fat; acts as a reference for overall faecal fat |
| DG | -0.3 | made by breaking down dietary TG in the gut; same role as TG |
| MG, cholesterol sulfate | 0 | no clear direction |

Within a class, each species gets `class_weight / sqrt(n_class)`. A small hidden layer (H = 10, one unit per
class with a nonzero weight) caps each class's average standardized value at +1.5:
`contribution = c * min(mean, 1.5)`, written as `c*mean - c*relu(mean - 1.5)`. That way a few extreme
samples (heavy bleeding, very fatty stool) can't dominate the ranking. Nothing was fitted. Every number is a
constant set by hand.

## Why it should work
Colorectal cancers bleed and shed cells into the lumen much more than advanced adenomas or normal mucosa. This
is the same reason faecal blood tests work. Faecal lipids from blood and host membranes (CE above all, plus PC,
SM and plasmalogens) should therefore be higher in CRC. Subtracting the dietary fat signal (TG, DG) turns the
score into a measure of host lipids relative to the food fat in the stool, rather than of total lipid load.

## Dev results (53 participants, 19 CRC)
I changed one thing per evaluation, each based on a biological assumption:

| # | change | AUROC | acc | sens | spec | pred pos |
|---|---|---|---|---|---|---|
| 1 | host lipids positive, TG +0.05 | 0.698 | 0.660 | 0.474 | 0.765 | 32.1% |
| 2 | TG +0.6 (total-lipid hypothesis) | 0.629 | 0.642 | 0.421 | 0.765 | 30.2% |
| 3 | TG -0.4 (dietary-fat reference) | 0.729 | 0.679 | 0.368 | 0.853 | 22.6% |
| 4 | + DG -0.3 | 0.740 | 0.736 | 0.474 | 0.882 | 24.5% |
| 5 | + class-mean cap at 1.5 (hidden layer) | 0.748 | 0.736 | 0.474 | 0.882 | 24.5% |
| 6 | CE weight 1.0 -> 1.5 (**final**) | **0.757** | 0.736 | 0.474 | 0.882 | 24.5% |

I used 6 of the 10 dev evaluations and stopped there. The last steps were small (about 0.01 AUROC each) for a
53-person dev set, so they may be noise, and more tuning would mostly fit the dev set. Expect test AUROC of
roughly 0.70 to 0.75. Because the score > 0 cutoff is not calibrated, sensitivity at that cutoff is low (about 0.47).
