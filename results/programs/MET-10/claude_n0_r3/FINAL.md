# Final model

A linear model (no hidden layer). `score = w · x`. Each lipid's weight comes from its lipid class,
which is read from the feature name. Each class has a total weight, split evenly across its members.
Splitting it evenly means a class with many correlated species (for example the 51 triacylglycerols)
acts as one signal and cannot outweigh the rest just because it has more members.

| class | total weight | reason |
|---|---|---|
| diacyl PC | +1.0 | from blood and cell membranes; tumours have more PC |
| SM | +1.0 | from blood and shed tumour cells |
| CE | +0.8 | the core of plasma lipoproteins, so it marks occult blood |
| ether/plasmalogen PC and PE | +0.6 | from blood cells and tumour membranes |
| Cer | +0.6 | tumour sphingolipid turnover and cell death |
| diacyl PE | +0.5 | membrane lipid |
| GlcCer | +0.3 | tumour glycosphingolipid metabolism |
| cholesterol sulfate | +0.2 | made by the gut lining |
| DG, MG | 0 | no clear prior |
| TG | -0.25 | mostly from diet and bacteria; dilutes the host-derived lipids |

On top of that, PC, PE, ether-lipid and CE species that contain arachidonate (20:4) each get +0.05,
for inflamed tumour membranes.

## Why I expect it to work
Unlike most advanced adenomas, carcinomas bleed occult blood and shed many fast-dividing tumour cells
into the bowel. Both add host lipids to stool, mainly phospholipids, sphingomyelins and cholesteryl
esters. This is also why faecal blood tests catch cancer much better than adenomas. So a score that
goes up with stool host-membrane and lipoprotein lipids should rank cancer above controls and
adenomas. The training distributions are strongly right-skewed (medians around -0.3, 99th
percentiles around +4 to +6). That fits a minority of samples carrying a large extra load of these
lipids, which is what I expect from bleeding cancers.

## Caveats
- I set every weight by hand from prior knowledge. Nothing was fitted or checked against data.
- `check.py` only confirmed the shapes and values on random synthetic inputs, and it gave no information
  about accuracy.
- The bias is 0, so the score > 0 cutoff, and with it accuracy, sensitivity and specificity, is
  not calibrated. I only aimed for good ranking (AUROC).
