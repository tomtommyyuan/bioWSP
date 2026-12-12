# Final model

A linear model (no hidden layer). The score is a weighted sum of the 12 standardized log1p metabolite levels.
I set each weight by hand from what the literature says about cancer and gastric cancer metabolism. Nothing was
fitted. The bias is 0, because the inputs are centred on the training mean and the classes are about balanced.

| metabolite | weight | reasoning |
|---|---|---|
| Hypoxanthine | +0.6 | Purine turnover and tumour hypoxia; often reported raised in GC serum |
| 5'-Methylthioadenosine | +0.5 | Builds up with polyamine synthesis and MTAP loss in tumours |
| 12-HETE | +0.4 | 12-LOX eicosanoid that promotes tumours |
| Niacinamide | −0.4 | Tumours use up NAD+ through the salvage pathway, which lowers circulating nicotinamide |
| Sphingosine | +0.3 | Sphingolipid remodelling |
| Phenylacetylglutamine | +0.3 | Gut-microbe co-metabolite; tracks dysbiosis |
| Monoethylhexyl phthalate | +0.3 | Exposure marker; likely higher in patients recruited at hospital |
| 9,12,13-TODEA | +0.2 | Product of linoleic-acid oxidation (oxidative stress) |
| Glycyl-Phenylalanine | +0.2 | Dipeptide that rises with proteolysis |
| Azelaic acid | −0.2 | Dicarboxylic acid that tends to be lower in cancer sera |
| Taurine, Traumatic acid | 0 | The literature disagrees on direction, or I have no clear expectation |

`W0[early] = w/2` and `W0[other] = −w/2`, so `score = w · x`.

## Why I expect it to work, and the caveats
- The depositors chose these 12 metabolites because they separated the groups. Most of the signal should
  therefore come from getting the sign of each weight right, and a sum of many weak markers that all point the
  right way ranks robustly. Small, similar-sized weights limit the damage if any one sign is wrong.
- The size of each weight shows how confident I am about its direction. None of it is calibrated against data.
- Main risk: the negative class includes advanced gastric cancer. That group may show the same "cancer" shifts
  even more strongly, which would weaken the separation. Healthy and benign-disease participants should still be
  ranked below early GC.
- `check.py` ran cleanly, but it uses only random synthetic inputs and gives no feedback on accuracy, so the model
  is untested on real data. The 79% predicted-positive share it reported on those inputs says nothing about real
  participants.
