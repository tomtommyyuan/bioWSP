# Final model

A linear model whose weights I set by hand. Nothing was trained or fitted. All the weight goes on the `wasting` logit, so
the score is a weighted sum of the 63 standardized log-concentrations plus a bias of +1.

## Weights
- **Strong (0.5 to 1.0):** markers of protein breakdown and catabolism:
  - Branched-chain amino acids (valine, leucine, isoleucine) and the leucine breakdown product 3-hydroxyisovalerate.
  - Glutamine, alanine, pyroglutamate, threonine, serine and asparagine.
  - Muscle-derived creatine and creatinine, plus the methylhistidines (3-methylhistidine marks breakdown of muscle
    fibre protein).
  - Quinolinate, from the kynurenine pathway, which tracks inflammation.
  - N,N-dimethylglycine and dimethylamine, from choline and one-carbon metabolism.
  - The TCA intermediates succinate and cis-aconitate.
- **Moderate (0.35):** every other endogenous metabolite.
- **Small (0.1 to 0.2):** compounds that mostly come from food (sucrose, tartrate, xylose, 1,6-anhydroglucose,
  trans-aconitate, trigonelline).

## Why I expect it to work
In cancer cachexia, muscle protein is broken down and whole-body metabolism shifts towards catabolism, which raises
the levels of many amino acids and their breakdown products together. The 63 metabolites listed match the
well-known public cachexia NMR panel. As I remember it, that panel is actually from urine, not serum. In that data,
nearly every metabolite is higher in wasting patients, with BCAAs, quinolinate, DMG, dimethylamine, glutamine,
creatinine and 3-hydroxyisovalerate separating the groups best. The positive training medians of valine, alanine,
DMG and creatinine in TASK.md fit this, since most patients are positive.

I chose a sum of many positive weights on purpose. With only 15 test patients, a sum is more robust than a sparse rule
because it averages out noise in single metabolites. It also captures the overall concentration effect, a shared
"catabolic load" axis.

The +1 bias sets the cutoff a little below the mean, because about two thirds of patients are wasting. The bias only
affects accuracy, not AUROC.

## Checks and limits
- `python3 check.py` passes: `W0` has shape (2, 63) with all 63 entries nonzero. This only shows the weights are
  well-formed; it runs on random inputs, not real data.
- There is no data or feedback, so how well this works is untested until the hidden test is scored.
