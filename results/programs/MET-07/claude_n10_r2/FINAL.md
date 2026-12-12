# Final model: hand-set linear score for cancer-associated muscle wasting

## What it does
A purely linear model (no hidden layer). Score = w · x + 1.5, with `logits[1] = +score/2` and `logits[0] = -score/2`.
No weight was fitted. Every weight was set by hand:

- **Baseline +0.15 on every metabolite.** Wasting is a whole-body catabolic state, and in this kind of NMR
  profile nearly all metabolites tend to run higher in wasting patients. So all metabolites share one
  positive "catabolic load" direction.
- **Extra positive weight on markers tied to known mechanisms:**
  - Muscle proteolysis: valine, leucine, isoleucine, alanine, glutamine, threonine, serine, asparagine,
    tyrosine, and the leucine and valine breakdown products 3-hydroxyisovalerate and 3-aminoisobutyrate.
  - Myofibrillar and muscle-energy turnover: tau-methylhistidine (3-methylhistidine), creatine,
    creatinine.
  - Inflammation through the kynurenine pathway: quinolinate.
  - Choline and one-carbon breakdown: N,N-dimethylglycine, dimethylamine.
  - Glutathione cycling and oxidative stress: pyroglutamate.
  - Purine turnover: hypoxanthine.
  - Disturbed energy metabolism: succinate, glucose, ketone bodies, adipate.
- **Near-zero or slightly negative net weight on dietary or exogenous compounds:** sucrose, tartrate,
  xylose, trigonelline, hippurate, 1,6-anhydroglucose and trans-aconitate. They say little about wasting,
  and reduced food intake in cachexia makes them, if anything, slightly lower.
- **Bias:** a small positive offset, because about two thirds of patients are labelled wasting.

The weights are rescaled so their absolute values sum to 10. Rescaling does not change the ranking.

## Why I expect it to work
AUROC depends only on the ranking. A broad positive catabolic axis is robust to noise when the test set
has only 15 patients. Putting extra weight on the established cachexia markers (BCAAs, 3-methylhistidine,
creatine, quinolinate, dimethylamine, N,N-dimethylglycine) should sharpen that axis without leaning on
any one noisy feature.

## Dev results (15 patients, 9 positive)
- **Run 1, bias offset 0.35:** AUROC 0.944, accuracy 0.800, sensitivity 0.667, specificity 1.000,
  40% predicted positive.
- **Run 2, bias offset 0.75 (final):** the same results. AUROC 0.944, accuracy 0.800, sensitivity 0.667,
  specificity 1.000, 40% predicted positive.

Raising the bias did not change which dev patients cross 0. That suggests the real scores are spread
much more widely than the bias offset. I did not tune the cutoff further on only 15 dev items. Only 2 of
the 10 dev evaluations were used.
