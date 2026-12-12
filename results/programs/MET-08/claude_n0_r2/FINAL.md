# Final model

A linear model I set by hand (no hidden layer). The score is `sum_j w_j * x_j - 0.2`, where x is the standardised
log2 level of each metabolite. The weights are split as +w/2 for adenocarcinoma and -w/2 for benign. The weights
come from what is known about tumour metabolism; nothing was fitted. I never saw the data, so no number here has been
checked against patients.

## Directions (+ = expected higher in stage I adenocarcinoma)
- **Glycolysis (+):** lactate 0.45, pyruvate 0.40, alanine 0.20. Tumours make more lactate and pyruvate (the Warburg
  effect), and these are among the most often reported serum markers of lung cancer.
- **Purine and pyrimidine turnover (+):** hypoxanthine 0.35, xanthine 0.30, dihydrothymine 0.20, arabinosylhypoxanthine
  0.10. Dividing, hypoxic tissue breaks down more ATP and nucleotides.
- **Tryptophan (kynurenine 0.40, serotonin -0.20):** IDO1/TDO2 are switched on in tumours and their immune environment,
  which pushes tryptophan toward kynurenine and away from serotonin.
- **1-Methylnicotinamide (+0.30):** the enzyme that makes it (NNMT) is over-expressed in lung adenocarcinoma.
- **2-Ketobutyric acid (+0.25):** comes from transsulfuration and threonine catabolism, which go up under oxidative stress.
- **Medium-chain acylcarnitines (+0.15 to 0.20 each, five features):** signs of incomplete fatty-acid oxidation and fat
  breakdown, which may come from the tumour or from the stress of waiting for surgery.
- **Sulfated pregnenolones (-0.30 each):** adrenal steroid sulfates (the DHEA-S family) are often lower in cancer
  patients.
- **Homoarginine (-0.30):** low levels go with cancer and with poor outcomes.
- **Small weights (0.05 to 0.10):** 3-chlorotyrosine (inflammation; benign nodules are often inflammatory too), TMAO,
  choline sulfate, eleostearic acid.
- **Zero weight:** cyclohexaneacetic acid, ecgonine, ethyl 3-oxohexanoate and DHA. They are mostly unconfirmed
  (`library`) identities with no clear biological direction.

## Why I expect it to work, and the risks
- **Many weak markers averaged:** the score combines many modest signals from biologically coherent groups. Ranking by
  AUROC tolerates a rough weight size as long as most directions are right, and one wrong group costs less than it
  would in a sparse model.
- **Weight sizes follow confidence:** weights are larger where the identity was confirmed with a standard and the
  direction is well documented (lactate, pyruvate, purines, kynurenine). They are near zero where the identity is
  putative and the biology unclear.
- **Robust to batch shift:** the features are relative to a pooled reference serum within each batch, which limits the
  drift to the later test batch. A linear score with no thresholds or interactions should hold up better under that
  shift than a more complex model.
- **Main risk, a wrong sign:** if a whole group points the other way in this cohort, AUROC drops. The groups most at
  risk are the acylcarnitines and the steroid sulfates, whose reported direction varies between studies.
- **Second risk, sample handling:** pre-analytical differences between how the two classes were collected could
  dominate the lactate and purine signal. Those differences may or may not carry over to the new hospital.
