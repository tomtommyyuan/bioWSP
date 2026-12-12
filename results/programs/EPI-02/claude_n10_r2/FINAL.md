# Hand-written smoking methylation score

## What the model does
A linear score with no hidden layer: score = sum over sites of direction × weight × (beta − mid) / sd.
- **Sites used (34 of 63)**: the CpGs whose link to tobacco smoking in blood has been replicated in published studies.
  - Hypomethylated in smokers: AHRR (cg05575921, the strongest single marker, plus 6 other AHRR sites), the 2q37.1 cluster (cg21566642, cg05951221, cg01940273, cg03329539, cg27241845), F2RL3 cg03636183, GPR15 cg19859270, the GFI1 sites, the 6p21.33 sites (cg06126421 etc.), and smaller ones: PRSS23, RARA, ANPEP, CNTNAP2, CPOX, LRP5, NFE2L2, NOS1AP, CCDC102B, 1p36, 12q21.
  - Hypermethylated in smokers: the MYO1G sites cg22132788 and cg12803068.
- **Sites left out**: the age-clock sites (ELOVL2, FHL2, KLF14, EDARADD, TRIM59, etc.) get weight 0.
- **Weights**: set by hand to follow how large and how well replicated each effect is in the literature (Zeilinger 2013, Joehanes 2016, Bojesen/AHRR, Elliott 2014). cg05575921 has weight 3. The 2q37, F2RL3, GPR15, GFI1 cg09935388 and 6p21 sites have weights of 1.5 to 2. The rest have weights of 0.2 to 1.
- **Scaling**: each site is centred on the midpoint of its training 1st–99th percentile range. It is divided by an SD estimated as that range / 4.65, so sites with a wide spread don't dominate just because of their scale. The weights are normalised to sum to 1. The threshold offset is 0.

## Why I expect it to work
These smoking signals, AHRR above all, are among the most reproducible findings in epigenetics. They replicate across cohorts and arrays, so I expect the ranking to carry over to GSE50660. Averaging many independent smoking sites reduces noise from any one probe. Standardising each site removes most of the scale differences between cohorts. AUROC depends only on the ranking, so a batch shift that is shared across sites does not hurt it, though the score > 0 threshold may move.

## Dev results (1 evaluation used)
AUROC 0.9929, accuracy 0.8214, sensitivity 0.730, specificity 1.000, predicted smoker 48.2% (56 persons).

The threshold is somewhat conservative: specificity is perfect but some smokers are missed. I left it unchanged because the goal is AUROC, and the test cohort's mix of smokers and never-smokers, and its batch offset, are unknown.
