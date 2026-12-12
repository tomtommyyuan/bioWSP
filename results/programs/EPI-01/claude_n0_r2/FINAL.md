# Hand-written blood methylation age model

**Model:** linear (`W0`, `b` only). 24 of the 63 sites have nonzero weight. No hidden layer.

## Which sites
I used only CpGs I know from the blood-age literature (Hannum 2013, Horvath 2013, Garagnani 2012,
Weidner 2014, Florath 2014, Zbieć-Piekarska 2015), each with the direction of its age change:
- **Gain methylation with age** (mostly CpG islands): ELOVL2 (3 sites, the strongest marker), FHL2 (2),
  KLF14 (3), TRIM59, OTUD7A, FAM123C, PDE4C, NHLRC1, SLC12A5, GREM1, ZYG11A, SST (2), HOXC4.
- **Lose methylation with age:** cg10501210 (chr1), CCDC102B, EDARADD, ASPA, ITGA2B.

Weight 0 for the smoking sites (AHRR, F2RL3, GPR15, GFI1, 2q37, 6p21, MYO1G, PRSS23, CPOX, ...) and
for any site where I wasn't sure of the age direction (e.g. RARA, ZNF423, LRP5, ANPEP, CNTNAP2
cg21322436). A site with the wrong sign would do more harm than leaving it out does.

## How the weights are set (rules, not fitting)
1. For each site I guessed a correlation with age, |r| from 0.40 to 0.90.
2. I estimated each site's mean and SD from the 1st–99th percentile range in TASK.md:
   - **SD:** the range divided by a number between 4.65 (normal-shaped, for weak sites) and 3.5
     (shaped like the age distribution, for strong sites).
   - **Mean:** the range midpoint, moved slightly toward the young end. The midpoint of the age
     range (~52 y) sits above the mean age (44.6).
3. I combined the sites under a one-factor model, `z_i = r_i·age_z + noise`. Each standardised site
   gets weight `r/(1−r²)`, normalised so the combined score estimates age in SD units.
4. I shrank that score by `1/(1+3/S)`, which is about 0.91. The factor of 3 allows for site noise
   being correlated (neighbouring CpGs, blood cell mix).
5. I converted to years with the training mean (44.6) and SD (21.3).

## Why I expect it to work
- ELOVL2, FHL2, KLF14, TRIM59 and the other sites are among the most reproducible age markers in
  blood on the 450K array. Each correlates strongly with age, and averaging two dozen of them
  cancels much of the site-level noise.
- The scale comes from the training age distribution and the given beta ranges. A sample at the
  midpoint of every site predicts about 50 years.

I'd expect an MAE of roughly 4–6 years.

## Risks
- **Batch shift:** the test samples were run a year later. If this shifts beta values, every
  prediction moves by the same offset.
- **My r guesses:** if they are too high, predictions will be compressed toward the mean.
- **Age extremes:** like most linear clocks, it will probably underestimate the oldest people.
