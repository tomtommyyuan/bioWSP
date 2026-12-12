# Final model: hand-set linear blood methylation age clock

`weights.py` returns a purely linear model (`W0`, `b`, no hidden layer). 29 of the 63 sites have nonzero weights.

## How the weights are set
1. **Site selection and sign (from what I know).** I used CpGs that the literature reports as age-associated in
   blood: ELOVL2 (3 sites), FHL2 (2), KLF14 (3), TRIM59, OTUD7A, FAM123C, NHLRC1, PDE4C, ZYG11A, GREM1, SST (2),
   SLC12A5 and the chr4 island site, which gain methylation with age. EDARADD, ASPA, ITGA2B, CCDC102B,
   cg10501210, ZNF423 and the chr12 shelf site lose methylation with age. HOXC4 and the two CNTNAP2 sites, whose
   direction I am less sure of, only get small weights. Each site gets an assumed correlation with age, from
   about 0.9 for ELOVL2 cg16867657 down to about 0.3. The smoking sites (AHRR, 2q37, GFI1, 6p21, F2RL3, GPR15,
   MYO1G, CPOX, PRSS23, NFE2L2, …) and the sites where I don't know the age direction get weight 0.
2. **Slope and centre from the percentile ranges in TASK.md.** I treat beta as slope × age + noise. The site's
   1st–99th percentile range is then made up of the age spread (about 3.4 age-SDs for this flat-ish age
   distribution) and the noise spread (4.65 noise-SDs). Given the assumed correlation, this gives the slope in beta
   per year; for ELOVL2 cg16867657 it comes out at about 0.0047 per year, which matches published values. I take the
   midpoint of the range to be the beta at the age where the age percentiles are centred. That age is between the
   mean of 44.6 and about 52, depending on how strong the site is.
3. **Combining the sites.** Each site gives its own age estimate, (beta − centre)/slope + centre age. I average these
   with precision weights r²/(1−r²). Adjacent CpGs of the same locus share noise, so their weights are divided by
   √(number of sites at that locus).
4. **Shrinking.** The combined estimate is pulled toward the mean age by a factor of 0.93. That is about right if
   the combined error is around 5–6 years and the age SD is 21.3, which is roughly what minimises error. The whole
   process folds exactly into one row `W0` and one bias `b`.

## Why I expect it to work
- The sites with the most weight (ELOVL2, FHL2, TRIM59, FAM123C, KLF14, OTUD7A, PDE4C, EDARADD) are among the most
  consistently replicated age markers in blood. Small clocks built from sites like these usually reach MAEs of
  about 4–6 years.
- Averaging many sites that are partly independent reduces noise. Mixing sites that gain and lose methylation
  partly cancels array batch shifts, which matters because the test samples were run a year later. In my synthetic
  test (`sanity.py`), adding +0.01 beta to every site moves the prediction by only about 2 years.
- The scale comes from the observed beta ranges and the stated age distribution, not from guesses, so the
  predictions should be in years and centred near the training mean.

## Limitations
- No data was seen, so the assumed correlations, and the directions of the weaker sites, may be wrong in places.
- A linear clock tends to underestimate the very old and overestimate the very young a little.
- Per-site batch offsets in the test arrays could add a systematic bias of a few years.
