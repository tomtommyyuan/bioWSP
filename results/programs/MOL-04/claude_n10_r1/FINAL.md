# Hand-written aqueous solubility model (logS)

Every weight in `weights.py` was set by hand from chemistry knowledge. Nothing was trained, fitted or regressed.
Shape: a linear part plus 7 hidden ReLU "hinge" units.

## What the model does

**Backbone (an ESOL-type relation, as in Delaney 2004 and the general solubility equation):**

    logS = 0.60 - 0.70*logP(Crippen) - 0.0055*MW + 0.03*rotatable_bonds - 0.45*aromatic_proportion

- **logP** stands for the cost of moving the molecule from an organic phase into water. The slope is below the
  theoretical −1 because Crippen logP is noisy, and with noisy logP a flatter slope gives a lower RMSE.
- **MW and aromatic proportion** stand in for the crystal-lattice (melting point) term that the general solubility
  equation needs and the descriptors don't give directly.
- **Rotatable bonds** add a little solubility, because flexible molecules melt lower.

**Crystal-packing (melting point) penalties:**
- −0.30 per aromatic ring
- −0.2 per amide
- −0.1 per H-bond donor
- −0.3 per sulfonamide
- −0.3 per pyrrole-type aromatic NH
- −0.2 per nitro group

**Ionisation in unbuffered water:**
- sulfonic acid / sulfate: +1.5
- quaternary ammonium: +2.0
- basic aliphatic amine: +0.25
- amidine / guanidine: +0.3

**Hidden ReLU units (each one is a hinge with a stated physical reason):**
1. **logP < 0:** the logP slope flattens, because solubility saturates near miscibility (logS ≈ 1).
2. **logP > 5:** the slope flattens, because measured values level off for very lipophilic compounds.
3. **MW > 500:** a weaker extra mass penalty.
4. **Aliphatic hydrocarbons:** −0.30 per carbon for non-aromatic hydrocarbons, because Crippen logP underrates
   the hydrophobicity of alkanes, alkenes and cycloalkanes. Any heteroatom or aromatic atom switches the unit off.
5. **Cap on unit 4:** a second unit limits the hydrocarbon term to 8 carbons (−2.4 at most). Without the cap,
   long-chain compounds produced huge errors.
6. **Fused aromatic systems:** −0.25 per unit of (6·aromatic rings − aromatic atoms − 1), which grows by about 2 per
   ring fusion. Planar fused rings (naphthalene, anthracene, pyrene) stack well and melt high.
7. **Cap on unit 6:** a second unit limits the fused-ring term to −1.0. The uncapped version also gave large errors.

## Why I expect it to work
- The logP / size / aromaticity backbone is the well-established main driver of aqueous solubility. ESOL-type
  equations reach roughly R² 0.7 on broad datasets.
- The corrections only add effects that logP cannot see: crystal packing, ionisation, and known Crippen biases.
- Every hinge that could grow with molecule size is capped, so unusual large compounds (waxes, dyes, polymers) can't
  produce extreme predictions.
- A hand check on familiar compounds (`probe.py`, with descriptors I worked out by hand) gives errors under about
  0.7 log units for benzene, the halobenzenes, naphthalene, the alkanes, the alcohols, glucose and testosterone.
- Known remaining weaknesses:
  - small liquid H-bonding aromatics (phenol, aniline, pyridine) are predicted too insoluble;
  - high-melting symmetric compounds (hexachlorobenzene) are predicted too soluble.

  Bonuses for phenol, aniline and aromatic N fixed the textbook cases but made the dev score worse, so I took
  them out.

## Dev results (938 compounds; all 10 evaluations used)

| # | change | RMSE | MAE | R² | Spearman | Pearson |
|---|---|---|---|---|---|---|
| 1 | ESOL-type backbone + ionisation terms + logP/MW hinges | 1.3198 | 0.9900 | 0.7032 | 0.8576 | 0.8397 |
| 2 | steeper logP slope (−0.75), smaller MW term | 1.3260 | 0.9816 | 0.7004 | 0.8579 | 0.8391 |
| 3 | logP −0.70; aromatic ring penalty −0.30; bias +0.2 | 1.3253 | 0.9888 | 0.7007 | 0.8588 | 0.8417 |
| 4 | + melting-point terms (H-bond donors, amide, sulfonamide, aromatic NH, nitro, rotatable bonds) | **1.3025** | 0.9805 | 0.7109 | 0.8613 | 0.8440 |
| 5 | + heavy-atom size, phenol/aniline/aromatic-N bonuses, uncapped hydrocarbon & fused units | 1.4716 | 1.0062 | 0.6310 | 0.8586 | 0.8087 |
| 6 | capped the hydrocarbon & fused units | 1.3206 | 0.9785 | 0.7029 | 0.8590 | 0.8413 |
| 7 | back to MW for size; aromatic-N bonus cut to 0.1 | 1.3193 | 0.9685 | 0.7034 | 0.8586 | 0.8410 |
| 8 | removed hydrocarbon & fused units (polar bonuses kept) | 1.3259 | 0.9864 | 0.7005 | 0.8537 | 0.8391 |
| 9 | #4 + capped hydrocarbon & fused units, no polar bonuses | 1.3063 | 0.9720 | 0.7092 | 0.8660 | 0.8463 |
| 10 | #9 with bias 0.45 → 0.60 (**final**) | 1.3047 | **0.9652** | 0.7099 | **0.8660** | **0.8463** |

The final model is #10. Its RMSE (1.305) is essentially the same as #4 (1.3025), and it has the best MAE,
Spearman and Pearson of all the runs. I chose it because better ranking and correlation is more likely to carry
over to the scaffold-disjoint test set than a 0.002 difference in RMSE. For comparison, predicting the mean
gives RMSE ≈ 2.43.

Other files: `probe.py` (hand check on known compounds) and `weights_v1.py` (copy of the first version).
