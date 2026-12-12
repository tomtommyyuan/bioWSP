# Final model: hand-written solubility model (logS)

## What it does
`weights.py` builds a linear score `L` plus two ReLU "soft limit" units (H = 2). No weight was trained or fitted.

**Linear score** (an ESOL / General Solubility Equation style relation):

    L = 0.70 - 0.66*calc_logp - 0.0030*mol_wt - 0.12*n_c - 0.12*n_cl - 0.10*n_br
        + 0.009*tpsa - 0.36*n_aromatic_rings - 0.15*aromatic_proportion
        + 0.02*n_rotatable + 0.10*fraction_csp3 - 0.08*n_hbd - 0.15*amide
        - 0.10*amine_aromatic - 0.10*nitro + 0.35*amine_aliphatic + 0.10*carboxylic_acid
        + 1.6*sulfonic_acid + 1.5*quaternary_n

The reasoning behind each term:
- **Hydrophobicity**: the GSE has `logS ≈ 0.5 − logP − 0.01(MP − 25)`. The logP slope is set below 1 (−0.66) because Crippen logP has errors, and a noisy predictor should get a smaller slope.
- **Known Crippen biases**: Crippen gives too little hydrophobicity to C–H and C–Cl/Br, so there are extra penalties per carbon and per halogen. It gives too high a logP for polar, H-bonding molecules, so there is a small positive TPSA term.
- **Melting point (crystal lattice)**: there is no melting point among the inputs, so I used structural stand-ins. Aromatic rings, aromatic proportion, H-bond donors, amides, NH groups on heteroaromatic rings and nitro groups lower the prediction. Rotatable bonds and sp3 character raise it. Molecular weight carries the usual ESOL size penalty.
- **Ionisation in water**: basic aliphatic amines, carboxylic acids, sulfonic acids and sulfates, and quaternary ammonium get positive corrections.

**Hidden units:** `relu(L − 0.3)` with weight −0.55, and `relu(−7 − L)` with weight +0.30. Above about 0.3 the slope roughly halves, because water-miscible compounds level off (logS tops out near 1.5). Below −7 the slope is reduced by 30%, pulling extreme predictions back toward the data, where the descriptors are least reliable.

## Checks
- `python3 check.py` passes: W0 is (1, 40), and W1, b1 and W2 match H = 2.
- `sanity.py` runs the model on 39 well-known compounds. I typed in their descriptors and literature logS values from memory, so they are approximate. The RMSE there is about 0.96 and the mean error +0.18. The weights were adjusted by hand on chemical grounds, not fitted to these compounds.

## Why I expect it to work, and its limits
ESOL-type equations built on logP, MW, rotatable bonds and aromaticity give an RMSE of about 1.0–1.3 log units on AqSolDB-like data. They depend only on general physical chemistry, not on particular scaffolds, so they should hold up under the scaffold split. I expect an RMSE of roughly 1.1–1.4 on the hidden test set.

Known weak spots:
- **Alkanes**: plain alkanes are predicted too soluble by about 2 log units, because Crippen badly underestimates their hydrophobicity.
- **High-melting compounds**: highly symmetric, high-melting compounds such as hexachlorobenzene, anthracene and triazines are also predicted too soluble.
- **Small phenols and polar solvents** are predicted somewhat too insoluble.
- **No melting point**: melting point is the main thing missing from the inputs, and this model can only approximate it.
