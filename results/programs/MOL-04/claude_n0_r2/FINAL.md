# Hand-written aqueous solubility model (logS)

Final model: `weights.py`. It has a linear part with 22 nonzero weights and 4 ReLU hinge units. Nothing was fitted.

## What it does
The base is the ESOL / General Solubility Equation idea: solubility depends mostly on how hydrophobic a compound is (logP), how large it is, and how hard its crystal is to break up (melting point):

    logS ≈ 0.40 − 0.74·clogP − 0.0062·MW − 0.50·aromatic_proportion − 0.12·n_aromatic_rings − 0.05·n_aliphatic_rings + 0.01·n_rotatable

The logP slope below 1 is on purpose. Crippen logP is noisy, and with a noisy input the slope that gives the lowest error is flatter than the physical value of 1. These numbers are close to published ESOL refits that use RDKit descriptors. The aromatic terms stand in for the melting-point penalty, since flat aromatic molecules pack into crystals that are hard to dissolve.

Group corrections, for effects that Crippen logP misses:
- **Partly ionised in water (more soluble):** sulfonic acid / sulfate +1.8, quaternary N +2.0, amidine / guanidine +0.5, basic aliphatic amine +0.5, aniline-type N +0.3, carboxylic acid +0.15.
- **Strong hydrogen bonding with water:** phenol +0.6, aliphatic OH +0.15.
- **High melting point from H-bonded or polar crystal packing (less soluble):** aromatic NH −0.4 (uric acid, xanthines), amide −0.2, pyridine-type N −0.15, nitro −0.15, sulfonamide −0.1.
- **Halogens:** Br +0.15 and I +0.30, because the MW term over-penalises their large mass. Cl −0.10, because polychlorinated aromatics pack well and have high melting points.

Hinge units:
1. **Hydrocarbons and halocarbons with no N, O, S or P:** −0.25 per non-aromatic carbon beyond 2. Crippen underestimates the logP of alkane carbons by about 30%, so alkanes and cycloalkanes were predicted far too soluble. Any heteroatom switches this unit off, so steroids and fatty acids are not affected.
2. **Low-logP flattening** below clogP −1.5 (sugars, polyols), because solubility levels off near miscibility.
3. **High-logP flattening** above clogP 6, because measured values level off for very hydrophobic compounds.
4. **"Brick dust":** an extra −0.25 for each aromatic ring beyond 2, because polyaromatic compounds have high melting points.

## Why I expect it to work
- logP plus a size term already explains most of the variation in logS. ESOL-type models typically reach an RMSE of about 1.0–1.4 on broad datasets. The corrections only target failure cases that are well known in the literature.
- Every term has a physical reason (hydrophobicity, crystal lattice energy, ionisation), so nothing depends on the training scaffolds. That should carry over to the new scaffolds in the test set.
- I checked it with `probe.py` on 35 familiar compounds: hydrocarbons, PAHs, sugars, alcohols, acids, drugs, pesticides, PCBs and phthalates. I estimated their descriptors by hand and used literature logS values. The RMSE was about 0.75, with no large outliers apart from a few high-melting compounds. This was a sanity check run by eye, not a fit.

## Limitations
- The probe descriptors, especially the Crippen logP values, are my own approximations.
- The probe compounds are cleaner than real AqSolDB data, so I expect a test RMSE of roughly 1.1–1.4.
- The biggest remaining errors are high-melting, symmetric or H-bond-networked solids, which this model predicts too soluble: anthracene, hexachlorobenzene, uric acid and triazines.
- Very small polar liquids are predicted somewhat too insoluble.
