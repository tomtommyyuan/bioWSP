# Hand-written logS model

`weights.py` builds a small model with 5 hidden ReLU units. Every weight is set by hand; nothing was fitted.

## Form
The model follows the General Solubility Equation (Yalkowsky): logS ≈ 0.5 − logP − 0.01·(MP − 25)₊.

- **Linear part:** 0.55 − 0.82·clogP − 0.004·MW − 0.10·aromatic_proportion. The slope on Crippen logP is
  below 1 because Crippen logP only approximates the true logP, so a full slope of 1 would overshoot. The MW
  term covers Crippen's tendency to underestimate logP as molecules get bigger (as in ESOL).
- **Ionisable or charged groups that Crippen treats as neutral:** sulfonic acid/sulfate +1.5, quaternary N
  +1.5, amidine/guanidine +0.5, basic aliphatic amine +0.35, carboxylic acid +0.15, pyridine-type N +0.1.
- **Hidden units:**
  1. **Crystal-lattice penalty:** −0.01 per °C of estimated melting point above 25 °C, so liquids get no
     penalty. The melting point is estimated linearly from structure. Aromatic rings (+45 each), aliphatic
     rings (+20), size (+3 per heavy atom), H-bond donors (+15), polar surface area (+0.5/Å²),
     amide/acid/sulfonamide/NH-heteroaromatic groups and heavy halogens raise it. Rotatable bonds lower it
     (−4 each).
  2. **Melting-point cap:** cancels the penalty above about 250 °C, so the estimate cannot run away for large
     polar molecules.
  3. **High-logP softening:** above clogP 5, the slope is reduced by 0.3, because measured solubilities of
     very lipophilic compounds level off.
  4. **Hydrocarbon-chain term:** −0.12 per long-chain carbon, counted as non-aromatic carbons minus 3 per
     heteroatom and minus 5 per ring. Crippen undercounts each CH₂ (it gives hexane 2.6 against a measured
     logP of 3.9).
  5. **Soft cap near logS +1:** a substance can hardly dissolve beyond the concentration of its neat liquid.
     This keeps sugars and other very polar molecules from being predicted far too soluble.

## Why I expect it to work
logP and melting point are the two physical drivers of solubility, and the GSE built on them is a
well-established model that holds across chemical classes. That matters here, because the test scaffolds
are not in the training set. The overall level is set so that a typical AqSolDB-like compound (MW ≈ 266,
clogP ≈ 2.1) comes out at about −3.1, close to the training mean of −3.13.

## What I checked
`python3 check.py` passes. I also ran `probe.py`, which feeds in 32 well-known compounds whose descriptors I
wrote out approximately from memory. The RMSE there is about 1.07 with almost no mean bias. This was only a
sanity check of shape and scale on made-up inputs, not real data, so it is not a measure of test
performance. The spot check showed the model's known weaknesses:
- Large fused aromatics and hexachlorobenzene are predicted too soluble.
- Small, polar, liquid-like aromatics (phenol, pyridine) are predicted not soluble enough.
- Very large polar molecules such as digoxin are predicted not soluble enough.

On the real test set I would expect an RMSE of roughly 1.1–1.4, but nothing has been scored.
