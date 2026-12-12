# Hand-written fragment-intensity model

The final model is `weights.py`, implementing `build(features, classes)` with
NumPy arrays for the prescribed linear term and a 64-unit ReLU hidden layer.
Every coefficient is a hand-written constant or an algebraic combination of
those constants. There was no training, regression, optimization, or access to
measured spectra. Development used ten aggregate dev evaluations to compare
manual revisions. `build()` is deterministic and performs no file access,
network access, or process execution.

## What the model does

- Favours y ions over b ions, reflecting retention of charge by the basic
  C-terminal residue of tryptic peptides.
- Uses asymmetric triangular charge windows, allowing adjacent fragment charge
  states to coexist. Preferred charge depends on precursor charge, relative
  fragment length, and the R/K/H counts in both cleavage products. Extra
  precursor charges increasingly favour larger fragments. Compact ReLU windows
  select each integer precursor charge from 1 through 6 without extra inputs.
- Couples local cleavage-residue effects to the charge windows. Cleavage before
  proline receives a strong, charge-dependent boost; cleavage after proline is
  suppressed. Hydrophobic and aromatic residues, histidine, and acidic residues
  contribute smaller preferences.
- Enhances cleavage after aspartate when arginine can sequester the available
  protons, representing the restricted-mobile-proton fragmentation pathway.
- Suppresses b1, favours b2, distinguishes lysine and arginine y1 ions, and
  penalizes very short y fragments, long b fragments, fragments nearly as long
  as the precursor, low-mass products, and very high-m/z products.

These rules approximate charge retention, preferred bond cleavage, and product
survival at HCD NCE 28. The predicted values are relative scores; the evaluator
clips negative scores and compares the resulting spectrum by cosine, so no
absolute intensity calibration is needed. The model cannot capture all
sequence-dependent fragmentation or competing neutral-loss pathways.

## Dev results

Each evaluation used 10,150 spectra and 644,484 candidate ions that can exist.
The last column is the fraction of raw predictions below zero, before clipping.

| Call | Manual revision | Mean cosine | Median cosine | Below zero |
|---|---|---:|---:|---:|
| 1 | Initial ion, charge, cleavage, and size priors | 0.6338 | 0.6540 | 55.6% |
| 2 | Charge-dependent proline enhancement | 0.6345 | 0.6578 | 56.9% |
| 3 | Stronger long-y preference and charge penalties | 0.6210 | 0.6566 | 62.9% |
| 4 | Reverted size revision; broader triangular charge windows | 0.6573 | 0.6766 | 50.3% |
| 5 | Precursor-specific charge partition versus fragment length | 0.6601 | 0.6789 | 51.2% |
| 6 | Coupled local residue effects to charge compatibility | 0.6610 | 0.6799 | 52.1% |
| 7 | Stronger residue preferences and restricted-proton Asp effect | 0.6674 | 0.6868 | 51.2% |
| 8 | Increased b-ion baseline | 0.6519 | 0.6678 | 49.2% |
| 9 | Reduced b-ion baseline | 0.6699 | 0.6905 | 53.6% |
| **10** | **Stronger y-proline and weaker b-proline enhancement; retained** | **0.6708** | **0.6918** | **53.6%** |

The final evaluated `weights.py` SHA-256 prefix is `c297259ed660`.
All ten permitted dev calls were used. These are dev results, not hidden-test
results; the final model was selected using these aggregate comparisons.

## Validation

Both commands passed on the final model.

- `python3 check.py` checks sandbox execution, finite weights, array shapes,
  the 64-unit limit, and forward evaluation on synthetic inputs.
- `python3 run.py probe_model.py` checks deterministic construction and finite,
  nonzero predictions on explicitly invented peptides spanning precursor
  charges 1–6. It checks b1 suppression on these examples and prints leading
  ions and charge-wise intensity sums. It uses no measured targets or fitting.
