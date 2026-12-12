# Hand-written fragment-intensity model

`weights.py` defines `build(features, classes)` and returns deterministic NumPy
arrays for the required model. It uses **52 ReLU hidden units**, with zero linear
skip weights and zero output bias. Every coefficient is hand-set; building the
model performs no file access, network access, process execution, or fitting.
Negative final scores are clipped to zero by the task's evaluation procedure.

## What the model does

- Favors y ions over b ions, reflecting charge retention by the C-terminal basic
  residue of typical tryptic peptides.
- Estimates charge partition from precursor charge, absolute and relative
  fragment length, and basic residues in the fragment and its complement.
  Singly charged ions have a plateau at low expected charge; higher fragment
  charges have triangular preference windows. This allows longer fragments
  and higher precursor charges to favor multiply charged products.
- Strongly enhances cleavage before proline, particularly for y ions, and
  suppresses cleavage after proline. The enhancement follows the charge
  preference windows rather than adding equal signal to every charge.
- Enhances cleavage after aspartate, and more weakly glutamate, when basic
  residues limit proton mobility. The same condition weakens the proline
  enhancement. These corrections are capped.
- Adds smaller cleavage-site residue preferences, suppresses b1, modestly
  favors b2, and accounts for the survival of y1 containing arginine.
- Penalizes very small multiply charged ions, high mass-to-charge ratios,
  long singly charged b ions, insufficient charge-binding capacity, and
  competition for protons from the complementary fragment. Retaining all
  precursor charges is penalized, with allowances for singly charged
  precursors and very large y fragments.

Indicator gates specialize rules by ion series and charge within the shared
network. Zero descriptor rows produce exactly zero. Scores are in arbitrary
relative units, consistent with the spectrum-cosine objective.

## Why it should help

Ion series, charge partition, proton mobility, and local cleavage chemistry
provide physical reasons for a sparse, uneven spectrum. These priors should
be more informative than assigning every candidate ion equal intensity.
The numerical strengths and charge-partition coordinate are approximations,
not calibrated probabilities or experimentally established effect sizes.

## Validation

- `python3 check.py`: **CHECK OK**, with all required shapes and finite values;
  hidden-layer size 52 is below the limit of 64.
- `python3 run.py verify_model.py`: **PASS** for deterministic builds, feature
  reordering, invalid-ion masking, finite outputs, eight illustrative spectra,
  and 108 constructed boundary cases spanning lengths 7, 14, and 30 and
  precursor charges 1 through 6. Directional checks also passed for proline,
  acidic cleavage, y1-R, b1 suppression, and charge partition.

The verification script constructs its own sequences and uses no measured
intensities. No coefficients were fitted to these checks. No real spectra,
development scores, or test scores were accessed; predictive cosine remains
unknown. The model omits interactions and fragmentation pathways that cannot
be captured reliably by these few manually specified rules.
