This model predicts chronological age by averaging 12 manually calibrated
blood methylation markers. ELOVL2 receives 52% of the weight, FHL2 15%,
TRIM59 10%, PDE4C 9%, KLF14 5%, ASPA 3.5%, EDARADD 3%, and ITGA2B 2.5%.
All other sites have zero weight, including the prominent smoking markers
in AHRR, GFI1, and F2RL3.

ELOVL2, FHL2, TRIM59, PDE4C, and KLF14 contribute increasing age estimates
as methylation increases; ASPA, EDARADD, and ITGA2B contribute decreasing
estimates. These directions and the emphasis on ELOVL2 reflect established
blood methylation aging associations. Nearby sites share an allocation so
that having multiple probes does not give a gene disproportionate weight.

For each selected marker, the supplied beta percentiles are oriented from
younger to older and mapped linearly to 15 and 90 years. These are heuristic
anchors: marginal methylation percentiles are not paired age observations.
The 90-year anchor represents the older tail without assigning a 99th
percentile to the maximum observed age of 94. Two ReLU units clip each
marker's estimate to 15–94 years before averaging, limiting the influence
of an extreme measurement. The complete model uses 24 hidden units and
returns the required NumPy arrays through `build(features, classes)`.

Every constant is specified by hand, using biological knowledge and the
task's supplied ranges. There is no training, optimization, data access,
network access, or process launch in `build`. The principal uncertainties
are absolute calibration, nonlinearity of individual markers, and the
later array batch. Multiple loci may reduce site-specific noise but cannot
guarantee robustness to a shared batch shift. No real-data accuracy or MAE
has been measured.

Validation is limited to the permitted structural checker and synthetic
implementation checks in `verify_model.py`; synthetic anchors are not
evidence of predictive accuracy.

- `python3 check.py`: passed; valid shapes and values, with 24 hidden units.
- `python3 run.py verify_model.py`: passed; deterministic construction,
  anchor arithmetic, feature reordering, marker directions, zero influence
  from unused sites, and bounded outputs.
