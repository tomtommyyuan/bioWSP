# Hand-written RBFOX2 model

`weights.py` implements `build(features, classes)` using NumPy and 15 fixed
convolutional filters. Every weight is specified by hand; there is no training,
fitting, file access, network access, or process creation in the model.

The main signal is the RBFOX recognition core **GCAUG**, with a substantial bonus
for the preferred **UGCAUG** motif. Exact-match filters scan the complete 101-base
RNA in transcript orientation. Max pooling detects a strong site, and mean
pooling, scaled by the number of valid starts, counts exact sites. Additional
sites receive modest bonuses.

Nested central regions add small bonuses for motif midpoints within 40, 30, 20,
and 10 bases of the window centre. Strong sites remain detectable everywhere,
including the sequence edges. This expresses a mild proximity preference while
allowing the contact to be displaced from the peak centre by tens of bases.

Three low-weight filters use a qualitative mismatch-cost matrix to give weak
credit to near matches and refine ties. The costs are biological assumptions,
not measured affinities or an experimentally derived PWM. Exact recognition
cores dominate the score. No reverse-complement search is used because the
input already follows the RNA's orientation.

The negative-class score is zero; the positive-class score sums these features
and adds prior log odds of -log(4), reflecting the specified 20% prevalence.
This constant cannot change AUPRC or AUROC. Scores are not empirically calibrated
probabilities.

The expected transfer signal is RBFOX2's sequence specificity, which should
remain relevant across cell lines and genes. The model does not assume that
transcript compartment or general nucleotide composition identifies binding.
It cannot represent RNA accessibility, protein partners, or binding without a
recognizable local motif. Positional bonuses, mismatch costs, and site-count
bonuses are unvalidated priors; hidden-set performance is unknown.

Validation uses only the supplied structural checker and `synthetic_checks.py`,
which constructs sequences to check motif preference, positional bonuses,
multiple sites, boundary detection, orientation, and deterministic rebuilding.
No real sequences or labels are accessed and no synthetic scores are used to
fit weights.

Both `python3 check.py` and `python3 run.py synthetic_checks.py` passed. The
supplied checker accepted all 15 filters (widths 5 and 6), and every constructed
sequence behavior check passed. These checks do not estimate AUPRC, AUROC,
sensitivity, or specificity on experimental data.
