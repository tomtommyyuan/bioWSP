# Hand-written splice acceptor detector

`weights.py` provides `build(features, classes)` using only NumPy and fixed
constants. The model has 12 filters, with widths 32, 16, and 2. It uses no data,
training, fitting, file access, network access, or subprocesses.

The main filters require a central AG and score the surrounding sequence using
hand-specified nucleotide preferences relative to an approximate human genomic
background. They favor the upstream polypyrimidine tract, especially closer to
the junction, C immediately before AG, and G at the first exonic base. Distal
tract preferences are weaker to accommodate variation near the branch point.
A smaller contribution from a shorter consensus supports short tracts. A weak
AG-only signal preserves some support for conventional sites with poor context.

Each signal has both a primary central pooling interval and a slightly broader
interval to tolerate coordinate offsets. Forward AG starts are 298–299 in the
primary interval and 297–300 in the broader interval, using zero-based indices.
Every filter has an equally weighted reverse-complement counterpart with its
pooling interval reflected across the 600-base window. The score is therefore
invariant to reverse complementation and recognizes minus-strand acceptors.

These signals should distinguish genuine acceptors from incidental genomic AG
or CT dinucleotides. Exact motif gating prevents a strong pyrimidine tract from
overriding a missing canonical dinucleotide. All numerical preferences and
output coefficients are biological heuristics, not estimated frequencies or
calibrated probabilities. The fixed score threshold does not affect AUROC.

The model does not explicitly recognize the variable, more distant branch-point
motif. Rare noncanonical acceptors and sites with weak pyrimidine tracts may be
missed. No real-data performance estimate is available in this setting.

Validation passed with `python3 check.py` and `python3 run.py verify_model.py`. The
additional script checks determinism, legal filter dimensions and intervals,
reverse-complement symmetry, class ordering, exact AG gating, and behavior on a
few fixed illustrative sequences. These checks do not fit or select weights and
do not estimate hidden-test performance.
