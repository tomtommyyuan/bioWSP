The final model is `weights.py`; `build(None, classes)` returns 21 hand-written
convolutional filters and a three-class linear readout. It uses NumPy and fixed
constants only, with no training, file access, network access, or processes.

The main scores combine classical Chou--Fasman helix and strand propensities
across tapered local windows. A fixed general amino-acid composition normalizes
the published tables. The task's supplied class proportions define the class
priors and a complementary coil propensity. The resulting log evidence has a
longer context for helices than for strands, with greatest weight on the residue
being classified. Nearby favourable segments provide modest cooperative support.

Additional filters penalize proline in regular structure, favour coil in flexible
clusters and position-specific four-residue turn motifs, and detect hydrophobic
faces. Helix filters use approximately 100-degree spacing; strand filters use
alternating residues. Multiple phases avoid assuming which side faces the core.
Pattern thresholds limit weak incidental matches. The prior favours coil when
there is little evidence, and zero input remains neutral in the linear channels.

These rules encode local preferences, structural persistence, backbone breaks,
and amphipathic organization that should improve on a constant coil prediction.
They cannot determine long-range beta-sheet contacts or distinguish every folded
segment from a loop. The published propensities also do not exactly match this
task's H-only helix definition. No hidden-test accuracy is known or claimed.

Both `python3 check.py` and `python3 run.py synthetic_checks.py` passed.
The supplied validator accepted all 21 filters (widths 4 to 15, pooling windows
of 3 where used). The synthetic checks exercise determinism, dimensions, finite
scores, short chains, unknown residues, cancellation of linear-channel offsets,
and constructed sequence motifs. They contain no fitting or accuracy evaluation.
