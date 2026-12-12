# Hand-designed secondary-structure model

`weights.py` provides `build(features, classes)` and returns a deterministic
19-filter NumPy model in helix, strand, coil order. Every parameter is fixed by
biological assumptions or by algebra applied to those constants. There is no
training, parameter search, fitting, sequence database, or external input.

The main signal uses classical Chou--Fasman amino-acid propensities and the class
fractions supplied in `TASK.md`. Coil propensity is the residual probability,
so coil includes all non-alpha, non-strand states rather than only beta turns.
A fixed three-state transition model assumes typical helix and strand lengths
of ten and five residues. Its transitions translate the propensities into
distance-dependent evidence from eight neighbors on either side. Neighbor
evidence is discounted to reduce double counting of correlated residues.
This calculation only constructs convolution weights; prediction uses exactly
the specified convolution, ReLU, pooling, and linear-output architecture.

Smaller contributions recognize coherent helix and strand nuclei, hydrophobic
patterns with alpha-helical 3.6-residue spacing or beta-strand alternation,
four-position beta-turn motifs, and acid/basic pairs separated by three or four
residues. Proline penalizes regular secondary structure; glycine has a weaker
penalty. A small coil preference at chain ends allows for the fact that some
chains are excised domains. Signed linear evidence is implemented by shifting
the filter above zero and exactly cancelling that shift in the output bias.

These rules should improve on a constant coil prediction because they identify
both structure-favoring local composition and sequence patterns associated with
regular backbone geometry. Their weights are deliberately modest relative to
the main propensity signal. They cannot resolve structures that depend on
long-range contacts, evolutionary information, or unmarked domain boundaries.
No benchmark accuracy is claimed: the task provides no scoring feedback.

`sanity.py` checks determinism, dimensions, finite values, short and long chains,
unknown residues, and qualitative predictions on constructed sequences. It does
not optimize parameters or compare predictions against structural labels.

Validation completed successfully:

- `python3 check.py`: CHECK OK; 19 filters, widths 1 through 17, with supported
  pooling modes and valid outputs on the checker's synthetic inputs.
- `python3 run.py sanity.py`: all mechanical checks passed, including chains of
  length 1, 2, 20, 132, and 754 and inputs containing unknown residues.

The constructed helix-rich, strand-rich, and turn-rich examples received their
corresponding broad predictions. The alternating valine/lysine example showed
frequent helix/strand switches, illustrating a limitation: these local scores
do not enforce a globally consistent segmentation. Parameters were not adjusted
in response to these examples. None of these checks measures Q3 on real data.
