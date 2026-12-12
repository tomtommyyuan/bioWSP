# Hand-written secondary-structure model

`weights.py` provides `build(features, classes)` and returns 35 convolutional
filters, the three output rows, and their biases. It uses only NumPy and fixed
constants. It performs no training, fitting, file access, network access, process
execution, or random sampling.

## What the model does

The main three filters turn conventional Chou–Fasman alpha-helix and beta-strand
propensities into local sequence evidence. A fixed, conventional amino-acid
background normalizes these tables. The task's supplied class proportions
(0.318 helix, 0.216 strand, 0.466 coil) supply the prior and define a complementary
coil propensity. This treats coil as all the specified non-helix/non-strand
states, rather than equating coil with beta turns.

A hand-specified transition model, with typical runs of approximately ten
helical residues and five strand residues, spreads this evidence across a
21-residue window. Distant contributions taper down. The transition model is
used only to calculate the fixed convolution weights; inference is exactly the
convolution/ReLU/pooling/output architecture in TASK.md. The main filters use
positive bias shifts canceled at the output, preserving signed evidence through
the ReLU.

The remaining filters add modest, nonlinear sequence cues:

- Cooperative clusters of helix or strand formers.
- Proline interruptions and clusters of flexible or turn-prone residues.
- Short proline/glycine/polar turn motifs.
- Hydrophobic periodicity at approximately 3.6 residues for helices and two
  residues for strands. Several phases cover different orientations; removing
  the constant component separates periodicity from overall hydrophobicity.
- Oppositely charged residues three or four positions apart, and compatible
  side chains two positions apart in strands.
- Context-dependent helix caps.

These are soft contributions, not compulsory assignments. Padding contributes
no sequence evidence, and the model does not impose coil labels at chain ends:
the task notes that some inputs are fragments of longer chains.

## Why it should help

Secondary structure depends on both a residue's own conformational preferences
and the surrounding sequence. Local persistence makes multiple compatible
residues more informative than an isolated favorable residue. Periodic patterns
provide additional evidence about helix and strand geometry, while interruption
and cap motifs help locate boundaries. The coil prior keeps weak sequence
evidence from automatically producing a regular-structure prediction.

All context lengths, thresholds, and motif strengths are hand choices based on
these principles. No numerical values were selected by fitting synthetic or real
examples. Long-range contacts, evolutionary profiles, and unmarked domain gaps
are unavailable, so many structures and exact boundaries remain ambiguous.

## Validation

- `python3 check.py` passed: 35 filters, widths 3–21, valid pooling, shapes, and
  numerical values.
- `python3 run.py verify_model.py` passed deterministic-build checks and finite
  score checks on short chains, missing letters, and synthetic sequences.
- Textbook repeated-residue checks give helix for alanine/glutamate, strand for
  valine/isoleucine, and coil for glycine/proline/asparagine. Constructed mixed
  sequences show distinct helix, strand, and coil segments. An entirely unknown
  sequence reduces to the supplied class priors.

These checks verify implementation and qualitative behavior only. No benchmark
data were accessed, no weights were revised from evaluation feedback, and Q3 or
other hidden-test metrics have not been measured.
