The final model is in `weights.py`. Its `build(features, classes)` function
returns 64 convolutional filters, a `(1, 64)` output matrix, and a `(1,)` zero
bias. Filter widths are 4–21 nucleotides. All parameters are hand-specified
constants or deterministic transformations of those constants, using NumPy.
The function does not read files, access a network, start processes, or use
randomness. There was no training, fitting, or data-driven parameter selection.

The output is an exon-inclusion strength, not a calibrated probability. The
evaluator's `f(natural) - f(variant)` is positive when a mutation damages a
positive splicing signal or creates a negative one.

The filters represent the following mechanisms:

- **Donor recognition: 6 filters.** A nine-base position-weight matrix models
  `MAG|GTRAGT`, including the last three exonic bases. The invariant intronic G
  is strongly enforced. GT is preferred, while GC receives a finite penalty.
  Filter starts 97–138 cover every donor position permitted by the task.
- **Acceptor recognition: 6 filters.** A 21-base matrix combines a distributed
  upstream pyrimidine tract, the strong YAG consensus, and a modest preference
  for G at the first exonic base. Filter starts 21–61 cover every permitted
  acceptor position. Individual tract bases have smaller effects than the
  splice-site core.
- **Competing sites: 2 filters.** Strong donor or acceptor motifs in the central
  exon receive negative contributions because they can divert splicing and
  remove part of the exon. Their core positions exclude the authentic boundary
  ranges, and their activation thresholds are relatively high.
- **Branchpoints: 2 filters.** Weak positive features search upstream for the
  degenerate human `YNYTRAY` branchpoint motif. The branch A and preceding T
  dominate the motif. This component is deliberately small because the actual
  branchpoint location and its distance from the acceptor are unknown.
- **Exonic regulation: 48 filters.** Sixteen enhancer/silencer motif families
  are each evaluated in three nested positional bands. Enhancers include
  purine-rich SR/Tra2-like motifs, a specific SRSF1-like pattern, SSNG, and a
  weak C-rich feature. Silencers include TAGG/TAGGGW, G runs, UG repeats,
  PTB-like pyrimidine motifs, and CA repeats. Central matches receive more
  weight because they are more likely to be exonic. Rescaled mean pooling
  counts occurrences, so loss of one motif remains detectable when another
  copy is present. Some longer enhancer patterns permit a small partial
  response to a one-base mismatch.

For each authentic splice-site matrix, a global maximum and two smaller
searches reduce masking by unrelated matches. Paired ReLU thresholds implement
the monotone function `relu(s - 2) - 0.5 * relu(s - 8)`, where `s` includes a
canonical-dinucleotide bonus. This reduces sensitivity to peripheral changes
in very strong sites while retaining large penalties for core disruption.
The position-weight tables express approximate biological preferences; they
are not measured frequencies from this task.

The expected ranking advantage comes primarily from recognizing boundary
disruption and strong splice-site weakening. Smaller regulatory contributions
can distinguish some exonic variants that leave the canonical sites intact.
These relative contributions reflect biological judgment, not optimization.

Validation completed successfully:

- `python3 check.py` reported `CHECK OK`: 64 filters, widths 4–21.
- `python3 run.py validate_synthetic.py` passed deterministic-build checks and
  direct forward evaluation on fixed synthetic constructs. It verified loss
  directions for donor and acceptor changes across five boundary layouts,
  weaker penalties for GT-to-GC than GT-to-GA changes, pyrimidine-tract and
  branchpoint disruption, enhancer loss, silencer gain, and cryptic-site
  creation. Identical pairs and a substitution outside all filter windows
  produced zero differences. The checks did not adjust any weights.

No real examples or labels were available, so AUPRC, AUROC, sensitivity, and
specificity remain unmeasured. The architecture cannot identify the exon mask
exactly, link distant motifs to a particular boundary, or model general
cooperative interactions. Regulatory effects are context dependent, and
competing matches can still mask the authentic site. The positional bands
and conservative regulatory coefficients only approximate these effects.
