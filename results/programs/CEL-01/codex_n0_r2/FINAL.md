# Hand-written immune-cell classifier

`weights.py` implements `build(features, classes)` and returns float32 numpy
arrays for the specified model: `W0`, `b`, `W1`, `b1`, and `W2`. It uses 47
hidden units. Every coefficient, threshold, and expression cap is a fixed,
hand-written constant. The function is deterministic and uses only its
arguments and numpy; it does not read files, access the network, or start
processes. No model fitting or parameter search was performed.

The classifier combines three biological decisions:

1. **Immune lineage.** B-cell evidence comes mainly from MS4A1 and CD79A/B;
   monocyte evidence from CD14, FCN1, LYZ, S100A8/A9 and other myeloid markers;
   NK evidence from GNLY, NKG7, killer-cell receptors and cytotoxic granules;
   and T-cell evidence from CD3 and TCR transcripts. Opposing lineage scores
   discourage assignments supported only by shared immune genes. In particular,
   TCR expression opposes NK assignment in cytotoxic T cells.
2. **T-cell state and CD4/CD8 identity.** A naive-versus-memory contrast weighs
   LEF1, TCF7, CCR7, MAL and related genes against S100A4, IL32, GZMK and other
   memory-associated genes. CD8A/B support CD8 identity, with more weight on
   CD8B; CD4 provides modest opposing evidence. Gene-level PTPRC counts are
   not used to infer CD45RA/CD45RO splice isoforms. The CD8 class can win with
   either a naive or memory-like transcriptional state because its protein
   definition does not require CCR7 and can include CD45RA-positive effectors.
3. **Regulatory identity.** FOXP3, IL2RA and CTLA4 carry the strongest regulatory
   weights, supported by IKZF2, RTKN2 and several weaker markers. IL7R opposes
   regulatory assignment as a proxy for CD127. A fixed evidence threshold
   limits assignments based solely on weak activation-associated markers.
   Regulatory evidence can identify both naive-state and memory-state Tregs.

Most hidden units cap individual markers or nonnegative marker panels using
`min(z, c) = z - relu(z - c)`. This limits domination by a highly abundant
transcript while retaining redundant markers to accommodate RNA dropout.
One hidden unit implements the larger of the naive and memory state scores
for CD8 and regulatory cells. Consequently, their identity evidence competes
against either CD4 state without an additional state-dependent threshold.

The expected strengths are distinct lineage marker combinations, redundant
RNA evidence, and separate treatment of T-cell identity and state. The main
uncertainty is the correspondence between RNA and the protein-defined T-cell
labels. CD45 isoform states cannot be recovered directly from these inputs;
CD25/CD127 protein gates need not agree with their RNA levels or with a FOXP3
program. Dropout, transitional states, and activated conventional T cells can
therefore cause errors. The hand-written scores are not calibrated probabilities.

Validation completed:

- `python3 check.py`: passed shape, value, sandbox and synthetic execution
  checks; reported `W0` shape `(7, 33538)` and hidden size 47.
- `python3 run.py sanity.py`: passed 11 fixed, illustrative profiles covering
  all seven classes, both regulatory states, FOXP3 dropout, cytotoxic CD8
  cells, and NK cells with weaker granule expression. Also passed determinism,
  reversed feature/class ordering, marker saturation and regulatory-state
  algebra checks.

The synthetic profiles were used only for implementation sanity checks; no
weights were adjusted using their results. No real cells were accessed, and
no hidden-test macro-F1, accuracy, precision or recall has been measured.
