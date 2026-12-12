# Hand-written sorting-signal model

`weights.py` builds 28 filters by hand. Every weight comes from known sorting signals and residue
properties. Nothing was fitted. Each of the 6 scores is a hand-set linear readout (`V`) over these
filters. The biases `b` are rough prior offsets; they do not change the ranking, so they do not affect AUPRC.

## Features (filters)
| group | filters | what they detect |
|---|---|---|
| N-terminal signals (first window) | `sp` (10-residue Kyte-Doolittle (KD) hydropathy, starting at residue 0-25, max) | signal-peptide h-region |
| | `nanchor` (19-residue KD at residues 0-68) | long N-terminal anchor (type II proteins such as Golgi glycosyltransferases) |
| | `mts`, `mts20` (residues 0-30 / 1-21) | mitochondrial presequence: R/K/A/S-rich with no D/E. Hydrophobic residues get little credit, so signal peptides score lower |
| transmembrane | `tm_n`, `tm_c` (19-residue KD > 1.8, max, one per window) | at least one TM helix past the signal-peptide region |
| | `tm_cnt_n`, `tm_cnt_c` (mean pool) | how much TM sequence there is, a stand-in for multi-pass proteins |
| | `ctm` (17-residue KD, ending in the last ~45 residues) | tail anchor or GPI signal |
| C-terminal motifs | `kdel`, `kkxx`, `pts1`, `caax` | ER lumen retention, ER di-lysine retrieval, peroxisomal PTS1, prenylation box |
| N-terminal lipidation | `myr` | M-G-x-x-x-S/T N-myristoylation |
| nuclear | `nls` (basic hexamer), `nls_bi` (bipartite), `znf` (C2H2 zinc finger consensus), `tgekp` (zinc-finger linker), `homeo` (WFxNxR homeodomain), `rrm` (RNP1 octamer) | nuclear localisation signals and DNA/RNA-binding domains |
| composition (residues 0-200 and the last 200, mean of width-1 filters) | `kr`, `de`, `hyd`, `spq` | basic, acidic, hydrophobic and S/P/Q/G-rich (disordered) content |

All filter biases are 0 or below, so empty (padding) positions give exactly 0. The nuclear composition
readout roughly cancels out on an average protein (K+R and S/P/Q against hydrophobic), so short
proteins diluted by padding are not pushed much either way.

## Readout logic
- **Cytoplasm**: the default. It gets negative weight on every secretory, TM, mitochondrial and
  nuclear-specific signal, and mild positive weight on acidic or hydrophobic (globular) composition.
- **Nucleus**: NLSs, zinc fingers, homeodomains and RRMs, plus basic and low-complexity composition.
  Hydrophobicity, signal peptides and TMs count against it.
- **Cell membrane**: TM helices (strongest) and TM amount (multi-pass), plus signal peptide,
  C-terminal hydrophobic segment (GPI / single-pass), myristoylation and CAAX. KDEL and KKXX count against it.
- **ER**: KDEL (strongest), KKXX, signal peptide, TM, tail anchor and hydrophobic composition.
- **Mitochondrion**: presequence score. Signal peptides, long N-terminal anchors, nuclear motifs and
  N-terminal acidity count against it.
- **Golgi**: N-terminal signal anchor (type II), signal peptide, myristoylation and single TM.
  Multi-pass TM content and KDEL count against it.

## Why I expect it to work, and what limits it
These signals are the main determinants that tools such as SignalP, TargetP and TMHMM rely on, and
they mostly do not depend on sequence similarity. That matters because the test set was chosen to
share little sequence with the training proteins. In HPA microscopy, secreted proteins are often seen
in ER or Golgi on their way out, so signal peptides give positive weight to ER, Golgi and cell
membrane rather than to none of them.

**Checks run:** `python3 check.py` passes. `probe.py` runs the model on synthetic sequences: a
background with human amino-acid frequencies, with real signal segments inserted. In those tests each
inserted signal raised the intended compartment's score clearly above the background protein.

**Weaker classes:**
- Cytoplasm versus nucleus, and peripheral Golgi or membrane proteins, have no strong sequence
  signal, so those rankings rest on composition.
- Partial records may lack their real N-terminus, which hides signal peptides and presequences.
