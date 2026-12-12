# Hand-written subcellular-location model

`weights.py` builds 28 filters, all set by hand, and a 6 x 28 read-out matrix `V` whose entries are also set by hand.
No weight was fitted. The filters are built from rules: Kyte-Doolittle hydropathy for the hydrophobic-segment
filters, and position-specific motif templates for the short motifs. `probe.py` is a helper of mine that runs the
model in numpy on about 11 example sequences I typed from memory (albumin, beta-2 adrenergic receptor, OTC, actin,
H1, a KRAB zinc-finger protein, BiP, B4GALT1, GAPDH, tropomyosin, ST6GAL1). I used it only to check that each
feature fires on its intended example and to put the features on comparable scales.

## Features (filters)
| group | filters | idea |
|---|---|---|
| Secretory pathway | `sp`: 12-residue hydropathy, max over residues 0-33 | signal-peptide h-region |
| | `nterm_tm`: 20-residue stretch near the N-terminus; `sig_anchor`: 18 residues starting at residue 6-29; `er_anchor`: 18 residues starting at residue 0-5 | Type II signal anchor with a short cytoplasmic tail (Golgi glycosyltransferases) vs. an anchor right at the N-terminus with no tail (P450-like ER proteins) |
| | `tm_max` / `tm_cnt`: 20-residue hydropathy windows in each 500-residue window, max- and mean-pooled | Whether there is a TM helix, and roughly how many (multi-pass proteins) |
| | `cterm_hyd`: hydrophobic stretch in the last ~35 residues | Tail anchor or GPI signal |
| Mitochondria | `mts`: 25 residues from position 1 | Presequence: rich in R, L, A, S, F; acidic residues strongly penalized |
| Nucleus | `nls_max`, `nls_cnt` | K/R clusters of 6 residues (classic NLS) |
| | `znf_cnt` | Count of C2H2 zinc fingers (C-x2-C-x3-F-x5-L-x2-H-x3-H) |
| | `homeobox` | W-F-x-N-R-R |
| | `rs_rep` | RS repeats |
| | `basic_seg` | Basic, disordered 30-residue segment |
| | `nuc_comp` | Composition axis: K/R/S/P/Q up, hydrophobics down |
| Shape | `coil` | Heptad coiled-coil detector, mean-pooled (cytoskeleton, golgins) |
| | `cys_comp` | Cysteine content (extracellular domains) |
| C-terminal / N-terminal motifs | KDEL/HDEL, KKXX, PTS1 (SKL), CAAX, Rab-type CC/CXC, PDZ-binding S/T-x-V, N-myristoylation M-G-x-x-x-S/T | |

How each compartment's score is built (one row of `V`):
- **Cytoplasm**: no secretory, TM or mitochondrial signal, plus coiled coils. Lowered by zinc fingers and nuclear composition.
- **Nucleus**: zinc fingers, NLS, basic segments and nuclear composition. Lowered by secretory and TM signals.
- **Cell membrane**: TM count (multi-pass), TM presence, signal peptide, Cys content, myristoylation, CAAX, PDZ motif.
- **ER**: KDEL (dominant), ER-type N-terminal anchor, tail anchor, KKXX, TMs.
- **Mitochondrion**: presequence. Lowered by signal peptides and N-terminal anchors, nuclear composition and zinc fingers.
- **Golgi**: type II signal anchor, myristoylation, Rab C-terminal cysteines, coiled coils, tail anchor.

Biases only set where the score crosses 0; they do not affect the ranking.

## Why I expect it to work, and on the HPA test
These are the sorting signals cells actually use, so they should carry over to microscopy labels.

The caveat is the record type. Many features (signal peptide, presequence, anchors, C-terminal motifs) read the
record's ends. For partial Ensembl records those ends may not be the protein's real termini, and those features will
miss. The composition, zinc-finger, NLS, TM-count and coiled-coil features do not depend on the ends.

## Dev results (macro AUPRC; per class: Cyt / Nuc / Mem / ER / Mito / Golgi)
| eval | change | macro | Cyt | Nuc | Mem | ER | Mito | Golgi |
|---|---|---|---|---|---|---|---|---|
| 1 | First model | 0.446 | 0.645 | 0.660 | 0.605 | 0.232 | 0.446 | 0.087 |
| 3 | Split ER vs Golgi anchors | 0.451 | | | | | | |
| 4 | Real coiled-coil filter | 0.457 | | | | | | |
| 7 | Myristoylation, larger ER weights | 0.465 | | | | | | |
| 10 (final `weights.py`) | | **0.4709** (AUROC 0.785) | 0.663 | 0.664 | 0.628 | 0.310 | 0.457 | 0.103 |

Each compartment's score depends only on its own row of `V`, so each eval tested one hand-chosen change per row.
The final model takes, for each row, the best version I tried. That is a light form of selection on the dev set:
10 evaluations, coarse steps, every change backed by a biological reason. After the last eval I changed only the
mitochondrion bias, which does not change any ranking.

Golgi (0.103, against a base rate of about 0.06) stays the weakest class. Its sequence signals overlap heavily with
the ER and plasma membrane.
