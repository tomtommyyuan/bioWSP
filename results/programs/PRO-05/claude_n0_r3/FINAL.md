# Hand-written subcellular localisation model

`weights.py` builds 24 filters, each detecting a known sorting signal or a composition bias. A hand-set
linear layer `V` combines them into 6 scores. No number was fitted. Each was chosen from what is known about
protein sorting. I checked them only on sequences I wrote myself (`probe.py`, `mtsprobe.py`).

## Detectors (filters)
| filter | what it detects | how |
|---|---|---|
| pres, nuc_comp, kd_mean, cys | overall composition | width-1 mean pools. A constant offset keeps the relu linear, and `pres` (the fraction of positions filled) removes the offset in `V`. `nuc_comp` gives positive weight to K/R/S/P/Q (basic, disordered, typical of nuclear proteins). `kd_mean` is mean hydropathy. `cys` is cysteine content (high in secreted and extracellular proteins). |
| sp | signal-peptide h-region | 12-residue Kyte-Doolittle window starting in the first 22 residues, threshold mean 1.5 |
| anchor | N-terminal signal anchor (type II membrane proteins such as Golgi glycosyltransferases) | 20-residue window, threshold mean 1.6, starting at residues 4–49 |
| tm_max / tm_mean | any TM helix / total amount of TM (multi-pass) | 20-residue window, threshold mean 1.7 |
| tm_long | long TMD (plasma-membrane TMDs are longer than ER/Golgi ones) | 26-residue window |
| cterm_tm | tail-anchor or GPI-attachment hydrophobic stretch | hydrophobic window ending in the last ~45 residues |
| mts | mitochondrial presequence | Arg/Leu/Ala/Ser-rich and free of Asp/Glu, over residues 1–24 |
| kdel, kkxx | ER retention (C-terminal K/HDEL) and retrieval (KKxx / KxKxx) | fixed to the last 4–5 positions |
| nls, nls_bip, rs | monopartite NLS, bipartite or extended basic stretch, SR-rich domain | max pools |
| zf_max, zf_mean | C2H2 zinc finger C-x2-C-x3-F-x5-L-x2-H-x3-H (very common in human nuclear proteins) | presence and count |
| myr, caax, rabcys, pdz | N-myristoylation (MG…S), CAAX prenylation box, Rab C-terminal Cys pairs, PDZ-binding C-terminus | membrane-association motifs |
| pts1, coil | peroxisomal SKL (counts against cytosol and nucleus); E/K/Q/L-rich coiled-coil stretch | weak terms |

## How the scores are combined
- **Cytoplasm**: high by default. Lowered by any secretory or membrane signal (SP, anchor, TM), by a
  presequence, a zinc finger, high Cys, or nuclear-type composition.
- **Nucleus**: zinc fingers, NLSs, SR domains and basic/disordered composition. Lowered by
  secretory/TM signals and a presequence.
- **Cell membrane**: amount of TM (multi-pass counts most), long TMDs, GPI/tail signal, lipidation motifs,
  PDZ ligand. Lowered by ER-retention motifs.
- **ER**: KDEL and KKxx (strongest), SP, TM, tail anchor. Lowered slightly by long TMDs and PDZ motifs.
- **Mitochondrion**: the presequence. Strongly lowered by a signal peptide, since a hydrophobic SP can look
  presequence-like, and lowered by TM content.
- **Golgi**: an N-terminal signal anchor that is not part of a multi-pass protein, plus Rab-Cys, myristoylation
  and SP terms.

## Why I expect it to work
These are the signals that the cell's own machinery reads (SRP, TOM/TIM, importins, KDEL receptor, COPI).
They were tested only on sequences I wrote myself, never on real data. On those, each detector fires where it
should, and each test protein ranks first in the column for its compartment. Composition terms give some
signal when a partial record has lost its true termini.

## Limitations
- Signals that hold within one window (presequence, SP, KDEL) assume that the record's ends are the real
  termini, which is not always true for partial HPA records.
- Proteins that are peripherally associated with Golgi or ER, and the cytoplasm/nucleus overlap seen by
  microscopy, are only weakly separable with these features.
