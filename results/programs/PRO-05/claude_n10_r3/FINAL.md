# Hand-written subcellular localisation model: final notes

## What the model does
`weights.py` builds 35 hand-set filters. Each one detects a known sorting signal or measures a
composition, and a hand-set linear read-out (`V`, `b`) combines them into 6 independent scores.
Nothing was trained.

**Secretory pathway / membranes** (Kyte-Doolittle hydropathy filters, threshold mean > 1.6 for TMs)
- `SP`: a 10-residue hydrophobic h-region starting within the first ~24 residues (signal peptide).
- `TM` (19 residues, max), `TMmean` (mean over the sequence, a proxy for multi-pass), `TM15` and
  `TM23` (short or long TM: Golgi and ER TMs are shorter than plasma-membrane ones).
- `TM_N0` (TM starting within residues 0-5: P450-type ER signal anchor), `TM_N` (TM starting at
  8-45: type II signal anchor, as in Golgi glycosyltransferases), `TM_C` (C-terminal tail anchor or GPI signal).
- `Nglyc`: density of N-x-S/T sequons (lumenal or extracellular domains).
- C-terminal motifs: `KDEL`/HDEL (ER lumen retention), `KKXX`/KxKxx (ER membrane retrieval),
  `CAAX` (prenylation, plasma membrane), Rab-type `CC`/`CXC`, `PTS1` (peroxisome, counted against
  cytoplasm/nucleus). N-terminal `Myr` (MG...S/T myristoylation, plasma membrane).

**Mitochondria**: `MTS` (Arg-rich, acid-free residues 2-26), `AMPH` (amphipathic helix with a
hydrophobic face and an Arg face at a 100° period), `Nacid`/`Nbasic` counts in the first 30
residues, plus composition (A/G and hydrophobic up; S/P/Q and C down) and a preference for short proteins.

**Nucleus**: basic NLS cluster (≥5 of 6 K/R), density of basic clusters, C2H2 zinc-finger linker
(HTGEKPY) and finger core (C-x2-C…H-x3-H), coiled-coil content, light K/R/S/P/Q composition. A strong
nuclear signal also counts *against* cytoplasm, which helped cytoplasm a lot (0.615 → 0.648).

**Cytoplasm** is mostly scored as "no sorting signal": negative weights on SP, TM, MTS, glycosylation
sequons, basic NLS clusters and zinc fingers; positive weight on coiled coils.

**Golgi**: type II signal anchor, short TM, coiled coil (golgins), Rab C-terminus, sequons.

Composition features are means over a fixed range, so they shrink for proteins under 500 residues.
A "coverage" feature cancels that using average human proteome composition, and an explicit length
preference is then added on top.

## Why I expect it to work
These signals are what the cell's sorting machinery actually reads: SRP and the translocon for
SPs and TMs, TOM/TIM for presequences, importins for NLSs, KDEL receptor and COPI for retention
motifs. Hydrophobicity, Arg-richness and lysine clusters are general physicochemical properties
rather than family-specific sequence, so they should carry over to the low-homology HPA test set.

Caveats for the test set:
- The N-terminal signals (SP, MTS, signal anchors) and C-terminal motifs fail on partial records whose ends
  are not the real termini. The composition, TM and NLS features do not depend on the ends.
- Golgi stays weak (it relies on generic membrane features), and ER remains hard to separate from the
  plasma membrane.

## Dev results (eval_dev.py, all 10 runs used)
| run | macro AUPRC | Cyto | Nuc | PM | ER | Mito | Golgi |
|---|---|---|---|---|---|---|---|
| 1 first model | 0.441 | 0.607 | 0.658 | 0.587 | 0.258 | 0.436 | 0.103 |
| 2 + coiled coil, sequons, TM_N0 | 0.444 | 0.612 | 0.653 | 0.595 | 0.274 | 0.430 | 0.100 |
| 3 | 0.439 | 0.615 | 0.637 | 0.598 | 0.271 | 0.404 | 0.107 |
| 4 | 0.452 | 0.637 | 0.660 | 0.603 | 0.264 | 0.442 | 0.109 |
| 5 | 0.457 | 0.645 | 0.661 | 0.608 | 0.277 | 0.442 | 0.107 |
| 6 | 0.460 | 0.646 | 0.665 | 0.609 | 0.294 | 0.444 | 0.102 |
| 7 | 0.461 | 0.646 | 0.662 | 0.612 | 0.304 | 0.430 | 0.111 |
| 8 | 0.466 | 0.647 | 0.664 | 0.614 | 0.308 | 0.449 | 0.111 |
| 9 | 0.468 | 0.648 | 0.659 | 0.613 | 0.318 | 0.458 | 0.110 |
| **10 final** | **0.4688** | 0.648 | 0.664 | 0.614 | 0.318 | 0.458 | 0.111 |

Final macro AUROC is 0.783. Runs 3-9 each tested one hand-chosen change per compartment. Each score
uses only its own row of `V`, so the compartments could be tested side by side. The final model keeps the
best row for each compartment, and run 10 confirmed the combination. Using dev scores this way means the
final dev number is slightly optimistic. The changes were few, coarse and hand-made, with nothing fitted
by an optimizer.

`test_seqs.py` is a helper I wrote to check feature values on hand-typed example proteins
(insulin, calreticulin, COX4, histone H2B, HRAS, GAPDH, a KRAB-ZNF, ADRB2, ST6GAL1, a P450 and
others) through `run.py`.
