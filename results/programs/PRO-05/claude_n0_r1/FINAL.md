# Hand-written localisation model: what it does

`weights.py` builds 37 filters. Every one of them encodes a known sorting signal or a known bias in amino-acid
composition. The 6 output rows weight these features by sign and size, chosen from biology. Nothing is fitted.

## Filters (z features)
All signal filters use negative biases and max pooling. Padding positions therefore contribute nothing, and
the duplicated short proteins in both windows do no harm.

Secretory pathway and membranes (scored per residue with a capped, Kyte–Doolittle-like hydrophobicity: charges −1.5, Pro −0.5):
- `sp`: an h-region of 12 residues with about 9 or more strongly apolar ones, starting at residues 1–21. This is the N-terminal signal peptide.
- `tm_max`: the best window of 17 hydrophobic residues anywhere, i.e. a transmembrane helix. The threshold is set above most signal peptides.
- `tm_mean`: the same filter, mean-pooled. It measures how much membrane helix the protein has, so multi-pass proteins score high.
- `tm_nterm`: a TM helix starting in the first 45 residues. This is a type II signal anchor (Golgi glycosyltransferases, P450s).
- `tm_cterm`: a TM helix in the last 37 residues. This is a tail anchor (ER, mitochondrial outer membrane, SNAREs).

Organelle-specific motifs:
- `mts`: a mitochondrial presequence. Over residues 1–27 it scores R, K, L, A and S positive and D and E strongly negative.
- `kdel`: (K/H/R)DEL at the last 4 residues, for ER lumenal retention. `kkxx`: the C-terminal KKXX/KXKXX ER retrieval motif.
- `nls`: monopartite NLS. `bipnls`: bipartite NLS. `zf`: C2H2 zinc finger (C-x2-C-x3-F-x5-L-x2-H-x3-H). `homeo`: the homeodomain WFxNxR. `lzip`: a 5-heptad leucine zipper.
- `caax`: C-terminal prenylation box. `pdz`: C-terminal PDZ-binding S/T-x-Φ. `myr`: N-myristoylation MGxxxS/T. All three point to the cell membrane.
- `pts1`: the peroxisomal SKL-like C-terminus. It is a weak negative for all six compartments.

Composition: there are 20 width-1, mean-pooled filters, one per amino acid. Each class has a composition
preference vector from the literature:
- Nucleus: rich in K, R, S, P and Q, poor in C and aromatic residues.
- Membranes: rich in apolar residues and C, poor in D, E and K.
- Mitochondrion: rich in A, R and G, poor in S, P and Q.

Each vector is centred so that a protein with background human composition gets a contribution of 0. This
matters because padded positions might dilute mean pooling for short proteins.

## Output weights (V)
- **Cytoplasm**: penalised by every secretory, membrane, presequence and specific-nuclear (zinc finger,
  homeodomain) signal, plus mild composition terms. In practice it ranks "soluble, no targeting signal" proteins
  first.
- **Nucleus**: NLS, zinc finger, homeodomain and basic/S/P/Q composition count for it; signal peptide and TM count against it.
- **Cell membrane**: multi-pass TM is the strongest term. TM, CAAX, myristoylation and PDZ motifs add to it.
- **ER**: KDEL is the strongest term, followed by a tail anchor and then signal peptide, TM and N-terminal TM.
- **Mitochondrion**: the presequence is the main term. Signal peptide and multi-pass TM count against it, since
  hydrophobic signal peptides also lack acidic residues.
- **Golgi**: the N-terminal signal anchor is the main term. Signal peptide, TM, tail anchor and myristoylation add to it.

`b` is roughly each compartment's log base rate. It does not affect AUPRC.

## Why I expect it to work, and its limits
- These are the same signals that sorting predictors such as SignalP, TargetP, TMHMM and NLS predictors rely
  on. Each one picks out a high-precision subset of its compartment, which is what lifts AUPRC above the base
  rate.
- Composition terms separate nuclear from cytoplasmic and membrane proteins for the large majority of proteins
  that carry no clear motif.

Limits:
- Partial HPA records can lose the N-terminus, which hides the signal peptide, presequence and signal anchor.
- A linear model cannot combine "signal peptide AND C-terminal TM", which would mark GPI-anchored proteins.
- Secreted proteins can rank too high for ER and Golgi.
- Cytoplasm and Golgi peripheral proteins have weak sequence signals.

## How it was checked
- `python3 check.py` passes.
- `probe.py` (run with `python3 run.py probe.py`) runs my own forward pass on hand-made sequences: a signal
  peptide, SP+KDEL, type I, type II, tail anchor, 7TM, a presequence, a zinc-finger protein and an NLS protein.
  Within each compartment's score, the matching examples ranked above background and unrelated examples. For
  example, the type II Golgi example has the highest Golgi score. Its raw ER score is higher still, but only
  ranking within a compartment is scored. I used this only to catch scale errors (for example, I
  raised the weight on mean-pooled TM after seeing how small it was). No weights were fitted, and the model was
  never scored on real data.
