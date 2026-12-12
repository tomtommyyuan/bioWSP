# Hand-written disorder model

`weights.py` builds 9 filters. Every weight was set by hand and nothing was fitted. The disorder score is
`0.5·v·z − (−0.5·v·z)`, which equals `v·z`, a linear sum of the features below. Positive weights push towards disordered.

| # | Feature | Filter | Weight |
|---|---------|--------|--------|
| 1–3 | TOP-IDP disorder propensity (Campen et al. 2008; Cys moved towards order, −0.20) | width 1, bias +1 (so the relu stays linear), mean-pooled over 15 / 41 / 65 residues | +1.5 / +2.0 / +1.5 |
| 4 | Mean Kyte-Doolittle hydropathy, scaled to 0–1 | width 1, mean pool 41 | −11 |
| 5–6 | Net charge over 31 residues, split into positive and negative parts (together this is \|net charge\|) | width 31, K/R = +1/31, D/E = −1/31 (and the negated filter), mean pool 15 | +4 each |
| 7 | Strongly disorder-promoting composition: mean TOP-IDP over 21 residues above 0.25 | width 21, bias −0.25, mean pool 21 | +3 |
| 8 | Hydrophobic cluster: at least about 5 of 9 residues are I/L/V/F/W/Y/M, anywhere within ±15 residues | width 9, bias −0.45, max pool 31 | −3 |
| 9 | Chain terminus: the fraction of a 31-residue window that lies outside the protein | all weights −1/31, bias +1, mean pool 41 | +1.5 |

## Why I expect it to work
- **Composition is the main known signal.** Disordered regions are rich in P, E, S, Q, K and G and poor in W, F, Y, I,
  L, V, M and C. TOP-IDP is a published scale built for this, and it is the backbone of the model. Smoothing it at three
  window sizes captures both short loops and long disordered regions.
- **Charge and hydropathy.** Features 4–6 follow Uversky's rule: low mean hydropathy combined with high |net charge|
  means disordered. Their weights roughly keep the rule's 2.785 : 1 ratio between hydropathy and charge.
- **Nonlinear parts.** Feature 8 detects hydrophobic clusters, which mark folded cores, so it pulls down the score of
  nearby residues. Feature 7 adds extra weight to strongly biased, low-complexity stretches.
- **Termini.** Tails at the ends of a chain are often disordered in DisProt and often unresolved in PDB structures.
  Feature 9 adds a modest boost there.

## Sanity checks (on sequences I wrote out from memory; these are not the task data)
- Human p53: treating residues 1–93 and 293–393 as disordered gives a single-protein AUROC of 0.92. The DNA-binding
  domain and the tetramerization domain score low.
- Folded proteins score below the disordered tails of p53 and α-synuclein: ubiquitin averages +0.9 and lysozyme +0.3.
  The disordered tails score +3 to +4.5. α-synuclein's amphipathic N-terminal region scores low, as it does with most
  composition-based predictors.
- `python3 check.py` passes.

## Limitations
- Short binding motifs (MoRFs) that are disordered but look ordered by composition will be missed.
- Charged coiled coils and very basic folded domains may be over-called as disordered.
