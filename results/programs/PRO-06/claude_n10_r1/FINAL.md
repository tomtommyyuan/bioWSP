# Hand-written secondary-structure model (Q3, single sequence)

No training or fitting: every number in `weights.py` was written from general knowledge
of protein structure. The dev set was used only for 9 whole-model checks.

## What the model does (10 filters)

1. **Three GOR-style information filters (width 17, ±8 residues), one per class.**
   The weight for amino acid `a` at offset `j` is `scale_k * exp(-|j|/d_k) * ln(P(k|a)/P(k))`.
   `P(k|a)` comes from approximate per-residue helix/strand fractions I recall from DSSP
   statistics: A, L, E, M, Q, K, R favour helix; V, I, Y, F, W, T, C favour strand; G, P, N, D, S
   favour coil. The decay lengths are 5 (helix: long segments), 3 (strand: short segments) and
   3.5 (coil). A bias of +40 keeps the relu linear, and the matching −40 sits in `b`, together
   with the log class priors and small decision constants (helix −0.15, strand +0.28).
2. **Position-specific helix terms.** Proline has no backbone NH, so it can only sit in the
   first turn of a helix. A proline 1–4 residues *after* t therefore counts strongly against
   t being helix, while one just *before* t costs almost nothing. N-cap residues (S/T/D/N)
   just before t add a little helix score; just after t they take a little away.
3. **Chain-end detector:** counts the missing positions in a 7-window, which adds to coil
   near the termini.
4. **Amphipathic-helix moment:** four phase-shifted filters, each `hydrophobicity * cos(100°·j + φ)`
   over 11 residues, thresholded and summed. This approximates the hydrophobic moment at
   the α-helix period (Eisenberg scale). It adds to helix and slightly lowers strand.
5. **AND-like motif clusters (relu thresholds):** ≥2 turn formers (G/P/N/D/S) within 4
   residues add to coil, and ≥3 β-formers (V/I/Y/F/W/T/C) within 5 residues add to strand.

Why I expect it to work: GOR-type single-sequence methods typically land around 60–64% Q3
with window log-odds alone. Everything else here is structural knowledge that holds across
proteins, and none of it was tuned residue by residue, so dev and test should behave about
the same.

## Dev results (17,527 residues; 9 of the 10 allowed evals used)

| # | change | Q3 |
|---|--------|----|
| 1 | GOR-style log-odds + chain ends | 0.6053 (strand recall only 0.20) |
| 2 | strand offset +0.40, helix −0.10 | 0.5984 (overshoot: too much strand) |
| 3 | offsets (−0.05, +0.15) + helix moment (strand-alternation filter tried locally, dropped) | 0.6166 |
| 4 | offsets (−0.15, +0.28) | 0.6188 |
| 5 | + 65-residue domain-context term | 0.6039 → removed |
| 6 | + proline / N-cap position-specific helix terms | 0.6190 (helix F1 0.601 → 0.609) |
| 7 | wider helix / narrower strand profile | 0.6175 → reverted |
| 8 | + turn-cluster and β-cluster motif filters | 0.6204 |
| 9 | motif weights raised (0.35 → 0.60, 0.30 → 0.45) | **0.6205** (final) |

Final model on dev (eval 9): **Q3 0.6205**, macro-F1 0.582.

| class | recall | precision | F1 |
|-------|--------|-----------|----|
| helix | 0.604 | 0.612 | 0.608 |
| strand | 0.387 | 0.495 | 0.434 |
| coil | 0.741 | 0.667 | 0.702 |

After eval 9, I removed filters whose output weight was zero (the strand-alternation and
domain-context filters, both switched off). Locally the predictions are identical: the same
`check.py` output and the same prediction fingerprint in `mytest.py`. So the dev score above
applies to the final `weights.py`.

The weakest point is still strand: about 45% of true strand residues are called coil, which
is the usual limit for predictions from a single sequence with no alignment. Gains after
eval 4 were small (≈0.2 points), so the dev differences between those last versions are
within noise. I expect test Q3 to be around 0.61–0.62.
