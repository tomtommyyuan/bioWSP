# Final model: a hand-written GOR-style predictor (6 filters)

No weights were fitted. Every constant comes from published knowledge of amino-acid conformational preferences.
`build()` turns those constants into filters using fixed rules.

## What it does
1. **Three windowed log-propensity filters, one per class (linear).** Per-residue propensities
   P(aa | class)/P(aa) are written in from Chou–Fasman, Levitt, Williams and later DSSP-based tables:
   - Helix favours A, E, L, M, Q, K, R; P and G break helices.
   - Strand favours V, I, Y, F, W, T, C.
   - Coil propensity is derived by conservation, so the three classes average to 1 under a background
     composition. This makes G, P, N, D and S coil-favouring.

   Each filter weights log-propensity by an exponential decay over the window, as in GOR information decaying
   with distance:
   - helix: ±8 residues, τ = 5 (helices are long);
   - strand: ±6, τ = 2.8;
   - coil: ±6, τ = 3.

   Each position is centred so that an average residue contributes 0. That way, positions past the chain end and
   non-standard residues act as "no information". A large bias keeps the relu from clipping, so the filters stay
   exactly linear, and `b` cancels the bias. A mean-pool over 3 residues smooths the output.
2. **Position-specific rules in the helix filter:**
   - Pro after residue t (j = +1…+4) is strongly against helix.
   - Pro before t, or at t, is tolerated (Pro is common at helix position N1).
   - N-cap residues S/T/D/N ahead of t count against helix; behind t they count slightly for it.
   - Gly right after t counts against helix (the C′ Gly).
   - In the strand filter, Pro next to t counts against strand. In the coil filter, the residue before a Pro is
     pushed toward coil.
3. **Chain-end detector:** a filter whose weights are the same for every amino acid. It measures how much of a
   ±4 window lies past the end of the chain, and gives coil a bonus near the termini.
4. **Beta alternation detector:** a hydrophobic/polar alternation pattern (i, i±2 against i±1), passed through a
   relu with a threshold and max-pooled over 3 so the phase doesn't matter. It counts for strand.
5. **Amphipathic helix detector:** hydrophobic at i, i+3, i+4, i+7, i+8, i+11 and polar in between, max-pooled
   over 7 to cover all phases. It counts for helix.
6. **Scores:** class score = log prior (31.8 / 21.6 / 46.6 %) + the evidence from the filters, plus +0.25 for
   strand, because single-sequence GOR methods are known to under-predict strand.

## Why I expect it to work
This is the GOR / Chou–Fasman approach, which uses single-sequence windowed propensities. On benchmarks like CB513
it typically reaches about 60–65 % Q3, against 46.6 % for the all-coil baseline. The termini, capping, proline and
periodicity rules add the well-established local signals that a plain propensity sum misses.

## Sanity checks
These used `run.py` on sequences I wrote from memory, with no real data:
- Ubiquitin: Q3 ≈ 0.64 against its known secondary structure.
- Myoglobin: comes out mostly helix with its loops as coil.
- Hen lysozyme: its main helices are found.
- Random sequences of background composition: predicted as about 36 % helix, 18 % strand and 46 % coil.

## Limitations
- There are no evolutionary profiles, so the ceiling is the usual single-sequence limit.
- Strand prediction, which depends on distant pairing partners, will stay the weakest class.
