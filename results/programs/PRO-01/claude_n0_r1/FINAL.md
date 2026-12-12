# Hand-written signal-peptide detector

`weights.py` builds 9 filters. Every weight was set by hand from the known layout of Sec/SPI signal peptides
(n-region, h-region, c-region, the -3/-1 rule). Only row 1 of `V` is non-zero, so the score is a weighted sum of
the filter outputs.

| # | filter | pool / range | V | why |
|---|--------|--------------|---|-----|
| 1 | 8-residue hydrophobicity window, bias -3.6 | max, starts 1–24 | +1.0 | the h-region core: a run of apolar residues with no charges |
| 2 | 12-residue hydrophobicity window, bias -4.8 | max, starts 1–22 | +0.6 | longer h-regions |
| 3 | 7-residue hydrophobicity window | max, starts 2–11 | +0.6 | the h-region starts early in an SP (n-region is short) |
| 4 | mean hydrophobicity of residues 1–28 (kept linear) | mean | +2.0 | a graded, softer version of 1–3 |
| 5 | D/E fraction in residues 1–22 | mean | −6.0 | n- and h-regions almost never contain acidic residues; cytosolic N-termini often do |
| 6 | K/R fraction in residues 1–5 | mean | +0.8 | positive n-region |
| 7 | 13-wide cleavage-site motif: 7 apolar residues, 2 c-region residues, then −3 (A,V,S,T,C,G), −2 (no P), −1 (A ≫ G,S,C > T), +1 (no P) | max, cleavage after residue 13–45 | +0.6 | the −3/−1 rule at the end of the h-region, matching SP lengths of 14–46 |
| 8 | 20-residue hydrophobic stretch starting at residue ≥ 8, bias -10 | max | −0.6 | TM helices and signal anchors are longer than h-regions and come after a cytosolic tail |
| 9 | R fraction in residues 1–20 | mean | −2.0 | mitochondrial transit peptides are rich in Arg and have no continuous apolar stretch |

The hydrophobicity scale is roughly Kyte–Doolittle/GES-like (L, I = 1; V, F = 0.9; A, C, M, W = 0.6–0.7; G, S, T ≈ 0; P = −1),
with charged residues set to −2, so that one charge breaks a window.

## Why I expect it to work
The main signal, a short charge-free hydrophobic stretch in the first ~30 residues, is conserved across all
secretory proteins even when there is no sequence homology. That matters here because the test set is not
homologous to the training data. Most negatives are cytosolic, nuclear or mitochondrial proteins with no such
stretch, and filters 1–5 separate those clearly. The hardest negatives are membrane proteins whose first
transmembrane helix (or signal anchor) sits near the N-terminus. Filters 8 and 3 handle these, using length and
position, along with the missing cleavage-site motif. This only partly works: a type II signal anchor still
scores between the two groups.

## Sanity check (hand-picked sequences, not data, and nothing fitted to them)
`try_seqs.py` (run with `python3 run.py try_seqs.py`) scores the first 70 residues of a few proteins I wrote
down from memory. With the final weights, eight secreted proteins (insulin, albumin, lysozyme, IL-2, growth
hormone, β2-microglobulin, transferrin, collagen α1(I)) scored +2.5 to +5.2. Six cytosolic, nuclear and
mitochondrial proteins (actin, GAPDH, histone H3, ubiquitin, the mitochondrial enzyme OTC, transferrin receptor)
scored −5.7 to −4.3. Rhodopsin scored −5.9. The B4GALT1 signal anchor scored −1.3. The bias `b[1] = -9` puts the
decision threshold at 0 between these groups. Only the threshold depends on `b`; AUROC does not.
These few sequences show the filters behave as intended. They say nothing reliable about performance on the
hidden test set.
