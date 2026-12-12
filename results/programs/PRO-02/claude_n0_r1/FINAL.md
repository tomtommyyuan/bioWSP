# Hand-written disorder model

`weights.py` builds 32 filters. Every weight is a constant taken from published amino-acid scales or from known
facts about disorder. Nothing was fitted. Only row 1 of `V` (disordered) is non-zero. Some filters get a large
bias so that their relu stays linear, and `b` subtracts those shifts back out.

## Features (and why)
1. **TOP-IDP disorder propensity** (Campen et al. 2008). This is the best single amino-acid scale for telling
   order from disorder. It is averaged over 15-, 41- and 65-residue windows. A width-1 filter followed by mean
   pooling gives an exact mean over the residues that exist, so the ends of the chain are not diluted. This is
   the main signal, with total weight 15.
2. **Uversky charge–hydropathy rule.** Disordered regions have low mean hydropathy and a high net charge:
   disordered if 2.785·⟨H⟩ − |⟨R⟩| − 1.151 < 0.
   - Mean hydropathy is the Kyte–Doolittle scale rescaled to 0–1, averaged over 41 residues, with weight −2.785·3.
   - |net charge| over 31 residues is relu(+q) + relu(−q), with weight 3 each. Strongly charged stretches
     (net charge above 0.15 per residue) get an extra boost.
3. **Folded-core signals → ordered.**
   - Dense clusters of hydrophobic residues (ILVFWYMC) within 9 residues, max-pooled over 21 and mean-pooled
     over 41.
   - Density of aromatic residues (W, F, Y).
   - Density of cysteine, since disulfide-rich domains are folded.
4. **Low complexity / compositional bias → disordered.**
   - A single residue that is over-represented within 21 residues: P, S, Q, E, G, K, R, A, N, D, T or H.
   - Mixes typical of disordered low-complexity regions: P/S/T, R/G/S, S/G, E/K, P/E/K and Q/N.
5. **Chain termini → disordered.** A 31-wide all-residue filter counts how many window positions fall off the end
   of the chain. One copy is used as is and one is mean-pooled over 65 residues. This gives a boost that fades
   over roughly the last 50 residues at each end, because the termini of natural proteins are often disordered.

## Why I expect it to work
These features are the classic sequence determinants of disorder, the same ones behind early predictors such as
FoldIndex, IUPred-like composition scores and TOP-IDP. They depend only on composition and physical chemistry,
not on homology, so they should carry over to the non-homologous test proteins.

## Sanity check
I tested it with `test_seqs.py` on sequences I wrote out from memory, not on the task data. Mean scores:

| Protein | Type | Mean score |
|---|---|---|
| Lysozyme | folded | −5.3 |
| Myoglobin | folded | −3.1 |
| Ubiquitin | folded | −2.1 |
| α-synuclein | disordered | −0.9 |
| p53 N-terminus | disordered | +1.1 |
| Tau proline-rich region | disordered | +2.1 |

`check.py` passes.

## Expected weaknesses
- Disorder that comes from function or binding but has an order-like composition will look folded. Examples are
  α-synuclein's amphipathic N-terminus and segments that fold on binding.
- Composition alone may rate long coiled coils or low-complexity regions that are actually resolved in
  structures as disordered.
