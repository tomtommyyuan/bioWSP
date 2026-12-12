# Hand-written TATA-less promoter detector — final model

`weights.py` (sha256 `db25a3cd016f…`): 34 hand-set filters, nothing trained. The score is a sum
of evidence terms in "CpG-count units" (one CpG = 1 point), minus a fixed cutoff of 62.

## What the model scores
1. **CpG islands.** CpG count over the whole window (+1 per CpG), plus +0.5 per CpG in positions
   0–109, the TSS-proximal part (TSS at position 49 on the plus strand, 10 on the minus strand).
   Most TATA-less promoters lie in CpG islands. The rest of the genome has few CpGs because
   methylated CpGs mutate away over time.
2. **GC content.** +0.35 per G/C over the window, plus +0.10 per G/C in positions 0–109.
   Promoters are about 60–65% GC; the genome average is about 41%.
3. **Promoter motifs, counted on both strands:**
   - Sp1 GC-box GGGCGG
   - NRF1 GCGCANGCGC
   - ETS CCGGAAG
   - CRE TGACGTCA and the half-site TGACGY
   - YY1 AANATGGCG
   - NF-Y CCAAT (positions 0–199 only)
   - E-box CACGTG
   - G-runs GGGG/CCCC near the TSS
4. **Strand skew.** Over positions 49–299: +0.2 per (G − C) and +0.1 per (T − A).
   - The sense strand has extra G and T downstream of a TSS. Upstream the excess flips because of
     divergent (antisense) transcription.
   - Plus-strand windows read the downstream sense strand there.
   - Minus-strand windows read the upstream antisense strand there.
   - Both cases therefore show forward-strand G>C. This is the one strand-specific signal that
     works for both window types.
5. **Initiator (BBCA+1BW).** A position-specific weight matrix at the annotated TSS: positions
   47–51 for plus-strand windows and its reverse complement at positions 8–12 for minus-strand
   windows.
6. **Penalties:**
   - Alu repeats, the main GC-rich, CpG-containing non-promoter sequence: four CpG-free 18–19-mers
     from the Alu consensus, each allowing up to 3 mismatches, scored on both strands.
   - Poly-A/poly-T runs (8 bp).
   - AT-only runs (12 bp).

Constant terms from the always-on linear filters (skew and Inr) are subtracted inside the bias, so
the cutoff stays in the same units.

## Dev results (4,000 windows; 8 of 10 evals used)
| eval | model | AUROC | acc | sens | spec | pred+ |
|---|---|---|---|---|---|---|
| 1 | CpG + GC (0.1) + motifs, cutoff badly set | 0.9099 | 0.514 | 0.998 | 0.032 | 98% |
| 2 | diagnostic: GC content only | 0.9026 | 0.827 | 0.719 | 0.935 | 39% |
| 3 | diagnostic: CpG count only | 0.8913 | 0.815 | 0.655 | 0.974 | 34% |
| 4 | + GC weight 0.25, TSS-proximal weighting, Alu penalty | 0.9199 | 0.849 | 0.755 | 0.942 | 41% |
| 5 | + GC weight 0.35, G-runs, stronger Alu penalty | 0.9202 | 0.851 | 0.842 | 0.860 | 49% |
| **6** | **+ strand skew and initiator weight matrix (final)** | **0.9275** | **0.861** | **0.850** | **0.872** | **49%** |
| 7 | skew weights doubled + positions 0–9 term | 0.9208 | 0.847 | 0.848 | 0.846 | 50% |
| 8 | skew G–C only (no T–A) | 0.9275 | 0.857 | 0.848 | 0.866 | 49% |

The final `weights.py` is exactly the model from eval 6 (same hash). I expect a test AUROC of about
0.92–0.93. The model is built mostly on CpG and GC composition, which works on any chromosome, and
I only made a few coarse changes based on dev results.

The remaining errors are mostly promoters outside CpG islands. Without the island signal they look
like ordinary genomic DNA to a one-layer linear-pooling model.
