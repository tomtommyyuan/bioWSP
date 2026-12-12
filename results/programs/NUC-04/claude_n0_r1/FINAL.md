# Hand-written TATA-box promoter detector

`weights.py` builds a 6-filter, one-layer CNN. Every weight is set by hand from prior knowledge. Nothing was trained or fitted.

## Filters
1. **TATA box, plus strand** (11 bp, max-pool, starts 12–25). This is a log2-odds matrix (genomic background A/T 0.30, C/G 0.20) for the TBP site `S TATAWAWR SS`. I wrote it from the Bucher/EPD/JASPAR TBP consensus. When the promoter is on the plus strand the TSS is at index 49, so the core T at −36…−23 sits at index 13–26. The bias is −50% of the best possible score, so only reasonably good TATA matches fire. Example scores: TATAAAAG gives +6.1 bits and TATATAAG gives +5.4.
2. **TATA box, minus strand**. This is the same matrix reverse-complemented, max-pooled over starts 24–37. When the promoter is on the minus strand the TSS is at index 10 and upstream position −u lies at index 10+u, so the reversed TATA falls around index 33–46.
3. **GC fraction**. A width-1 filter on C+G, mean-pooled over the whole window. Promoter windows, including the 5′UTR/first exon or the proximal upstream region, are more GC-rich than average genomic DNA (about 41% GC).
4. **CpG frequency**. A width-2 `CG` detector (bias −1), mean-pooled. CpG is strongly depleted across the genome but much less so near promoters.
5–6. **Initiator (YYANWYY)** at the TSS on each strand (plus: A(+1) at index 49; minus: reverse complement around index 10). These are max-pooled within ±3 bp and given a small weight.

## Read-out
score = 1.0·(TATA+) + 1.0·(TATA−) + 30·GC + 60·CpG + 0.3·(Inr+ + Inr−) + intercept.

The TATA terms are in bits above threshold. With the GC and CpG weights, a 10-point GC difference is worth about 3 units and a 0.03 CpG frequency difference about 1.8 units. The intercept sits midway between a typical background window and a typical TATA promoter, so `score > 0` means "promoter". The logits are ±score/2.

## Why I expect it to work
- Every positive window holds an EPD-annotated TATA box at a fixed place: about 30 bp upstream of a TSS that is at index 49 (plus strand) or index 10 (minus strand). The two position-restricted TATA filters target exactly this. A random genomic window rarely has a strong TATA match in those 14-position slots: about 2–3% per slot on random sequence at 36–46% GC.
- GC and CpG content add a second, independent signal for the TATA promoters whose motif scores weakly.

## Tests and caveats
- `python3 check.py` passes.
- On my own synthetic data (random sequence at 36–46% GC against random sequence at 42–58% GC with a TATA variant planted at the expected place), the model reached AUROC 0.93 and accuracy 0.83. This only checks the wiring and the threshold, because the synthetic positives were built to match the model's own assumptions. It says nothing reliable about real data.
- Real negatives include AT-rich repeats, which may fire the TATA filters more often than random sequence does. Real TATA promoters are also less GC/CpG-rich than CpG-island promoters. So the accuracy at the 0 threshold may be off, but the ranking (AUROC) should be more robust than the cutoff.
