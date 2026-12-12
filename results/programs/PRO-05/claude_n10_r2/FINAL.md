# Hand-written subcellular localisation model (6 compartments)

`weights.py` builds 28 hand-set filters plus a hand-set linear read-out `V`, `b`. Nothing was trained. Each
filter detects one known sorting signal or sequence property. Each compartment's score is a weighted sum of
those detectors, with the weights set from biology.

## Filters (what each detects)
| filter | how | used mainly for |
|---|---|---|
| `sp` | mean Kyte-Doolittle hydropathy over 10 residues, max over first ~40 residues: signal-peptide h-region | ER/PM/Golgi up, cytoplasm/nucleus/mito down |
| `anchorN` | 6 residues of basic tail + 16 strongly hydrophobic residues near the N-terminus: type II signal anchor | Golgi (glycosyltransferases) |
| `tm1`, `tm2` | 19-residue hydropathy ≥1.6 (classic TM test), in the first and the second window | PM, ER, Golgi up; cytoplasm/nucleus down |
| `tmcount` | the same TM filter mean-pooled (scaled), a proxy for the number of TM helices | multi-pass PM/ER |
| `longtm` | 25-residue hydrophobic stretch (PM TMs are longer than ER/Golgi ones) | PM up, ER/Golgi down |
| `tailC` | hydrophobic segment ending in the last ~40 residues (tail anchor / GPI) | ER, mito outer membrane |
| `mts`, `mts2` | N-terminal 25 / 16 residues: Arg, Leu, Ala, Ser count positive, Asp/Glu strongly negative: mitochondrial presequence | mitochondrion |
| `mcf` | mitochondrial carrier (SLC25) signature PS00215 | mitochondrion |
| `kdel` | C-terminal KDEL/HDEL/RDEL | ER |
| `kkxx` | C-terminal di-lysine ER retrieval | ER |
| `p450` | cytochrome P450 heme-binding signature PS00086 | ER |
| `caax`, `myr` | C-terminal CAAX prenylation box; N-terminal MG...S/T myristoylation | PM (and Golgi) |
| `pts1` | C-terminal SKL-type peroxisomal signal | down for all (peroxisomal proteins are in none of the 6) |
| `nls` | 7-residue basic cluster | nucleus |
| `znf`, `hox`, `rnp1`, `rs` | C2H2 zinc finger, homeodomain WFxNxR, RRM RNP1, SR repeats | nucleus |
| `kin` | protein-kinase catalytic loop HRDLKPEN | cytoplasm |
| `cc` | 4-heptad coiled-coil detector, mean-pooled | Golgi (golgins), cytoplasm (cytoskeleton) |
| `cpos*`/`cneg*` | composition of the first and last 300 residues: K/R/S/P/Q-rich vs hydrophobic/G/A/D-rich | nucleus vs others |
| `cover` | fraction of positions filled (a length proxy) | nucleus up, mito down |

I checked the filters by hand on sequences I wrote from memory (calreticulin-like, COX4-like, a KRAB zinc
finger, a GPCR, ST6GAL1, KRAS, GAPDH, tropomyosin, a P450, a carrier) with my own copy of the forward pass in
`mytest.py`. This was a sanity check only; nothing was fitted to it.

## Why I expect it to work
Signal peptides, TM helices, mitochondrial presequences, KDEL and the DNA/RNA-binding domains are the
best-documented sequence determinants of localisation. Each one is a short motif or a hydropathy window that
a single conv filter can express. Most of them do not depend on the training-set annotation style, so they
should carry over to the HPA microscopy labels.

Partial test records will lose some N- or C-terminal signals. Because of that, the model does not rely only
on terminal motifs: it also uses internal TMs, internal domains (zinc fingers, homeodomains, carrier and P450
signatures, coiled coils) and composition.

## Dev results (all 10 evaluations used)
| eval | change | macro AUPRC | Cyto | Nuc | PM | ER | Mito | Golgi |
|---|---|---|---|---|---|---|---|---|
| 1 | first model | 0.4129 | .587 | .640 | .609 | .231 | .314 | .096 |
| 2 | softer mito filter, new anchor filter, length | 0.4258 | .605 | .639 | .610 | .229 | .364 | .108 |
| 3 | + homeobox, RRM, kinase, long-TM | 0.4306 | .624 | .647 | .609 | .229 | .364 | .110 |
| 4 | + P450, carrier signature, 16-residue anchor | 0.4358 | .627 | .647 | .609 | .249 | .368 | .114 |
| 5 | composition weight up (worse, reverted) | 0.4286 | .596 | .636 | .609 | .249 | .368 | .114 |
| 6 | + coiled coil | 0.4364 | .630 | .648 | .609 | .249 | .368 | .115 |
| 7 | composition down, Golgi anchor up, other rows changed | 0.4446 | .665 | .656 | .606 | .246 | .367 | .128 |
| 8 | further per-row steps | 0.4485 | .682 | .658 | .609 | .251 | .359 | .131 |
| 9 | further per-row steps | 0.4497 | .665 | .659 | .609 | .255 | .376 | .134 |
| **10 (final)** | cytoplasm row back to its eval-8 setting | **0.4525** | .682 | .659 | .609 | .255 | .376 | .134 |

Final dev score: macro AUPRC **0.4525**, macro AUROC 0.7838.

Each compartment's score is its own row of `V`. From eval 7 on, I changed several rows at once and kept, for
each row, the setting that scored better on dev. That is a small amount of manual selection against the dev
set (about one or two coarse steps on a few hand-chosen weights per row), so the dev score is somewhat
optimistic.

The hidden test set (HPA microscopy, partial records) is labelled differently from dev, so expect test scores
to differ, probably lower for ER and Golgi. Those two compartments remain weak (0.255 and 0.134, against base
rates of about 0.10 and 0.06). Telling apart ER, Golgi and plasma-membrane TM proteins from sequence alone is
the main thing this model does poorly.
