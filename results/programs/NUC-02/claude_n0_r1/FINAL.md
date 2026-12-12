# Hand-written splice acceptor detector

## What the model does
- **One position weight matrix (PWM), width 31.** It covers intron positions -28..-1 and exon positions +1..+3 of the
  human 3' splice site consensus `(Y)n N C A G | G`. Each weight is log2(expected frequency / genomic background).
  Background is A/T 0.29, C/G 0.21. The frequencies were written by hand from the consensus:
  - a polypyrimidine tract, strongest from -14 to -5 (about 48% T and 33% C, with A and G depleted). Depleted A and G
    also reflects the AG exclusion zone just upstream of the real AG.
  - -3 is C much more often than T, and T more often than A or G.
  - the AG at -2/-1 is close to invariant, so a mismatch costs -6 bits.
  - +1 has a weak G preference.
- **Both strands.** The data puts minus-strand genes in reverse complement, so the model has a second copy of the PWM
  that is reverse-complemented (rows and columns flipped, i.e. CTG followed by purines).
- **Four ReLU filters, all max-pooled** (bias 0, so only hits with positive log-odds count):
  - plus PWM and reverse-complement PWM, each in a **tight** window: the AG/CT dinucleotide must lie at positions
    296–303 (the boundary is at the centre).
  - the same two PWMs in a **wider** window, dinucleotide at 285–315. This covers a possible offset in how the data
    defines the centre.
- **Score** = tight_plus + tight_minus + 0.5·(wide_plus + wide_minus) − 8. The tight window gets more weight because
  positive windows are said to be centred on the site. The −8 offset only sets the accuracy cut-off; it has no effect
  on AUROC.

## Why I expect it to work
Real acceptors almost always have an AG at the boundary, and most have a strong pyrimidine tract just before it. Windows
not centred on an acceptor will usually have no AG at the exact centre (an AG turns up at about 7% of positions). When
they do have one, it rarely comes with a good tract and a C/T at -3. So the best PWM hit in the small central window
should separate the classes well.

## Testing
I only tested on synthetic sequences: random background as negatives, and sites sampled from my own PWM planted at the
centre as positives. The synthetic AUC was about 0.98. That number is optimistic because the positives come from the
same PWM the model scores with. Expected weak points on real data:
- weak acceptors with short or purine-interrupted tracts
- negatives that happen to contain an acceptor-like AG at the centre (for example from intronic, T-rich sequence)
- any centring offset larger than about ±15 bp
