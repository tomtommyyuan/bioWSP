# Task: hand-write a model of the fragment-ion intensities of peptide tandem mass spectra

Write, by hand, the weights of one small model that scores a candidate fragment ion of a peptide from 60 descriptors
of the ion and of the bond whose cleavage produces it. The same weights are applied to every candidate ion of a
peptide, and the scores of one peptide are read as its predicted spectrum. The model is never trained: you set every
weight yourself, from what you know about how protonated peptides fragment.

## Data (you never see it)
- ProteomeTools (Zolg et al. 2017; PRIDE PXD004732): synthetic copies of tryptic peptides of human proteins, measured
  by liquid chromatography and tandem mass spectrometry on an Orbitrap Fusion Lumos; the spectra as annotated for
  Prosit (Gessulat et al. 2019). One acquisition condition is used: higher-energy collisional dissociation (HCD) at a
  normalised collision energy of 28, fragment ions read out in the Orbitrap.
- A peptide has 7 to 30 residues and carries no modification except that every cysteine is
  carbamidomethylated.
- One item is one spectrum: a peptide at one precursor charge. Where a peptide and charge were measured several
  times, each ion's intensity is the median over those spectra. Precursor charges in the training spectra:
  1+ 0.1%, 2+ 58.1%, 3+ 34.1%, 4+ 6.9%, 5+ 0.8%, 6+ 0.1%.
- Each spectrum has 174 candidate ions in a fixed order: for fragment length 1 to 29, the y ion and then the b
  ion of that length, each with fragment charge 1, 2 and 3. A y ion of length k is the last k residues of the
  peptide, a b ion of length k the first k.
- Target: the measured intensity of each candidate ion, relative within the spectrum (0 to 1). An ion that was not
  observed has intensity 0 and is scored: 63% of the candidate ions that can exist in the
  training spectra have intensity 0, and their mean intensity is 0.074.
- An ion cannot exist if its fragment would be as long as the peptide or longer, or if it would carry more charges
  than the precursor ion had. Such ions are not scored, and all their descriptors are 0.
- The hidden test set has 4,235 spectra (3,125 peptides of 1,331 protein groups); the training
  set has 12,983 spectra (9,511 peptides of 4,168 groups).
- Peptides are grouped by parent protein: a peptide belongs to every protein of the human reference proteome
  (UniProt) that contains it, and proteins that share a peptide form one group. No group of the hidden test set
  occurs in the training set or in the dev set.
{{#dev}}
- A dev set of 10,150 spectra (7,364 peptides of 1,378 other protein groups) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- An array of shape (174, 60) per spectrum: one row of 60 numbers for each candidate ion, in the order of
  `features.txt`, computed from the peptide's sequence, the precursor charge and the definition of the ion alone, and
  given unscaled. The cleaved bond of an ion is the bond between its fragment and the rest of the peptide.

| feature | meaning | unit | typical range (1st to 99th percentile of the candidate ions that can exist in the training spectra) |
|---|---|---|---|
| ion_is_b | 1 for a b ion: the fragment is the N-terminal part of the peptide | 0 or 1 | 0 or 1; 1 in 50.0% |
| ion_is_y | 1 for a y ion: the fragment is the C-terminal part of the peptide | 0 or 1 | 0 or 1; 1 in 50.0% |
| frag_charge_is_1 | 1 if the fragment ion carries one charge | 0 or 1 | 0 or 1; 1 in 40.1% |
| frag_charge_is_2 | 1 if the fragment ion carries two charges | 0 or 1 | 0 or 1; 1 in 40.1% |
| frag_charge_is_3 | 1 if the fragment ion carries three charges | 0 or 1 | 0 or 1; 1 in 19.8% |
| precursor_charge | measured charge of the precursor ion that was fragmented | elementary charges | 2 to 5 |
| peptide_length | number of residues of the peptide | count | 7 to 29 |
| frag_length | number of residues in the fragment | count | 1 to 23 |
| frag_rel_length | frag_length / peptide_length | 0 to 1 | 0.05 to 0.95 |
| frag_mz | mass-to-charge ratio of the fragment ion: b, (residue masses + c x 1.007276) / c; y, (residue masses + 18.010565 + c x 1.007276) / c, c the fragment charge | Da per charge | 49.53 to 2190 |
| nside_A | 1 if the residue on the N-terminal side of the cleaved bond is alanine | 0 or 1 | 0 or 1; 1 in 7.8% |
| nside_C | 1 if the residue on the N-terminal side of the cleaved bond is cysteine | 0 or 1 | 0 or 1; 1 in 1.9% |
| nside_D | 1 if the residue on the N-terminal side of the cleaved bond is aspartate | 0 or 1 | 0 or 1; 1 in 5.7% |
| nside_E | 1 if the residue on the N-terminal side of the cleaved bond is glutamate | 0 or 1 | 0 or 1; 1 in 8.5% |
| nside_F | 1 if the residue on the N-terminal side of the cleaved bond is phenylalanine | 0 or 1 | 0 or 1; 1 in 3.8% |
| nside_G | 1 if the residue on the N-terminal side of the cleaved bond is glycine | 0 or 1 | 0 or 1; 1 in 6.9% |
| nside_H | 1 if the residue on the N-terminal side of the cleaved bond is histidine | 0 or 1 | 0 or 1; 1 in 3.4% |
| nside_I | 1 if the residue on the N-terminal side of the cleaved bond is isoleucine | 0 or 1 | 0 or 1; 1 in 4.5% |
| nside_K | 1 if the residue on the N-terminal side of the cleaved bond is lysine | 0 or 1 | 0 or 1; 1 in 2.3% |
| nside_L | 1 if the residue on the N-terminal side of the cleaved bond is leucine | 0 or 1 | 0 or 1; 1 in 11.0% |
| nside_M | 1 if the residue on the N-terminal side of the cleaved bond is methionine | 0 or 1 | 0 or 1; 1 in 1.4% |
| nside_N | 1 if the residue on the N-terminal side of the cleaved bond is asparagine | 0 or 1 | 0 or 1; 1 in 3.7% |
| nside_P | 1 if the residue on the N-terminal side of the cleaved bond is proline | 0 or 1 | 0 or 1; 1 in 7.5% |
| nside_Q | 1 if the residue on the N-terminal side of the cleaved bond is glutamine | 0 or 1 | 0 or 1; 1 in 5.4% |
| nside_R | 1 if the residue on the N-terminal side of the cleaved bond is arginine | 0 or 1 | 0 or 1; 1 in 2.1% |
| nside_S | 1 if the residue on the N-terminal side of the cleaved bond is serine | 0 or 1 | 0 or 1; 1 in 8.6% |
| nside_T | 1 if the residue on the N-terminal side of the cleaved bond is threonine | 0 or 1 | 0 or 1; 1 in 5.5% |
| nside_V | 1 if the residue on the N-terminal side of the cleaved bond is valine | 0 or 1 | 0 or 1; 1 in 6.2% |
| nside_W | 1 if the residue on the N-terminal side of the cleaved bond is tryptophan | 0 or 1 | 0 or 1; 1 in 1.1% |
| nside_Y | 1 if the residue on the N-terminal side of the cleaved bond is tyrosine | 0 or 1 | 0 or 1; 1 in 2.8% |
| cside_A | 1 if the residue on the C-terminal side of the cleaved bond is alanine | 0 or 1 | 0 or 1; 1 in 7.1% |
| cside_C | 1 if the residue on the C-terminal side of the cleaved bond is cysteine | 0 or 1 | 0 or 1; 1 in 1.8% |
| cside_D | 1 if the residue on the C-terminal side of the cleaved bond is aspartate | 0 or 1 | 0 or 1; 1 in 5.2% |
| cside_E | 1 if the residue on the C-terminal side of the cleaved bond is glutamate | 0 or 1 | 0 or 1; 1 in 7.9% |
| cside_F | 1 if the residue on the C-terminal side of the cleaved bond is phenylalanine | 0 or 1 | 0 or 1; 1 in 3.5% |
| cside_G | 1 if the residue on the C-terminal side of the cleaved bond is glycine | 0 or 1 | 0 or 1; 1 in 6.4% |
| cside_H | 1 if the residue on the C-terminal side of the cleaved bond is histidine | 0 or 1 | 0 or 1; 1 in 3.2% |
| cside_I | 1 if the residue on the C-terminal side of the cleaved bond is isoleucine | 0 or 1 | 0 or 1; 1 in 4.0% |
| cside_K | 1 if the residue on the C-terminal side of the cleaved bond is lysine | 0 or 1 | 0 or 1; 1 in 5.6% |
| cside_L | 1 if the residue on the C-terminal side of the cleaved bond is leucine | 0 or 1 | 0 or 1; 1 in 10.1% |
| cside_M | 1 if the residue on the C-terminal side of the cleaved bond is methionine | 0 or 1 | 0 or 1; 1 in 1.2% |
| cside_N | 1 if the residue on the C-terminal side of the cleaved bond is asparagine | 0 or 1 | 0 or 1; 1 in 3.4% |
| cside_P | 1 if the residue on the C-terminal side of the cleaved bond is proline | 0 or 1 | 0 or 1; 1 in 7.2% |
| cside_Q | 1 if the residue on the C-terminal side of the cleaved bond is glutamine | 0 or 1 | 0 or 1; 1 in 5.1% |
| cside_R | 1 if the residue on the C-terminal side of the cleaved bond is arginine | 0 or 1 | 0 or 1; 1 in 5.7% |
| cside_S | 1 if the residue on the C-terminal side of the cleaved bond is serine | 0 or 1 | 0 or 1; 1 in 8.1% |
| cside_T | 1 if the residue on the C-terminal side of the cleaved bond is threonine | 0 or 1 | 0 or 1; 1 in 5.1% |
| cside_V | 1 if the residue on the C-terminal side of the cleaved bond is valine | 0 or 1 | 0 or 1; 1 in 5.7% |
| cside_W | 1 if the residue on the C-terminal side of the cleaved bond is tryptophan | 0 or 1 | 0 or 1; 1 in 1.1% |
| cside_Y | 1 if the residue on the C-terminal side of the cleaved bond is tyrosine | 0 or 1 | 0 or 1; 1 in 2.5% |
| frag_n_R | arginine residues in the fragment | count | 0 to 2 |
| frag_n_K | lysine residues in the fragment | count | 0 to 2 |
| frag_n_H | histidine residues in the fragment | count | 0 to 2 |
| rest_n_R | arginine residues in the rest of the peptide, on the other side of the bond | count | 0 to 2 |
| rest_n_K | lysine residues in the rest of the peptide, on the other side of the bond | count | 0 to 2 |
| rest_n_H | histidine residues in the rest of the peptide, on the other side of the bond | count | 0 to 2 |
| frag_n_acidic | acidic residues, D + E, in the fragment | count | 0 to 5 |
| rest_n_acidic | acidic residues, D + E, in the rest of the peptide | count | 0 to 5 |
| cterm_is_K | 1 if the peptide's C-terminal residue is lysine | 0 or 1 | 0 or 1; 1 in 46.6% |
| cterm_is_R | 1 if the peptide's C-terminal residue is arginine | 0 or 1 | 0 or 1; 1 in 51.2% |

## The model
    intensity = W0 @ x + b + W2 @ relu(W1 @ x + b1)        for every candidate ion x of a spectrum
- `W0`: shape (1, 60), `b`: shape (1,). The output is a single number per ion; an output below zero counts as zero.
- Optional hidden layer: `W1`: (H, 60), `b1`: (H,), `W2`: (1, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.
- The weights are the same for every ion of every spectrum: nothing is set per ion type or per position except
  through the descriptors.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` is the list in `features.txt`, so inputs can be looked up by name, for example
`idx = {f: i for i, f in enumerate(features)}`; `classes` holds the one name of the output.

## Goal
Maximize the mean spectrum cosine on the hidden test set: for each spectrum, the cosine between the predicted and the
measured intensities over the ions that can exist, predictions below zero counted as zero; then the mean over the
spectra. Only the pattern within a spectrum matters, not its scale. A model that predicts the same positive number
for every ion scores 0.392 on the training spectra, and a model whose predictions are all zero or
below scores 0. The scores reported are the mean and the median spectrum cosine and the share of predictions below
zero.

{{^dev}}
There is no feedback in this setting: nothing is scored before the hidden test.

{{/dev}}
## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.
