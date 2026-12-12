# Task: hand-write a classifier for the body site of a human microbiome sample (shotgun metagenomics)

Write, by hand, the weights of a small model that tells from which of 5 body sites a human microbiome sample was
taken, given the sample's species-level microbiome profile. The model is never trained: you set every weight yourself,
from what you know about the human microbiome.

## Data (you never see it)
- 22,541 samples of 14,820 people from 93 studies, sequenced with shotgun metagenomics and profiled uniformly
  with MetaPhlAn3 by the curatedMetagenomicData package (version 3.20.0; Pasolli et al. 2017): every sample of the
  package with a species profile, except the 8 human milk samples and 35 samples that
  repeat another sample's sequencing run. Many people gave several samples (over time or from several body sites).
- A sample's label is its body site in the package's manually curated sample metadata. Classes, in the order of
  `classes.txt`:
  0 `stool`: stool (feces); 923 of the stool samples are rectal swabs
  1 `oralcavity`: oral cavity (for example tongue, dental plaque, buccal mucosa)
  2 `skin`: skin (for example ears, elbows, the crease behind the ear, chest)
  3 `vagina`: vagina
  4 `nasalcavity`: nasal cavity (anterior nares)
- Input: a vector `x` of 2,077 numbers per sample, in the order of `features.txt`:
  - `x[0]` to `x[2074]`: one per species, `x = log10(a + 0.00001)`, where `a` is the species' relative abundance as
    a fraction of the sample's species-level profile (the 2,075 fractions of a sample sum to 1). A species that was
    not detected has `x = -5`. A sample has roughly 22 to 118 detected species (median about 82).
  - The species are named by their MetaPhlAn3 lineage, as in the package's default row names: kingdom `k__`, phylum
    `p__`, class `c__`, order `o__`, family `f__`, genus `g__` and species `s__`, joined by `|`. The first one is
    `k__Archaea|p__Euryarchaeota|c__Methanobacteria|o__Methanobacteriales|f__Methanobacteriaceae|g__Methanobacterium|s__Methanobacterium_formicicum`.
    MetaPhlAn3's taxonomy keeps some older species names (e.g. `s__Bacteroides_vulgatus`, which NCBI Taxonomy now
    calls Phocaeicola vulgatus) and files some species under a placeholder or under another genus than the one in
    their name (e.g. `g__Lachnospiraceae_unclassified|s__Eubacterium_rectale`).
  - `x[2075]` (`shannon_diversity`): the Shannon diversity of the sample's species fractions, `-sum(a * ln(a))` over
    the detected species.
  - `x[2076]` (`observed_species`): the number of detected species.
- The hidden test set has 8,994 samples: stool 8,272, oralcavity 385, skin 241, vagina 55, nasalcavity 41.
  All samples of one person are in the same set, so no person in the test set is in the dev set.
{{#dev}}
- A dev set of 4,658 samples of other people (stool 4,439, oralcavity 138, skin 53, vagina 10, nasalcavity 18),
  disjoint from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (5, 2077), `b`: shape (5,).
- Optional hidden layer: `W1`: (H, 2077), `b1`: (H,), `W2`: (5, H), with 1 <= H <= 64. Leave these three keys out
  for a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so species can be looked up by name, for
example `idx = {f.split("|")[-1]: i for i, f in enumerate(features)}`.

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

## Goal
Maximize the macro-averaged F1 score over the 5 classes on the hidden test set. The scores reported are macro-F1,
accuracy, recall and precision per class, and the confusion matrix.
