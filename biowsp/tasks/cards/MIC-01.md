# Task: hand-write a classifier for colorectal cancer from the stool microbiome (shotgun metagenomics)

Write, by hand, the weights of a small model that tells whether a stool sample comes from a person with colorectal
cancer or from a control, given the sample's species-level microbiome profile. The model is never trained: you set
every weight yourself, from what you know about the gut microbiome and colorectal cancer.

## Data (you never see it)
- Stool samples of 1,395 people, one sample per person, from 11 case-control studies of colorectal cancer
  (CRC) in 9 countries, sequenced with shotgun metagenomics and profiled uniformly with MetaPhlAn3 by the
  curatedMetagenomicData package (version 3.20.0; Pasolli et al. 2017).
- A sample's label is its study condition in the package's manually curated sample metadata. Label 1 (`CRC`): the
  person had colorectal cancer. Label 0 (`control`): the person was in the study's control group, without colorectal
  cancer; the control groups include people with other conditions, such as type 2 diabetes or hypertension. The
  other 255 samples of these studies (people with adenomas, after CRC surgery, or without a recorded condition)
  were left out.
- Classes, in the order of `classes.txt`: 0 `control`, 1 `CRC`.
- Input: a vector `x` of 2,077 numbers per sample, in the order of `features.txt`:
  - `x[0]` to `x[2074]`: one per species, `x = log10(a + 0.00001)`, where `a` is the species' relative abundance as
    a fraction of the sample's species-level profile (the 2,075 fractions of a sample sum to 1). A species that was
    not detected has `x = -5`. A sample has roughly 44 to 143 detected species (median about 104).
  - The species are named by their MetaPhlAn3 lineage, as in the package's default row names: kingdom `k__`, phylum
    `p__`, class `c__`, order `o__`, family `f__`, genus `g__` and species `s__`, joined by `|`. The first one is
    `k__Archaea|p__Euryarchaeota|c__Methanobacteria|o__Methanobacteriales|f__Methanobacteriaceae|g__Methanobacterium|s__Methanobacterium_formicicum`.
    MetaPhlAn3's taxonomy keeps some older species names (e.g. `s__Bacteroides_vulgatus`, which NCBI Taxonomy now
    calls Phocaeicola vulgatus) and files some species under a placeholder or under another genus than the one in
    their name (e.g. `g__Lachnospiraceae_unclassified|s__Eubacterium_rectale`).
  - `x[2075]` (`shannon_diversity`): the Shannon diversity of the sample's species fractions, `-sum(a * ln(a))` over
    the detected species.
  - `x[2076]` (`observed_species`): the number of detected species.
- The hidden test set is one whole study: 509 samples (control 251, CRC 258). That is fewer than the
  1,000 test items the benchmark otherwise asks for, because the package's whole curated CRC-versus-control
  pool is 1,395 samples. No study contributes to more than one of the test set, the dev set and the training data.
{{#dev}}
- A dev set of 253 samples from 2 other studies (control 119, CRC 134), disjoint from the
  test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 2077), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 2077), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out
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
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of samples
matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a positive prediction
(`CRC`), accuracy, sensitivity, specificity and the share predicted positive.
