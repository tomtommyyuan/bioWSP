# Task: hand-write a model of the secondary structure of a protein, residue by residue

Write, by hand, the weights of a small convolutional model that decides, **for every residue of a protein chain**,
whether it lies in a helix, in a strand or in neither (coil), from the amino-acid sequence alone. The model is
never trained: you set every weight yourself, from what you know about which stretches of sequence form which
kind of structure.

## Data (you never see it)
- Source: the CB513 set of Cuff & Barton (1999), as distributed with the JPred server of the University of Dundee:
  513 protein chains and domains of known three-dimensional structure, which its authors selected to be
  non-redundant in sequence. **It is a long-standing public benchmark of secondary-structure prediction.**
- The class of a residue comes from the experimental structure: the DSSP program assigns each residue one of its
  eight states, and they are reduced to three as in the paper that accompanies the data (Cuff & Barton 2000):
  - `helix`: the state H (alpha helix);
  - `strand`: the states E (extended strand) and B (isolated beta bridge);
  - `coil`: everything else, that is G (3-10 helix), I (pi helix), T (turn), S (bend) and the residues to which
    DSSP gives none of these.
- The training set has 172 chains with 27,152 scored residues: 31.8% are `helix`,
  21.6% `strand` and 46.6% `coil`. The chains are 20 to
  754 residues long (median 132).
- A few residues are not scored, in any split: those for which the source holds no DSSP state
  (16 in the training set) and those whose amino acid is not one of the 20
  (3 in the training set). Your model still reads the chain around them.
- Many chains are domains cut out of a longer chain. In 23 of the
  172 training chains the source's residue numbering jumps at least once (pieces that are not
  neighbours in the chain, or residues missing from the structure); the input does not mark those places.
- The hidden test set is 236 further chains. Chains that come from the same structure entry, and
  chains whose sequences are detectably similar, are always kept in the same set.
{{#dev}}
- A dev set of 105 further chains (17,527 scored residues), kept apart from the training and
  test chains in the same way, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- The chain's sequence, one of 20 amino acids per residue, in the order the source gives them. The letters are, in
  this order: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y.
- A residue that is not one of the 20 has no letter: it adds nothing to any filter and is skipped by a pooling
  window.
- Nothing else is in the input: no alignment or profile of related sequences, no measured or predicted property of
  the structure, not the protein's name or its organism, not which residues are scored.

## The model
Three scores per residue `t`, one per class:

    a_k(t)    = relu(sum_j weight_k[j, x[t - c + j]] + bias_k),   c = (w - 1) // 2
    z_k(t)    = a_k(t), or the max or the mean of a_k over the `window` residues centred on t
    scores(t) = V @ z(t) + b
    class(t)  = the class with the largest score
- `filters`: a list of 1 to 64 filters. Filter `k` is a dict:
  - `weight`: an array of shape (w, 20) with 1 <= w <= 32: the filter is centred on residue t and
    reads the w residues around it, one weight per position and per amino acid, in the order above;
  - `bias`: a number added before the relu;
  - `pool`: `"none"`, `"max"` or `"mean"`, and `window`: an odd number from 1 to 65. With a pool,
    the filter's value at t is the max or the mean of its activations over the `window` residues centred on t.
- Residues past either end of the chain contribute nothing to a filter, and a pooling window is taken over the
  residues that exist.
- `V`: shape (3, K) and `b`: shape (3,), where K is the number of filters; row 0 scores `helix`, row 1 `strand`,
  row 2 `coil`. Only the differences between the rows matter. If two scores are exactly equal, the class listed
  first is taken.

Write `weights.py` with a function `build(features, classes)` that returns a dict with the keys `filters`, `V` and
`b`. `features` is `None` for this task; `classes` holds the three class names in the order above.

## Goal
Maximize **Q3** on the hidden test set: the share of scored residues whose class is right, over all chains
together. A model that answers `coil` for every residue is right for 46.6% of the
scored residues of the training set. The scores reported are Q3, macro-F1, the recall and the precision of each
class, and the confusion matrix.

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
