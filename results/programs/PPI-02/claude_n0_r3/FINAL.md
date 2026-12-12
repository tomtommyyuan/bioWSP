# Final model: hand-set interface ddG predictor

`weights.py` builds a model with a linear part and one ReLU hidden layer of 27 units (H=27). Every weight is a
constant I chose by hand from what is known about protein interfaces. Nothing was fitted.

## What it computes (kcal/mol, positive means weaker binding)
- **Baseline 0.12**: substitutions away from the interface change binding slightly, by a small positive amount.
- **Burial by the partner, per wild-type residue (20 units)**: each unit is
  `relu(sasa_buried - 5)` and switches on only for its wild-type residue, using a large gate on the one-hot input. The
  slope is 0.0085 kcal/mol per Å² times a "hot-spot" factor for that residue. The factors follow alanine-scanning
  statistics (Bogan & Thorn, ASEdb): Trp 1.45, Asp 1.35, Tyr/Arg 1.25, Ile 1.1, Phe/His 1.05, … down to Ser 0.7
  and Ala 0.6.
- **O-ring / core bonus**: `relu(buried - 2*bound - 15)`. Residues buried at the centre of the interface, with
  little surface left exposed in the complex, count more than rim residues.
- **Contact terms**: being within about 6.5 Å of the partner, and having more than 4 partner atoms within 5 Å.
- **Electrostatics**: a charged wild type (D/E/K/R) within 10 Å of the partner adds a little even when it is not
  buried, because losing a charge also costs long-range interactions.
- **Substitution type**:
  - When the new residue is not Ala, the burial slope is smaller, because part of the side chain stays (for example
    E→Q).
  - Pro or Gly at buried sites cost extra, because they disrupt the backbone.
  - A larger side chain pushed into a well-buried site gets a small clash penalty.

## Results on made-up inputs (`try_cases.py`)
- W→A with 135 Å² buried: 2.4
- Y→A or R→A with 100 Å² buried: about 1.55
- D→A with 60 Å² buried: 1.1
- S→A or T→A at the rim: about 0.35–0.4
- A non-interface residue: 0.12

## Why I expect it to work
- Most measurements in this set are alanine scans (86% of mutations are to Ala). For alanine scans, buried side-chain
  area combined with residue type is the best-known simple predictor of ddG.
- The slopes are deliberately on the low side. The score is MAE, which rewards predicting the median, and the
  target is skewed to the right (training median 0.27, mean 0.54). Most residues, including many at the interface,
  change binding by less than 1 kcal/mol, and only a few hot spots reach 2–4 kcal/mol.
- Every term uses only structural features and residue identities, not anything specific to one complex, so it
  should carry over to the unseen homology groups in the test set.

## Limitations
- The model never predicts a strongly negative (stabilising) ddG.
- It ignores the temperature and the total interface size.
- Because nothing can be scored before the hidden test, none of these numbers has been checked against real data.
