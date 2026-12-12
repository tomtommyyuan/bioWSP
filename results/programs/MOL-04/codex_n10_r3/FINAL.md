The final model in `weights.py` predicts aqueous solubility as log10(mol/L),
using a linear ESOL baseline and 26 hand-written ReLU units. On the 938-compound
dev set it achieved **RMSE 1.2584**, **MAE 0.9233**, **R² 0.7302**,
**Spearman 0.8742**, and **Pearson 0.8612**. This was the best RMSE among the
ten scored candidates, improving on the unmodified ESOL baseline of 1.4128.

The baseline is the published equation:

`s0 = 0.16 - 0.63*calc_logp - 0.0062*mol_wt + 0.066*n_rotatable - 0.74*aromatic_proportion`.

LogP represents unfavorable partitioning into water. Molecular weight and
aromaticity approximate the size and crystal-packing penalties, while
rotatable bonds partially offset rigid packing. The following additions
address chemistry that this four-descriptor equation misses:

- Bounded ionization allowances for carboxylic acids, aliphatic amines,
  amidines, sulfonic acids, and quaternary ammonium groups. Neutralized
  descriptors can omit the solubilizing effect of ionization. Corrections
  vanish when the corresponding group is absent and increase as baseline
  solubility falls. They do not assume a known assay pH.
- Softer baseline extrapolation: halve the baseline slope below -6 and cap
  the baseline above 1.2. These apply to `s0`, not to the complete prediction;
  the structural corrections can move the final result outside these values.
- Saturating penalties for additional aromatic rings and long nonpolar
  chains, and saturating hydration bonuses for phenol and aliphatic hydroxyl
  groups. Bounding these terms avoids indefinitely multiplying a local
  chemical effect across very large structures.
- A penalty for rigid structures with multiple non-hydroxyl hydrogen-bond
  donors, representing cohesive crystal networks in polar heterocycles.
  Flexibility discounts this penalty, which is limited to 1.5 log units.
- A bonus below 200 g/mol for small molecules, plus a small polar-solvent
  allowance discounted by rings, amides, and donor networks. Small molecules
  more often have low melting points and can reach high molar concentrations.
- A reduced molecular-weight penalty above 500 g/mol: add
  `0.003*relu(mol_wt - 500)`. At this scale, mass is an increasingly imperfect
  surrogate for lattice energy, particularly for polar macromolecules.

All coefficients were specified manually from the ESOL equation and these
chemical hypotheses. No molecular records, observed labels, optimizer,
gradient steps, or regression were used. Aggregate dev scores guided the
choice among successive hand-written hypotheses.

All scored dev results, in order:

| Call | Candidate | RMSE | MAE | R² | Spearman | Pearson |
|---|---|---:|---:|---:|---:|---:|
| 1 | Published ESOL baseline | 1.4128 | 1.0560 | 0.6599 | 0.8458 | 0.8168 |
| 2 | Baseline + bounded ionization | 1.4109 | 1.0565 | 0.6608 | 0.8566 | 0.8201 |
| 3 | Candidate 2, logP coefficient -0.85 and intercept 0.5 | 1.5265 | 1.0854 | 0.6030 | 0.8558 | 0.8132 |
| 4 | Candidate 2 + unbounded chain/ring penalties and bounded OH bonuses | 1.6336 | 1.0923 | 0.5453 | 0.8621 | 0.7950 |
| 5 | Candidate 2 + 0.005*relu(MW - 500) | 1.3842 | 1.0409 | 0.6735 | 0.8577 | 0.8299 |
| 6 | Candidate 2 + softened baseline extremes | 1.3718 | 1.0318 | 0.6794 | 0.8562 | 0.8387 |
| 7 | Candidate 6 + bounded chain/ring/OH terms and small-molecule bonus | 1.2878 | 0.9522 | 0.7174 | 0.8669 | 0.8523 |
| 8 | Candidate 7 + donor-network lattice penalty | 1.2677 | 0.9382 | 0.7262 | 0.8715 | 0.8561 |
| 9 | Candidate 8 + small polar-solvent allowance | 1.2652 | 0.9297 | 0.7272 | 0.8737 | 0.8593 |
| 10 | Candidate 9 + 0.003*relu(MW - 500); final selection | **1.2584** | **0.9233** | **0.7302** | **0.8742** | **0.8612** |

There were exactly ten scored evaluations. An earlier attempt to import a
local helper failed before scoring and was explicitly not counted. The final
`weights.py` is self-contained and imports only numpy.

The final `python3 check.py` passed with shapes W0=(1,40), b=(1,), W1=(26,40),
b1=(26,), and W2=(1,26). `python3 run.py verify_model.py` confirmed finite,
deterministic arrays and correct behavior when descriptor names are reordered.
The selected candidate and the cleaned final implementation produced the
same weight-array SHA256:
`916cc429b086d5289bc4db77cdb1649dd3b794c66f07e9784a039e2085511930`.
Thus cleanup preserved the exact model scored in call 10.

The dev set was used for model selection; these scores are not a hidden-test
measurement. Unknown pH, melting point, polymorphism, aggregation, and assay
conditions remain sources of error that these structural descriptors cannot
fully resolve.
