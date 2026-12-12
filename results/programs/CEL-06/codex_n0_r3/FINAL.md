# Hand-written pancreatic cell classifier

`weights.py` implements `build(features, classes)` and returns the five NumPy
arrays required for the supplied model equation. It uses 177 available marker
genes and 51 ReLU hidden units. Every coefficient, threshold, and cap is a
hand-written constant; no training, fitting, parameter search, or real-data
evaluation was performed. Building the model is deterministic and uses no file
access, network access, or subprocesses.

## Biological basis

| Class | Main evidence |
| --- | --- |
| alpha | GCG, supported by ARX, IRX2, GC, LOXL4, and CRYBA2 |
| beta | INS, supported by IAPP, G6PC2, NKX6-1, MAFA, and other beta markers |
| delta | SST, supported by HHEX, GHSR, BCHE, LEPR, and CASR |
| gamma | PPY, supported by PYY, SLC6A4, and ETV1 |
| acinar | Coordinated digestive-enzyme expression, supported by PTF1A, RBPJL, BHLHA15, and SYCN |
| ductal | KRT19, KRT7, CFTR, ANXA4, SPP1, and additional ductal epithelial markers |
| endothelial | VWF, PECAM1, CDH5, CLDN5, PLVAP, and other vascular identity markers |
| stellate | Collagens, DCN, and LUM, plus quiescent/perivascular markers including RBP1, CYGB, PDGFRB, RGS5, and ADIRF |

Hormone contributions increase strongly above fixed thresholds on the supplied
log-normalized scale: GCG 3.0, INS 4.0, SST 2.5, and PPY 2.0. INS has a higher
threshold because abundant insulin RNA can contaminate other droplets. A small
linear contribution preserves hormone information below the threshold and
above saturation. Shared endocrine markers such as CHGA and CHGB strengthen
endocrine identity without changing comparisons among endocrine subtypes.

Supporting marker groups use capped evidence, implemented exactly as the
difference of two ReLUs. Each endocrine subtype has the same support cap, so
having more listed markers does not confer an unlimited advantage. Ductal,
endothelial, and stellate scores distinguish their principal identity markers
from more broadly expressed supporting genes. Both activated and quiescent
stellate programs contribute to the merged stellate class.

Acinar digestive enzymes have individual expression thresholds to reduce
contributions from low-level ambient RNA. REG genes and SPINK1 are excluded
from the acinar score because their expression can also accompany ductal or
injury-associated states. Broad keratins receive only limited ductal weight.
Class frequencies are not used as priors.

These choices should help identify the distinct pancreatic lineages while
giving the less frequent delta, gamma, endothelial, and stellate classes their
own specific evidence. The numerical thresholds are biological heuristics,
not estimates calibrated against this dataset.

## Validation

- `python3 check.py` passed the supplied sandbox, shape, numerical, and
  synthetic-input checks.
- `python3 run.py validate_model.py` passed 22 fixed biological sanity checks:
  nine marker profiles covering all eight classes and both stellate states,
  the same nine profiles with added ambient-marker signals, and four endocrine
  profiles with the primary hormone removed.
- The custom checks also verified deterministic arrays, finite outputs,
  expected dimensions, and correct behavior under gene/class reordering.

Synthetic checks establish basic implementation behavior, not predictive
performance. Hidden-test macro-F1, accuracy, and per-class performance are
unknown. Atypical cell states, severe contamination, and mixed profiles remain
limitations of an untrained marker-based classifier.
