The final classifier is in `weights.py`. Its `build(features, classes)` returns
deterministic NumPy arrays for the prescribed model, with 56 ReLU hidden units.
All weights are hand-written constants or rules based on taxonomy. There is no
training, optimization, regression, randomization, file access, network access,
or process execution inside `build`.

Species contributions use `x + 5`, making an undetected species contribute zero.
Genus-level rules cover established intestinal, oral, cutaneous, vaginal, and
nasal communities. Species-level overrides distinguish ecologically different
members of the same genus, including gut versus oral Prevotella, oral versus
cutaneous Corynebacterium, and vaginal versus intestinal lactobacilli. Features
are matched by name, including older species names and placeholder genera.

The hidden layer implements explicit abundance thresholds. A unit of the form
`relu(x_species + 2)` gives extra weight above approximately 1% relative
abundance; `relu(x_species + 3)` starts near 0.1%. These terms emphasize dominant
vaginal lactobacilli and BV-associated organisms, characteristic skin and nasal
species, major oral commensals, and intestinal organisms that can dominate a
sparse infant or disturbed gut community. Two additional units implement a
bounded bonus for corroborating intestinal markers, with counterevidence for
other sites. Characteristic intestinal markers also receive extra linear stool
weight and supply negative evidence for the vaginal class.

Small Shannon-diversity and species-count coefficients provide context. They
favor diverse stool communities and reduce vaginal scores for very diverse
profiles. Species count also modestly reduces nasal scores. The stool intercept
provides a fallback when there is little recognizable site evidence.

This should work because characteristic microbial communities differ strongly
between anatomical sites. Combining multiple markers and abundance thresholds
helps distinguish a resident community from incidental detections. Skin and
anterior nares overlap substantially, so their distinction uses species-specific
weights, including Corynebacterium, Lawsonella, Dolosigranulum, staphylococci,
Cutibacterium, and Malassezia.

All ten permitted development evaluations were used. Only the reported
aggregate scores and confusion matrices were available; no sample profiles or
individual predictions were inspected. Revisions were manual ecological rules,
not fitted parameters. The development history follows; per-class values are F1
scores in the specified class order.

| Evaluation | Macro-F1 | Accuracy | Stool F1 | Oral F1 | Skin F1 | Vaginal F1 | Nasal F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.7821 | 0.9815 | 0.991 | 0.879 | 0.741 | 0.741 | 0.558 |
| 2 | 0.8160 | 0.9850 | 0.993 | 0.903 | 0.766 | 0.833 | 0.585 |
| 3 | 0.8367 | 0.9886 | 0.995 | 0.924 | 0.797 | 0.783 | 0.686 |
| 4 | 0.8499 | 0.9891 | 0.995 | 0.925 | 0.810 | 0.833 | 0.686 |
| 5 | 0.8635 | 0.9888 | 0.995 | 0.915 | 0.814 | 0.909 | 0.684 |
| 6 | 0.8600 | 0.9882 | 0.995 | 0.897 | 0.865 | 0.909 | 0.634 |
| 7 | 0.8689 | 0.9906 | 0.996 | 0.922 | 0.828 | 0.909 | 0.690 |
| 8 | 0.8631 | 0.9897 | 0.995 | 0.922 | 0.835 | 0.952 | 0.611 |
| 9 | 0.8849 | 0.9908 | 0.996 | 0.922 | 0.821 | 0.952 | 0.733 |
| **10, final** | **0.9021** | **0.9912** | **0.996** | **0.922** | **0.828** | **0.952** | **0.813** |

The main changes were stronger intestinal evidence in evaluations 2–3, oral and
nasal marker refinements in 4, removal of score caps and use of vaginal diversity
in 5, broader intestinal evidence in 6, greater selectivity in 7, stronger
vaginal abundance requirements in 8, and nasal refinements in 9–10. Evaluation
10 increased the nasal contribution of Lawsonella clevelandensis,
Corynebacterium accolens, and Corynebacterium tuberculostearicum. It had the
highest development macro-F1 and was retained. Its evaluated source hash prefix
was `2ad36c769b06`; the only subsequent edit to `weights.py` corrected a comment.

Final development results, as reported by `python3 eval_dev.py`:

| Class | Recall | Precision | F1 |
| --- | --- | --- | --- |
| stool | 0.995 | 0.998 | 0.996 |
| oralcavity | 0.942 | 0.903 | 0.922 |
| skin | 0.906 | 0.762 | 0.828 |
| vagina | 1.000 | 0.909 | 0.952 |
| nasalcavity | 0.722 | 0.929 | 0.813 |

The final confusion matrix has true classes in rows and predicted classes in
columns. Class order is stool, oralcavity, skin, vagina, nasalcavity.

```text
                 stool  oralcavity  skin  vagina  nasalcavity
stool             4416          13     8       1            1
oralcavity           4         130     4       0            0
skin                 4           1    48       0            0
vagina               0           0     0      10            0
nasalcavity          2           0     3       0           13
```

There were 41 errors among 4,658 development samples. These are development
results, not a hidden-test estimate: the model was revised using aggregate
development feedback, and the vaginal and nasal development classes contain
only 10 and 18 samples. Residual mistakes include shared skin/nasal communities,
stool profiles assigned to oral or skin sites, and sparse communities assigned
to the stool fallback.

Validation uses the permitted `python3 check.py` and
`python3 run.py audit_model.py` commands. The audit constructs twelve explicit
communities spanning all five sites, checks their predictions, checks repeatable
array construction, and verifies that reordering features and classes preserves
the corresponding logits. Synthetic checks are implementation checks, not
performance measurements, and do not adjust any weights.
