# Task: hand-write a model that tells a viral from a bacterial acute respiratory infection by blood gene expression

Write, by hand, the weights of a small model that scores whether a patient's acute respiratory infection is viral
rather than bacterial, from the expression of 12,651 genes in a blood sample taken when the patient first presented.
The model is never trained: you set every weight yourself, from what you know about how blood cells respond to viral
and to bacterial infection.

## Data (you never see it)
- Patients of one study in the United States (Tsalik et al. 2016; NCBI GEO series GSE63990). As the article describes
  them (aged 6 to 88 years): patients who came to the emergency departments of four hospitals with a suspected
  community-onset infection and at least two criteria of the systemic inflammatory response syndrome, and university
  students with a respiratory infection who were enrolled through a student health service (about two in five of the
  study's viral infections). Blood was taken at enrolment, at the first clinical presentation.
- Label: the cause of the illness, adjudicated by the study's physicians from the medical record at least 28 days
  after enrolment and without any gene expression result. 1 `viral`: a compatible respiratory illness and a
  respiratory virus identified (by routine testing or a multiplex PCR panel). 0 `bacterial`: a compatible illness,
  pneumonia in nearly all and streptococcal pharyngitis in a few, and a bacterial pathogen identified by culture,
  antigen test or serology. Patients whose illness was adjudicated as not infectious are not in the data, nor are
  patients in whom an infection was only possible or no pathogen was identified. The data have no category for a
  patient in whom both a virus and a bacterium were found, and the article does not say how such a patient was
  adjudicated.
- One item is one patient: one blood sample. Where the expression data indicate that two samples come from one person
  or from close relatives, both are in the same set.
- The study's arrays were run in two batches. The 110 training patients are patients of the first batch: 68 `viral`
  and 42 `bacterial`. The arrays of that batch come from two laboratory projects, and class and project go together:
  40 of the 42 `bacterial` training patients are in one project and 66 of the 68 `viral` ones in the other. The two
  projects differ technically (their hybridisation controls, which do not depend on the patient, differ by about 0.6
  log2 units), and among these patients a technical difference between the projects cannot be told from a difference
  between the classes.
- Classes, in the order of `classes.txt`: 0 `bacterial`, 1 `viral`.
- The hidden test set has 39 other patients of the same study: every patient of the second batch with a viral or a
  bacterial infection. The arrays of that batch are one laboratory project.
{{#dev}}
- A dev set of 36 other patients of the first batch (20 `viral`, 16 `bacterial`), set apart from the training patients
  by a hash of the accession number of their sample, can be scored with `python3 eval_dev.py` (see Rules). Class and
  laboratory project go together in it as in the training patients (15 of its 16 `bacterial` patients in one project,
  19 of its 20 `viral` ones in the other), so a dev score can owe something to the difference between the two
  projects, which the test set does not have.
{{/dev}}

## The input
- Input: a vector `x` of 12,651 numbers per patient, one per gene, in the order of `features.txt` (one gene symbol per
  line).
- Measurement: total RNA of whole blood (collected in a PAXgene tube; globin transcripts were blocked before
  labelling), hybridised to an Affymetrix Human Genome U133A 2.0 array. The values deposited with the study are the
  RMA-normalised log2 signals of the array's probe sets.
- Gene: a gene's value `v` is the mean of the log2 signals of the probe sets that the array's annotation, as GEO
  distributes it with the data (annotation date October 2014), assigns to that gene and to no other: one probe set for
  8,213 of the genes, two or more for 4,438. The names are the gene symbols of that annotation, so a gene that has
  been renamed since appears under its symbol of 2014. The manufacturer describes the array as covering about 14,500
  well-characterised human genes: a gene that is not in `features.txt` was not measured, or only by probe sets that
  the annotation assigns to several genes, which are not used.
- Batches: the signals of the two batches differ for technical reasons. The values of the second batch, the test
  patients', were moved onto the scale of the first, gene by gene, by the median difference between the two runs of 5
  training patients whose RNA was run in both batches (for a typical gene +0.30 log2 units; for eight genes in ten
  between -0.28 and +1.00). The correction is one number per gene, the same for every test patient; it rests on those
  few patients, so some technical difference between the batches remains. The batch is not an input.
- Scale: for gene g, `x[g] = (v - m_g) / s_g`, where `m_g` and `s_g` are the mean and the standard deviation of `v`
  over the training patients, viral and bacterial together. So `x[g] = 0` is the average level of that gene among the
  training patients, and one unit of `x[g]` is `s_g` doublings of its signal. The median `s_g` is 0.32 (10th to 90th
  percentile 0.16 to 0.70; 99th percentile 1.33; largest 2.91): for most genes one unit is a small change of the
  signal, for a few it is several doublings. Over the training patients the 1st percentile of `x[g]` is typically -2.0
  and the 99th 2.3. Signals of different genes are not comparable with each other: a probe set's level also depends on
  its probes.
- No value is missing.
- Nothing else is given: no age, sex, symptom, vital sign, white cell count, procalcitonin or other laboratory value,
  and not the hospital, the batch or the laboratory project.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 12651), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 12651), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so genes can be looked up by name, for
example `idx = {g: i for i, g in enumerate(features)}`. `check.py` also calls `build` with another gene list (some
names removed, the others in another order), so look every gene up by name and do not assume that a name is there.

## Goal
Maximize the area under the precision-recall curve (AUPRC, average precision) of the score for the class `viral` on
the hidden test set; only the ranking of the patients matters. A constant score gives the share of `viral` patients,
which is 0.618 in the training set and can differ in the test set, another batch of the study. The scores reported are
AUPRC, the area under the ROC curve (AUROC) and, counting score > 0 as a prediction of `viral`, accuracy, sensitivity,
specificity and the share predicted `viral`.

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
