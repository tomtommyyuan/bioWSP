# Task: hand-write a model of neonatal death from what is known when an infant is born

Write, by hand, the weights of a small model that scores how likely a live-born infant is to die before the age of
28 days, from 78 facts about the mother, the pregnancy, the labour and delivery and the infant at birth, as the U.S.
birth certificate records them. The model is never trained: you set every weight yourself, from what you know
about perinatal epidemiology.

## Data (you never see it)
- Source: the linked birth and infant death public-use files of the U.S. National Center for Health Statistics, read
  as birth cohorts. A cohort is every live birth registered in the 50 states and the District of Columbia in one
  calendar year; the death certificate of an infant of the cohort who died before the first birthday, in that
  year or the next, is linked to the birth certificate where the two can be matched and both events occurred in
  the 50 states and the District of Columbia. One item is one live-born infant. Births to mothers who do
  not live in the United States are left out, as in the Center's own tables.
- Label: 1 `neonatal_death` when the linked death record gives an age at death of 0 to 27 days; 0
  `no_neonatal_death` otherwise, which includes an infant who died at 28 days or later. Every birth was followed for
  a full year, so a label of 0 is not a short follow-up. One limit of the source: about 1.4% of a cohort's
  infant deaths could not be linked to a birth certificate; those infants cannot be told from survivors and have
  label 0.
- Training births: 400,000 births of the 2022 cohort, of which 1,357 (0.34%) are
  `neonatal_death`. That is the frequency among all births of the cohort up to chance: the births were drawn by a
  hash of their position in the file, and nothing was oversampled.
- Classes, in the order of `classes.txt`: 0 `no_neonatal_death`, 1 `neonatal_death`.
- The hidden test set has 400,000 births of the 2023 cohort, the following year, drawn the same way.
{{#dev}}
- A dev set of 200,000 other births of the 2022 cohort (755 of them `neonatal_death`) can be scored with `python3
  eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 78 numbers per infant, in the order of `features.txt` and of the table below. Every one is a
  fact that was fixed by the moment the infant was delivered: about the mother, her earlier pregnancies, this
  pregnancy, the labour and the delivery, and about the infant at birth (sex, plurality, order in the delivery,
  gestational age, birth weight).
- Nothing observed after the delivery is given: no Apgar score, no resuscitation, intensive care or other condition
  of the newborn, no congenital anomaly, no transfer of the infant, nothing about survival. Also not given: the father, the
  mother's marital status, the state or county, and the date or time of birth.
- Coding: a number is in the unit named, as recorded, without scaling, so the inputs are on very different scales
  (grams, weeks, 0 or 1). A yes/no item is 1 for yes. An item with several categories is a group of 0/1 inputs of
  which exactly one is 1.
- A value the certificate does not state: whether an item was recorded is not an input. Such a value is replaced by
  the constant in the last column (the median of the training births where the item is stated, or its most frequent
  category), so the birth looks typical in that item; the column also says how often that happens in the training
  births. The percentiles and shares of the column "training births" are taken after this fill. Two numbers do not exist for some births (the months since a previous live birth of a first-born; the
  month in which prenatal care began where there was none) and take their constant too; `live_birth_order` and
  `no_prenatal_care` say when.
- Birth weight: where the certificate gives none, the source file in most cases carries an imputed weight instead.
  Its documentation describes that as the weight of the previous record with the same weeks of gestation, race, sex
  and plurality, where the period of gestation is known; that description was not checked against the file.
  The imputed weights are used as they are (0.05% of the training births).
- The last but one column describes the training births: for a number the 1st to 99th percentile and the median, for
  a 0/1 input the share of births with 1.

| feature | what it is | values | training births | not stated: share, value it takes |
|---|---|---|---|---|
| mother_age_years | Age of the mother | years; 12 stands for 10 to 12, 50 for 50 or older | 17 to 42, median 30 | never |
| mother_born_outside_us | Mother was born outside the 50 U.S. states (U.S. territories count as outside) | 1 yes, 0 no | 1 in 22.8% | 0.22%: 0 |
| mother_education | Mother's education, highest level completed | 1 8th grade or less, 2 9th to 12th grade without diploma, 3 high school graduate or GED, 4 some college without degree, 5 associate degree, 6 bachelor's degree, 7 master's degree, 8 doctorate or professional degree | 1 to 8, median 4 | 1.7%: 4 |
| mother_non_hispanic_white | Race and Hispanic origin the mother reported, NCHS's combined grouping: non-Hispanic, White only | 1 this one, 0 another | 1 in 51.0% | 0.94%: 1 |
| mother_non_hispanic_black | Race and Hispanic origin the mother reported, NCHS's combined grouping: non-Hispanic, Black only | 1 this one, 0 another | 1 in 14.0% | 0.94%: 0 |
| mother_non_hispanic_american_indian_alaska_native | Race and Hispanic origin the mother reported, NCHS's combined grouping: non-Hispanic, American Indian or Alaska Native only | 1 this one, 0 another | 1 in 0.70% | 0.94%: 0 |
| mother_non_hispanic_asian | Race and Hispanic origin the mother reported, NCHS's combined grouping: non-Hispanic, Asian only | 1 this one, 0 another | 1 in 6.0% | 0.94%: 0 |
| mother_non_hispanic_pacific_islander | Race and Hispanic origin the mother reported, NCHS's combined grouping: non-Hispanic, Native Hawaiian or other Pacific Islander only | 1 this one, 0 another | 1 in 0.26% | 0.94%: 0 |
| mother_non_hispanic_multiple_races | Race and Hispanic origin the mother reported, NCHS's combined grouping: non-Hispanic, more than one race | 1 this one, 0 another | 1 in 2.4% | 0.94%: 0 |
| mother_hispanic | Race and Hispanic origin the mother reported, NCHS's combined grouping: Hispanic, of any race | 1 this one, 0 another | 1 in 25.6% | 0.94%: 0 |
| live_birth_order | Live birth order as the file gives it: which live birth of the mother this one is, her earlier live births plus one (by the certificate's instructions an infant born earlier in the same delivery counts as an earlier live birth) | 1 to 7; 8 stands for the eighth or a later one | 1 to 7, median 2 | 0.31%: 2 |
| previous_other_pregnancy_outcomes | Number of the mother's earlier pregnancy outcomes that were not a live birth (spontaneous or induced loss, ectopic pregnancy, fetal death; any gestational age); by the certificate's instructions, for an infant of a plural delivery this includes a loss in this pregnancy delivered before this infant | count | 0 to 4, median 0 | 0.31%: 0 |
| months_since_last_live_birth | Months from the mother's previous live birth to this birth, as the file computes them from month and year | months, 4 to 300; 0 to 3 is the file's code for a plural delivery (an infant born earlier in the same delivery is the previous live birth), in the training births always 3 | 3 to 171, median 37 | no previous live birth 38.4%, unknown 3.1%: 37 |
| no_prenatal_care | The mother had no prenatal care | 1 yes, 0 no | 1 in 2.1% | 2.1%: 0 |
| prenatal_care_start_month | Month of the pregnancy in which prenatal care began | month of pregnancy, 1 to 10 | 1 to 8, median 3 | no prenatal care 2.1%, unknown 2.1%: 3 |
| prenatal_visits | Number of prenatal care visits | count; 0 with no prenatal care | 0 to 23, median 11 | 2.1%: 11 |
| wic | The mother received WIC food for herself during the pregnancy (the U.S. supplemental nutrition programme for women, infants and children) | 1 yes, 0 no | 1 in 29.9% | 1.2%: 0 |
| cigarettes_before_pregnancy | Cigarettes the mother smoked per day in the three months before the pregnancy | per day; 98 stands for 98 or more | 0 to 20, median 0 | 0.42%: 0 |
| cigarettes_first_trimester | Cigarettes per day in the first three months of the pregnancy | per day; 98 stands for 98 or more | 0 to 12, median 0 | 0.42%: 0 |
| cigarettes_second_trimester | Cigarettes per day in the second three months of the pregnancy | per day; 98 stands for 98 or more | 0 to 10, median 0 | 0.42%: 0 |
| cigarettes_third_trimester | Cigarettes per day in the third trimester of the pregnancy | per day; 98 stands for 98 or more. Not stated for every training birth before 27 completed weeks, where the pregnancy ended before the third trimester | 0 to 10, median 0 | 0.92%: 0 |
| mother_height_inches | Height of the mother | inches | 57 to 71, median 64 | 0.53%: 64 |
| prepregnancy_bmi | Body mass index of the mother before the pregnancy | kg/m^2 | 17.4 to 48.9, median 26.4 | 2.0%: 26.4 |
| weight_gain_pounds | Weight the mother gained during the pregnancy (weight at delivery minus weight before the pregnancy) | pounds; a loss is recorded as 0, 98 stands for 98 or more | 0 to 72, median 28 | 2.8%: 28 |
| prepregnancy_diabetes | Risk factor in this pregnancy: diabetes diagnosed before this pregnancy | 1 yes, 0 no | 1 in 1.1% | 0.17%: 0 |
| gestational_diabetes | Risk factor in this pregnancy: diabetes diagnosed in this pregnancy | 1 yes, 0 no | 1 in 8.1% | 0.17%: 0 |
| prepregnancy_hypertension | Risk factor in this pregnancy: chronic hypertension, diagnosed before this pregnancy | 1 yes, 0 no | 1 in 2.9% | 0.17%: 0 |
| gestational_hypertension | Risk factor in this pregnancy: hypertension of this pregnancy (pregnancy-induced hypertension, preeclampsia) | 1 yes, 0 no | 1 in 9.5% | 0.17%: 0 |
| eclampsia | Risk factor in this pregnancy: eclampsia | 1 yes, 0 no | 1 in 0.29% | 0.17%: 0 |
| previous_preterm_birth | Risk factor in this pregnancy: an earlier live birth before 37 completed weeks | 1 yes, 0 no | 1 in 3.9% | 0.17%: 0 |
| infertility_treatment | Risk factor in this pregnancy: the pregnancy resulted from infertility treatment | 1 yes, 0 no | 1 in 2.5% | 0.17%: 0 |
| fertility_enhancing_drugs | Infertility treatment: fertility-enhancing drugs, artificial or intrauterine insemination | 1 yes, 0 no | 1 in 0.84% | 0.23%: 0 |
| assisted_reproductive_technology | Infertility treatment: assisted reproductive technology (for example in vitro fertilisation) | 1 yes, 0 no | 1 in 1.8% | 0.23%: 0 |
| previous_cesarean | Risk factor in this pregnancy: the mother had an earlier cesarean delivery | 1 yes, 0 no | 1 in 15.4% | 0.17%: 0 |
| previous_cesareans_number | Number of the mother's earlier cesarean deliveries | count | 0 to 3, median 0 | 0.19%: 0 |
| gonorrhea | Infection present or treated during this pregnancy: gonorrhea | 1 yes, 0 no | 1 in 0.29% | 0.49%: 0 |
| syphilis | Infection present or treated during this pregnancy: syphilis | 1 yes, 0 no | 1 in 0.27% | 0.49%: 0 |
| chlamydia | Infection present or treated during this pregnancy: chlamydia | 1 yes, 0 no | 1 in 1.7% | 0.49%: 0 |
| hepatitis_b | Infection present or treated during this pregnancy: hepatitis B | 1 yes, 0 no | 1 in 0.17% | 0.49%: 0 |
| hepatitis_c | Infection present or treated during this pregnancy: hepatitis C | 1 yes, 0 no | 1 in 0.42% | 0.49%: 0 |
| external_cephalic_version_successful | Obstetric procedure: external cephalic version, successful | 1 yes, 0 no | 1 in 0.14% | 0.24%: 0 |
| external_cephalic_version_failed | Obstetric procedure: external cephalic version, failed | 1 yes, 0 no | 1 in 0.16% | 0.24%: 0 |
| labor_induced | Characteristic of labour and delivery: induction of labour | 1 yes, 0 no | 1 in 31.9% | 0.08%: 0 |
| labor_augmented | Characteristic of labour and delivery: augmentation of labour | 1 yes, 0 no | 1 in 20.8% | 0.08%: 0 |
| steroids_for_fetal_lung_maturation | Characteristic of labour and delivery: steroids (glucocorticoids) for fetal lung maturation received by the mother before delivery | 1 yes, 0 no | 1 in 4.0% | 0.08%: 0 |
| antibiotics_during_labor | Characteristic of labour and delivery: antibiotics received by the mother during labour | 1 yes, 0 no | 1 in 25.3% | 0.08%: 0 |
| chorioamnionitis | Characteristic of labour and delivery: clinical chorioamnionitis diagnosed during labour, or a maternal temperature of 38 degrees Celsius or more | 1 yes, 0 no | 1 in 1.6% | 0.08%: 0 |
| epidural_or_spinal_anesthesia | Characteristic of labour and delivery: epidural or spinal anaesthesia during labour | 1 yes, 0 no | 1 in 77.3% | 0.08%: 1 |
| presentation_cephalic | Fetal presentation at birth: cephalic | 1 this one, 0 another | 1 in 94.8% | 0.27%: 1 |
| presentation_breech | Fetal presentation at birth: breech | 1 this one, 0 another | 1 in 4.3% | 0.27%: 0 |
| presentation_other | Fetal presentation at birth: other | 1 this one, 0 another | 1 in 0.88% | 0.27%: 0 |
| delivery_spontaneous_vaginal | Final route and method of delivery: vaginal, spontaneous | 1 this one, 0 another | 1 in 65.0% | 0.07%: 1 |
| delivery_forceps | Final route and method of delivery: vaginal, forceps | 1 this one, 0 another | 1 in 0.47% | 0.07%: 0 |
| delivery_vacuum | Final route and method of delivery: vaginal, vacuum | 1 this one, 0 another | 1 in 2.4% | 0.07%: 0 |
| delivery_cesarean | Final route and method of delivery: cesarean | 1 this one, 0 another | 1 in 32.2% | 0.07%: 0 |
| cesarean_after_trial_of_labor | Cesarean delivery after a trial of labour (labour was allowed, augmented or induced with a plan for a vaginal delivery) | 1 yes; 0 a cesarean without one, or no cesarean | 1 in 8.8% | 0.36%: 0 |
| attendant_md | Attendant at the delivery: doctor of medicine | 1 this one, 0 another | 1 in 77.2% | 0.07%: 1 |
| attendant_do | Attendant at the delivery: doctor of osteopathy | 1 this one, 0 another | 1 in 9.4% | 0.07%: 0 |
| attendant_certified_nurse_midwife | Attendant at the delivery: certified nurse midwife | 1 this one, 0 another | 1 in 10.9% | 0.07%: 0 |
| attendant_other_midwife | Attendant at the delivery: other midwife | 1 this one, 0 another | 1 in 1.2% | 0.07%: 0 |
| attendant_other | Attendant at the delivery: other | 1 this one, 0 another | 1 in 1.2% | 0.07%: 0 |
| mother_transferred_in | The mother was transferred to this facility for delivery, for maternal medical or fetal indications | 1 yes, 0 no | 1 in 0.51% | 0.17%: 0 |
| payment_medicaid | Principal source of payment for the delivery: Medicaid | 1 this one, 0 another | 1 in 41.0% | 0.90%: 0 |
| payment_private_insurance | Principal source of payment for the delivery: private insurance | 1 this one, 0 another | 1 in 51.6% | 0.90%: 1 |
| payment_self_pay | Principal source of payment for the delivery: self-pay | 1 this one, 0 another | 1 in 4.0% | 0.90%: 0 |
| payment_other | Principal source of payment for the delivery: other (Indian Health Service, military coverage, other government, other) | 1 this one, 0 another | 1 in 3.3% | 0.90%: 0 |
| birthplace_hospital | Place where the birth occurred: hospital | 1 this one, 0 another | 1 in 97.8% | <0.01%: 1 |
| birthplace_freestanding_birth_center | Place where the birth occurred: freestanding birth centre | 1 this one, 0 another | 1 in 0.66% | <0.01%: 0 |
| birthplace_home_intended | Place where the birth occurred: home, intended | 1 this one, 0 another | 1 in 1.2% | <0.01%: 0 |
| birthplace_home_not_intended | Place where the birth occurred: home, not intended | 1 this one, 0 another | 1 in 0.17% | <0.01%: 0 |
| birthplace_home_intent_not_known | Place where the birth occurred: home, not known whether intended | 1 this one, 0 another | 1 in 0.03% | <0.01%: 0 |
| birthplace_clinic_or_doctors_office | Place where the birth occurred: clinic or doctor's office | 1 this one, 0 another | 1 in 0.01% | <0.01%: 0 |
| birthplace_other | Place where the birth occurred: other | 1 this one, 0 another | 1 in 0.12% | <0.01%: 0 |
| plurality | Number of fetuses delivered in this pregnancy, live or dead | 1 single, 2 twin, 3 triplet; 4 stands for four or more | 1 to 2, median 1 | never |
| set_order | Order in which this infant was born in the delivery | 1 for a single birth; 1 to 4 in a plural delivery, 5 stands for the fifth or a later one | 1 to 2, median 1 | <0.01%: 1 |
| male | Sex of the infant | 1 male, 0 female | 1 in 51.2% | never |
| gestational_age_weeks | Obstetric estimate of gestation at delivery: the clinician's final estimate, in completed weeks | weeks | 30 to 41, median 39 | 0.07%: 39 |
| birth_weight_grams | Weight of the infant at birth | grams | 1260 to 4479, median 3286 | 0.02%: 3286 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 78), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 78), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of the infants
matters (a constant score gives 0.5). Also reported: the area under the precision-recall curve (AUPRC, average
precision) at the frequency the label has in the data, where a constant score gives that frequency; and, counting
score > 0 as a positive prediction, sensitivity, specificity and the share of infants predicted to die.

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
