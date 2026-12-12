# Task: hand-write a model of pathological complete response to neoadjuvant treatment of breast cancer

Write, by hand, the weights of a small model that scores whether a breast cancer will show a pathological complete
response at surgery after neoadjuvant treatment, from the levels of 139 proteins and phosphoproteins in a biopsy taken
before treatment, the receptor status of the tumour and the trial arm the patient was assigned to. The model is never
trained: you set every weight yourself, from what you know about breast cancer, its signalling pathways and the drugs.

## Data (you never see it)
- Women with high-risk stage II or III breast cancer, enrolled from 2010 to 2017 in eight arms of one multicentre
  neoadjuvant platform trial (I-SPY2, NCT01042379): the patients whose pretreatment biopsy was profiled on a
  reverse-phase protein array (NCBI GEO series GSE196093). One item is one patient.
- Treatment: the regimen of the patient's arm (the table below), then doxorubicin and cyclophosphamide, then
  surgery.
- Label: the response assessed at surgery, as the trial recorded it. 1 `pCR`: pathological complete response, no
  invasive cancer left in the breast or the regional lymph nodes; 0 `no_pCR`: anything else. The trial also counts as
  `no_pCR` a patient who left the protocol treatment, progressed, had no surgery or withdrew.
  141 of the 442 training patients (32%) reached a pathological complete response.
- Classes, in the order of `classes.txt`: 0 `no_pCR`, 1 `pCR`.
- What a score is: a prediction of the response of a patient to the regimen of the arm she was assigned to. It is
  not an estimate of what another regimen would have achieved in her. The trial assigned patients to arms with
  probabilities that depended on the subtype of the tumour and on the responses accumulating in each arm, arms
  were open at different times and some only to HER2-negative or only to HER2-positive patients.
- The hidden test set has 147 other patients of the same trial, set apart by a hash of the patient number.
{{#dev}}
- A dev set of 147 other patients of the same trial (66 with a pathological complete response) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 149 numbers per patient, in the order of `features.txt` (one name per line): 2 for the
  receptor status, 8 for the arm, then 139 protein endpoints. All of them describe the patient before
  treatment: the receptor status and the arm were known then; the protein endpoints were measured later, in the
  biopsy taken before treatment.
- Receptor status, determined at screening: `HR` is 1 if the tumour is hormone-receptor positive (estrogen and
  progesterone receptors), else 0; `HER2` is 1 if it is HER2-positive, else 0. Of the 442 training patients
  246 have `HR` = 1 and 138 have `HER2` = 1. (Hormone-receptor-positive, HER2-negative tumours entered the
  trial only if a 70-gene expression test classed them as high risk.)
- Arm: exactly one of the eight indicators is 1. The table gives the regimen of the first phase of the treatment
  as the trial recorded it, for a HER2-negative and for a HER2-positive patient of the arm, and the arrays the
  arm's patients were run on (see Scale):

  | feature | regimen of a HER2-negative patient | regimen of a HER2-positive patient | training patients, HER2-negative / HER2-positive | arrays |
  |---|---|---|---|---|
  | arm_Control | paclitaxel | paclitaxel + trastuzumab | 98 / 14 | 1, 2, 3 |
  | arm_VC | paclitaxel + ABT-888 (veliparib) + carboplatin | arm not open to these patients | 38 / 0 | 1 |
  | arm_AMG-386 | paclitaxel + AMG-386 (trebananib) | paclitaxel + AMG-386 (trebananib) + trastuzumab | 59 / 10 | 2 |
  | arm_MK-2206 | paclitaxel + MK-2206 | paclitaxel + MK-2206 + trastuzumab | 33 / 14 | 2 |
  | arm_N | paclitaxel + neratinib | paclitaxel + neratinib | 30 / 36 | 1 |
  | arm_Pembro | paclitaxel + pembrolizumab | arm not open to these patients | 46 / 0 | 3 |
  | arm_Pertuzumab | arm not open to these patients | paclitaxel + pertuzumab + trastuzumab | 0 / 28 | 3 |
  | arm_TDM1/P | arm not open to these patients | T-DM1 + pertuzumab (no paclitaxel) | 0 / 36 | 3 |

- Protein endpoints: each is the level of one protein, or of one phosphorylated or cleaved form of a protein, in
  tumour epithelium that was cut out of the pretreatment core biopsy by laser capture microdissection. The lysate was
  printed on an array and probed with one antibody for each endpoint (reverse-phase protein array); what is recorded
  is a spot intensity.
- Scale: the patients were run on three arrays (1, 2, 3 in the tables). Within an array, the intensity `i` of an
  endpoint is standardised as `x = (i - m) / s`, where `m` and `s` are the mean and the standard deviation of the
  endpoint's intensity over the training patients on that array, with the four receptor subtypes weighted to fixed
  shares: HR+HER2- 0.384, HR-HER2- 0.368, HR+HER2+ 0.158, HR-HER2+ 0.09. These are the shares the depositors used in their
  own normalisation, weighting the subtypes so that differences in their prevalence between arrays would not "warp"
  the scale. So `x = 0` is the mean intensity of the endpoint on the patient's array at that mix of subtypes, and one
  unit is one standard deviation between patients. `x` is linear in the intensity, not a logarithm: the
  distributions have a long upper tail (the table gives the 1st, 50th and 99th percentile; the largest training value
  of an endpoint lies between 2.32 and 16.45), and a spot without signal (intensity 0) holds the lowest value its
  endpoint can take on that array.
- Three arrays, one name: the arrays are separate print runs, and the standardisation aligns the mean and the
  spread of an endpoint between them, not what its antibody picked up. 21 training patients of the control arm
  were run on two arrays and hold the mean of their two values (the one value where only one array gave an
  intensity); their two values of an endpoint, taken over all endpoints both arrays carry, correlate at
  r = 0.55 and differ by a median of 0.54.
- No value: 20% of the training values. An array carries only some of the endpoints (the table says
  which), and single spots fail. An endpoint without a value is given the median of that endpoint over the training
  patients who have one: the 50th percentile in the table, a number between -0.46 and 0.06. Every arm but
  the control arm was run on one array, so an endpoint that this array does not carry holds that one number for
  every patient of the arm.
- The table. `feature` is the endpoint's name as deposited: a dot stands for a space, a hyphen or a bracket, and an
  `X` precedes a name that starts with a digit. The second column says the name in words. The accession is the one
  the platform record of the array (GPL28470) lists for the endpoint.

| feature | the name in words | UniProt accession (platform record) | arrays that carry it | training patients with a value | x of those patients: 1st, 50th, 99th percentile |
|---|---|---|---|---|---|
| A.RAF.S299 | A-RAF kinase, phosphorylated at Ser299 | P10398 | 1, 2, 3 | 99% | -1.03, -0.36, 3.35 |
| Acetyl.CoA.Carboxylase.S79 | acetyl-CoA carboxylase, phosphorylated at Ser79 | Q13085 | 1, 2, 3 | 99% | -1.01, -0.27, 4.39 |
| AKT.S473 | AKT kinase, phosphorylated at Ser473 | P31749 | 1, 2, 3 | 100% | -0.68, -0.39, 4.00 |
| AKT.T308 | AKT kinase, phosphorylated at Thr308 | P31749 | 1, 2, 3 | 100% | -0.83, -0.35, 4.25 |
| ALK.total | ALK receptor tyrosine kinase, total protein | Q9UM73 | 2 | 35% | -0.57, -0.13, 2.41 |
| ALK.Y1586 | ALK receptor tyrosine kinase, phosphorylated at Tyr1586 | Q9UM73 | 1, 2, 3 | 98% | -2.02, -0.08, 2.72 |
| ALK.Y1604 | ALK receptor tyrosine kinase, phosphorylated at Tyr1604 | Q9UM73 | 1, 2, 3 | 96% | -1.25, -0.22, 3.75 |
| AMPKa1.S485 | AMP-activated protein kinase, alpha-1 subunit, phosphorylated at Ser485 | Q13131 | 1, 2, 3 | 100% | -1.65, -0.16, 2.66 |
| AMPKb1.S108 | AMP-activated protein kinase, beta-1 subunit, phosphorylated at Ser108 | Q9Y478 | 1, 2, 3 | 100% | -1.82, -0.13, 2.74 |
| Androgen.Rec.S650 | androgen receptor, phosphorylated at Ser650 | P10275 | 3 | 36% | -0.45, -0.37, 4.20 |
| Androgen.Rec.total | androgen receptor, total protein | P10275 | 2, 3 | 66% | -0.73, -0.33, 4.07 |
| ATM.S1981 | ATM kinase, phosphorylated at Ser1981 | Q13315 | 1, 2, 3 | 97% | -2.63, -0.16, 2.45 |
| ATR.S428 | ATR kinase, phosphorylated at Ser428 | Q13535 | 1, 2, 3 | 97% | -1.71, -0.09, 2.41 |
| Aurora.A.T288.B.T232.C.T198 | Aurora kinases A, B and C, phosphorylated at Thr288 (A), Thr232 (B) or Thr198 (C); one antibody | Q9UQB9, Q96GD4, O14965 | 1, 2, 3 | 97% | -1.31, -0.23, 3.43 |
| B.catenin.S33.S37.T41 | beta-catenin, phosphorylated at Ser33, Ser37 and Thr41 | P35222 | 2, 3 | 67% | -1.73, -0.10, 2.85 |
| B.RAF.S445 | B-RAF kinase, phosphorylated at Ser445 | P15056 | 1, 2, 3 | 99% | -1.46, -0.25, 3.25 |
| BAD.S136 | BAD (BCL2-associated agonist of cell death), phosphorylated at Ser136 | Q92934 | 1, 2, 3 | 98% | -1.68, -0.24, 2.87 |
| BRCA1.S1524 | BRCA1, phosphorylated at Ser1524 | P38398 | 3 | 36% | -0.31, -0.12, 0.96 |
| C.RAF.S338 | C-RAF (RAF1) kinase, phosphorylated at Ser338 | P04049 | 2, 3 | 70% | -1.98, -0.10, 2.82 |
| cABL.T735 | c-ABL kinase, phosphorylated at Thr735 | P00519 | 1, 2, 3 | 97% | -1.45, -0.28, 3.20 |
| cABL.Y245 | c-ABL kinase, phosphorylated at Tyr245 | P00519 | 3 | 37% | -0.93, -0.32, 3.67 |
| Caspase.3..cleaved.D175 | caspase-3, the fragment cleaved at Asp175 | P42574 | 2, 3 | 70% | -1.67, -0.26, 3.33 |
| Caspase.7..cleaved.D198 | caspase-7, the fragment cleaved at Asp198 | P55210 | 1, 2, 3 | 100% | -1.70, -0.20, 2.80 |
| Caspase.9..cleaved.D330 | caspase-9, the fragment cleaved at Asp330 | P55211 | 1, 2, 3 | 99% | -1.78, -0.19, 2.38 |
| CD3.epsilon | CD3 epsilon chain of the T-cell receptor complex | P07766 | 3 | 36% | -1.07, -0.27, 2.43 |
| CD3.zeta | CD3 zeta chain of the T-cell receptor complex, by its name (the platform record annotates it as the epsilon chain) | P07766 | 3 | 36% | -1.69, -0.27, 2.70 |
| CHK1.S345 | checkpoint kinase 1 (CHK1), phosphorylated at Ser345 | O14757 | 1, 2, 3 | 99% | -2.62, -0.22, 2.53 |
| CHK2.S33.S35 | checkpoint kinase 2 (CHK2), phosphorylated at Ser33 and Ser35 | O96017 | 1, 2, 3 | 99% | -1.95, -0.24, 3.85 |
| cKIT.Y703 | c-KIT receptor tyrosine kinase, phosphorylated at Tyr703 | P10721 | 1, 2, 3 | 96% | -1.19, -0.13, 3.60 |
| Cofilin.S3 | cofilin, phosphorylated at Ser3 | P23528 | 1, 2, 3 | 97% | -1.25, -0.39, 3.31 |
| CREB.S133 | CREB transcription factor, phosphorylated at Ser133 | P16220 | 1, 2, 3 | 100% | -1.53, -0.18, 2.76 |
| Cyclin.A2.total | cyclin A2, total protein | P20248 | 1, 2, 3 | 99% | -1.55, -0.19, 3.10 |
| Cyclin.B1.total | cyclin B1, total protein | P14635 | 1, 2, 3 | 99% | -1.14, -0.30, 3.60 |
| Cyclin.D1.total | cyclin D1, total protein | P24385 | 1, 2, 3 | 99% | -1.02, -0.26, 4.23 |
| DNAPK.T2609 | DNA-dependent protein kinase, catalytic subunit, phosphorylated at Thr2609 | P78527 | 3 | 36% | -1.34, -0.08, 3.15 |
| E.cadherin.total | E-cadherin, total protein | P12830 | 1, 2, 3 | 99% | -1.86, -0.20, 2.86 |
| EGFR.total | EGFR (epidermal growth factor receptor), total protein | P00533 | 1, 2, 3 | 98% | -1.44, -0.21, 3.00 |
| EGFR.Y1068 | EGFR, phosphorylated at Tyr1068 | P00533 | 1, 2, 3 | 100% | -0.41, -0.31, 5.32 |
| EGFR.Y1148 | EGFR, phosphorylated at Tyr1148 | P00533 | 1, 2, 3 | 100% | -2.14, -0.08, 2.33 |
| EGFR.Y1173 | EGFR, phosphorylated at Tyr1173 | P00533 | 1, 2, 3 | 100% | -0.48, -0.31, 5.66 |
| EGFR.Y992 | EGFR, phosphorylated at Tyr992 | P00533 | 1, 2, 3 | 87% | -1.66, -0.07, 4.78 |
| eIF4E.S209 | translation initiation factor eIF4E, phosphorylated at Ser209 | P06730 | 1, 2, 3 | 97% | -1.46, -0.20, 3.43 |
| eIF4G.S1108 | translation initiation factor eIF4G, phosphorylated at Ser1108 | Q04637 | 1, 2, 3 | 99% | -1.12, -0.29, 3.83 |
| eNOS.NOSIII.S116 | endothelial nitric oxide synthase (eNOS, NOS III), phosphorylated at Ser116 | P29474 | 1, 2, 3 | 96% | -1.72, -0.13, 2.48 |
| eNOS.S113 | endothelial nitric oxide synthase (eNOS), phosphorylated at Ser113 | P29474 | 1, 2, 3 | 95% | -1.87, -0.18, 4.16 |
| Ephrin.A3.Y799.A4.Y799.A5.Y833 | Eph receptors A3, A4 and A5 (the deposit's name says Ephrin; its accessions are the receptors'), phosphorylated at Tyr799 (A3), Tyr799 (A4) or Tyr833 (A5); one antibody | P29320, P54764, P54756 | 2 | 33% | -1.95, -0.07, 2.27 |
| ERBB2.total | HER2 (ERBB2), total protein | P04626 | 1, 2, 3 | 100% | -0.77, -0.43, 3.16 |
| ERBB2.Y1248 | HER2 (ERBB2), phosphorylated at Tyr1248 | P04626 | 1, 2, 3 | 100% | -0.47, -0.30, 5.11 |
| ERBB2.Y877 | HER2 (ERBB2), phosphorylated at Tyr877 | P04626 | 1, 2, 3 | 99% | -1.57, -0.11, 3.24 |
| ERBB3.total | HER3 (ERBB3), total protein | P21860 | 1, 2, 3 | 100% | -1.42, -0.16, 3.15 |
| ERBB3.Y1289 | HER3 (ERBB3), phosphorylated at Tyr1289 | P21860 | 1, 2, 3 | 100% | -0.80, -0.30, 4.46 |
| ERBB4.total | HER4 (ERBB4), total protein | Q15303 | 1, 2, 3 | 99% | -1.13, -0.27, 4.02 |
| ERBB4.Y1284 | HER4 (ERBB4), phosphorylated at Tyr1284 | Q15303 | 1, 2 | 64% | -1.23, -0.28, 3.45 |
| ERK1.2.T202.Y204 | ERK1 and ERK2 (MAP kinases), phosphorylated at Thr202 and Tyr204 | P28482, P27361 | 1, 2, 3 | 100% | -1.32, -0.30, 2.78 |
| Estrogen.Rec.alpha.S118 | estrogen receptor alpha, phosphorylated at Ser118 | P03372 | 2, 3 | 70% | -1.81, -0.11, 3.31 |
| Estrogen.Rec.alpha.total | estrogen receptor alpha, total protein | P03372 | 1, 2, 3 | 99% | -2.12, -0.16, 3.44 |
| FADD.S194 | FADD (Fas-associated death domain protein), phosphorylated at Ser194 | Q13158 | 1, 2, 3 | 99% | -1.11, -0.32, 3.51 |
| FAK.Y397 | focal adhesion kinase (FAK), phosphorylated at Tyr397 | Q05397 | 3 | 36% | -1.65, -0.29, 2.76 |
| FAK.Y576.Y577 | focal adhesion kinase (FAK), phosphorylated at Tyr576 and Tyr577 | Q05397 | 1, 2, 3 | 97% | -1.46, -0.18, 4.26 |
| FOXO1.S256 | FOXO1 transcription factor, phosphorylated at Ser256 | Q12778 | 1, 2, 3 | 100% | -1.67, -0.21, 3.10 |
| FOXO1.T24.FOXO3a.T32 | FOXO1 phosphorylated at Thr24 or FOXO3a phosphorylated at Thr32; one antibody | Q12778, O43524 | 1, 2, 3 | 100% | -1.43, -0.23, 3.89 |
| FOXO3a.S253 | FOXO3a transcription factor, phosphorylated at Ser253 | O43524 | 1, 2, 3 | 100% | -2.44, -0.04, 3.66 |
| GSK3aB.S21.S9 | glycogen synthase kinase 3, alpha phosphorylated at Ser21 or beta phosphorylated at Ser9; one antibody | P49840, P49841 | 1, 2, 3 | 100% | -1.53, -0.16, 2.90 |
| H2A.X.S139 | histone H2A.X, phosphorylated at Ser139 | P16104 | 3 | 36% | -1.03, -0.28, 3.13 |
| Heregulin.total | heregulin (neuregulin-1), total protein | Q02297 | 1, 2, 3 | 99% | -1.83, -0.21, 2.81 |
| Histone.H3.S10 | histone H3, phosphorylated at Ser10 | P68431, P84243, Q71DI3 | 1, 2, 3 | 94% | -1.96, -0.13, 2.94 |
| HLA.DR.DP.DQ.DX.total | HLA class II antigens DR, DP, DQ and DX, total protein; one antibody | P01920, Q30154, P79483, P20036, P13762, P05538, P04229, P01909, P01906, P01903, P04440 | 3 | 36% | -0.40, -0.37, 3.73 |
| HLA.DR.total | HLA-DR (HLA class II), total protein | P01903, P04229, P13762, P79483, Q30154 | 3 | 36% | -0.37, -0.22, 3.55 |
| IGF1R.total | IGF-1 receptor, total protein | P08069 | 1, 2 | 63% | -0.54, -0.21, 5.76 |
| IGF1R.Y1131.IR.Y1146 | IGF-1 receptor phosphorylated at Tyr1131 or insulin receptor phosphorylated at Tyr1146; one antibody | P06213, P08069 | 1, 2, 3 | 100% | -1.49, -0.15, 4.01 |
| IGF1R.Y1135.Y1136.IR.Y1150.Y1151 | IGF-1 receptor phosphorylated at Tyr1135 and Tyr1136 or insulin receptor phosphorylated at Tyr1150 and Tyr1151; one antibody | P06213, P08069 | 1, 2 | 65% | -1.39, -0.21, 4.73 |
| IGFBP5.total | IGF-binding protein 5, total protein | P24593 | 1 | 32% | -0.98, -0.22, 2.83 |
| IkBa.S32.S36 | IkB-alpha (inhibitor of NF-kB), phosphorylated at Ser32 and Ser36 | P25963 | 1, 2, 3 | 99% | -2.67, 0.04, 2.06 |
| Insulin.Rec.beta.total | insulin receptor, beta subunit, total protein | P06213 | 1, 2 | 64% | -1.00, -0.32, 4.84 |
| IRS1.S612 | insulin receptor substrate 1, phosphorylated at Ser612 | P35568 | 1, 2, 3 | 100% | -1.67, -0.19, 3.43 |
| JAK1.Y1022.Y1023 | JAK1 kinase, phosphorylated at Tyr1022 and Tyr1023 | P23458 | 1, 2, 3 | 97% | -1.86, -0.11, 3.18 |
| JAK2.Y1007 | JAK2 kinase, phosphorylated at Tyr1007 | O60674 | 1, 2, 3 | 95% | -1.39, -0.17, 3.23 |
| Ki67.total | Ki-67 proliferation antigen, total protein | P46013 | 1, 2, 3 | 99% | -0.80, -0.36, 4.01 |
| LC3B.total | LC3B (autophagy protein), total protein | Q9GZQ8 | 1, 2, 3 | 99% | -1.10, -0.23, 3.53 |
| MCSF.Rec.Y723 | M-CSF receptor (CSF1R), phosphorylated at Tyr723 | P07333 | 1, 2 | 62% | -1.84, -0.17, 2.46 |
| MDM2.S166 | MDM2, phosphorylated at Ser166 | Q00987 | 3 | 37% | -1.78, -0.09, 2.49 |
| MEK1.2.S217.S221 | MEK1 and MEK2 kinases, phosphorylated at Ser217 and Ser221 | Q02750 | 1, 2, 3 | 100% | -1.52, -0.27, 3.27 |
| MET.total | MET receptor tyrosine kinase, total protein | P08581 | 1, 2 | 62% | -1.34, -0.17, 3.30 |
| MET.Y1234.Y1235 | MET receptor tyrosine kinase, phosphorylated at Tyr1234 and Tyr1235 | P08581 | 1, 2, 3 | 99% | -1.80, -0.12, 2.79 |
| MLH1.total | MLH1 (DNA mismatch repair), total protein | P40692 | 2, 3 | 70% | -1.27, -0.25, 3.73 |
| MSH2.total | MSH2 (DNA mismatch repair), total protein | P43246 | 3 | 36% | -0.91, -0.40, 3.24 |
| MSH6.total | MSH6 (DNA mismatch repair), total protein | P52701 | 2, 3 | 66% | -0.98, -0.24, 4.14 |
| MSK1.S360 | MSK1 kinase, phosphorylated at Ser360 | O75582 | 3 | 37% | -0.65, -0.34, 3.68 |
| mTOR.S2448 | mTOR kinase, phosphorylated at Ser2448 | P42345 | 1, 2, 3 | 99% | -1.61, -0.15, 2.48 |
| mTOR.total | mTOR kinase, total protein | P42345 | 1, 2 | 64% | -1.69, -0.17, 3.37 |
| NFkB.p65.S536 | NF-kB p65 (RelA), phosphorylated at Ser536 | Q04206 | 1, 2, 3 | 93% | -1.24, -0.20, 3.15 |
| p27.T187 | p27 (cyclin-dependent kinase inhibitor 1B), phosphorylated at Thr187 | P46527 | 1, 2, 3 | 99% | -1.56, -0.21, 3.30 |
| p38.MAPK.T180.Y182 | p38 MAP kinase, phosphorylated at Thr180 and Tyr182 | P53778, O15264, Q15759, Q16539 | 1, 2, 3 | 99% | -1.04, -0.34, 3.66 |
| p53.S15 | p53, phosphorylated at Ser15 | P04637 | 1, 2, 3 | 99% | -0.47, -0.32, 4.32 |
| p53.total | p53, total protein | P04637 | 3 | 37% | -0.77, -0.46, 3.23 |
| p70S6K.S371 | p70 S6 kinase, phosphorylated at Ser371 | P23443 | 1, 2, 3 | 99% | -1.27, -0.20, 4.66 |
| p70S6K.T389 | p70 S6 kinase, phosphorylated at Thr389 | P23443 | 1, 2, 3 | 99% | -0.96, -0.24, 5.15 |
| p70S6K.T412 | p70 S6 kinase, phosphorylated at Thr412 | P23443 | 1, 2, 3 | 99% | -1.27, -0.22, 4.15 |
| p90RSK.S380 | p90 ribosomal S6 kinase (RSK), phosphorylated at Ser380 | Q15418 | 1, 2, 3 | 96% | -1.35, -0.27, 3.13 |
| PARP..cleaved.D214 | PARP, the fragment cleaved at Asp214 | P09874 | 1, 2, 3 | 100% | -0.89, -0.22, 3.59 |
| PARP.total | PARP, total protein | P09874 | 1, 2 | 64% | -2.10, 0.06, 2.42 |
| PD1..Nivolumab. | PD-1, detected with the therapeutic antibody nivolumab | Q15116 | 3 | 36% | -2.69, -0.04, 2.28 |
| PD1..Pembrolizumab. | PD-1, detected with the therapeutic antibody pembrolizumab | Q15116 | 3 | 35% | -2.03, -0.26, 2.62 |
| PDGFRa.Y754 | PDGF receptor alpha, phosphorylated at Tyr754 | P16234 | 1, 2 | 61% | -1.25, -0.26, 2.71 |
| PDGFRb.Y751 | PDGF receptor beta, phosphorylated at Tyr751 | P09619 | 1, 2, 3 | 96% | -1.71, -0.20, 3.21 |
| PDL1..22C3. | PD-L1, detected with antibody clone 22C3 | Q9NZQ7 | 3 | 36% | -1.84, -0.25, 2.62 |
| PDL1..28.8. | PD-L1, detected with antibody clone 28-8 | Q9NZQ7 | 3 | 36% | -1.93, -0.19, 2.53 |
| PDL1..Atezolizumab. | PD-L1, detected with the therapeutic antibody atezolizumab | Q9NZQ7 | 3 | 36% | -1.98, -0.20, 2.59 |
| PDL1..E1L3N. | PD-L1, detected with antibody clone E1L3N | Q9NZQ7 | 2, 3 | 66% | -1.42, -0.26, 3.77 |
| PDL1..SP142. | PD-L1, detected with antibody clone SP142 | Q9NZQ7 | 3 | 36% | -0.79, -0.25, 5.26 |
| PI3K.p85.Y458.p55.Y199 | PI3-kinase regulatory subunits, p85 phosphorylated at Tyr458 or p55 phosphorylated at Tyr199; one antibody | Q92569, P27986, O00459 | 1, 2, 3 | 99% | -1.62, -0.17, 3.57 |
| PLK1.T210 | polo-like kinase 1 (PLK1), phosphorylated at Thr210 | P53350 | 1, 2, 3 | 99% | -2.34, -0.06, 2.33 |
| PTEN.S380 | PTEN, phosphorylated at Ser380 | P60484 | 1, 2, 3 | 99% | -1.71, -0.19, 3.06 |
| PTEN.total | PTEN, total protein | P60484 | 1, 2, 3 | 97% | -2.09, 0.04, 2.26 |
| RB.S780 | retinoblastoma protein (RB), phosphorylated at Ser780 | P06400 | 1, 2, 3 | 96% | -1.33, -0.17, 3.14 |
| RET.Y905 | RET receptor tyrosine kinase, phosphorylated at Tyr905 | P07949 | 1, 2 | 64% | -1.24, -0.27, 4.56 |
| RON.Y1353 | RON receptor tyrosine kinase, phosphorylated at Tyr1353 | Q04912 | 1, 2 | 62% | -2.29, -0.16, 2.56 |
| ROS.Y2274 | ROS1 receptor tyrosine kinase, phosphorylated at Tyr2274 | P08922 | 1, 2 | 62% | -1.64, -0.23, 3.49 |
| RSK3.T356.S360 | RSK3 kinase, phosphorylated at Thr356 and Ser360 | Q15349 | 2, 3 | 65% | -1.36, -0.26, 2.01 |
| RTK.ROR1.total | ROR1 (receptor tyrosine kinase-like orphan receptor 1), total protein | Q01973 | 1, 2, 3 | 99% | -2.18, -0.11, 2.31 |
| S6RP.S240.S244 | ribosomal protein S6, phosphorylated at Ser240 and Ser244 | P62753 | 1, 2, 3 | 99% | -0.76, -0.30, 5.12 |
| SGK.S78 | serum- and glucocorticoid-regulated kinase (SGK), phosphorylated at Ser78 | O00141 | 2, 3 | 70% | -1.86, -0.09, 3.22 |
| SHC.Y317 | SHC adaptor protein, phosphorylated at Tyr317 | Q6S5L8, P98077, Q92529, P29353 | 1, 2, 3 | 100% | -1.04, -0.30, 4.78 |
| SRC.Y527 | SRC kinase, phosphorylated at Tyr527 | P12931 | 1, 2, 3 | 96% | -1.61, -0.14, 3.55 |
| STAT1.Y701 | STAT1, phosphorylated at Tyr701 | P42224 | 1, 2, 3 | 100% | -1.30, -0.17, 3.58 |
| STAT3.S727 | STAT3, phosphorylated at Ser727 | P40763 | 1, 2, 3 | 97% | -1.07, -0.17, 3.77 |
| STAT3.Y705 | STAT3, phosphorylated at Tyr705 | P40763 | 1, 2, 3 | 99% | -1.54, -0.12, 3.12 |
| STAT5.Y694 | STAT5, phosphorylated at Tyr694 | P42229 | 1, 2, 3 | 98% | -0.60, -0.28, 5.95 |
| Survivin.total | survivin, total protein | O15392 | 1, 2 | 62% | -1.91, -0.15, 2.57 |
| TIE2.S1119 | TIE2 receptor tyrosine kinase, phosphorylated at Ser1119 | Q02763 | 1, 2 | 65% | -1.84, -0.23, 3.60 |
| TIE2.total | TIE2 receptor tyrosine kinase, total protein | Q02763 | 2 | 36% | -1.91, -0.06, 2.52 |
| TIE2.Y992 | TIE2 receptor tyrosine kinase, phosphorylated at Tyr992 | Q02763 | 1, 2 | 65% | -1.98, -0.20, 3.16 |
| Tuberin.TSC2.Y1571 | tuberin (TSC2), phosphorylated at Tyr1571 | P49815 | 2, 3 | 64% | -1.57, -0.10, 3.05 |
| TYK2.Y1054.Y1055 | TYK2 kinase, phosphorylated at Tyr1054 and Tyr1055 | P29597 | 3 | 37% | -0.68, -0.34, 4.43 |
| VEGFR2.Y996 | VEGF receptor 2, phosphorylated at Tyr996 | P35968 | 1, 2, 3 | 96% | -1.45, -0.15, 3.39 |
| X4EBP1.S65 | 4E-BP1 (translation repressor), phosphorylated at Ser65 | Q13541 | 1, 2, 3 | 99% | -1.39, -0.21, 2.89 |
| X4EBP1.T70 | 4E-BP1 (translation repressor), phosphorylated at Thr70 | Q13541 | 3 | 37% | -1.00, -0.24, 2.44 |
| YAP.S127 | YAP transcription coactivator, phosphorylated at Ser127 | P46937 | 1, 2, 3 | 96% | -1.57, -0.18, 2.80 |
| ZAP70.Y319.SYK.Y352 | ZAP-70 phosphorylated at Tyr319 or SYK phosphorylated at Tyr352; one antibody | P43403, P43405 | 3 | 37% | -1.39, -0.12, 2.88 |

- Nothing else is given: not which array a patient was run on, no gene expression, no age, tumour size, grade or
  nodal status, and nothing recorded after treatment started.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 149), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 149), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score over the patients of the hidden test set, all arms
together; only the ranking of the patients matters (a constant score gives 0.5). The scores reported are AUROC and,
counting score > 0 as a positive prediction, accuracy, sensitivity, specificity and the share predicted to reach a
pathological complete response.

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
