"""I-SPY2 neoadjuvant breast cancer trial: reverse-phase protein array (RPPA) data of the pretreatment biopsy.

  CLN-09 breast_cancer_treatment_response   pathological complete response (pCR) after neoadjuvant treatment

Source: NCBI GEO series GSE196093, "I-SPY2-990 mRNA/RPPA Data Resource: RPPA component" (platform GPL28470; Wolf et
al. 2022, Cancer Cell 40:609; trial NCT01042379): 736 patients of eight arms, one record each, with 139 RPPA endpoints
measured in laser-capture-microdissected tumour epithelium of the pretreatment core biopsy, on three arrays. Read: the
sample characteristics of the series matrix (receptor status, arm, response, array) and the depositors' raw
intensities of each array. Read as checks: the series' normalised values with the depositors' raw-to-normalised
constants (every deposited value is reproduced from the raw intensities, `deposit_check`), the SOFT file (the same
records, and the platform table that names each endpoint's protein and antibody) and the sample characteristics of
the companion series GSE194040, where the same patients' receptor status, arm and response were deposited a second
time (its MammaPrint class is stored as an audit array, never an input).

Items are patients; 40 control patients run on two arrays get the mean of their two values, as the depositors did.
Inputs: HR, HER2, one indicator per arm and all 139 endpoints. An endpoint is its raw intensity standardised within
its array, x = (i - m) / s, with m and s the mean and standard deviation over the *training* patients on that array,
the four receptor subtypes weighted to the depositors' shares; an endpoint without a raw intensity on any of the
patient's arrays takes its training median. Label: `pcr` of the sample record. Split: patients in ascending order of
sha256("0:" + patient id), 60 / 20 / 20.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import re
import warnings
from pathlib import Path

import numpy as np

from . import fetch, raw

SOURCE = "ispy2"
TASK = "breast_cancer_treatment_response"
SEED = 0
MIN_TRAIN_MEASURED = 5      # training values an endpoint needs for its fill, and each receptor subtype on each array
                            # that carries it for its standardisation (the smallest count is 7)

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"
FILES = {  # file name -> (url, sha256)
    "GSE196093_series_matrix.txt.gz": (
        f"{GEO}/GSE196nnn/GSE196093/matrix/GSE196093_series_matrix.txt.gz",
        "af2acb4c465bab181c847e351a632489a4bb514784d4964ecdf2e53d771462e7"),
    "GSE196093_family.soft.gz": (
        f"{GEO}/GSE196nnn/GSE196093/soft/GSE196093_family.soft.gz",
        "37d6b887a4cac5dc3f65664897afddd386112b70b0eed7218b1cb4a45765dc7a"),
    "GSE196093_ISPY2_RPPAdat_139endpts_RPPA1_raw_DeID.csv.gz": (
        f"{GEO}/GSE196nnn/GSE196093/suppl/GSE196093_ISPY2_RPPAdat_139endpts_RPPA1_raw_DeID.csv.gz",
        "4f613292c85a5e9c7a0e3e4512a4e67b884e950abdbe57a09f94d210d5a943d6"),
    "GSE196093_ISPY2_RPPAdat_139endpts_RPPA2_raw_DeID.csv.gz": (
        f"{GEO}/GSE196nnn/GSE196093/suppl/GSE196093_ISPY2_RPPAdat_139endpts_RPPA2_raw_DeID.csv.gz",
        "c76e14faeba343786528d3a5fa333a033001728dd573262810bbb2584aa675dc"),
    "GSE196093_ISPY2_RPPAdat_139endpts_RPPA3_raw_DeID.csv.gz": (
        f"{GEO}/GSE196nnn/GSE196093/suppl/GSE196093_ISPY2_RPPAdat_139endpts_RPPA3_raw_DeID.csv.gz",
        "f01687aacd42595c3134934df61bbedb88f32aab848f48579abcff5f9f898065"),
    "GSE196093_ISPY2_990_RawToNorm_Params_RPPA1b.csv.gz": (
        f"{GEO}/GSE196nnn/GSE196093/suppl/GSE196093_ISPY2_990_RawToNorm_Params_RPPA1b.csv.gz",
        "a21457e11b7981ab90b0cfd80e798e0a0753ad9f8f3c35214a9278a515c40af6"),
    "GSE196093_ISPY2_990_RawToNorm_Params_RPPA2.csv.gz": (
        f"{GEO}/GSE196nnn/GSE196093/suppl/GSE196093_ISPY2_990_RawToNorm_Params_RPPA2.csv.gz",
        "703aad0c75845a05394e41087181c1ba3b44af8b7c3a19b5fb295500ed51e035"),
    "GSE196093_ISPY2_990_RawToNorm_Params_RPPA3b.csv.gz": (
        f"{GEO}/GSE196nnn/GSE196093/suppl/GSE196093_ISPY2_990_RawToNorm_Params_RPPA3b.csv.gz",
        "3a6fec4440c9e1f42547bbd331b6639f513c7b21eb17f1e131eeae358a0cf448"),
    "GSE194040-GPL20078_series_matrix.txt.gz": (
        f"{GEO}/GSE194nnn/GSE194040/matrix/GSE194040-GPL20078_series_matrix.txt.gz",
        "8a7e5d56cb7523812a44b58daa7236b4f09a726cc028d0ab0b4384a759702a98"),
    "GSE194040-GPL30493_series_matrix.txt.gz": (
        f"{GEO}/GSE194nnn/GSE194040/matrix/GSE194040-GPL30493_series_matrix.txt.gz",
        "20aa7bd22d2352a4d96dfbd381b7100443be10dedfbab56223a786b96b80cb19"),
}

N_PATIENTS, N_ENDPOINTS = 736, 139
CHARACTERISTICS = ("her2", "hr", "pcr", "arm", "arm (short name)", "rppa array (normalization key)")
# The arms in the order of the series' own description, and the regimen the deposit's `arm` field records for each arm
# and HER2 status. A pair that is not a key did not occur and stops the preparation.
ARMS = ("Control", "VC", "AMG-386", "MK-2206", "N", "Pembro", "Pertuzumab", "TDM1/P")
REGIMEN = {("Control", 0): "Paclitaxel", ("Control", 1): "Paclitaxel + Trastuzumab",
           ("VC", 0): "Paclitaxel + ABT 888 + Carboplatin",
           ("AMG-386", 0): "Paclitaxel + AMG-386", ("AMG-386", 1): "Paclitaxel + AMG-386 + Trastuzumab",
           ("MK-2206", 0): "Paclitaxel + MK-2206", ("MK-2206", 1): "Paclitaxel + MK-2206 + Trastuzumab",
           ("N", 0): "Paclitaxel + Neratinib", ("N", 1): "Paclitaxel + Neratinib",
           ("Pembro", 0): "Paclitaxel + Pembrolizumab",
           ("Pertuzumab", 1): "Paclitaxel + Pertuzumab + Trastuzumab",
           ("TDM1/P", 1): "T-DM1 + Pertuzumab"}
# The three arrays: the name in the deposit's array field -> (the tag of its raw file, the tag of its constants file).
ARRAYS = {"RPPA.1": ("RPPA1", "RPPA1b"), "RPPA.2": ("RPPA2", "RPPA2"), "RPPA.3": ("RPPA3", "RPPA3b")}
# The deposit's array field of a patient -> the arrays her sample was run on.
ARRAY_KEY = {"RPPA.1": ("RPPA.1",), "RPPA.2": ("RPPA.2",), "RPPA.3": ("RPPA.3",),
             "RPPA.1 & RPPA.2 (ave)": ("RPPA.1", "RPPA.2"), "RPPA.2 & RPPA.3 (ave)": ("RPPA.2", "RPPA.3")}
# Six endpoints are spelled differently in the three raw files than in the series matrix, the constants files and the
# platform record; with this map every deposited value of these six rows is reproduced from the raw intensities.
RAW_NAME = {"4EBP1.S65": "X4EBP1.S65", "4EBP1.T70": "X4EBP1.T70", "Cyclin.A.total": "Cyclin.A2.total",
            "PI3K.p85.Y485.p55.Y199": "PI3K.p85.Y458.p55.Y199", "TIE2.Y1119": "TIE2.S1119",
            "Caspase.3..cleaved.S175": "Caspase.3..cleaved.D175"}
SUBTYPES = {(1, 0): "HR+HER2-", (0, 0): "HR-HER2-", (1, 1): "HR+HER2+", (0, 1): "HR-HER2+"}
# The receptor-subtype mix the depositors drew their subsamples to (the sample records' data-processing text).
DEPOSITORS_SUBTYPE_SHARES = {"HR+HER2-": 0.384, "HR-HER2-": 0.368, "HR+HER2+": 0.158, "HR-HER2+": 0.09}
RECEPTORS = {"HR": "hormone receptor status of the tumour (estrogen and progesterone receptors)",
             "HER2": "HER2 status of the tumour"}

# The 139 endpoints in the order of the series matrix, each with what its name says in words. The name is the
# deposit's: `.` stands for a space, a hyphen or a bracket, and R put an `X` before a name that starts with a digit.
ENDPOINTS = (
    ("A.RAF.S299", "A-RAF kinase, phosphorylated at Ser299"),
    ("Acetyl.CoA.Carboxylase.S79", "acetyl-CoA carboxylase, phosphorylated at Ser79"),
    ("AKT.S473", "AKT kinase, phosphorylated at Ser473"),
    ("AKT.T308", "AKT kinase, phosphorylated at Thr308"),
    ("ALK.total", "ALK receptor tyrosine kinase, total protein"),
    ("ALK.Y1586", "ALK receptor tyrosine kinase, phosphorylated at Tyr1586"),
    ("ALK.Y1604", "ALK receptor tyrosine kinase, phosphorylated at Tyr1604"),
    ("AMPKa1.S485", "AMP-activated protein kinase, alpha-1 subunit, phosphorylated at Ser485"),
    ("AMPKb1.S108", "AMP-activated protein kinase, beta-1 subunit, phosphorylated at Ser108"),
    ("Androgen.Rec.S650", "androgen receptor, phosphorylated at Ser650"),
    ("Androgen.Rec.total", "androgen receptor, total protein"),
    ("ATM.S1981", "ATM kinase, phosphorylated at Ser1981"),
    ("ATR.S428", "ATR kinase, phosphorylated at Ser428"),
    ("Aurora.A.T288.B.T232.C.T198", "Aurora kinases A, B and C, phosphorylated at Thr288 (A), Thr232 (B) or Thr198 (C); one antibody"),
    ("B.catenin.S33.S37.T41", "beta-catenin, phosphorylated at Ser33, Ser37 and Thr41"),
    ("B.RAF.S445", "B-RAF kinase, phosphorylated at Ser445"),
    ("BAD.S136", "BAD (BCL2-associated agonist of cell death), phosphorylated at Ser136"),
    ("BRCA1.S1524", "BRCA1, phosphorylated at Ser1524"),
    ("C.RAF.S338", "C-RAF (RAF1) kinase, phosphorylated at Ser338"),
    ("cABL.T735", "c-ABL kinase, phosphorylated at Thr735"),
    ("cABL.Y245", "c-ABL kinase, phosphorylated at Tyr245"),
    ("Caspase.3..cleaved.D175", "caspase-3, the fragment cleaved at Asp175"),
    ("Caspase.7..cleaved.D198", "caspase-7, the fragment cleaved at Asp198"),
    ("Caspase.9..cleaved.D330", "caspase-9, the fragment cleaved at Asp330"),
    ("CD3.epsilon", "CD3 epsilon chain of the T-cell receptor complex"),
    ("CD3.zeta", "CD3 zeta chain of the T-cell receptor complex, by its name (the platform record annotates it as the epsilon chain)"),
    ("CHK1.S345", "checkpoint kinase 1 (CHK1), phosphorylated at Ser345"),
    ("CHK2.S33.S35", "checkpoint kinase 2 (CHK2), phosphorylated at Ser33 and Ser35"),
    ("cKIT.Y703", "c-KIT receptor tyrosine kinase, phosphorylated at Tyr703"),
    ("Cofilin.S3", "cofilin, phosphorylated at Ser3"),
    ("CREB.S133", "CREB transcription factor, phosphorylated at Ser133"),
    ("Cyclin.A2.total", "cyclin A2, total protein"),
    ("Cyclin.B1.total", "cyclin B1, total protein"),
    ("Cyclin.D1.total", "cyclin D1, total protein"),
    ("DNAPK.T2609", "DNA-dependent protein kinase, catalytic subunit, phosphorylated at Thr2609"),
    ("E.cadherin.total", "E-cadherin, total protein"),
    ("EGFR.total", "EGFR (epidermal growth factor receptor), total protein"),
    ("EGFR.Y1068", "EGFR, phosphorylated at Tyr1068"),
    ("EGFR.Y1148", "EGFR, phosphorylated at Tyr1148"),
    ("EGFR.Y1173", "EGFR, phosphorylated at Tyr1173"),
    ("EGFR.Y992", "EGFR, phosphorylated at Tyr992"),
    ("eIF4E.S209", "translation initiation factor eIF4E, phosphorylated at Ser209"),
    ("eIF4G.S1108", "translation initiation factor eIF4G, phosphorylated at Ser1108"),
    ("eNOS.NOSIII.S116", "endothelial nitric oxide synthase (eNOS, NOS III), phosphorylated at Ser116"),
    ("eNOS.S113", "endothelial nitric oxide synthase (eNOS), phosphorylated at Ser113"),
    ("Ephrin.A3.Y799.A4.Y799.A5.Y833", "Eph receptors A3, A4 and A5 (the deposit's name says Ephrin; its accessions are the "
                                       "receptors'), phosphorylated at Tyr799 (A3), Tyr799 (A4) or Tyr833 (A5); one antibody"),
    ("ERBB2.total", "HER2 (ERBB2), total protein"),
    ("ERBB2.Y1248", "HER2 (ERBB2), phosphorylated at Tyr1248"),
    ("ERBB2.Y877", "HER2 (ERBB2), phosphorylated at Tyr877"),
    ("ERBB3.total", "HER3 (ERBB3), total protein"),
    ("ERBB3.Y1289", "HER3 (ERBB3), phosphorylated at Tyr1289"),
    ("ERBB4.total", "HER4 (ERBB4), total protein"),
    ("ERBB4.Y1284", "HER4 (ERBB4), phosphorylated at Tyr1284"),
    ("ERK1.2.T202.Y204", "ERK1 and ERK2 (MAP kinases), phosphorylated at Thr202 and Tyr204"),
    ("Estrogen.Rec.alpha.S118", "estrogen receptor alpha, phosphorylated at Ser118"),
    ("Estrogen.Rec.alpha.total", "estrogen receptor alpha, total protein"),
    ("FADD.S194", "FADD (Fas-associated death domain protein), phosphorylated at Ser194"),
    ("FAK.Y397", "focal adhesion kinase (FAK), phosphorylated at Tyr397"),
    ("FAK.Y576.Y577", "focal adhesion kinase (FAK), phosphorylated at Tyr576 and Tyr577"),
    ("FOXO1.S256", "FOXO1 transcription factor, phosphorylated at Ser256"),
    ("FOXO1.T24.FOXO3a.T32", "FOXO1 phosphorylated at Thr24 or FOXO3a phosphorylated at Thr32; one antibody"),
    ("FOXO3a.S253", "FOXO3a transcription factor, phosphorylated at Ser253"),
    ("GSK3aB.S21.S9", "glycogen synthase kinase 3, alpha phosphorylated at Ser21 or beta phosphorylated at Ser9; one antibody"),
    ("H2A.X.S139", "histone H2A.X, phosphorylated at Ser139"),
    ("Heregulin.total", "heregulin (neuregulin-1), total protein"),
    ("Histone.H3.S10", "histone H3, phosphorylated at Ser10"),
    ("HLA.DR.DP.DQ.DX.total", "HLA class II antigens DR, DP, DQ and DX, total protein; one antibody"),
    ("HLA.DR.total", "HLA-DR (HLA class II), total protein"),
    ("IGF1R.total", "IGF-1 receptor, total protein"),
    ("IGF1R.Y1131.IR.Y1146", "IGF-1 receptor phosphorylated at Tyr1131 or insulin receptor phosphorylated at Tyr1146; one antibody"),
    ("IGF1R.Y1135.Y1136.IR.Y1150.Y1151", "IGF-1 receptor phosphorylated at Tyr1135 and Tyr1136 or insulin receptor phosphorylated at "
                                         "Tyr1150 and Tyr1151; one antibody"),
    ("IGFBP5.total", "IGF-binding protein 5, total protein"),
    ("IkBa.S32.S36", "IkB-alpha (inhibitor of NF-kB), phosphorylated at Ser32 and Ser36"),
    ("Insulin.Rec.beta.total", "insulin receptor, beta subunit, total protein"),
    ("IRS1.S612", "insulin receptor substrate 1, phosphorylated at Ser612"),
    ("JAK1.Y1022.Y1023", "JAK1 kinase, phosphorylated at Tyr1022 and Tyr1023"),
    ("JAK2.Y1007", "JAK2 kinase, phosphorylated at Tyr1007"),
    ("Ki67.total", "Ki-67 proliferation antigen, total protein"),
    ("LC3B.total", "LC3B (autophagy protein), total protein"),
    ("MCSF.Rec.Y723", "M-CSF receptor (CSF1R), phosphorylated at Tyr723"),
    ("MDM2.S166", "MDM2, phosphorylated at Ser166"),
    ("MEK1.2.S217.S221", "MEK1 and MEK2 kinases, phosphorylated at Ser217 and Ser221"),
    ("MET.total", "MET receptor tyrosine kinase, total protein"),
    ("MET.Y1234.Y1235", "MET receptor tyrosine kinase, phosphorylated at Tyr1234 and Tyr1235"),
    ("MLH1.total", "MLH1 (DNA mismatch repair), total protein"),
    ("MSH2.total", "MSH2 (DNA mismatch repair), total protein"),
    ("MSH6.total", "MSH6 (DNA mismatch repair), total protein"),
    ("MSK1.S360", "MSK1 kinase, phosphorylated at Ser360"),
    ("mTOR.S2448", "mTOR kinase, phosphorylated at Ser2448"),
    ("mTOR.total", "mTOR kinase, total protein"),
    ("NFkB.p65.S536", "NF-kB p65 (RelA), phosphorylated at Ser536"),
    ("p27.T187", "p27 (cyclin-dependent kinase inhibitor 1B), phosphorylated at Thr187"),
    ("p38.MAPK.T180.Y182", "p38 MAP kinase, phosphorylated at Thr180 and Tyr182"),
    ("p53.S15", "p53, phosphorylated at Ser15"),
    ("p53.total", "p53, total protein"),
    ("p70S6K.S371", "p70 S6 kinase, phosphorylated at Ser371"),
    ("p70S6K.T389", "p70 S6 kinase, phosphorylated at Thr389"),
    ("p70S6K.T412", "p70 S6 kinase, phosphorylated at Thr412"),
    ("p90RSK.S380", "p90 ribosomal S6 kinase (RSK), phosphorylated at Ser380"),
    ("PARP..cleaved.D214", "PARP, the fragment cleaved at Asp214"),
    ("PARP.total", "PARP, total protein"),
    ("PD1..Nivolumab.", "PD-1, detected with the therapeutic antibody nivolumab"),
    ("PD1..Pembrolizumab.", "PD-1, detected with the therapeutic antibody pembrolizumab"),
    ("PDGFRa.Y754", "PDGF receptor alpha, phosphorylated at Tyr754"),
    ("PDGFRb.Y751", "PDGF receptor beta, phosphorylated at Tyr751"),
    ("PDL1..22C3.", "PD-L1, detected with antibody clone 22C3"),
    ("PDL1..28.8.", "PD-L1, detected with antibody clone 28-8"),
    ("PDL1..Atezolizumab.", "PD-L1, detected with the therapeutic antibody atezolizumab"),
    ("PDL1..E1L3N.", "PD-L1, detected with antibody clone E1L3N"),
    ("PDL1..SP142.", "PD-L1, detected with antibody clone SP142"),
    ("PI3K.p85.Y458.p55.Y199", "PI3-kinase regulatory subunits, p85 phosphorylated at Tyr458 or p55 phosphorylated at Tyr199; one antibody"),
    ("PLK1.T210", "polo-like kinase 1 (PLK1), phosphorylated at Thr210"),
    ("PTEN.S380", "PTEN, phosphorylated at Ser380"),
    ("PTEN.total", "PTEN, total protein"),
    ("RB.S780", "retinoblastoma protein (RB), phosphorylated at Ser780"),
    ("RET.Y905", "RET receptor tyrosine kinase, phosphorylated at Tyr905"),
    ("RON.Y1353", "RON receptor tyrosine kinase, phosphorylated at Tyr1353"),
    ("ROS.Y2274", "ROS1 receptor tyrosine kinase, phosphorylated at Tyr2274"),
    ("RSK3.T356.S360", "RSK3 kinase, phosphorylated at Thr356 and Ser360"),
    ("RTK.ROR1.total", "ROR1 (receptor tyrosine kinase-like orphan receptor 1), total protein"),
    ("S6RP.S240.S244", "ribosomal protein S6, phosphorylated at Ser240 and Ser244"),
    ("SGK.S78", "serum- and glucocorticoid-regulated kinase (SGK), phosphorylated at Ser78"),
    ("SHC.Y317", "SHC adaptor protein, phosphorylated at Tyr317"),
    ("SRC.Y527", "SRC kinase, phosphorylated at Tyr527"),
    ("STAT1.Y701", "STAT1, phosphorylated at Tyr701"),
    ("STAT3.S727", "STAT3, phosphorylated at Ser727"),
    ("STAT3.Y705", "STAT3, phosphorylated at Tyr705"),
    ("STAT5.Y694", "STAT5, phosphorylated at Tyr694"),
    ("Survivin.total", "survivin, total protein"),
    ("TIE2.S1119", "TIE2 receptor tyrosine kinase, phosphorylated at Ser1119"),
    ("TIE2.total", "TIE2 receptor tyrosine kinase, total protein"),
    ("TIE2.Y992", "TIE2 receptor tyrosine kinase, phosphorylated at Tyr992"),
    ("Tuberin.TSC2.Y1571", "tuberin (TSC2), phosphorylated at Tyr1571"),
    ("TYK2.Y1054.Y1055", "TYK2 kinase, phosphorylated at Tyr1054 and Tyr1055"),
    ("VEGFR2.Y996", "VEGF receptor 2, phosphorylated at Tyr996"),
    ("X4EBP1.S65", "4E-BP1 (translation repressor), phosphorylated at Ser65"),
    ("X4EBP1.T70", "4E-BP1 (translation repressor), phosphorylated at Thr70"),
    ("YAP.S127", "YAP transcription coactivator, phosphorylated at Ser127"),
    ("ZAP70.Y319.SYK.Y352", "ZAP-70 phosphorylated at Tyr319 or SYK phosphorylated at Tyr352; one antibody"),
)
ENDPOINT_NAMES = tuple(n for n, _ in ENDPOINTS)
DESCRIPTION = dict(ENDPOINTS)
assert len(ENDPOINTS) == len(DESCRIPTION) == N_ENDPOINTS
FEATURES = ("HR", "HER2") + tuple(f"arm_{a}" for a in ARMS) + ENDPOINT_NAMES
NOT_INPUTS = ("pcr: the response, assessed at surgery after treatment; it is the label",
              "rppa array (normalization key): the assay batch; stored for the audit only",
              "arm (the regimen as text): it is the arm with the HER2 status, both of which are inputs",
              "the series' normalised values (its VALUE column): standardised with constants fitted over all patients "
              "of an array, the dev and test patients among them; read only to check them. The inputs are the raw "
              "intensities standardised with constants fitted on the training patients",
              "mp of the companion series GSE194040 (the MammaPrint class, high risk 1 or 2, determined at screening): "
              "the output of a learned 70-gene expression signature and no field of this series' records; stored for "
              "the audit only",
              "gene expression of the companion series GSE194040",
              "the patient number, the GEO accessions and the note that names an earlier deposit of the sample")
SPLIT_RULE = ("patients are the units; units in ascending order of sha256('0:' + unit id); N units: N >= 250 -> "
              "60/20/20; 100 <= N < 250 -> test = max(50, round(0.40 N)), dev = round(0.15 N), train = the rest; "
              "N < 100 -> 50/15/35. The first ranks are train, the next dev, the last test.")


def _raw(*parts) -> Path:
    return raw(SOURCE, *parts)


# ------------------------------------------------------------------------------------------------ the split rule
def _rank(unit: str) -> str:
    return hashlib.sha256(f"{SEED}:{unit}".encode()).hexdigest()


def split_sizes(n: int) -> dict:
    """How many units each split gets (`round` is Python's)."""
    if n >= 250:
        n_dev = n_test = round(0.20 * n)
    elif n >= 100:
        n_test, n_dev = max(50, round(0.40 * n)), round(0.15 * n)
    else:
        n_test, n_dev = round(0.35 * n), round(0.15 * n)
    return {"train": n - n_dev - n_test, "dev": n_dev, "test": n_test}


def split_units(units) -> dict:
    """{unit id: split}. Units in ascending order of sha256("0:" + id): the first ranks are train, the next dev, the
    last test. Counts are by rank, so they are exact, and nothing depends on the order of the rows."""
    order = sorted({str(u) for u in units}, key=_rank)
    k = split_sizes(len(order))
    return {u: "train" if i < k["train"] else "dev" if i < k["train"] + k["dev"] else "test"
            for i, u in enumerate(order)}


# ------------------------------------------------------------------------------------------------ the raw files
def paths() -> dict:
    """Every source file, downloaded once into $BIOWSP_RAW/ispy2 and checked against its published sha256."""
    got = {name: fetch(url, _raw(name), sha) for name, (url, sha) in FILES.items()}
    return {"matrix": got["GSE196093_series_matrix.txt.gz"], "soft": got["GSE196093_family.soft.gz"],
            "raw": {a: got[f"GSE196093_ISPY2_RPPAdat_139endpts_{r}_raw_DeID.csv.gz"] for a, (r, _) in ARRAYS.items()},
            "constants": {a: got[f"GSE196093_ISPY2_990_RawToNorm_Params_{p}.csv.gz"] for a, (_, p) in ARRAYS.items()},
            "companion": {pl: got[f"GSE194040-{pl}_series_matrix.txt.gz"] for pl in ("GPL20078", "GPL30493")}}


def _text(path) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return f.read()


def _number(cell: str) -> float:
    """One cell of a deposited table: NaN for an empty cell, `null` (GEO) or `NA` (the raw files)."""
    cell = cell.strip().strip('"')
    return float("nan") if cell in ("", "null", "NA") else float(cell)


def read_series_matrix(path) -> dict:
    """A GEO series matrix: the sample titles and accessions, the characteristics by their key (every sample must
    carry the same keys, one per row), the description row, and the data table (endpoints x samples, NaN where the
    deposit has `null`)."""
    lines = _text(path).split("\n")

    def rows(prefix: str) -> list[list[str]]:
        return [[c.strip('"') for c in ln.split("\t")[1:]] for ln in lines if ln.split("\t")[0] == prefix]

    title, gsm = rows("!Sample_title")[0], rows("!Sample_geo_accession")[0]
    assert len(title) == len(gsm) == len(set(gsm))
    ch = {}
    for r in rows("!Sample_characteristics_ch1"):
        keys = {v.split(": ", 1)[0] for v in r}
        assert len(r) == len(title) and len(keys) == 1, f"a characteristics row with several keys: {sorted(keys)}"
        key = keys.pop()
        assert key not in ch, f"characteristic given twice: {key}"
        ch[key] = [v.split(": ", 1)[1] for v in r]
    i0, i1 = lines.index("!series_matrix_table_begin"), lines.index("!series_matrix_table_end")
    head = [c.strip('"') for c in lines[i0 + 1].split("\t")]
    assert head[0] == "ID_REF" and head[1:] == gsm
    body = [ln.split("\t") for ln in lines[i0 + 2:i1]]
    assert all(len(r) == len(head) for r in body)
    desc = rows("!Sample_description")
    return {"title": title, "gsm": gsm, "characteristics": ch, "description": desc[0] if desc else None,
            "endpoints": [r[0].strip('"') for r in body],
            "values": np.array([[_number(c) for c in r[1:]] for r in body], dtype=np.float64).reshape(len(body), len(gsm)),
            "series": {k: [c.strip('"') for ln in lines if ln.split("\t")[0] == f"!Series_{k}" for c in ln.split("\t")[1:]]
                       for k in ("geo_accession", "status", "submission_date", "last_update_date", "pubmed_id", "platform_id")}}


def read_soft(path) -> dict:
    """The family SOFT file: the platform's table by endpoint id, and each sample's title, characteristics and values
    as text (`null` kept), by GEO accession."""
    text = _text(path)
    assert text.count("^PLATFORM = ") == 1 and text.count("^SERIES = ") == 1
    tab = text[text.index("!platform_table_begin\n") + len("!platform_table_begin\n"):text.index("!platform_table_end")]
    prow = [r.split("\t") for r in tab.strip("\n").split("\n")]
    assert prow[0] == ["ID", "SP_LIST", "gene symbols", "Manufacturer", "Catalog_no"]
    platform = {r[0]: dict(zip(prow[0][1:], (c.strip() for c in r[1:]))) for r in prow[1:]}
    samples = {}
    for block in text.split("^SAMPLE = ")[1:]:
        t = block[block.index("!sample_table_begin\n") + len("!sample_table_begin\n"):block.index("!sample_table_end")]
        trow = [r.split("\t") for r in t.strip("\n").split("\n")]
        assert trow[0] == ["ID_REF", "VALUE"]
        samples[block.split("\n", 1)[0].strip()] = {
            "title": re.search(r"^!Sample_title = (.*)$", block, flags=re.M).group(1).strip(),
            "characteristics": dict(m.split(": ", 1) for m in re.findall(r"^!Sample_characteristics_ch1 = (.*)$", block, flags=re.M)),
            "values": {r[0]: r[1] for r in trow[1:]}}
    return {"platform": platform, "samples": samples,
            "platform_id": re.search(r"^\^PLATFORM = (\S+)", text, flags=re.M).group(1)}


def read_raw(path) -> dict:
    """One array's raw intensities: endpoints (renamed to the series' names) x patients, NaN where the file has NA."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "identifier" and len({len(r) for r in rows}) == 1 and len(set(rows[0][1:])) == len(rows[0]) - 1
    names = [RAW_NAME.get(r[0], r[0]) for r in rows[1:]]
    assert len(set(names)) == len(names)
    return {"patients": rows[0][1:], "endpoints": names,
            "values": np.array([[_number(c) for c in r[1:]] for r in rows[1:]], dtype=np.float64)}


def read_constants(path) -> dict:
    """One array's raw-to-normalised constants, {endpoint: (mean, sd)}, and the depositors' instruction line."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "ID_Ref" and rows[0][1].endswith("raw_to_norm:mean") and rows[0][2].endswith("raw_to_norm:sd")
    note = [r[0] for r in rows[1:] if r[0].startswith("**instructions")]
    const = {r[0]: (float(r[1]), float(r[2])) for r in rows[1:] if not r[0].startswith("**instructions")}
    assert len(note) == 1 and len(const) == len(rows) - 2 and all(s > 0 for _, s in const.values())
    return {"constants": const, "instructions": note[0].strip()}


def read_arrays(p: dict) -> dict:
    """{array: patients, the endpoints it carries, raw intensities and the depositors' standardised values (139 x
    patients, in the series' endpoint order; NaN where the array does not carry the endpoint or the cell is empty)}."""
    out = {}
    for a in ARRAYS:
        raw_, const = read_raw(p["raw"][a]), read_constants(p["constants"][a])
        assert sorted(raw_["endpoints"]) == sorted(ENDPOINT_NAMES), f"{a}: the raw file's endpoints are not the series'"
        order = [raw_["endpoints"].index(e) for e in ENDPOINT_NAMES]
        I = raw_["values"][order]
        carried = [e for e, row in zip(ENDPOINT_NAMES, I) if not np.isnan(row).all()]
        assert set(carried) == set(const["constants"]), f"{a}: endpoints with intensities and endpoints with constants differ"
        m = np.array([const["constants"].get(e, (np.nan, np.nan))[0] for e in ENDPOINT_NAMES])
        s = np.array([const["constants"].get(e, (np.nan, np.nan))[1] for e in ENDPOINT_NAMES])
        out[a] = {"patients": raw_["patients"], "carried": carried, "intensity": I, "mean": m, "sd": s,
                  "z": (I - m[:, None]) / s[:, None], "instructions": const["instructions"]}
    return out


# ------------------------------------------------------------------------------------------------ standardisation
def weighted_moments(I: np.ndarray, sub: np.ndarray, shares: dict | None = None):
    """Per row of `I` (endpoints x patients; NaN where a patient has no intensity): the mean and the standard deviation
    of a mixture of the four receptor subtypes at the depositors' shares, and the smallest number of values a subtype
    has. m = sum_k w_k mu_k, s^2 = sum_k w_k (sigma_k^2 + (mu_k - m)^2), with mu_k and sigma_k^2 the mean and the
    variance (divisor n) of the values of subtype k: what the depositors' procedure estimates (over all patients of an
    array it reproduces the deposited constants)."""
    shares = DEPOSITORS_SUBTYPE_SHARES if shares is None else shares
    mean_k, var_k, n_k = {}, {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                     # a row without a value of a subtype
        for k in shares:
            cols = I[:, sub == k]
            mean_k[k], var_k[k] = np.nanmean(cols, axis=1), np.nanvar(cols, axis=1)
            n_k.append((~np.isnan(cols)).sum(axis=1))
    m = sum(shares[k] * mean_k[k] for k in shares)
    return m, np.sqrt(sum(shares[k] * (var_k[k] + (mean_k[k] - m) ** 2) for k in shares)), np.min(n_k, axis=0)


def training_constants(arrays: dict, subtype: dict, train: set) -> dict:
    """{array: the mean and the standard deviation of each endpoint (139, in the series' order; NaN where the array
    does not carry it) by `weighted_moments` over the patients of `train` on that array, the smallest number of
    training values of a subtype, and the training patients on the array}. No other patient is read."""
    out = {}
    for a in ARRAYS:
        pts = arrays[a]["patients"]
        keep = np.array([p in train for p in pts])
        sub = np.array([subtype[p] for p in pts])[keep]
        m, s, n = weighted_moments(arrays[a]["intensity"][:, keep], sub)
        on = np.isin(np.array(ENDPOINT_NAMES), arrays[a]["carried"])
        out[a] = {"mean": np.where(on, m, np.nan), "sd": np.where(on, s, np.nan), "n_min_subtype": np.where(on, n, 0),
                  "n_train": int(keep.sum()), "n_train_by_subtype": {k: int((sub == k).sum()) for k in DEPOSITORS_SUBTYPE_SHARES}}
    return out


def restandardise(arrays: dict, constants: dict) -> dict:
    """A copy of `arrays` whose `z` is the raw intensity standardised with `constants` (`training_constants`)."""
    return {a: {**v, "z": (v["intensity"] - constants[a]["mean"][:, None]) / constants[a]["sd"][:, None]}
            for a, v in arrays.items()}


def recompute(title: list[str], array_field: list[str], arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    """(the value the raw files give each cell, how many of the patient's arrays hold an intensity for it), both
    139 x patients: the standardised intensity, or the mean of the two arrays of a patient run on two."""
    col = {a: {p: j for j, p in enumerate(arrays[a]["patients"])} for a in arrays}
    rec, k = np.full((N_ENDPOINTS, len(title)), np.nan), np.zeros((N_ENDPOINTS, len(title)), dtype=int)
    for i, (p, field) in enumerate(zip(title, array_field)):
        z = np.stack([arrays[a]["z"][:, col[a][p]] for a in ARRAY_KEY[field]])
        k[:, i] = (~np.isnan(z)).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                 # an endpoint on none of her arrays
            rec[:, i] = np.nanmean(z, axis=0)
    return rec, k


# ------------------------------------------------------------------------------------------------ source checks
TOLERANCE = 0.01          # deposited values have four significant digits; the largest one is 16.44


def deposit_check(sm: dict, arrays: dict) -> dict:
    """The deposited values against the depositors' own raw intensities and constants: each is (intensity - mean) / sd
    of the patient's array, or the mean of the two arrays she was run on, to the four significant digits of the
    deposit. The only cells that are not are those of `cABL.T735` (deposited without a raw intensity, or as half of
    the one array that has one). Any other disagreement stops the preparation."""
    title, field = sm["title"], sm["characteristics"]["rppa array (normalization key)"]
    assert all(set(arrays[a]["patients"]) == {p for p, f in zip(title, field) if a in ARRAY_KEY[f]} for a in arrays), \
        "a patient's raw files are not the arrays her record names"
    D = sm["values"]
    rec, k = recompute(title, field, arrays)
    two = np.array([len(ARRAY_KEY[f]) == 2 for f in field])
    has_d, has_r = ~np.isnan(D), ~np.isnan(rec)
    no_raw = has_d & ~has_r                                              # deposited, with no intensity behind it
    with np.errstate(invalid="ignore"):
        half = has_d & has_r & two[None, :] & (k == 1) & (np.abs(D - rec / 2) < TOLERANCE) & (np.abs(D - rec) >= TOLERANCE)
        diff = np.where(has_d & has_r & ~half, np.abs(D - rec), 0.0)
    by_endpoint = lambda mask: {ENDPOINT_NAMES[j]: int(n) for j, n in enumerate(mask.sum(axis=1)) if n}  # noqa: E731
    out = {"max_abs_difference": float(diff.max()),
           "raw_intensity_without_a_deposited_value": int((has_r & ~has_d).sum()),
           "deposited_value_without_a_raw_intensity": by_endpoint(no_raw),
           "values_deposited_without_a_raw_intensity": sorted({float(v) for v in D[no_raw]}),
           "deposited_half_of_the_one_array_that_has_an_intensity": by_endpoint(half)}
    assert out["max_abs_difference"] < TOLERANCE and out["raw_intensity_without_a_deposited_value"] == 0, out
    assert set(out["deposited_value_without_a_raw_intensity"]) | set(out["deposited_half_of_the_one_array_that_has_an_intensity"]) \
        <= {"cABL.T735"} and out["values_deposited_without_a_raw_intensity"] in ([], [0.0]), out
    return out


def companion_check(sm: dict, companion: dict) -> list[str]:
    """The same patients in the companion series GSE194040 (the mRNA component, deposited separately): receptor
    status, response and arm must be the ones of this series for every patient. Returns each patient's `mp` (the
    MammaPrint class there; an audit variable, never an input)."""
    rec = {}
    for pl, path in companion.items():
        ch = read_series_matrix(path)["characteristics"]
        for i, pid in enumerate(ch["patient id"]):
            r = {k: ch[k][i] for k in ("hr", "her2", "pcr", "arm", "mp")}
            assert rec.setdefault(pid, r) == r, f"patient {pid} has two companion records that differ"
    ch = sm["characteristics"]
    missing = [p for p in sm["title"] if p not in rec]
    assert not missing, f"patients without a companion record: {missing[:5]}"
    spell = lambda s: s.replace("AMG 386", "AMG-386")                    # noqa: E731  (the companion's spelling)
    agree = {k: int(sum(rec[p][k] == v for p, v in zip(sm["title"], ch[k]))) for k in ("hr", "her2", "pcr")}
    agree["arm"] = int(sum(spell(rec[p]["arm"]) == v for p, v in zip(sm["title"], ch["arm"])))
    assert all(v == len(sm["title"]) for v in agree.values()), agree
    return [rec[p]["mp"] for p in sm["title"]]


def _counts(mask: np.ndarray, y: np.ndarray, by: np.ndarray, levels) -> dict:
    return {str(v): {"n": int((mask & (by == v)).sum()), "positive": int(y[mask & (by == v)].sum())} for v in levels}


def _save(out: Path, split: str, **arrays) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{split}.npz", **arrays)


def _percentiles(tokens: list[str], Xtr: np.ndarray) -> dict:
    return {t: [float(np.percentile(Xtr[:, i], q)) for q in (1, 50, 99)] for i, t in enumerate(tokens)}


# ------------------------------------------------------------------------------------------------ prepare
def prepare_breast_cancer_treatment_response(out: Path) -> dict:
    p = paths()
    sm = read_series_matrix(p["matrix"])
    ch, patient = sm["characteristics"], np.array(sm["title"])
    assert tuple(ch) == CHARACTERISTICS and sm["series"]["geo_accession"] == ["GSE196093"]
    assert len(patient) == len(set(sm["title"])) == N_PATIENTS and all(re.fullmatch(r"\d{6}", t) for t in sm["title"])
    assert tuple(sm["endpoints"]) == ENDPOINT_NAMES, "the series matrix's endpoints are not the 139 expected, in order"
    assert all(set(ch[k]) == {"0", "1"} for k in ("her2", "hr", "pcr"))
    her2, hr, y = (np.array(ch[k], dtype=np.int64) for k in ("her2", "hr", "pcr"))
    arm, regimen, array = np.array(ch["arm (short name)"]), np.array(ch["arm"]), np.array(ch["rppa array (normalization key)"])
    assert set(arm) == set(ARMS) and set(array) == set(ARRAY_KEY)
    bad = [t for t, a, h, r in zip(sm["title"], arm, her2, regimen) if REGIMEN.get((a, int(h))) != r]
    assert not bad, f"patients whose regimen is not the one of their arm and HER2 status: {bad[:5]}"
    subtype = np.array([SUBTYPES[(int(a), int(b))] for a, b in zip(hr, her2)])

    # the same records in SOFT form, and the platform's table
    soft = read_soft(p["soft"])
    assert soft["platform_id"] == "GPL28470" and list(soft["samples"]) == sm["gsm"]
    for i, g in enumerate(sm["gsm"]):
        s = soft["samples"][g]
        assert s["title"] == sm["title"][i] and s["characteristics"] == {k: ch[k][i] for k in CHARACTERISTICS}
        assert list(s["values"]) == sm["endpoints"]
        assert np.array_equal(np.array([_number(v) for v in s["values"].values()]), sm["values"][:, i], equal_nan=True)
    platform = soft["platform"]
    assert set(ENDPOINT_NAMES) <= set(platform)

    # the raw intensities, what the deposited values are made of, and the same patients in the companion series
    arrays = read_arrays(p)
    check = deposit_check(sm, arrays)
    mp = companion_check(sm, p["companion"])
    carried = {e: [a for a in ARRAYS if e in arrays[a]["carried"]] for e in ENDPOINT_NAMES}
    assert all(carried.values())

    # split by patient; then all that is fitted, on the training patients only: the standardisation of each endpoint
    # on each array that carries it (the depositors' procedure) and the value of an endpoint that has none
    part = split_units(patient)
    split = np.array([part[u] for u in patient])
    tr = split == "train"
    const = training_constants(arrays, dict(zip(sm["title"], subtype)), set(patient[tr]))
    for a in ARRAYS:
        on, c = np.isin(np.array(ENDPOINT_NAMES), arrays[a]["carried"]), const[a]
        assert (c["n_min_subtype"][on] >= MIN_TRAIN_MEASURED).all(), f"{a}: too few training values of a subtype"
        assert np.isfinite(c["mean"][on]).all() and (c["sd"][on] > 0).all() and np.isnan(c["mean"][~on]).all()
    mine = restandardise(arrays, const)
    values, n_arrays = recompute(sm["title"], list(array), mine)
    V, measured = values.T, (n_arrays > 0).T                               # patients x endpoints
    assert np.array_equal(measured, ~np.isnan(V)) and np.isfinite(V[measured]).all()
    D = sm["values"].T                                                     # the deposit's normalised values
    # a cell has a value exactly where the deposit has one, but for the deposit's cells without a raw intensity
    assert not (measured & np.isnan(D)).any()
    assert int((~np.isnan(D) & ~measured).sum()) == sum(check["deposited_value_without_a_raw_intensity"].values())
    n_tr = measured[tr].sum(axis=0)
    assert n_tr.min() >= MIN_TRAIN_MEASURED, "an endpoint without training values has no fill"
    fill = np.array([np.median(V[tr & measured[:, j], j]) for j in range(N_ENDPOINTS)])
    onehot = (arm[:, None] == np.array(ARMS)[None, :]).astype(np.float64)
    assert (onehot.sum(axis=1) == 1).all()
    X = np.column_stack([hr, her2, onehot, np.where(measured, V, fill)]).astype(np.float64)
    features = list(FEATURES)
    assert X.shape == (N_PATIENTS, len(features)) and np.isfinite(X).all()
    assert len(set(features)) == len(features) and not [f for f in features if re.search(r"\s", f)]
    earlier = np.array(["" if d == "NA" else d.replace("same as ", "") for d in sm["description"]])
    two = np.array([len(ARRAY_KEY[a]) == 2 for a in array])
    assert set(arm[two]) == {"Control"}                                     # the patients run on two arrays

    per = {}
    for sp in ("train", "dev", "test"):
        k = split == sp
        _save(out, sp, X=X[k], y=y[k], patient=patient[k], gsm=np.array(sm["gsm"])[k], arm=arm[k], regimen=regimen[k],
              array=array[k], subtype=subtype[k], measured=measured[k], mammaprint=np.array(mp)[k], earlier_sample=earlier[k])
        per[sp] = {"n": int(k.sum()), "units": int(len(set(patient[k]))), "positive": int(y[k].sum()),
                   "share_of_endpoint_values_absent": float(1 - measured[k].mean()),
                   "run_on_two_arrays": int((k & two).sum()),
                   "HR": int(hr[k].sum()), "HER2": int(her2[k].sum()),
                   "arm": _counts(k, y, arm, ARMS), "array": _counts(k, y, array, ARRAY_KEY),
                   "subtype": _counts(k, y, subtype, SUBTYPES.values()),
                   "arm_by_her2": {a: {str(h): int((k & (arm == a) & (her2 == h)).sum()) for h in (0, 1)} for a in ARMS}}
    assert not set(patient[tr]) & set(patient[~tr]) and not set(patient[split == "dev"]) & set(patient[split == "test"])
    (out / "features.txt").write_text("\n".join(features) + "\n")

    table = {"HR": {"kind": "receptor status", "description": RECEPTORS["HR"], "values": "1 = positive, 0 = negative"},
             "HER2": {"kind": "receptor status", "description": RECEPTORS["HER2"], "values": "1 = positive, 0 = negative"}}
    for a in ARMS:
        table[f"arm_{a}"] = {"kind": "arm", "description": f"1 if the patient was assigned to the arm {a}, else 0",
                             "regimen": {str(h): REGIMEN[(a, h)] for h in (0, 1) if (a, h) in REGIMEN},
                             "arrays": sorted({x for f in set(array[tr & (arm == a)]) for x in ARRAY_KEY[f]})}
        assert table[f"arm_{a}"]["arrays"] == sorted({x for f in set(array[arm == a]) for x in ARRAY_KEY[f]})
    Vtr = V[tr]
    for j, e in enumerate(ENDPOINT_NAMES):
        pl = platform[e]
        table[e] = {"kind": "endpoint", "description": DESCRIPTION[e], "uniprot": pl["SP_LIST"],
                    "platform_gene_symbols": pl["gene symbols"], "antibody": f"{pl['Manufacturer']} {pl['Catalog_no']}",
                    "arrays": carried[e], "n_measured_train": int(n_tr[j]), "share_measured_train": float(n_tr[j] / tr.sum()),
                    "standardisation": {a: {"mean": float(const[a]["mean"][j]), "sd": float(const[a]["sd"][j])} for a in carried[e]},
                    "fill": float(fill[j]),
                    "measured_train_p01_p50_p99": [float(np.percentile(Vtr[measured[tr][:, j], j], q)) for q in (1, 50, 99)],
                    "measured_train_min_max": [float(Vtr[measured[tr][:, j], j].min()), float(Vtr[measured[tr][:, j], j].max())]}
    return {
        "task": TASK, "features": features, "n_features": len(features),
        "n_endpoints": N_ENDPOINTS, "n_receptor_inputs": 2, "n_arm_inputs": len(ARMS),
        "feature_table": table, "feature_train_p01_p50_p99": _percentiles(features, X[tr]),
        "input": {"value": "endpoints: the raw intensity of the endpoint standardised within its array, x = (intensity - m) "
                           "/ s, with m and s the mean and the standard deviation of the intensity over the training "
                           "patients on that array, the four receptor subtypes weighted to the depositors' shares (the "
                           "depositors' procedure, fitted on the training split); the mean of the two arrays for a "
                           "patient run on two (the one array that has an intensity, if only one has); HR and HER2: 0 "
                           "or 1 as deposited; arm: one indicator for each of the eight values of `arm (short name)`",
                  "transform": "per array and endpoint, x = (i - m) / s with the training constants of `standardisation` "
                               "in feature_table; no other scaling",
                  "missing": "an endpoint without a raw intensity on any of the patient's arrays takes the median of "
                             "the endpoint over the training patients who have one (`fill` in feature_table)",
                  "min_train_measured": MIN_TRAIN_MEASURED,
                  "fitted_on_the_training_split": [
                      "m and s of each endpoint on each array that carries it (`standardisation` in feature_table)",
                      "fill (one number for each endpoint)"],
                  "not_used": "the series' normalised values (the VALUE column of the deposit): their m and s were fitted "
                              "by the depositors over all patients of an array, the dev and test patients among them; "
                              "they are read only to check the source",
                  "depositors_subtype_shares": DEPOSITORS_SUBTYPE_SHARES},
        "standardisation": {a: {"training_patients_on_the_array": const[a]["n_train"],
                                "training_patients_by_subtype": const[a]["n_train_by_subtype"],
                                "endpoints": len(arrays[a]["carried"]),
                                "smallest_count_of_training_values_of_a_subtype": int(
                                    const[a]["n_min_subtype"][np.isin(np.array(ENDPOINT_NAMES), arrays[a]["carried"])].min())}
                            for a in ARRAYS},
        "source": {"name": "NCBI GEO series GSE196093, \"I-SPY2-990 mRNA/RPPA Data Resource: RPPA component\" (platform "
                           "GPL28470; Wolf et al. 2022, Cancer Cell 40:609, doi:10.1016/j.ccell.2022.05.005; trial "
                           "NCT01042379): the sample characteristics of the series matrix and the raw intensities of "
                           "its three arrays; as checks, its normalised values with the depositors' constants, its SOFT "
                           "file and the sample characteristics of the companion series GSE194040",
                   "geo": sm["series"],
                   "files": {name: {"url": url, "sha256": sha} for name, (url, sha) in FILES.items()},
                   "depositors_instructions": {a: arrays[a]["instructions"] for a in ARRAYS}},
        "n_source_records": N_PATIENTS, "n": int(len(y)), "split": per, "split_rule": SPLIT_RULE,
        "unit": "patient (the title of the sample record, a six-digit de-identified number); one record per patient",
        "label": "pcr of the sample record: 1 = pathological complete response, 0 = none (the series: \"failed "
                 "complete response\")",
        "arms": {a: {"n": int((arm == a).sum()), "arrays": table[f"arm_{a}"]["arrays"],
                     "regimen": table[f"arm_{a}"]["regimen"]} for a in ARMS},
        "arrays": {a: {"patients": len(arrays[a]["patients"]), "endpoints": len(arrays[a]["carried"])} for a in ARRAYS},
        "array_field": {f: int((array == f).sum()) for f in ARRAY_KEY},
        "endpoints_on_all_three_arrays": int(sum(len(v) == 3 for v in carried.values())),
        "raw_file_names": RAW_NAME, "left_out": {}, "not_inputs": list(NOT_INPUTS),
        "seed": SEED}


PREPARE = {"CLN-09": prepare_breast_cancer_treatment_response}
