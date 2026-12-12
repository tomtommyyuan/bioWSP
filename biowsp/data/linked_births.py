"""NCHS linked birth / infant death public-use files, United States, used as birth cohorts (CLN-06).

CLN-06 `neonatal_mortality`: whether a live-born infant dies at an age of 0 to 27 days, from what the birth
certificate records about the mother, the pregnancy, labour and delivery and the infant by the time of delivery.

Source: https://www.cdc.gov/nchs/nvss/linked-birth.htm. One package "<Y>PE<Y-1>CO.zip" holds the denominator files
(every birth) and the numerator files (linked infant deaths) of the years Y-1 and Y; the user guide's "User Created
Cohort File" is the denominator file of Y-1 joined to the numerator files of Y-1 and Y by the cohort sequence number
and the cohort year of death. The 2022 cohort (2023PE2022CO.zip) gives train and dev, the 2023 cohort
(2024PE2023CO.zip) the test split. The fixed-width records are streamed out of the archives and copied field by field
(positions of the user guide's record layout) into tables under $BIOWSP_RAW/linked_births/derived/.

Items: births in the 50 states and D.C. to U.S. residents (RESTATUS 1 to 3), one infant each. Label: 1 when the
birth's linked death record has an age at death (AGEDX) of 0 to 27 days, else 0. Split: within a cohort year the
eligible births are ordered by the first 64 bits of sha256('0:<year>:<n>'), n the 1-based position of the record in
the denominator file, and cut by rank (2022: 400,000 train, the next 200,000 dev; 2023: 400,000 test). Inputs: 78
columns coded from 54 birth-certificate items; a value the record does not state takes a constant fitted on the
training split (median of a number, the more frequent value of a yes/no item, the most frequent level of a
categorical item).
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from . import raw, sha256_file

SOURCE = "linked_births"
TASK = "neonatal_mortality"
SEED = 0
NEONATAL_MAX_DAYS = 27                # neonatal: under 28 days (user guide, documentation table 4, headnote)
COHORT = {"train": 2022, "dev": 2022, "test": 2023}
SIZES = {"train": 400_000, "dev": 200_000, "test": 400_000}
CLASSES = ["no_neonatal_death", "neonatal_death"]

DATASETS = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/period-cohort-linked"
GUIDES = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/DVS/period-cohort-linked"
# One package is one birth cohort: the denominator of the cohort year and the numerators of that year and the next.
# (The denominator of the later year in each package is not read.)
PACKAGES = {
    2022: {"zip": "2023PE2022CO.zip", "bytes": 434_390_502,
           "sha256": "1c2ad811a4b8c4aecded084162cfcba0ecf6d8c7dd06909aaacddd30967e3fe6",
           "denominator": "VS2022LINK.Public.USDENPUB_add_Seq_for2022Cohort_r2024_11_20",
           "numerators": ["VS2022LINK.Public.USNUMPUB_R2024_08_07", "VS2023LINK.Public.USNUMPUB_R2024_11_27"]},
    2023: {"zip": "2024PE2023CO.zip", "bytes": 432_493_258,
           "sha256": "24742c158e15134383514a0516dbaa0e6f94ba49ec253fe552719ceaa5f735c8",
           "denominator": "VS2023LINK.Public.USDENPUB_add_Seq_for2023Cohort_r2026_01_14",
           "numerators": ["VS2023LINK.Public.USNUMPUB_R2024_11_27", "VS2024LINK.Public.USNUMPUB_R2026_01_14"]},
}

# What each user guide states about its cohort: record counts, linkage and the cohort documentation tables 1 and 4.
# `prepare` stops unless the extracted tables reproduce every count.
DOCUMENTED = {
    2022: {"user_guide": f"{GUIDES}/23PE22CO_linkedUG.pdf", "births_by_occurrence": 3_676_029,
           "linked_infant_deaths_by_occurrence": 20_299, "unlinked_infant_deaths": 282, "percent_linked": 98.6,
           "resident_births": 3_667_758, "resident_infant_deaths": 20_268, "neonatal": 12_948,
           "early_neonatal": 10_085, "late_neonatal": 2_863, "postneonatal": 7_320},
    2023: {"user_guide": f"{GUIDES}/24PE23CO_linkedUG.pdf", "births_by_occurrence": 3_605_081,
           "linked_infant_deaths_by_occurrence": 19_772, "unlinked_infant_deaths": 260, "percent_linked": 98.7,
           "resident_births": 3_596_017, "resident_infant_deaths": 19_743, "neonatal": 12_892,
           "early_neonatal": 10_046, "late_neonatal": 2_846, "postneonatal": 6_851},
}
# Birth-certificate fields a numerator record repeats; after the join they must equal the denominator record's.
# (Not the birth weight: NCHS imputes a missing weight in each file separately.)
JOIN_CHECK = ("DOB_MM", "DOB_TT", "DOB_WK", "RESTATUS", "MAGER", "SEX", "DPLURAL", "SETORDER_R", "OEGest_Comb",
              "MRACEHISP", "BFACIL")

SPLIT_RULE = ("births to U.S. residents of one cohort year, in ascending order of the first 64 bits of "
              f"sha256('{SEED}:<year>:<n>'), n the 1-based position of the birth's record in the cohort's denominator "
              "file as distributed (ties, of which there are none, by n). 2022 cohort: ranks 1 to "
              f"{SIZES['train']:,} are train, the next {SIZES['dev']:,} are dev. 2023 cohort: ranks 1 to "
              f"{SIZES['test']:,} are test. The order depends on nothing in a record, so the label's frequency in a "
              "split is the cohort's up to sampling error; nothing is oversampled.")


def _raw(*parts) -> Path:
    return raw(SOURCE, *parts)


# ------------------------------------------------------------------------------------------------ download
def _curl(url: str, dest: Path, sha256: str) -> Path:
    """Download with curl (NCHS's server refuses a custom User-Agent; it answers curl's default one)."""
    dest = Path(dest)
    if not dest.exists():
        if shutil.which("curl") is None:
            raise RuntimeError(f"curl is needed to download {url} (or put the file at {dest} by hand)")
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "--retry-delay", "10", "-C", "-", "-o", str(part),
                        url], check=True)
        part.rename(dest)
    if sha256_file(dest) != sha256:
        raise ValueError(f"{dest}: sha256 differs from the published file ({sha256[:12]}...); re-download it")
    return dest


def download(year: int) -> Path:
    """The package of one birth cohort (about 435 MB, kept compressed)."""
    pk = PACKAGES[year]
    return _curl(f"{DATASETS}/{pk['zip']}", _raw(pk["zip"]), pk["sha256"])


# ------------------------------------------------------------------------------------------------ extraction
RECORD_LENGTH = {"denominator": 1346, "numerator": 1743}     # user guide, "Record length"
LINE_END = b"\r\n"                                             # as distributed; checked on every record
CHUNK_RECORDS = 100_000

# name, first position, last position (1-based, inclusive), PDF page of the 2023 period / 2022 cohort user guide.
# The layout of the 2024 period / 2023 cohort guide is the same, position for position.
LAYOUT = """
DOB_YY        9    12  23
DOB_MM       13    14  23
DOB_TT       19    22  23
DOB_WK       23    23  23
BFACIL       32    32  23
F_BFACIL     33    33  24
MAGEIMP      73    73  24
MAGER        75    76  24
MBSTATE_REC  84    84  25
RESTATUS    104   104  25
MRACEIMP    111   111  27
F_MHISP     116   116  27
MRACEHISP   117   117  27
MAR_P       119   119  27
DMAR        120   120  28
F_MAR_P     123   123  28
MEDUC       124   124  28
F_MEDUC     126   126  28
FAGECOMB    147   148  28
PRIORLIVE   171   172  31
PRIORDEAD   173   174  31
PRIORTERM   175   176  31
LBO_REC     179   179  31
TPO_REC     182   182  32
ILLB_R      198   200  32
ILOO_R      206   208  32
ILP_R       214   216  33
PRECARE     224   225  33
F_MPCB      226   226  33
PREVIS      238   239  34
F_TPCV      244   244  34
WIC         251   251  34
F_WIC       252   252  34
CIG_0       253   254  34
CIG_1       255   256  34
CIG_2       257   258  34
CIG_3       259   260  34
F_CIGS_0    265   265  35
F_CIGS_1    266   266  35
F_CIGS_2    267   267  35
F_CIGS_3    268   268  35
MHTR        280   281  36
F_M_HT      282   282  36
BMI         283   286  36
F_PWGT      295   295  36
F_DWGT      303   303  36
WTGAIN      304   305  36
F_WTGAIN    307   307  37
RF_PDIAB    313   313  37
RF_GDIAB    314   314  37
RF_PHYPE    315   315  37
RF_GHYPE    316   316  37
RF_EHYPE    317   317  37
RF_PPB      318   318  37
F_RF_PDIAB  319   319  37
F_RF_GDIAB  320   320  37
F_RF_PHYPE  321   321  37
F_RF_GHYPE  322   322  37
F_RF_EHYPE  323   323  37
F_RF_PPB    324   324  37
RF_INFT     325   325  37
RF_DRG      326   326  37
RF_ART      327   327  37
F_RF_INFT   328   328  37
F_RF_DRG    329   329  37
F_RF_ART    330   330  37
RF_CESAR    331   331  37
RF_CESARN   332   333  38
F_RF_CESAR  335   335  38
F_RF_NCESAR 336   336  38
IP_GON      343   343  38
IP_SYPH     344   344  38
IP_CHLAM    345   345  38
IP_HEPB     346   346  38
IP_HEPC     347   347  38
F_IP_GON    348   348  38
F_IP_SYPH   349   349  38
F_IP_CHLAM  350   350  38
F_IP_HEPB   351   351  38
F_IP_HEPC   352   352  38
OB_SUCC     360   360  38
OB_FAIL     361   361  38
F_OB_SUCC   363   363  39
F_OB_FAIL   364   364  39
CO_SEQNUM   365   371  39
CO_YOD      372   375  39
LD_INDL     383   383  39
LD_AUGM     384   384  39
LD_STER     385   385  39
LD_ANTB     386   386  39
LD_CHOR     387   387  39
LD_ANES     388   388  39
F_LD_INDL   389   389  39
F_LD_AUGM   390   390  39
F_LD_STER   391   391  39
F_LD_ANTB   392   392  39
F_LD_CHOR   393   393  39
F_LD_ANES   394   394  39
ME_PRES     401   401  39
ME_ROUT     402   402  40
ME_TRIAL    403   403  40
F_ME_PRES   404   404  40
F_ME_ROUT   405   405  40
F_ME_TRIAL  406   406  40
ATTEND      433   433  41
MTRAN       434   434  41
PAY         435   435  41
PAY_REC     436   436  41
F_PAY       437   437  41
F_PAY_REC   438   438  41
DPLURAL     454   454  42
IMP_PLUR    456   456  42
SETORDER_R  459   459  42
SEX         475   475  42
IMP_SEX     476   476  42
COMBGEST    490   491  43
OEGest_Comb 499   500  44
BRTHWGT     512   515  45
BWTIMP      516   516  45
FLGND      1346  1346  47
AGEDX      1356  1358  48
AGER5X     1359  1359  48
AGER22X    1360  1361  48
RECWT      1377  1384  49
DOD_YY     1672  1675  52
DOD_MM     1742  1743  52
"""
FIELDS = {p[0]: (int(p[1]), int(p[2])) for p in (ln.split() for ln in LAYOUT.strip().splitlines())}

# The birth-certificate fields coded into model inputs.
INPUT_FIELDS = (
    "MAGER", "MBSTATE_REC", "MRACEHISP", "MEDUC", "PRIORTERM", "LBO_REC", "ILLB_R", "PRECARE", "PREVIS",
    "WIC", "CIG_0", "CIG_1", "CIG_2", "CIG_3", "MHTR", "BMI", "WTGAIN",
    "RF_PDIAB", "RF_GDIAB", "RF_PHYPE", "RF_GHYPE", "RF_EHYPE", "RF_PPB", "RF_INFT", "RF_DRG", "RF_ART", "RF_CESAR",
    "RF_CESARN", "IP_GON", "IP_SYPH", "IP_CHLAM", "IP_HEPB", "IP_HEPC", "OB_SUCC", "OB_FAIL",
    "LD_INDL", "LD_AUGM", "LD_STER", "LD_ANTB", "LD_CHOR", "LD_ANES", "ME_PRES", "ME_ROUT", "ME_TRIAL",
    "ATTEND", "MTRAN", "PAY_REC", "BFACIL", "DPLURAL", "SETORDER_R", "SEX", "OEGest_Comb", "BRTHWGT")
# Birth-certificate fields that are never inputs: the population rule (RESTATUS), the checks of the join, the
# fields behind an exclusion, recodes, the imputation flags and the reporting flag of every input item.
AUDIT_FIELDS = (
    "DOB_YY", "DOB_MM", "DOB_TT", "DOB_WK", "RESTATUS", "DMAR", "MAR_P", "FAGECOMB", "PRIORLIVE", "PRIORDEAD",
    "TPO_REC", "ILOO_R", "ILP_R", "COMBGEST", "PAY", "MAGEIMP", "MRACEIMP", "IMP_PLUR", "IMP_SEX", "BWTIMP",
    "F_BFACIL", "F_MHISP", "F_MAR_P", "F_MEDUC", "F_MPCB", "F_TPCV", "F_WIC", "F_CIGS_0", "F_CIGS_1", "F_CIGS_2",
    "F_CIGS_3", "F_M_HT", "F_PWGT", "F_DWGT", "F_WTGAIN", "F_RF_PDIAB", "F_RF_GDIAB", "F_RF_PHYPE", "F_RF_GHYPE",
    "F_RF_EHYPE", "F_RF_PPB", "F_RF_INFT", "F_RF_DRG", "F_RF_ART", "F_RF_CESAR", "F_RF_NCESAR", "F_IP_GON",
    "F_IP_SYPH", "F_IP_CHLAM", "F_IP_HEPB", "F_IP_HEPC", "F_OB_SUCC", "F_OB_FAIL", "F_LD_INDL", "F_LD_AUGM",
    "F_LD_STER", "F_LD_ANTB", "F_LD_CHOR", "F_LD_ANES", "F_ME_PRES", "F_ME_ROUT", "F_ME_TRIAL", "F_PAY", "F_PAY_REC")
BIRTH_FIELDS = INPUT_FIELDS + AUDIT_FIELDS
# The link a denominator record carries to a numerator record (the user guide's merge keys) and its match flag.
LINK_FIELDS = ("CO_SEQNUM", "CO_YOD", "FLGND")
# From a numerator record: the keys, the age at death, the year and month of death, the period weight (never applied
# to a cohort) and the birth-certificate fields compared across the join.
DEATH_FIELDS = ("CO_SEQNUM", "CO_YOD", "FLGND", "AGEDX", "AGER5X", "AGER22X", "RECWT", "DOD_YY", "DOD_MM",
                "DOB_YY", "DOB_MM", "DOB_TT", "DOB_WK", "RESTATUS", "MAGER", "SEX", "DPLURAL", "SETORDER_R",
                "OEGest_Comb", "BRTHWGT", "MRACEHISP", "BFACIL")
assert not set(BIRTH_FIELDS) & {"CO_SEQNUM", "CO_YOD", "FLGND", "AGEDX", "AGER5X", "AGER22X", "RECWT", "DOD_YY", "DOD_MM"}
assert len(set(BIRTH_FIELDS)) == len(BIRTH_FIELDS) and set(BIRTH_FIELDS + LINK_FIELDS + DEATH_FIELDS) == set(FIELDS)
assert all(FIELDS[f][1] <= RECORD_LENGTH["denominator"] for f in BIRTH_FIELDS + LINK_FIELDS)


def parse_block(buf: bytes, record_length: int, names) -> dict:
    """{field: array of dtype S<width>} for a block of whole records, each `record_length` characters + CR LF.

    A field is the bytes of its character range, exactly as in the file (blanks included). A block that is not a
    whole number of records, or a record that does not end in CR LF, raises."""
    step = record_length + len(LINE_END)
    if len(buf) % step:
        raise ValueError(f"{len(buf)} bytes is not a whole number of records of {record_length} + {len(LINE_END)}")
    block = np.frombuffer(buf, dtype=np.uint8).reshape(-1, step)
    if not (block[:, record_length:] == np.frombuffer(LINE_END, dtype=np.uint8)).all():
        raise ValueError(f"a record does not end in CR LF after {record_length} characters")
    out = {}
    for name in names:
        a, b = FIELDS[name]
        if b > record_length:
            raise ValueError(f"{name} ends at {b}, beyond a record of {record_length}")
        out[name] = np.ascontiguousarray(block[:, a - 1:b]).view(f"S{b - a + 1}")[:, 0]
    return out


def read_member(zf: zipfile.ZipFile, member: str, record_length: int, names, chunk_records: int = CHUNK_RECORDS) -> dict:
    """Every record of one archive member, streamed: {field: S array}, rows in file order."""
    info = zf.getinfo(member)
    step = record_length + len(LINE_END)
    if info.file_size % step:
        raise ValueError(f"{member}: {info.file_size} bytes is not a whole number of records of {record_length} + 2")
    n = info.file_size // step
    out = {name: np.empty(n, dtype=f"S{FIELDS[name][1] - FIELDS[name][0] + 1}") for name in names}
    done = 0
    with zf.open(member) as f:
        while done < n:
            want = min(chunk_records, n - done) * step
            parts, got = [], 0
            while got < want:                       # a zip stream may hand back less than was asked for
                piece = f.read(want - got)
                if not piece:
                    raise ValueError(f"{member}: ended after {done * step + got} of {info.file_size} bytes")
                parts.append(piece); got += len(piece)
            block = parse_block(b"".join(parts), record_length, names)
            k = len(next(iter(block.values())))
            for name in names:
                out[name][done:done + k] = block[name]
            done += k
        if f.read(1):
            raise ValueError(f"{member}: bytes after the last record")
    return out


def _savez(path: Path, arrays: dict) -> None:
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez_compressed(f, **arrays)
    part.replace(path)


def extract_cohort(path: Path, folder: Path, year: int, package: dict | None = None) -> None:
    """Write births_<year>.npz, link_<year>.npz and deaths_<year>.npz into `folder`, rows in the order of the files.

    births: one row per denominator record (the fields of BIRTH_FIELDS); link: the same rows, the link keys and
    the match flag; deaths: one row per numerator record of an infant born in `year`, from the numerator files of
    `year` and `year` + 1 (the user guide's condition for a cohort: birth year = cohort year)."""
    pk = package or PACKAGES[year]
    with zipfile.ZipFile(path) as zf:
        den = read_member(zf, pk["denominator"], RECORD_LENGTH["denominator"], BIRTH_FIELDS + LINK_FIELDS)
        births = {k: den[k] for k in BIRTH_FIELDS}
        link = {k: den[k] for k in LINK_FIELDS}
        parts = []
        for j, member in enumerate(pk["numerators"]):
            num = read_member(zf, member, RECORD_LENGTH["numerator"], DEATH_FIELDS)
            keep = num["DOB_YY"] == str(year).encode()
            part = {k: v[keep] for k, v in num.items()}
            part["source"] = np.full(int(keep.sum()), j, dtype=np.int8)
            part["row"] = np.flatnonzero(keep).astype(np.int64)  # 0-based record number in its numerator file
            parts.append(part)
        deaths = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    folder.mkdir(parents=True, exist_ok=True)
    for name, arrays in ((f"births_{year}.npz", births), (f"link_{year}.npz", link), (f"deaths_{year}.npz", deaths)):
        _savez(folder / name, arrays)


def _table(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def tables(year: int, folder: Path | None = None) -> tuple[dict, dict, dict]:
    """(births, link, deaths) of one cohort year, extracted from its package first if they are not on disk."""
    folder = Path(folder) if folder is not None else _raw("derived")
    names = [f"{k}_{year}.npz" for k in ("births", "link", "deaths")]
    if not all((folder / n).exists() for n in names):
        extract_cohort(download(year), folder, year)
    return tuple(_table(folder / n) for n in names)


# ------------------------------------------------------------------------------------------------ the inputs
def _n(name, field, lo, hi, meaning, values, when, unknown=(), not_applicable=(), step=1.0):
    return {"kind": "number", "name": name, "field": field, "lo": lo, "hi": hi, "meaning": meaning, "values": values,
            "when": when, "unknown": tuple(unknown), "not_applicable": tuple(not_applicable), "step": step}


def _f(name, field, meaning, when, ones=("Y",), zeros=("N",), unknown=("U",), values="1 yes, 0 no"):
    return {"kind": "flag", "name": name, "field": field, "meaning": meaning, "values": values, "when": when,
            "ones": tuple(ones), "zeros": tuple(zeros), "unknown": tuple(unknown)}


def _c(field, meaning, when, levels, unknown=("9",)):
    return {"kind": "category", "field": field, "meaning": meaning, "when": when, "unknown": tuple(unknown),
            "levels": tuple(levels)}                      # (code, feature name, what the level is)


PREGNANCY = "during this pregnancy, recorded by delivery (prenatal care record, mother's worksheet, labour admission)"
HISTORY = "fixed before this pregnancy"
LABOUR = "during labour, before delivery"
DELIVERY = "at delivery"
BIRTH = "the infant at the moment of birth"
RISK = "Risk factor in this pregnancy: "
INFECTION = "Infection present or treated during this pregnancy: "
LD = "Characteristic of labour and delivery: "

# Every model input, in the order of features.txt. `field` is the record field the item reads; SET_ORDER is derived.
ITEMS = [
    _n("mother_age_years", "MAGER", 12, 50, "Age of the mother", "years; 12 stands for 10 to 12, 50 for 50 or older",
       HISTORY),
    _f("mother_born_outside_us", "MBSTATE_REC", "Mother was born outside the 50 U.S. states (U.S. territories count as "
       "outside)", HISTORY, ones=("2",), zeros=("1",), unknown=("3",)),
    _n("mother_education", "MEDUC", 1, 8, "Mother's education, highest level completed",
       "1 8th grade or less, 2 9th to 12th grade without diploma, 3 high school graduate or GED, 4 some college "
       "without degree, 5 associate degree, 6 bachelor's degree, 7 master's degree, 8 doctorate or professional "
       "degree", HISTORY, unknown=("9",)),
    _c("MRACEHISP", "Race and Hispanic origin the mother reported, NCHS's combined grouping", HISTORY, [
        ("1", "mother_non_hispanic_white", "non-Hispanic, White only"),
        ("2", "mother_non_hispanic_black", "non-Hispanic, Black only"),
        ("3", "mother_non_hispanic_american_indian_alaska_native", "non-Hispanic, American Indian or Alaska Native only"),
        ("4", "mother_non_hispanic_asian", "non-Hispanic, Asian only"),
        ("5", "mother_non_hispanic_pacific_islander", "non-Hispanic, Native Hawaiian or other Pacific Islander only"),
        ("6", "mother_non_hispanic_multiple_races", "non-Hispanic, more than one race"),
        ("7", "mother_hispanic", "Hispanic, of any race")], unknown=("8",)),
    _n("live_birth_order", "LBO_REC", 1, 8, "Live birth order as the file gives it: which live birth of the mother "
       "this one is, her earlier live births plus one (by the certificate's instructions an infant born earlier in "
       "the same delivery counts as an earlier live birth)", "1 to 7; 8 stands for the eighth or a later one",
       DELIVERY, unknown=("9",)),
    _n("previous_other_pregnancy_outcomes", "PRIORTERM", 0, 30, "Number of the mother's earlier pregnancy outcomes "
       "that were not a live birth (spontaneous or induced loss, ectopic pregnancy, fetal death; any gestational age); "
       "by the certificate's instructions, for an infant of a plural delivery this includes a loss in this pregnancy "
       "delivered before this infant", "count",
       "fixed before this infant's delivery (before this pregnancy, or earlier in it for a plural delivery)",
       unknown=("99",)),
    _n("months_since_last_live_birth", "ILLB_R", 0, 300, "Months from the mother's previous live birth to this birth, "
       "as the file computes them from month and year", "months, 4 to 300; 0 to 3 is the file's code for a plural "
       "delivery (an infant born earlier in the same delivery is the previous live birth), in the training births "
       "always 3", HISTORY, unknown=("999",), not_applicable=("888",)),
    _f("no_prenatal_care", "PRECARE", "The mother had no prenatal care", PREGNANCY, ones=("00",),
       zeros=tuple(f"{m:02d}" for m in range(1, 11)), unknown=("99",)),
    _n("prenatal_care_start_month", "PRECARE", 1, 10, "Month of the pregnancy in which prenatal care began",
       "month of pregnancy, 1 to 10", PREGNANCY, unknown=("99",), not_applicable=("00",)),
    _n("prenatal_visits", "PREVIS", 0, 98, "Number of prenatal care visits", "count; 0 with no prenatal care", PREGNANCY,
       unknown=("99",)),
    _f("wic", "WIC", "The mother received WIC food for herself during the pregnancy (the U.S. supplemental nutrition "
       "programme for women, infants and children)", PREGNANCY),
    _n("cigarettes_before_pregnancy", "CIG_0", 0, 98, "Cigarettes the mother smoked per day in the three months before "
       "the pregnancy", "per day; 98 stands for 98 or more", HISTORY, unknown=("99",)),
    _n("cigarettes_first_trimester", "CIG_1", 0, 98, "Cigarettes per day in the first three months of the pregnancy",
       "per day; 98 stands for 98 or more", PREGNANCY, unknown=("99",)),
    _n("cigarettes_second_trimester", "CIG_2", 0, 98, "Cigarettes per day in the second three months of the pregnancy",
       "per day; 98 stands for 98 or more", PREGNANCY, unknown=("99",)),
    _n("cigarettes_third_trimester", "CIG_3", 0, 98, "Cigarettes per day in the third trimester of the pregnancy",
       "per day; 98 stands for 98 or more. Not stated for every training birth before 27 completed weeks, where the "
       "pregnancy ended before the third trimester", PREGNANCY, unknown=("99",)),
    _n("mother_height_inches", "MHTR", 30, 78, "Height of the mother", "inches", HISTORY, unknown=("99",)),
    _n("prepregnancy_bmi", "BMI", 13.0, 69.9, "Body mass index of the mother before the pregnancy", "kg/m^2",
       HISTORY, unknown=("99.9",), step=0.1),
    _n("weight_gain_pounds", "WTGAIN", 0, 98, "Weight the mother gained during the pregnancy (weight at delivery minus "
       "weight before the pregnancy)", "pounds; a loss is recorded as 0, 98 stands for 98 or more", DELIVERY,
       unknown=("99",)),
    _f("prepregnancy_diabetes", "RF_PDIAB", RISK + "diabetes diagnosed before this pregnancy", HISTORY),
    _f("gestational_diabetes", "RF_GDIAB", RISK + "diabetes diagnosed in this pregnancy", PREGNANCY),
    _f("prepregnancy_hypertension", "RF_PHYPE", RISK + "chronic hypertension, diagnosed before this pregnancy", HISTORY),
    _f("gestational_hypertension", "RF_GHYPE", RISK + "hypertension of this pregnancy (pregnancy-induced hypertension, "
       "preeclampsia)", PREGNANCY),
    _f("eclampsia", "RF_EHYPE", RISK + "eclampsia", PREGNANCY),
    _f("previous_preterm_birth", "RF_PPB", RISK + "an earlier live birth before 37 completed weeks", HISTORY),
    _f("infertility_treatment", "RF_INFT", RISK + "the pregnancy resulted from infertility treatment", PREGNANCY),
    _f("fertility_enhancing_drugs", "RF_DRG", "Infertility treatment: fertility-enhancing drugs, artificial or "
       "intrauterine insemination", PREGNANCY, zeros=("N", "X")),
    _f("assisted_reproductive_technology", "RF_ART", "Infertility treatment: assisted reproductive technology (for "
       "example in vitro fertilisation)", PREGNANCY, zeros=("N", "X")),
    _f("previous_cesarean", "RF_CESAR", RISK + "the mother had an earlier cesarean delivery", HISTORY),
    _n("previous_cesareans_number", "RF_CESARN", 0, 30, "Number of the mother's earlier cesarean deliveries", "count",
       HISTORY, unknown=("99",)),
    _f("gonorrhea", "IP_GON", INFECTION + "gonorrhea", PREGNANCY),
    _f("syphilis", "IP_SYPH", INFECTION + "syphilis", PREGNANCY),
    _f("chlamydia", "IP_CHLAM", INFECTION + "chlamydia", PREGNANCY),
    _f("hepatitis_b", "IP_HEPB", INFECTION + "hepatitis B", PREGNANCY),
    _f("hepatitis_c", "IP_HEPC", INFECTION + "hepatitis C", PREGNANCY),
    _f("external_cephalic_version_successful", "OB_SUCC", "Obstetric procedure: external cephalic version, successful",
       "before delivery"),
    _f("external_cephalic_version_failed", "OB_FAIL", "Obstetric procedure: external cephalic version, failed",
       "before delivery"),
    _f("labor_induced", "LD_INDL", LD + "induction of labour", LABOUR),
    _f("labor_augmented", "LD_AUGM", LD + "augmentation of labour", LABOUR),
    _f("steroids_for_fetal_lung_maturation", "LD_STER", LD + "steroids (glucocorticoids) for fetal lung maturation "
       "received by the mother before delivery", "before delivery"),
    _f("antibiotics_during_labor", "LD_ANTB", LD + "antibiotics received by the mother during labour", LABOUR),
    _f("chorioamnionitis", "LD_CHOR", LD + "clinical chorioamnionitis diagnosed during labour, or a maternal "
       "temperature of 38 degrees Celsius or more", LABOUR),
    _f("epidural_or_spinal_anesthesia", "LD_ANES", LD + "epidural or spinal anaesthesia during labour", LABOUR),
    _c("ME_PRES", "Fetal presentation at birth", DELIVERY, [
        ("1", "presentation_cephalic", "cephalic"), ("2", "presentation_breech", "breech"),
        ("3", "presentation_other", "other")]),
    _c("ME_ROUT", "Final route and method of delivery", DELIVERY, [
        ("1", "delivery_spontaneous_vaginal", "vaginal, spontaneous"), ("2", "delivery_forceps", "vaginal, forceps"),
        ("3", "delivery_vacuum", "vaginal, vacuum"), ("4", "delivery_cesarean", "cesarean")]),
    _f("cesarean_after_trial_of_labor", "ME_TRIAL", "Cesarean delivery after a trial of labour (labour was allowed, "
       "augmented or induced with a plan for a vaginal delivery)", DELIVERY, zeros=("N", "X"),
       values="1 yes; 0 a cesarean without one, or no cesarean"),
    _c("ATTEND", "Attendant at the delivery", DELIVERY, [
        ("1", "attendant_md", "doctor of medicine"), ("2", "attendant_do", "doctor of osteopathy"),
        ("3", "attendant_certified_nurse_midwife", "certified nurse midwife"),
        ("4", "attendant_other_midwife", "other midwife"), ("5", "attendant_other", "other")]),
    _f("mother_transferred_in", "MTRAN", "The mother was transferred to this facility for delivery, for maternal "
       "medical or fetal indications", "before delivery"),
    _c("PAY_REC", "Principal source of payment for the delivery", DELIVERY, [
        ("1", "payment_medicaid", "Medicaid"), ("2", "payment_private_insurance", "private insurance"),
        ("3", "payment_self_pay", "self-pay"), ("4", "payment_other", "other (Indian Health Service, military "
                                                                    "coverage, other government, other)")]),
    _c("BFACIL", "Place where the birth occurred", DELIVERY, [
        ("1", "birthplace_hospital", "hospital"), ("2", "birthplace_freestanding_birth_center", "freestanding birth "
                                                                                             "centre"),
        ("3", "birthplace_home_intended", "home, intended"), ("4", "birthplace_home_not_intended", "home, not intended"),
        ("5", "birthplace_home_intent_not_known", "home, not known whether intended"),
        ("6", "birthplace_clinic_or_doctors_office", "clinic or doctor's office"), ("7", "birthplace_other", "other")]),
    _n("plurality", "DPLURAL", 1, 4, "Number of fetuses delivered in this pregnancy, live or dead",
       "1 single, 2 twin, 3 triplet; 4 stands for four or more", BIRTH),
    _n("set_order", "SET_ORDER", 1, 5, "Order in which this infant was born in the delivery",
       "1 for a single birth; 1 to 4 in a plural delivery, 5 stands for the fifth or a later one", BIRTH,
       unknown=("9",)),
    _f("male", "SEX", "Sex of the infant", BIRTH, ones=("M",), zeros=("F",), unknown=(), values="1 male, 0 female"),
    _n("gestational_age_weeks", "OEGest_Comb", 17, 47, "Obstetric estimate of gestation at delivery: the clinician's "
       "final estimate, in completed weeks", "weeks", DELIVERY, unknown=("99",)),
    _n("birth_weight_grams", "BRTHWGT", 227, 8165, "Weight of the infant at birth", "grams", BIRTH, unknown=("9999",)),
]


def _columns() -> list[dict]:
    """One entry per model input: its name, its item and, for a level of a categorical item, the level."""
    out = []
    for it in ITEMS:
        if it["kind"] == "category":
            out += [{"name": name, "item": it, "code": code, "level": what} for code, name, what in it["levels"]]
        else:
            out.append({"name": it["name"], "item": it})
    return out


COLUMNS = _columns()
FEATURES = [c["name"] for c in COLUMNS]
INPUT_SOURCE_FIELDS = sorted({it["field"] for it in ITEMS} - {"SET_ORDER"} | {"SETORDER_R", "DPLURAL"})
assert len(set(FEATURES)) == len(FEATURES) == 78

# Fields of the record layout that are not inputs (as the user guide names them), by reason.
LEFT_OUT = {
    "after delivery: the infant's condition, care and survival": [
        "APGAR5", "APGAR5R", "APGAR10", "APGAR10R", "AB_AVEN1", "AB_AVEN6", "AB_NICU", "AB_SURF", "AB_ANTI", "AB_SEIZ",
        "NO_ABNORM", "CA_ANEN", "CA_MNSB", "CA_CCHD", "CA_CDH", "CA_OMPH", "CA_GAST", "CA_LIMB", "CA_CLEFT", "CA_CLPAL",
        "CA_DOWN", "CA_DISOR", "CA_HYPO", "NO_CONGEN", "ITRAN", "ILIVE", "BFED"],
    "after delivery: the mother": ["MM_MTR", "MM_PLAC", "MM_RUPT", "MM_UHYST", "MM_AICU", "NO_MMORB"],
    "as of the report, not of the birth": ["PRIORLIVE", "PRIORDEAD"],
    "established after the birth": ["MAR_P", "FAGECOMB", "FAGE11", "FRACE31", "FRACE6", "FRACE15", "FHISPX", "FHISP_R",
                                    "FRACEHISP", "FEDUC"],
    "not released for every area": ["DMAR", "MAR_IMP", "PAY"],
    "interval with a mostly unknown date": ["ILOO_R", "ILOO_R11", "ILP_R", "ILP_R11"],
    "date, clock and place": ["DOB_YY", "DOB_MM", "DOB_TT", "DOB_WK", "DLMP_MM", "DLMP_YY", "RESTATUS"],
    "another form of an included item": [
        "MAGER14", "MAGER9", "MRACE31", "MRACE6", "MRACE15", "MHISPX", "MHISP_R", "TPO_REC", "ILLB_R11", "PRECARE5",
        "PREVIS_REC", "CIG0_R", "CIG1_R", "CIG2_R", "CIG3_R", "CIG_REC", "BMI_R", "PWgt_R", "DWGT_R", "WTGAIN_REC",
        "RDMETH_REC", "DMETH_REC", "BFACIL3", "COMBGEST", "GESTREC10", "GESTREC3", "OEGest_R10", "OEGest_R3", "BWTR14",
        "BWTR4", "NO_RISKS", "NO_INFEC", "NO_LBRDLV"],
    "flags": ["LATEREC", "MAGEIMP", "MAGEREP", "MRACEIMP", "IMP_PLUR", "IMP_SEX", "COMPGST_IMP", "COMBGST_IMP",
              "OBGEST_FLG", "LMPUSED", "BWTIMP", "FAGERPT_FLG", "every reporting flag (F_...)"],
    "the link and the death record": [
        "CO_SEQNUM", "CO_YOD", "FLGND", "AGEDX", "AGER5X", "AGER22X", "MANNER", "DISPO", "AUTOPSY", "PLACE", "UCOD",
        "UCODR130", "RECWT", "EANUM", "ENTITY", "RANUM", "RECORD", "HOSPD", "DWEEKDAY", "DOD_YY", "DOD_MM"],
}
assert not {f for g in LEFT_OUT.values() for f in g if " " not in f} & set(INPUT_SOURCE_FIELDS)


def derived(fields: dict) -> dict:
    """The fields the items read, plus SET_ORDER: '1' for a single birth, the record's set order otherwise (the
    record carries the order born in the delivery for plural births only)."""
    out = dict(fields)
    out["SET_ORDER"] = np.where(fields["DPLURAL"] == b"1", b"1", fields["SETORDER_R"])
    return out


def _codes(codes) -> list:
    return [c.encode() for c in codes]


def code(fields: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(V, unknown, not_applicable), each (n, 78), from the record's fields (byte strings).

    V holds the value of every input where the record states one and NaN elsewhere. `unknown`: the record's code
    for unknown or not stated, or a blank. `not_applicable`: a number that does not exist for this birth (the months
    since a previous live birth of a first-born; the month in which care began where there was none). A code that
    the user guide does not list for a field raises."""
    fields = derived(fields)
    n = len(next(iter(fields.values())))
    V = np.full((n, len(FEATURES)), np.nan)
    U = np.zeros((n, len(FEATURES)), dtype=bool)
    A = np.zeros((n, len(FEATURES)), dtype=bool)
    j = 0
    for it in ITEMS:
        a = fields[it["field"]]
        blank = np.char.strip(a) == b""
        unknown = np.isin(a, _codes(it["unknown"])) | blank
        if it["kind"] == "number":
            na = np.isin(a, _codes(it["not_applicable"]))
            ok = ~(unknown | na)
            try:
                v = a[ok].astype(np.float64)
            except ValueError as exc:
                raise ValueError(f"{it['field']}: a value that is not a number ({exc})") from None
            if len(v) and (v.min() < it["lo"] or v.max() > it["hi"]):
                raise ValueError(f"{it['field']}: values {v.min():g} to {v.max():g} outside the documented "
                                 f"{it['lo']:g} to {it['hi']:g}")
            V[ok, j], U[:, j], A[:, j] = v, unknown, na
            j += 1
        elif it["kind"] == "flag":
            one, zero = np.isin(a, _codes(it["ones"])), np.isin(a, _codes(it["zeros"]))
            bad = ~(one | zero | unknown)
            if bad.any():
                raise ValueError(f"{it['field']}: undocumented codes {sorted(set(a[bad].tolist()))[:5]}")
            V[one, j], V[zero, j], U[:, j] = 1.0, 0.0, unknown
            j += 1
        else:
            levels = _codes(c for c, _, _ in it["levels"])
            bad = ~(np.isin(a, levels) | unknown)
            if bad.any():
                raise ValueError(f"{it['field']}: undocumented codes {sorted(set(a[bad].tolist()))[:5]}")
            for k, c in enumerate(levels):
                V[~unknown, j + k] = (a[~unknown] == c).astype(np.float64)
                U[:, j + k] = unknown
            j += len(levels)
    assert j == len(FEATURES) and not (np.isnan(V) ^ (U | A)).any()
    return V, U, A


def fit_fill(V: np.ndarray) -> np.ndarray:
    """One constant per input for a value the record does not state, from the rows given (the training split): the
    median of a number, the more frequent value of a yes/no item, and for a categorical item the indicator pattern of
    its most frequent level (the earlier level of the list on a tie)."""
    fill = np.zeros(len(FEATURES))
    j = 0
    for it in ITEMS:
        if it["kind"] == "category":
            k = len(it["levels"])
            known = ~np.isnan(V[:, j])
            if not known.any():
                raise ValueError(f"{it['field']}: no birth among the rows given states a level, so it has no constant")
            fill[j + int(np.argmax(V[known, j:j + k].sum(axis=0)))] = 1.0
            j += k
            continue
        v = V[~np.isnan(V[:, j]), j]
        if not len(v):
            raise ValueError(f"{it['name']}: no birth among the rows given states a value, so it has no constant")
        fill[j] = float(np.median(v)) if it["kind"] == "number" else float(v.mean() > 0.5)
        j += 1
    return fill


def apply_fill(V: np.ndarray, fill: np.ndarray) -> np.ndarray:
    X = np.where(np.isnan(V), fill, V)
    assert np.isfinite(X).all()
    return X


# ------------------------------------------------------------------------------------------------ label and split
def age_at_death(link: dict, deaths: dict, year: int, births: dict | None = None) -> tuple[np.ndarray, dict]:
    """Age at death in days of every birth record of the cohort (-1: no linked infant death), and counts of the join.

    The join is the user guide's: cohort sequence number and cohort year of death, one numerator record per key and
    one denominator record per key. Every denominator record that carries a sequence number must find its numerator
    record and every numerator record its birth; with `births`, the birth-certificate fields a numerator record
    repeats must equal those of the birth it joins to."""
    blank = np.char.strip(link["CO_SEQNUM"]) == b""
    rows = np.flatnonzero(~blank)
    kb = np.char.add(link["CO_SEQNUM"][rows], link["CO_YOD"][rows])
    kd = np.char.add(deaths["CO_SEQNUM"], deaths["CO_YOD"])
    if len(np.unique(kb)) != len(kb) or len(np.unique(kd)) != len(kd):
        raise ValueError("a cohort sequence number and year of death occurs twice")
    if set(kb.tolist()) != set(kd.tolist()):
        raise ValueError(f"the link does not close: {len(np.setdiff1d(kb, kd))} births without their death record, "
                         f"{len(np.setdiff1d(kd, kb))} death records without their birth")
    if len(kd) and not (deaths["DOB_YY"] == str(year).encode()).all():
        raise ValueError("a numerator record of another birth year")
    yod = deaths["CO_YOD"]
    if not (np.isin(yod, _codes((str(year), str(year + 1)))).all() and (yod == deaths["DOD_YY"]).all()):
        raise ValueError("a year of death that is not the cohort year or the next, or differs from the death record's")
    order = np.argsort(kb)
    at = rows[order][np.searchsorted(kb[order], kd)]             # the birth row of every death record
    try:
        days = deaths["AGEDX"].astype(np.int64)
    except ValueError:
        raise ValueError("an age at death that is not a number of days") from None
    if len(days) and (days.min() < 0 or days.max() > 364):
        raise ValueError(f"ages at death {days.min()} to {days.max()} days: an infant death is under one year")
    aged = np.full(len(blank), -1, dtype=np.int16)
    aged[at] = days
    rec = {"births_with_a_sequence_number": int(len(rows)), "numerator_records": int(len(kd)),
           "died_in_the_cohort_year": int((yod == str(year).encode()).sum()),
           "died_in_the_following_year": int((yod == str(year + 1).encode()).sum()),
           "match_flag_set_in_the_denominator": int((link["FLGND"] == b"1").sum())}
    if births is not None:
        rec["fields_compared_across_the_join"] = {f: int((deaths[f] != births[f][at]).sum()) for f in JOIN_CHECK}
        if any(rec["fields_compared_across_the_join"].values()):
            raise ValueError(f"a numerator record differs from the birth it joins to: {rec['fields_compared_across_the_join']}")
        rec["birth_weight_differs_across_the_join"] = int((deaths["BRTHWGT"] != births["BRTHWGT"][at]).sum())
    return aged, rec


def neonatal(aged: np.ndarray) -> np.ndarray:
    """Label 1: a linked infant death at an age of 0 to 27 days. -1 (no linked infant death) and 28 or more are 0."""
    aged = np.asarray(aged)
    return ((aged >= 0) & (aged <= NEONATAL_MAX_DAYS)).astype(np.int64)


def rank64(year: int, position) -> np.ndarray:
    """The first 64 bits of sha256('<SEED>:<year>:<position>') of every position, as unsigned integers."""
    return np.array([int.from_bytes(hashlib.sha256(f"{SEED}:{year}:{int(p)}".encode()).digest()[:8], "big")
                     for p in np.asarray(position).ravel()], dtype=np.uint64)


def draw(year: int, positions, sizes) -> list[np.ndarray]:
    """Consecutive blocks of `sizes` positions in ascending hash order: [positions of the first block, ...], each in
    ascending position (file order). Only the positions are used, so a block cannot depend on a record's content."""
    positions = np.unique(np.asarray(positions, dtype=np.int64))
    if sum(sizes) > len(positions):
        raise ValueError(f"{sum(sizes):,} births asked for, {len(positions):,} eligible")
    r = rank64(year, positions)
    if len(np.unique(r)) != len(r):
        raise ValueError("two positions share their first 64 hash bits")
    order = positions[np.argsort(r, kind="stable")]
    cuts = np.cumsum([0, *sizes])
    return [np.sort(order[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]


def cohort(year: int, folder: Path | None = None) -> dict:
    """One cohort year: births (fields), the age at death of every birth, residence and counts."""
    births, link, deaths = tables(year, folder)
    if not (births["DOB_YY"] == str(year).encode()).all():
        raise ValueError(f"the denominator file of {year} holds a birth of another year")
    aged, join = age_at_death(link, deaths, year, births)
    resident = births["RESTATUS"] != b"4"
    y = neonatal(aged)
    counts = {"births_by_occurrence": int(len(aged)), "linked_infant_deaths_by_occurrence": int((aged >= 0).sum()),
              "resident_births": int(resident.sum()), "resident_infant_deaths": int(((aged >= 0) & resident).sum()),
              "neonatal": int((y == 1)[resident].sum()), "early_neonatal": int(((aged >= 0) & (aged <= 6) & resident).sum()),
              "late_neonatal": int(((aged >= 7) & (aged <= NEONATAL_MAX_DAYS) & resident).sum()),
              "postneonatal": int(((aged > NEONATAL_MAX_DAYS) & resident).sum())}
    return {"births": births, "aged": aged, "resident": resident, "counts": counts, "join": join,
            "residence_status": {k.decode(): int(v) for k, v in zip(*np.unique(births["RESTATUS"], return_counts=True))}}


# ------------------------------------------------------------------------------------------------ prepare
def prepare_neonatal_mortality(out: Path, folder: Path | None = None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    years = {y: cohort(y, folder) for y in sorted(set(COHORT.values()))}
    for y, c in years.items():                       # the files are the cohorts their user guides describe
        want = {k: v for k, v in DOCUMENTED[y].items() if k in c["counts"]}
        if c["counts"] != want:
            raise ValueError(f"{y} cohort: counted {c['counts']}, the user guide states {want}")
    parts = {}
    for y, c in years.items():
        splits = [s for s in SIZES if COHORT[s] == y]
        blocks = draw(y, np.flatnonzero(c["resident"]) + 1, [SIZES[s] for s in splits])
        parts.update(dict(zip(splits, blocks)))
    coded = {}
    for s, pos in parts.items():
        c = years[COHORT[s]]
        coded[s] = code({f: c["births"][f][pos - 1] for f in INPUT_SOURCE_FIELDS})
    fill = fit_fill(coded["train"][0])
    per, X = {}, {}
    for s, pos in parts.items():
        c = years[COHORT[s]]
        V, U, A = coded[s]
        X[s] = apply_fill(V, fill).astype(np.float32)
        aged = c["aged"][pos - 1]
        y = neonatal(aged)
        np.savez_compressed(out / f"{s}.npz", X=X[s], y=y, record=pos.astype(np.int64),
                            year=np.full(len(pos), COHORT[s], dtype=np.int16), age_at_death_days=aged,
                            unknown=np.packbits(U, axis=1), not_applicable=np.packbits(A, axis=1))
        b = c["births"]
        per[s] = {"n": int(len(pos)), "units": int(len(pos)), "cohort_year": COHORT[s], "positive": int(y.sum())}
        if s != "test":                              # of the test split only counts are recorded
            per[s] |= {"prevalence": float(y.mean()), "early_neonatal_0_to_6_days": int(((aged >= 0) & (aged <= 6)).sum()),
                       "late_neonatal_7_to_27_days": int(((aged >= 7) & (aged <= NEONATAL_MAX_DAYS)).sum()),
                       "died_at_28_days_or_later_label_0": int((aged > NEONATAL_MAX_DAYS).sum())}
        per[s] |= {"infants_of_plural_deliveries": int((b["DPLURAL"][pos - 1] != b"1").sum()),
                   "share_of_values_not_stated": float((U | A).mean()),
                   "birth_weight_imputed_by_nchs": int((b["BWTIMP"][pos - 1] == b"1").sum())}
    (out / "features.txt").write_text("\n".join(FEATURES) + "\n")
    assert not set(parts["train"]) & set(parts["dev"])
    Xtr = X["train"].astype(np.float64)
    p = np.percentile(Xtr, [1, 50, 99], axis=0)
    share = {s: {"unknown": coded[s][1].mean(axis=0), "not_applicable": coded[s][2].mean(axis=0)} for s in parts}
    table = {}
    for col in COLUMNS:
        it = col["item"]
        table[col["name"]] = {"field": it["field"], "kind": it["kind"], "meaning": it["meaning"], "when": it["when"],
                              "values": it.get("values"), "level": col.get("level"), "code": col.get("code")}
    return {
        "task": TASK, "id": "CLN-06", "features": FEATURES, "n_features": len(FEATURES), "classes": CLASSES,
        "feature_table": table,
        "feature_train_p01_p50_p99": {f: [float(p[0, j]), float(p[1, j]), float(p[2, j])] for j, f in enumerate(FEATURES)},
        "feature_train_mean": {f: float(Xtr[:, j].mean()) for j, f in enumerate(FEATURES)},
        "fill": {f: float(fill[j]) for j, f in enumerate(FEATURES)},
        "fill_rule": "fitted on the training split: the median of a number, the more frequent value of a yes/no item, "
                     "the most frequent level of a categorical item; taken by a value the record does not state "
                     "(unknown, or not applicable). No indicator of a value being unknown is an input",
        "not_stated_share": {s: {f: {"unknown": float(share[s]["unknown"][j]),
                                     "not_applicable": float(share[s]["not_applicable"][j])}
                                 for j, f in enumerate(FEATURES)} for s in parts},
        "source": {"name": "NCHS linked birth / infant death public-use files, United States (50 states and D.C.): the "
                           "2023 period / 2022 cohort package and the 2024 period / 2023 cohort package, each used as "
                           "the birth cohort it documents",
                   "url": "https://www.cdc.gov/nchs/data_access/vitalstatsonline.htm",
                   "files": {pk["zip"]: {"url": f"{DATASETS}/{pk['zip']}", "sha256": pk["sha256"], "bytes": pk["bytes"]}
                             for pk in PACKAGES.values()},
                   "members_read": {str(y): {"denominator": pk["denominator"], "numerators": pk["numerators"]}
                                    for y, pk in PACKAGES.items()},
                   "terms": "NCHS Data User Agreement (statistical reporting and analysis only; no attempt to identify "
                            "a person or establishment; no linkage with individually identifiable data); public-use "
                            "files since 2005 carry no geography below the nation and no exact dates"},
        "cohorts": {str(y): {"counts": c["counts"], "documented": DOCUMENTED[y], "join": c["join"],
                             "residence_status": c["residence_status"]} for y, c in years.items()},
        "linkage": {str(y): {"linked_infant_deaths": DOCUMENTED[y]["linked_infant_deaths_by_occurrence"],
                             "unlinked_infant_deaths": DOCUMENTED[y]["unlinked_infant_deaths"],
                             "percent_linked": DOCUMENTED[y]["percent_linked"],
                             "unlinked_are": "not in the file; the infant is an ordinary birth record with label 0"}
                    for y in years},
        "population_rule": "births occurring in the 50 states and D.C. to residents of the United States (RESTATUS 1, "
                           "2 or 3; RESTATUS 4, a mother who lives abroad, is left out, as in every NCHS tabulation)",
        "label_rule": f"1 when the birth has a linked infant death record (cohort sequence number and year of death) "
                      f"whose age at death AGEDX is 0 to {NEONATAL_MAX_DAYS} days; 0 otherwise",
        "label_source_field": "AGEDX, positions 1356-1358 of the numerator record",
        "unit": "infant (one birth record); the file has no identifier of a mother, a family or a delivery",
        "n": int(sum(v["n"] for v in per.values())), "split": per, "split_rule": SPLIT_RULE, "sizes": SIZES,
        "left_out": {**{f"{y} cohort: births to mothers who do not live in the United States": int((~c["resident"]).sum())
                        for y, c in years.items()},
                     **{f"{y} cohort: eligible births not drawn": int(c["resident"].sum())
                        - sum(SIZES[s] for s in SIZES if COHORT[s] == y) for y, c in years.items()}},
        "not_inputs": LEFT_OUT,
        "extra_arrays": {"record": "1-based position of the birth record in the cohort's denominator file",
                         "year": "cohort year", "age_at_death_days": "AGEDX of the linked death record, -1 without one "
                         "(evaluator's side, never an input)", "unknown": "np.packbits of the (n, 78) mask of values "
                         "the record gives as unknown", "not_applicable": "the same for values that do not exist"},
        "seed": SEED}


PREPARE = {"CLN-06": prepare_neonatal_mortality}
