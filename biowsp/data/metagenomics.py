"""Shotgun metagenomes of curatedMetagenomicData 3.20.0 (Bioconductor; Pasolli et al. 2017): species-level MetaPhlAn3
relative abundance of every study, unpacked with R (scripts/metagenomics_export.R).

  MIC-01 gut_crc    colorectal cancer vs control in the 11 studies with CRC cases (other conditions left out);
                    leave one study out: test = the largest study, dev = the next studies while they bring dev closer
                    to 20% of the samples, train = the rest
  MIC-03 body_site  5 body sites of every sample with a profile (milk dropped, one sample per sequencing run);
                    subject-grouped 40 / 20 / 40 by a seeded hash of subject_id

Inputs (both): the 2,075 species under the package's default row names (the MetaPhlAn3 lineage
`k__...|p__...|...|s__Genus_species`), x = log10(relative abundance as a fraction + 1e-5), plus `shannon_diversity`
(natural log, over the species fractions) and `observed_species` (species with abundance > 0). The package stores
percentages, so fraction = percent / 100.
"""
from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import numpy as np

from . import raw, sha256_file
from ._splits import SEED, rscript, save, write_features

PACKAGE = "curatedMetagenomicData 3.20.0 (Bioconductor 3.23)"
PSEUDO = 1e-5                      # x = log10(fraction + PSEUDO); an undetected species has x = -5
EXTRA = ["shannon_diversity", "observed_species"]
GUT_CLASSES = ["control", "CRC"]
SITE_CLASSES = ["stool", "oralcavity", "skin", "vagina", "nasalcavity"]  # the package's own body_site strings
SITE_DROPPED = ("milk",)           # one study, 8 samples
GUT_DEV_FRAC = 0.2                 # MIC-01: dev's target share of the samples
TEST_SIZE_GUIDELINE = 1000
GUT_SPLIT_RULE = ("leave one study out, no RNG: the 11 studies are ranked by sample count, largest first, ties by "
                  "study name; test is the largest study; dev takes the next studies in that order while each one "
                  "brings dev's running total closer to 20% of all samples, and stops at the first that does not; "
                  "train is the rest")
RESOURCES = {  # the relative_abundance resource used for each study (date.study): sha256 of the .rda
    "2021-03-31.AsnicarF_2021": "89c635061b357583351ca33f520a72d0efced4a2963e73182e529228c8395c54",
    "2021-03-31.BritoIL_2016": "39a728c4ff608113a8ef7899e5629247e78c698dde20bedd95a4e059851bdaea",
    "2021-03-31.Castro-NallarE_2015": "a2a87f0695718bfb2718e87b1d76ac64a9d24c9c124ba0e66d3866b10c13485a",
    "2021-03-31.ChngKR_2016": "e220115a862072b11668f44afb2f39ab0afd294c2d9e51d17534e2e69881602b",
    "2021-03-31.DavidLA_2015": "e52b098a8d8806791d52249e855be84da59d68ab411c2c308fb105065a2c2d4c",
    "2021-03-31.DeFilippisF_2019": "c11c5e4ad532b9e9920a0d9a71360775be88af13ad722353a80ca3d93ba1461a",
    "2021-03-31.DhakanDB_2019": "186656d6e17b0d39dc2861817a7bc279a24004f392935da3c6930bfb2d895989",
    "2021-03-31.FengQ_2015": "7d33b4813f36ee3aa49e5ade0598bb6283c724a44591f316d49d9c349c871304",
    "2021-03-31.FerrettiP_2018": "c7c24da9c82fb7dc24fa627c6465b92378b15d503ca135fd7ecb95b644cbc8d8",
    "2021-03-31.GhensiP_2019": "638cad4b4a6c1d69d6c03e1a9297e9f651167ddc05af35ddc849e62d5b38ad12",
    "2021-03-31.GuptaA_2019": "3407b92ddfc6082b23a66a15264e5d5624f8b1c9d2975046092e384657f9f902",
    "2021-03-31.HMP_2012": "f42713b0d59d15f65172ead2375c2ea2c1b6309b44cb2b29231edb190e56ab23",
    "2021-03-31.HMP_2019_t2d": "cdf48f769e8599b60f3308b5bea658c6de3b6534fc1860845e249322737fa280",
    "2021-03-31.HanniganGD_2017": "06e72f25df214b7fe5695ea1a711265d79e66215281171c6b80bdc45dfc09e13",
    "2021-03-31.Heitz-BuschartA_2016": "517a658ea9f2f0ca00ad839d76db1fa98e353dd7041e15d8d103f8bc53ffdbd5",
    "2021-03-31.KeohaneDM_2020": "ae9688b899572ae4c3711095c7b2ce175d68a2936cea806da047d0ffbdec4883",
    "2021-03-31.KosticAD_2015": "fa4e35c2002e6ef21d4d8586986d978ffc1935748de49bd664acad9805f349ac",
    "2021-03-31.LassalleF_2017": "af8d726377a52a20adbf7802e49335292c2a80fc649cc52ff576462891771f6a",
    "2021-03-31.LeChatelierE_2013": "70d20551cd7bfb2960918ef0e03d7d35c64aa7511c49b76c96ceb7cc96431ee5",
    "2021-03-31.LiJ_2014": "bf9c739ace6feaec6c56e4ed0c3d24a6e152ed69b75283cebc219a9d673996ed",
    "2021-03-31.LifeLinesDeep_2016": "9c653f80ef600483186b8a0aa9237a59cdb5ebc04cbe0a4d6f5ce6b6ce838e77",
    "2021-03-31.LomanNJ_2013": "3900566813316b442097210b1b2cfc8817b9382e5a4270c9aa563f2704418d85",
    "2021-03-31.LouisS_2016": "3b5ceaaa4d0be47be0acf6688c409c8032fde31aa50fddd87787914a886e0b02",
    "2021-03-31.NielsenHB_2014": "19f6b0308cd9248740e22db2178a6608ff0498c774f272a77068212581269b0e",
    "2021-03-31.Obregon-TitoAJ_2015": "6ceb7ebf9c4b143062b580d3197f2cbc9ce6df7912530462f9a939fb39c2b3ff",
    "2021-03-31.OlmMR_2017": "5042d121d352eaffc9b3d7d8a424260887a0b7791f6467492221ee17632d1970",
    "2021-03-31.PasolliE_2019": "5db8b807cfd39a2b6871d61e48d5f8fadd27f4632dafd408a29b1cc6eed6ad1c",
    "2021-03-31.QinN_2014": "9503229fe58867e5c37fb3f643e3cceba3b55a676fc7e184c93974adc935a463",
    "2021-03-31.RampelliS_2015": "41e13257005c8dc20d235333047ecf0c61c678babc8babfe50254d22bf1a60f8",
    "2021-03-31.RaymondF_2016": "9c5692fe5a1a34cb476717fecec14fa43a0193dbc545526d873cbe6684cef5a0",
    "2021-03-31.SankaranarayananK_2015": "79f6b21673975570ee99519fa0a224e6f363066fbe660ab99c980f0eda206dee",
    "2021-03-31.SchirmerM_2016": "fa3feea6300a1391d6c14502837363f9075fd9e33d267b55efa39bad9430240c",
    "2021-03-31.ShaoY_2019": "2292d21ff1b1848a43f340742050a06a060eb40dda0cc531be0b450f9eb879df",
    "2021-03-31.SmitsSA_2017": "e376045549fefc07fcc5c3e9bdc6f121d06bb1a167e05cb108a4a0c93f406e3a",
    "2021-03-31.TettAJ_2016": "81a97fc4c76fde52d859dff5a5c1107d7e9fbc631e40d3e71bd097ceea840a7f",
    "2021-03-31.TettAJ_2019_a": "64e88d50240de040fcf352386ddf18107f69f038ac1f1956a7e81f6bb22e1823",
    "2021-03-31.TettAJ_2019_b": "7ff551a8f4a866eb2a1497fd3408dd40f815bd6aeedda54315cb1ba4708228f2",
    "2021-03-31.TettAJ_2019_c": "7a614d26706c25bafb1e6c713e4975cbda736fbe0bd9c55e26c3dace5e01793c",
    "2021-03-31.ThomasAM_2018a": "f353bf89c9fa749b9308f27bb3aaedad17a1d48615670b7564c689ac888daf48",
    "2021-03-31.ThomasAM_2018b": "6bb1dd1669c824a25e33de719612e54e597cf83a811b8f2173cb099e778f07f8",
    "2021-03-31.ThomasAM_2019_c": "1c32d598e1d050cfa4fba8f13d2a644d8e8146b2aba1dde45ebb30d9e015883e",
    "2021-03-31.VatanenT_2016": "b3b02b331c81f909e7553873ad272ab9e87c30c442ba0630eb2b338600b87077",
    "2021-03-31.VilaAV_2018": "31ea471de50a3f81234bc5486503031c8921eebc01ed8144b61b9ab3acbd9f64",
    "2021-03-31.VincentC_2016": "06bd6f9ef4381c224955826c540fc461bd4da3e0935f92be5d492dd85e468a5a",
    "2021-03-31.VogtmannE_2016": "ba624fa7a51c002909b54c8783073e861f3c512c4295cc82571bc6cce9dfe8da",
    "2021-03-31.WampachL_2018": "71bef6c1c80c07f31a9b70bea256f6e3fddc92c2bb52f10a515a05ed4a7fcfad",
    "2021-03-31.WirbelJ_2018": "8b7cdc0f4e6ba7546970bef6ae8b62d798488aecb9d0b6af627fb0bd95117fdd",
    "2021-03-31.XieH_2016": "199c2d0170aff0165e127d2de12cb5cbca07c552b1c1dfb9b4f9cf0b38867f10",
    "2021-03-31.YassourM_2016": "bfdd5fd8e4dd416402ed5b5aa5b06fc95bac18f1c3246a7adbf9d3b2238f41e8",
    "2021-03-31.YassourM_2018": "dcfe22b1e875cd9c2d6fde4d7063ac453131144dc97133b84155ac2d732007b5",
    "2021-03-31.YeZ_2018": "aff259acc3999be64138f4918ff3ed72839b6d39fc4c231547ff04ddebac8cfe",
    "2021-03-31.YuJ_2015": "7c5b4fc3bac6e83371105e147b40c41aa4399f005619da4ed2a92fa6ef777272",
    "2021-03-31.ZeeviD_2015": "c9b5565606fbabf2b4bccca2923e239dc71364960d959b05ceb6c1916e1a8a29",
    "2021-03-31.ZellerG_2014": "d8e0f3fd00b2339b1aa929197ca0869c43990ff885a04fc675e70d4aff5604b2",
    "2021-03-31.ZhuF_2020": "4797d7d9f7b40377cb659a8bd0e416e86e23c418965afa1519cc78c1e8bb78a4",
    "2021-04-02.ChuDM_2017": "ed23965c1e1c203cb9f96bee03d91cca6247f6db9da3885069f5e3ee323e63db",
    "2021-04-02.LiSS_2016": "a4030382c2be450f0d719a9fd7df576148150aa2c317828cda8d0387e7f5be15",
    "2021-10-14.AsnicarF_2017": "ad631532fbbab39dfc3550a676a58310887d317e947392dcae9e0d4e4d69db27",
    "2021-10-14.BackhedF_2015": "120546e0117ccb717d79064067d477aa8938fc24729ce2292c58183873d412b8",
    "2021-10-14.Bengtsson-PalmeJ_2015": "6e2223561ed34c037ee30c2f515206ad7cac5fde18386c0f4a8f9945fb5a30bb",
    "2021-10-14.BrooksB_2017": "8e61c8a61bfc07bcf8ae15af3acfc13fe21f036b7121ccd721419dc08c43da50",
    "2021-10-14.ChengpingW_2017": "5eedb896d56a729ca0aca6a14463eac39dd3804d5112094c15f9b7214edfc794",
    "2021-10-14.CosteaPI_2017": "16ef725dffb300b5132df13c223662f3fdc9be4a43f2e113f799af811efdfc65",
    "2021-10-14.GopalakrishnanV_2018": "fb393aef8a0ebd69bccaa0f511e5b4543873d51e0ef68b46e9bec99c5a0e43ae",
    "2021-10-14.HMP_2019_ibdmdb": "e0815b18a3adb6e80521d53a067d9f50d608be28e51e6a99978f0388490fa61f",
    "2021-10-14.HallAB_2017": "f17e92e386320f01b9b84bb8af9e96033db3ddb7908cbbd39ef32db425767db5",
    "2021-10-14.HansenLBS_2018": "51dfe636bba586cdc77a9159e1755a61e875e9e01c86a97ad6514e0b6da03371",
    "2021-10-14.IjazUZ_2017": "4ff1a0a98da752cfa97c127af79a8be806a2bacdfe1a5d86ec6169d2f2a9afca",
    "2021-10-14.JieZ_2017": "3a239a0e0101c9fac0a2dfb7a666f8d935f6a51caa984f0ca450efaff510dd3a",
    "2021-10-14.KarlssonFH_2013": "d76410268e0155f413a26da87458fffe522285f444d98c19c0aa71d67270c1fd",
    "2021-10-14.KaurK_2020": "010a480ac5afb1e2099f743f0247f22e812c6a0911a2970851c8ace43ea702a8",
    "2021-10-14.KieserS_2018": "b6cc6a398cbd47fd9522449eefdfafb9b47ed230e95a88b3b96d06d981ad52c4",
    "2021-10-14.LiJ_2017": "8ca847eef6ee516bfb122ad0f90abbd9cbc18132208824886506f522050e04b0",
    "2021-10-14.LiuW_2016": "6ad7704987cbbfab3541204815feca4db7f15b2257cb55e7d2e486469361f754",
    "2021-10-14.LokmerA_2019": "debb7cfc40466fb9c9f3f9836401fe7c209db926f792199ca6ae12eb0dee12f7",
    "2021-10-14.LoombaR_2017": "eaf52a351a268e30f685027f1405869bb57df7b819112bf646b7b55523f9daaf",
    "2021-10-14.MatsonV_2018": "03b0b7170683f5dbdf797d0dd5bc9f986b55f11a7ffa3724be193041e7066fed",
    "2021-10-14.MehtaRS_2018": "7757c0b60405318d1c0c0b710b9ea604870b3afb497b809db14d6897dd8abdc9",
    "2021-10-14.NagySzakalD_2017": "c9b131b42a5ba55f56db21796c6373bc09793c984c05ffb47894b696564c0def",
    "2021-10-14.OhJ_2014": "8ce9315ca9fc618d57edfdf6889b25167b94a87ca0bc29634b946276fa78972f",
    "2021-10-14.PehrssonE_2016": "5fa63b42941d471c939470c01c8a61712a448433ceba0caa21b9330959186c52",
    "2021-10-14.QinJ_2012": "95cf4ea5c9c12c2583d6ebc7a0999c84e73b4309cb71183d3580ed163323687a",
    "2021-10-14.RosaBA_2018": "753b59df39b1413917abfbf83e0cddd6980e873701747e4624552cb74928da93",
    "2021-10-14.RubelMA_2020": "753a6dfb26f6925ba467da2ced77c5262a7ceba7f9dab3306eb9e108c10f337a",
    "2021-10-14.ShiB_2015": "040b9309abd984fce36fc32c324015c30dd0eb15d8b2378f2a00cd2017b49393",
    "2021-10-14.YachidaS_2019": "b006db1159b11f9401f79137c0d83a8bc8322ff02443d0410da90d729c3b8d78",
    "2022-04-13.FrankelAE_2017": "f8a1dfc1a10c64d27cd9fcbd25c9dcbcb382055c2d3c162cd6cb24b02d2e023e",
    "2022-04-13.LeeKA_2022": "e9b2f9faaf68801376c38d4b066ac37a67bb9dd74d4dabc3f25eb553b5746a54",
    "2022-04-13.PetersBA_2019": "cc8a0c75576cd315a5181b981c1c3fc810f9cce1dfcaf4e0334afe2ea0612e73",
    "2022-04-13.WindTT_2020": "5f4ac80d6690f59767b07bcc910b2443df76c16e548cbd92839486b83dd669ab",
    "2022-10-19.BedarfJR_2017": "5dce694cf684c4ddc14bed9d467e8f3fbc71f735c723bce4e2dea68b48f59fb6",
    "2022-10-19.IaniroG_2022": "bc61a62fff21be94294c9053514703f776d3c720cc2d56e88b8260218953efbf",
    "2022-10-19.MetaCardis_2020_a": "e26ebf5076f6d83ab35269cc4e11b84338d5e33d850dfc2bcdd5f1fcc31e32ee",
}
# Collation of the species columns: the order of the package export's lineage names under the ICU root collation (R's
# sort() in an en_US locale): punctuation before digits before letters, letters compared without case first, then
# lower case before upper case.
_PUNCT = "_-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$"


def collation_key(s: str):
    primary, tertiary = [], []
    for ch in s:
        if ch in _PUNCT:
            primary.append((0, _PUNCT.index(ch))); tertiary.append(0)
        elif ch.isdigit():
            primary.append((1, ord(ch))); tertiary.append(0)
        elif ch.isascii() and ch.isalpha():
            primary.append((2, ord(ch.lower()))); tertiary.append(0 if ch.islower() else 1)
        else:
            raise ValueError(f"no collation weight for {ch!r} in {s!r}")
    return primary, tertiary


@functools.lru_cache(maxsize=None)
def _export() -> Path:
    """The plain-file export of the package (made once with R; the downloaded resources are checked)."""
    import pandas as pd

    d = raw("mic", "export")
    if not (d / "resources.tsv").exists():
        rscript("metagenomics_export.R", d, raw("mic", "experimenthub"))
    res = pd.read_csv(d / "resources.tsv", sep="\t", dtype=str)
    got = {f"{r.date}.{r.study_name}": r.cache_file for r in res.itertuples()}
    if set(got) != set(RESOURCES):
        raise ValueError(f"{d / 'resources.tsv'}: the export used other resources than the published splits "
                         f"(missing {sorted(set(RESOURCES) - set(got))}, extra {sorted(set(got) - set(RESOURCES))})")
    bad = [t for t, f in got.items() if sha256_file(Path(f)) != RESOURCES[t]]
    if bad:
        raise ValueError(f"resources differ from the published files: {bad}")
    return d


def _species():
    """(CSR samples x species in percent, sample_key -> row, the species lineages in column order)."""
    import gzip

    import pandas as pd
    import scipy.io

    d = _export()
    read = lambda p: pd.read_csv(p, sep="\t", low_memory=False, keep_default_na=False, na_values=[""])  # noqa: E731
    samples, taxa = read(d / "samples.tsv.gz"), read(d / "taxa.tsv.gz")
    with gzip.open(d / "relative_abundance.mtx.gz") as f:
        M = scipy.io.mmread(f).tocsr()
    assert M.shape == (len(samples), len(taxa)), (M.shape, len(samples), len(taxa))
    lineage = taxa["lineage"].astype(str).tolist()
    cols = sorted((j for j, l in enumerate(lineage) if l.count("|") == 6), key=lambda j: collation_key(lineage[j]))
    names = [lineage[j] for j in cols]
    tokens = [l.split("|")[-1] for l in names]
    assert all(t.startswith("s__") for t in tokens) and len(set(tokens)) == len(tokens) == len(set(names))
    assert not any(c.isspace() for l in names for c in l)  # features.txt is whitespace-separated
    rows = {k: i for i, k in enumerate(samples["sample_key"].astype(str))}
    assert len(rows) == len(samples)
    return M[:, cols].tocsr(), rows, names


def _percent(S, rows: dict, keys) -> np.ndarray:
    """Dense percentages of the given samples, Fortran-ordered as a DataFrame's values are (the order the Shannon sums
    of the splits were computed in)."""
    return np.asfortranarray(S[[rows[k] for k in keys]].toarray(), dtype=np.float64)


def _inputs(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P: percent (n, 2075), float64 -> (X float32 (n, 2077), observed species per sample)."""
    assert (P >= 0).all()
    A = P / 100.0
    pos = A > 0
    shannon = -(A * np.log(np.where(pos, A, 1.0))).sum(axis=1)
    observed = pos.sum(axis=1)
    X = np.concatenate([np.log10(A + PSEUDO), shannon[:, None], observed[:, None].astype(np.float64)], axis=1)
    return X.astype(np.float32), observed


def _metadata():
    import pandas as pd

    ids = {c: str for c in ("sample_key", "study_name", "sample_id", "subject_id")}
    m = pd.read_csv(_export() / "sample_metadata.tsv.gz", sep="\t", low_memory=False, dtype=ids)
    assert m["sample_key"].is_unique
    return m


def _pct(v, mask=None) -> list[int]:
    """The 10th / 50th / 90th percentile, over `mask` only when given."""
    a = np.asarray(v)
    return np.percentile(a if mask is None else a[mask], [10, 50, 90]).astype(int).tolist()


# ------------------------------------------------------------------------------------------------ MIC-01 gut_crc
def study_split(sizes: dict[str, int]) -> dict[str, list[str]]:
    """The study allocation of GUT_SPLIT_RULE; lists are in rank order."""
    ranked = sorted(sizes, key=lambda s: (-sizes[s], s))
    target, n, dev = GUT_DEV_FRAC * sum(sizes.values()), 0, []
    for s in ranked[1:]:
        if abs(n + sizes[s] - target) >= abs(n - target):
            break
        dev.append(s)
        n += sizes[s]
    return {"test": ranked[:1], "dev": dev, "train": [s for s in ranked[1:] if s not in dev]}


def prepare_gut_crc(out: Path) -> dict:
    m = _metadata()
    crc_studies = sorted(m.loc[m["study_condition"] == "CRC", "study_name"].unique())
    pool = m[m["study_name"].isin(crc_studies)]
    left_out = pool[~pool["study_condition"].isin(GUT_CLASSES)]["study_condition"].fillna("NA").value_counts()
    d = pool[pool["study_condition"].isin(GUT_CLASSES)].sort_values("sample_key").reset_index(drop=True)
    assert d["has_relative_abundance"].all() and (d["body_site"] == "stool").all()
    assert d["subject_id"].is_unique  # one sample per person in every CRC study
    y_all = np.array([GUT_CLASSES.index(c) for c in d["study_condition"]], dtype=np.int64)
    sizes = d["study_name"].value_counts().to_dict()
    sizes = {s: int(sizes[s]) for s in crc_studies}
    split_studies = study_split(sizes)

    S, rows, lineage = _species()
    X_all, observed = _inputs(_percent(S, rows, d["sample_key"]))
    feats = lineage + EXTRA
    write_features(out, feats)
    counts, n_items = {}, {}
    for split in ("train", "dev", "test"):
        ii = np.flatnonzero(d["study_name"].isin(split_studies[split]).to_numpy())
        save(out, split, X=X_all[ii], y=y_all[ii], group=d["study_name"].to_numpy(str)[ii],
             sample_key=d["sample_key"].to_numpy(str)[ii], subject_id=d["subject_id"].to_numpy(str)[ii])
        counts[split] = np.bincount(y_all[ii], minlength=2).tolist()
        n_items[split] = int(len(ii))
    assert sum(n_items.values()) == len(d)
    ctrl = d[d["study_condition"] == "control"]
    return {
        "source": f"{PACKAGE} (Pasolli et al. 2017, Nat Methods 14:1023), species-level relative_abundance "
                  "(MetaPhlAn3)",
        "raw": {"package": PACKAGE, "resources": "the latest relative_abundance resource of each study (sha256 in "
                                                 "biowsp/data/metagenomics.py)"},
        "classes": GUT_CLASSES,
        "label": "the package's curated study_condition: control -> 0, CRC -> 1; every other study_condition of the "
                 "11 studies is left out",
        "n_studies": len(crc_studies), "studies": sizes,
        "countries": sorted(d["country"].unique().tolist()), "n_countries": int(d["country"].nunique()),
        "n_samples": int(len(d)), "counts_total": np.bincount(y_all, minlength=2).tolist(),
        "one_sample_per_person": True,
        "left_out": {str(k): int(v) for k, v in left_out.items()}, "n_left_out": int(left_out.sum()),
        "controls_disease_field": {str(k): int(v) for k, v in ctrl["disease"].value_counts().items()},
        "split_design": GUT_SPLIT_RULE,
        "studies_ranked": [[s, sizes[s]] for s in sorted(sizes, key=lambda s: (-sizes[s], s))],
        "split_studies": split_studies,
        "split_study_samples": {s: sum(sizes[t] for t in v) for s, v in split_studies.items()},
        "studies_per_split": {s: len(v) for s, v in split_studies.items()},
        "counts_per_split": counts, "n_per_split": n_items,
        "counts_per_split_order": "per split: [control, CRC]",
        "test_size_guideline": TEST_SIZE_GUIDELINE,
        "n_species": len(lineage), "n_features": len(feats), "pseudocount": PSEUDO,
        "x_undetected": float(np.log10(PSEUDO)), "first_feature": feats[0],
        "detected_species_p10_median_p90": _pct(observed, d["study_name"].isin(split_studies["train"]).to_numpy()),
        "detected_species_over": "training samples only",
        "inputs": "x = log10(percent / 100 + 1e-5) per species (float64, then float32); shannon_diversity = "
                  "-sum(a ln a) over a = percent / 100 > 0; observed_species = number of species with a > 0",
        "npz_arrays": "X float32 (n, 2077); y int64; group = study_name; sample_key; subject_id",
        "seed": SEED, "split_uses_rng": False}


# ------------------------------------------------------------------------------------------------ MIC-03 body_site
def subject_hash(subject_id: str) -> float:
    """A seeded hash of a subject: the first 8 bytes of sha256("0:<subject_id>") as a fraction of 2^64. Train below
    0.4, dev below 0.6, test from 0.6 (40 / 20 / 40)."""
    return int.from_bytes(hashlib.sha256(f"{SEED}:{subject_id}".encode()).digest()[:8], "big") / 2.0 ** 64


def prepare_body_site(out: Path) -> dict:
    """5 body sites; milk and the samples without abundances dropped; subject-grouped split by seeded hash of
    `subject_id` (as given: IDs shared between studies are the same people)."""
    m = _metadata()
    no_ab = int((~m["has_relative_abundance"]).sum())
    dropped = {s: int((m["has_relative_abundance"] & (m["body_site"] == s)).sum()) for s in SITE_DROPPED}
    d = m[m["has_relative_abundance"] & m["body_site"].isin(SITE_CLASSES)]
    d = d.sort_values("sample_key").reset_index(drop=True)
    assert len(d) + no_ab + sum(dropped.values()) == len(m)
    # One sample per sequencing run: some NCBI_accession values carry two samples (the same run under two studies or
    # subject ids); the first in sample_key order is kept, so no run is in two splits.
    before = len(d)
    has_run = d["NCBI_accession"].notna()
    keep = ~(has_run & d.duplicated("NCBI_accession", keep="first"))
    d = d[keep].reset_index(drop=True)
    dup_runs = int(before - len(d))
    assert d["NCBI_accession"].dropna().is_unique
    assert d["subject_id"].notna().all()
    y_all = np.array([SITE_CLASSES.index(c) for c in d["body_site"]], dtype=np.int64)
    subj = d["subject_id"].to_numpy(str)
    u = np.array([subject_hash(s) for s in subj])
    split_of = np.where(u < 0.4, "train", np.where(u < 0.6, "dev", "test"))

    S, rows, lineage = _species()
    X_all, observed = _inputs(_percent(S, rows, d["sample_key"]))
    feats = lineage + EXTRA
    write_features(out, feats)
    counts, n_items, n_subj = {}, {}, {}
    for split in ("train", "dev", "test"):
        ii = np.flatnonzero(split_of == split)
        save(out, split, X=X_all[ii], y=y_all[ii], group=subj[ii], sample_key=d["sample_key"].to_numpy(str)[ii],
             study_name=d["study_name"].to_numpy(str)[ii])
        counts[split] = np.bincount(y_all[ii], minlength=len(SITE_CLASSES)).tolist()
        n_items[split], n_subj[split] = int(len(ii)), int(len(np.unique(subj[ii])))
    per_subject = d.groupby("subject_id").size()
    sites_per_subject = d.groupby("subject_id")["body_site"].nunique()
    sub = d["body_subsite"].fillna("not recorded")
    return {
        "source": f"{PACKAGE} (Pasolli et al. 2017, Nat Methods 14:1023), species-level relative_abundance "
                  "(MetaPhlAn3)",
        "raw": {"package": PACKAGE, "resources": "the latest relative_abundance resource of each study (sha256 in "
                                                 "biowsp/data/metagenomics.py)"},
        "classes": SITE_CLASSES, "label": "the package's curated body_site field",
        "n_samples": int(len(d)), "n_studies": int(d["study_name"].nunique()), "n_subjects": int(len(per_subject)),
        "counts_total": np.bincount(y_all, minlength=len(SITE_CLASSES)).tolist(),
        "studies_per_class": {c: int(d.loc[d["body_site"] == c, "study_name"].nunique()) for c in SITE_CLASSES},
        "left_out": {"no_relative_abundance": no_ab, **dropped, "duplicate_sequencing_run": dup_runs},
        "body_subsite_per_class": {c: {str(k): int(v) for k, v in sub[d["body_site"] == c].value_counts().items()}
                                   for c in SITE_CLASSES},
        "n_rectal_swab_stool": int(((d["body_site"] == "stool") & (d["body_subsite"] == "rectal_swab")).sum()),
        "samples_per_subject_max": int(per_subject.max()),
        "n_subjects_several_samples": int((per_subject > 1).sum()),
        "n_subjects_several_sites": int((sites_per_subject > 1).sum()),
        "split_design": "subject-grouped 40 / 20 / 40: u = first 8 bytes of sha256('0:' + subject_id) / 2^64; "
                        "train u < 0.4, dev u < 0.6, test otherwise (subject_hash)",
        "counts_per_split": counts, "n_per_split": n_items, "subjects_per_split": n_subj,
        "n_species": len(lineage), "n_features": len(feats), "pseudocount": PSEUDO,
        "x_undetected": float(np.log10(PSEUDO)), "first_feature": feats[0],
        "detected_species_p10_median_p90": _pct(observed, split_of == "train"),
        "detected_species_over": "training samples only",
        "inputs": "as gut_crc: x = log10(percent / 100 + 1e-5) per species; shannon_diversity; observed_species",
        "npz_arrays": "X float32 (n, 2077); y int64; group = subject_id; sample_key; study_name",
        "seed": SEED}


PREPARE = {"MIC-01": prepare_gut_crc, "MIC-03": prepare_body_site}
