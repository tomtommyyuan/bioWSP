"""Splicing effects of natural human variants (MFASS, Chong et al. 2019): VAR-01.

27,733 single-nucleotide variants observed in ExAC, each measured in a 170-nt minigene construct (an exon with its
flanking intron) in HEK293 cells. An item is the pair (natural construct, variant construct), in transcript
orientation; the label is the authors' strong loss of splicing function: the natural exon is spliced in at least
half the time and the variant lowers that by at least half. The unit is the exon background; exons whose natural
sequences are at least 85% identical share one, and whole backgrounds go to train / dev / test by a hash
(55 / 15 / 30).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..families import DNA, encode
from . import fetch, raw
from ._csv import exact_column

COMMIT = "9a8e4f27106be52aeb11acad27f95f5cded663a8"
TABLE = "var/mfass_github/processed_data/snv/snv_data_clean.txt"
URL = f"https://raw.githubusercontent.com/KosuriLab/MFASS/{COMMIT}/processed_data/snv/snv_data_clean.txt"
SHA256 = "a637ca0e307e66ff48811ec7efa22b9ce453bc7883b04f0cacb867f7283132d8"
LENGTH, HOMOLOGY, SEED = 170, 0.85, 0
COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}


def _hash01(key: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:16], 16) / 2 ** 64


def backgrounds(ids: list[str], seqs: list[str]) -> tuple[dict[str, str], int]:
    """One background per exon, except that exons whose natural sequences are >= 85% identical share one.

    The table carries no gene identifier, so homology is measured between the sequences themselves (single linkage).
    """
    A = np.frombuffer("".join(seqs).encode(), dtype="S1").reshape(len(seqs), LENGTH).view(np.uint8)
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    merged = 0
    for i in range(0, len(ids), 256):
        blk = (A[i:i + 256, None, :] == A[None, :, :]).sum(2) / float(LENGTH)
        for r, c in zip(*np.nonzero(blk >= HOMOLOGY)):
            a, b = find(i + int(r)), find(int(c))
            if a != b:
                parent[max(a, b)] = min(a, b)
                merged += 1
    return {ids[i]: ids[find(i)] for i in range(len(ids))}, merged


def prepare_mfass(out: Path) -> dict:
    import pandas as pd

    path = fetch(URL, raw(TABLE), SHA256)
    d = pd.read_csv(path, sep="\t", low_memory=False)
    text = pd.read_csv(path, sep="\t", usecols=["v2_dpsi", "nat_v2_index"], dtype=str)
    for c in ("v2_dpsi", "nat_v2_index"):
        d[c] = exact_column(d[c], text[c])
    # observed natural variants only: the designed controls are excluded
    m = d[(d.category == "mutant") & d.v2_dpsi.notna()].copy()
    assert len(m) == 27733 and m.ensembl_id.nunique() == 2185
    m["up"] = np.where(m.strand == "+", m.intron1_len, m.intron2_len)      # the upstream intron, in transcript order
    m["down"] = np.where(m.strand == "+", m.intron2_len, m.intron1_len)
    assert ((m.up + m.exon_len + m.down) == LENGTH).all()
    ref, alt = list(m.natural_seq), list(m.original_seq)
    R = np.frombuffer("".join(ref).encode(), dtype="S1").reshape(len(m), LENGTH)
    V = np.frombuffer("".join(alt).encode(), dtype="S1").reshape(len(m), LENGTH)
    pos = (m.rel_position - 1).to_numpy(np.int64)                          # `rel_position` is 1-based
    assert ((R != V).sum(axis=1) == 1).all() and (np.argmax(R != V, axis=1) == pos).all()
    want_ref = np.where(m.strand == "+", m.ref_allele, m.ref_allele.map(COMPLEMENT))
    want_alt = np.where(m.strand == "+", m.alt_allele, m.alt_allele.map(COMPLEMENT))
    at = np.arange(len(m))
    assert (R[at, pos].astype(str) == want_ref).all(), "natural_seq does not carry the reference allele"
    assert (V[at, pos].astype(str) == want_alt).all(), "original_seq does not carry the alternate allele"
    acceptor = np.array([s[i - 2:i] for s, i in zip(ref, m.up)])
    donor = np.array([s[i:i + 2] for s, i in zip(ref, m.up + m.exon_len)])
    assert (acceptor == "AG").all(), "the exon is not where the layout says it is"
    region = np.where(pos < m.up, "upstream intron", np.where(pos < m.up + m.exon_len, "exon", "downstream intron"))
    assert (region == m.label.map({"upstr_intron": "upstream intron", "exon": "exon",
                                   "downstr_intron": "downstream intron"})).all()
    # the label: the authors' strong loss of function, which reproduces their `strong_lof` column exactly
    y = ((m.nat_v2_index >= 0.5) & (m.v2_dpsi <= -0.5)).to_numpy()
    assert (y == (m.strong_lof == True)).all() and int(y.sum()) == 1050                               # noqa: E712

    exon = m.drop_duplicates("ensembl_id")
    bg, merged = backgrounds(list(exon.ensembl_id), list(exon.natural_seq))
    m["background"] = m.ensembl_id.map(bg)
    u = np.array([_hash01(b) for b in m.background])
    part = np.where(u < 0.55, "train", np.where(u < 0.70, "dev", "test"))
    canonical = ((pos == m.up - 1) | (pos == m.up - 2) | (pos == m.up + m.exon_len)
                 | (pos == m.up + m.exon_len + 1)).to_numpy()

    per = {}
    for split in ("train", "dev", "test"):
        k = part == split
        sub = m[k]
        X = np.stack([encode([s for s in np.array(ref)[k]], DNA, LENGTH),
                      encode([s for s in np.array(alt)[k]], DNA, LENGTH)], axis=1)
        np.savez_compressed(out / f"{split}.npz", X=X, y=y[k].astype(np.int64),
                            group=sub.background.to_numpy(str), dpsi=sub.v2_dpsi.to_numpy(np.float64),
                            exon=sub.ensembl_id.to_numpy(str), region=region[k].astype(str),
                            variant=sub.vcf_id.to_numpy(np.int64), position=pos[k],
                            exon_start=sub.up.to_numpy(np.int64), exon_len=sub.exon_len.to_numpy(np.int64),
                            at_canonical_dinucleotide=canonical[k])
        per[split] = {"n": int(k.sum()), "units": int(sub.background.nunique()), "exons": int(sub.ensembl_id.nunique()),
                      "positive": int(y[k].sum()), "prevalence": round(float(y[k].mean()), 5),
                      "chromosomes": int(sub.chr.nunique()),
                      "region": {r: int(v) for r, v in zip(*np.unique(region[k], return_counts=True))},
                      "dpsi_mean": round(float(sub.v2_dpsi.mean()), 4), "dpsi_sd": round(float(sub.v2_dpsi.std()), 4),
                      "dpsi_min": round(float(sub.v2_dpsi.min()), 4),
                      "at_canonical_dinucleotide": int(canonical[k].sum()),
                      "variants_per_background": {"median": float(np.median(sub.background.value_counts())),
                                                  "max": int(sub.background.value_counts().max())}}
    return {"task": "mfass",
            "source": {"name": "Chong et al. 2019 (Mol Cell 73:183), MFASS: a multiplexed functional assay of "
                               "splicing, the authors' cleaned per-variant table at github KosuriLab/MFASS "
                               f"(commit {COMMIT[:7]}); the v2 library, which is the one with measurements for these "
                               "variants",
                       "files": {TABLE: SHA256}},
            "target": "strong loss of splicing function: the natural exon is spliced in at least half the time "
                      "(nat_v2_index >= 0.5) and the variant lowers that by at least half (v2_dpsi <= -0.5); the "
                      "authors' own definition, which reproduces their `strong_lof` column exactly",
            "first_condition_is_vacuous_here": "every measured variant's natural exon is already above 0.5 "
                                               "(median 0.945), so the label reduces to dpsi <= -0.5",
            "secondary_target": "the continuous v2_dpsi, stored per variant in every split",
            "scope": "a reporter splice measurement, not clinical pathogenicity",
            "excluded": {"designed controls": int((d.category == "control").sum()),
                         "natural exon constructs (no variant)": int((d.category == "natural").sum()),
                         "variants the v2 library did not measure": int((d.category == "mutant").sum() - len(m))},
            "n": int(len(m)), "split": per,
            "split_rule": f"whole exon backgrounds are held out: a hash of the background id puts 55% in train, "
                          f"15% in dev and 30% in test, so every variant of an exon -- and of an exon at least "
                          f"{int(HOMOLOGY * 100)}% identical to it -- is in the same split",
            "unit": "exon background", "units": int(m.background.nunique()),
            "homologous_backgrounds_merged": merged,
            "alphabet": DNA, "length": LENGTH,
            "encoding": "DNA letters in 170 positions, transcript orientation, two sequences per item: [0] the "
                        "natural construct, [1] the variant one, differing at exactly one position",
            "layout": {"upstream_intron": [int(m.up.min()), int(m.up.max())],
                       "exon": [int(m.exon_len.min()), int(m.exon_len.max())],
                       "downstream_intron": [int(m.down.min()), int(m.down.max())],
                       "exon_start": [int(m.up.min()), int(m.up.max())],
                       "exon_end": [int((m.up + m.exon_len).min()), int((m.up + m.exon_len).max())],
                       "acceptor_AG_before_the_exon": float((acceptor == "AG").mean()),
                       "donor_GT_after_the_exon": float((donor == "GT").mean())},
            "canonical_dinucleotide": {"variants": int(canonical.sum()),
                                       "of which strong loss": int((canonical & y).sum()),
                                       "strong-loss variants elsewhere": int((~canonical & y).sum()),
                                       "share of strong loss outside them":
                                           round(float((~canonical & y).sum() / y.sum()), 4)},
            "versions": {"numpy": np.__version__, "pandas": pd.__version__}, "seed": SEED}


PREPARE = {"VAR-01": prepare_mfass}
