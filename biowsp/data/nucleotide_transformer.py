"""DNA windows of the Nucleotide Transformer downstream tasks (revised release, InstaDeepAI on Hugging Face).

Inputs are one-hot windows X (n, L, 4) in A, C, G, T order (uint8; any other letter is all zeros), labels y = the
last field of the FASTA header. Test = the benchmark's official test split; dev = a stratified random subset of its
official train split (seed 0); train = the rest of the official train split.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fetch, raw
from ._splits import SEED, save

URL = ("https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"
       "/resolve/main/{nt}/{split}.fna")
TASKS = {  # task id: (benchmark task, classes, dev size)
    "NUC-01": ("splice_sites_donors", ["no_donor", "donor"], 4_000),
    "NUC-02": ("splice_sites_acceptors", ["no_acceptor", "acceptor"], 4_000),
    "NUC-03": ("promoter_all", ["no_promoter", "promoter"], 4_000),
    "NUC-04": ("promoter_tata", ["no_promoter", "promoter"], 1_000),  # its official train split has only 5,062 windows
    "NUC-05": ("promoter_no_tata", ["no_promoter", "promoter"], 4_000),
    "NUC-06": ("enhancers", ["no_enhancer", "enhancer"], 4_000),
    "NUC-07": ("H3K4me3", ["no_H3K4me3", "H3K4me3"], 4_000),
    "NUC-08": ("H3K36me3", ["no_H3K36me3", "H3K36me3"], 4_000),
}
SHA256 = {  # (benchmark task, split): sha256 of the FASTA file
    ("splice_sites_donors", "train"): "e7b287bae75abccc76071edd0cece24bd1c6a070fdf9573a710b5c67ed005127",
    ("splice_sites_donors", "test"): "da98f68f1bec2dadc8a2002965da6b3cdd7a357e5856fd22ee91a164bf2eb74d",
    ("splice_sites_acceptors", "train"): "a409e4cafabe749382fe9747d112ad7fc942303f2b31ef7c6202de9cbfda476f",
    ("splice_sites_acceptors", "test"): "c41c5cf9554d12936ff77ee1c883cefc4c24a21d26da16cc68cde234b74e330e",
    ("promoter_all", "train"): "2e9b1952590952b262e5ccea2df8979d60bbe0ac713a9ccbbbd64d46bba098be",
    ("promoter_all", "test"): "7b92a628ee6b6c7bdb01dc7735a3347153d2ed3b3054c6777604bfe797b3cfb5",
    ("promoter_tata", "train"): "6e1d161ab249da6a611d008137cf88328f28a2394ab1f745b7ebfc3accf33d58",
    ("promoter_tata", "test"): "fcb1dd96da6f7afd7d97ce9fab6cee67347039fd73fe8f90e5d27e7e20c8b78e",
    ("promoter_no_tata", "train"): "7c5127d0c114a19ab28a36ab733fe21f1157b3d20c22ca2128465988a584f4c9",
    ("promoter_no_tata", "test"): "5561d6864bd3f1e7363694e70a88544acec2b175843b5b9c435fd55aba187fa8",
    ("enhancers", "train"): "3c6817b22ae5ba0f53739557fc68682e71e475a37a3d6cb34fda4b130d06e245",
    ("enhancers", "test"): "624c6b591352152f9fa1d14013a964718b66ee6b9e6c9df28c323e5af96f8b36",
    ("H3K4me3", "train"): "f971b8cb789d2b0731ff9c9a543f9cfc7515ca94da2f95ba17c0c1fd0d7187d7",
    ("H3K4me3", "test"): "0d4e42d5802f756dcaabbb664f82bd02321ae3e0f7c140f87018833f1bcd9852",
    ("H3K36me3", "train"): "790ffed524631061bf273ceec43b249c0d5f5256a62fb7d66d6275fe6edd6241",
    ("H3K36me3", "test"): "889079efcaf2d58344017463c7ebc113d1abc5089278c4ad625aa92fdb278c35",
}


def read_fna(path: Path) -> tuple[list[str], list[str]]:
    heads, seqs, buf = [], [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if heads:
                seqs.append("".join(buf))
            heads.append(line[1:]); buf = []
        elif line:
            buf.append(line)
    seqs.append("".join(buf))
    return heads, seqs


def onehot(seqs: list[str]) -> np.ndarray:
    lut = np.full(256, 4, dtype=np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i; lut[ord(b.lower())] = i
    codes = lut[np.frombuffer("".join(seqs).encode(), dtype=np.uint8)].reshape(len(seqs), -1)
    eye = np.vstack([np.eye(4, dtype=np.uint8), np.zeros((1, 4), dtype=np.uint8)])
    return eye[codes]


def prepare(task_id: str, out: Path) -> dict:
    from sklearn.model_selection import train_test_split

    nt, classes, n_dev = TASKS[task_id]
    data, sources = {}, {}
    for split in ("train", "test"):
        url = URL.format(nt=nt, split=split)
        path = fetch(url, raw("dna", f"{nt}_{split}.fna"), SHA256[nt, split])
        sources[split] = {"file": path.name, "sha256": SHA256[nt, split], "url": url}
        heads, seqs = read_fna(path)
        assert len({len(s) for s in seqs}) == 1
        data[split] = (heads, onehot(seqs), np.array([int(h.rsplit("|", 1)[1]) for h in heads], dtype=np.int64))
    heads, X, y = data["train"]
    tr, dv = train_test_split(np.arange(len(y)), test_size=n_dev, stratify=y, random_state=SEED)
    save(out, "train", X=X[tr], y=y[tr])
    save(out, "dev", X=X[dv], y=y[dv])
    save(out, "test", X=data["test"][1], y=data["test"][2])
    chrom = lambda hs: sorted({h.split(":")[0] for h in hs})  # noqa: E731
    return {"source": f"Nucleotide Transformer downstream tasks (revised), {nt}", "raw": sources,
            "classes": classes, "length": int(X.shape[1]),
            "n": {"train": len(tr), "dev": len(dv), "test": len(data["test"][2])},
            "test_chromosomes": chrom(data["test"][0]), "dev": f"stratified random {n_dev} of the official train split",
            "positives": {s: int(data[s][2].sum()) for s in data}, "seed": SEED}


PREPARE = {tid: (lambda out, tid=tid: prepare(tid, out)) for tid in TASKS}
