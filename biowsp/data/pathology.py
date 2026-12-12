"""PAT: pathology morphometry. Both tasks are answered from named measurements of nuclei the source outlined.

PAT-01  Breast Cancer Wisconsin (Diagnostic), UCI dataset 17 (CC BY 4.0): the source's 30 nuclear measurements of
        a fine-needle aspirate image, unscaled; benign (0) or malignant (1). The unit is the case: identifiers of
        eight or nine digits are an accession number followed by a two-digit record number, and the records of one
        accession stay together.
PAT-03  MoNuSAC2020 (CC BY-NC-SA 4.0): H&E tiles of TCGA slides with hand-drawn nucleus outlines in ImageScope XML.
        Each outlined nucleus is measured from the tile's level-0 pixels (16 values: shape in micrometres,
        haematoxylin and eosin optical density inside the outline and in a 2.5 um ring around it); the class is
        the annotation layer (epithelial, lymphocyte, neutrophil, macrophage). The measurement never sees a class:
        `parse` separates the polygons from their classes and `measure_instances` gets pixels, polygons and a pixel
        size only. The unit is the patient (first twelve characters of the TCGA barcode).

Splits: units ranked by sha256("0:" + unit id), cut positions floor(share * n + 0.5). PAT-01 has no official test:
ranks [0, 60%) train, [60%, 80%) dev, the rest test. PAT-03 keeps the official testing archive as test; of the other
patients the first 25% by rank are dev. Two patients are in both archives: they are test units and their
training-archive tiles are used nowhere.

PAT-03 needs scikit-image, tifffile and imagecodecs (JPEG 2000 tiles). The published splits were measured with
scikit-image 0.25.2, numpy 2.2.6, scipy 1.15.3, tifffile 2025.5.10 and imagecodecs 2025.3.30 on Linux x86-64; on
other platforms the instances, rows and labels are the same, and the optical-density measurements can differ by up
to a few 1e-5 (the decoded pixels of lossy tiles differ slightly between platforms).
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from . import fetch, raw, sha256_file

SEED = 0
SPLITS = ("train", "dev", "test")


# ------------------------------------------------------------------------------------------------ splits
def unit_rank(units) -> list[str]:
    """The distinct units in the order of sha256(f"{SEED}:{unit}")."""
    return sorted({str(u) for u in units}, key=lambda u: hashlib.sha256(f"{SEED}:{u}".encode()).hexdigest())


def _cut(n: int, share: float) -> int:
    return int(np.floor(share * n + 0.5))


def split_units(units, official_test=()) -> dict[str, str]:
    """{unit: split}. Without an official test partition the first 60% of the ranked units are train, the next 20%
    dev and the last 20% test; with one, those units are test and of the ranked others the first 25% are dev."""
    test = {str(u) for u in official_test}
    rest = unit_rank(u for u in units if str(u) not in test)
    n = len(rest)
    if test:
        k = _cut(n, 0.25)
        return {u: "dev" for u in rest[:k]} | {u: "train" for u in rest[k:]} | {u: "test" for u in test}
    a, b = _cut(n, 0.60), _cut(n, 0.80)
    return {u: "train" for u in rest[:a]} | {u: "dev" for u in rest[a:b]} | {u: "test" for u in rest[b:]}


SPLIT_RULE = ("units ranked by sha256('0:' + unit id); cut positions floor(share * n + 0.5). No official test: "
              "ranks [0, 60%) train, [60%, 80%) dev, [80%, 100%] test. Official test kept: of the other units, ranks "
              "[0, 25%) dev, the rest train")


def _percentiles(X: np.ndarray, names: list[str]) -> dict:
    return {f: [float(np.percentile(X[:, i], q)) for q in (1, 50, 99)] for i, f in enumerate(names)}


def _save(out: Path, split: str, **arrays) -> None:
    np.savez_compressed(out / f"{split}.npz", **arrays)


# ================================================================================================ PAT-01
WDBC_ZIP = ("https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip",
            "bc154869ef13f753f9e2b5a17e248cfe1ba4b6721db7c4da9f4880e40b05d3af")
WDBC_MEMBERS = {"wdbc.data": "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a",
                "wdbc.names": "840e04e3f20f8a5b326892f3b9cbc01c4cd6f7e6c597630b701ef6c0ac79f5ef"}

# wdbc.names, section 7: ten measurements of each nucleus, in the source's order. The second entry is the source's
# description, quoted; it names the measurement and is not a formula for the stored number. Two descriptions do
# not fit the values: compactness ("perimeter^2 / area - 1.0" is at least 4 pi - 1 for any closed outline, the
# stored values are below 1.1) and concave points (the stored values are fractions, not counts). The source states
# no unit for any measurement.
_NO_UNIT = "not stated by the source"
WDBC_MEASURES = [
    ("radius", '"mean of distances from center to points on the perimeter"', "length; the source states no unit"),
    ("texture", '"standard deviation of gray-scale values"', "grey levels"),
    ("perimeter", '"perimeter"', "length; the source states no unit"),
    ("area", '"area"', "length squared; the source states no unit"),
    ("smoothness", '"local variation in radius lengths"', _NO_UNIT),
    ("compactness", 'described as "perimeter^2 / area - 1.0"; the values are not on the scale of that expression '
                    "(see the note above the table)", _NO_UNIT),
    ("concavity", '"severity of concave portions of the contour"', _NO_UNIT),
    ("concave_points", 'described as "number of concave portions of the contour"; the values are fractions, not '
                       "counts (see the note above the table)", _NO_UNIT),
    ("symmetry", '"symmetry" (no further definition in the source)', _NO_UNIT),
    ("fractal_dimension", '"coastline approximation" - 1', _NO_UNIT),
]
# fields 3-12 are the means, 13-22 the standard errors, 23-32 the "worst" values (wdbc.names)
WDBC_SUMMARIES = [("mean", "mean over the nuclei of the image"), ("se", "standard error over the nuclei of the image"),
                  ("worst", "mean of the three largest values in the image")]
WDBC_FEATURES = [f"{m}_{s}" for s, _ in WDBC_SUMMARIES for m, _, _ in WDBC_MEASURES]
WDBC_DESC = {f"{m}_{s}": (f"{what}: {sw}", unit) for s, sw in WDBC_SUMMARIES for m, what, unit in WDBC_MEASURES}


def download_wdbc() -> Path:
    """wdbc.data and wdbc.names, unpacked from the UCI archive into $BIOWSP_RAW/pat/wdbc/."""
    d = raw("pat", "wdbc")
    z = fetch(WDBC_ZIP[0], d / "breast_cancer_wisconsin_diagnostic.zip", WDBC_ZIP[1])
    for name, digest in WDBC_MEMBERS.items():
        if not (d / name).exists():
            with zipfile.ZipFile(z) as zf:
                (d / name).write_bytes(zf.read(name))
        if sha256_file(d / name) != digest:
            raise ValueError(f"{d / name}: sha256 differs from the published file")
    return d


def wdbc_case(identifier: str) -> str:
    """The case a record belongs to. Identifiers of eight or nine digits are an accession number followed by a
    two-digit record number; sixteen accessions have two records, `...01` and `...02`. Records of one accession
    are one case and stay in one split (read off the identifiers; the source does not document it)."""
    return identifier[:-2] if len(identifier) >= 8 else identifier


def prepare_wdbc_diagnosis(out: Path) -> dict:
    d = download_wdbc()
    with open(d / "wdbc.data", newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    assert len(rows) == 569 and {len(r) for r in rows} == {32}, "wdbc.data is not 569 x 32"
    ids = np.array([r[0] for r in rows])
    assert len(set(ids)) == 569, "record identifiers repeat"
    assert {r[1] for r in rows} == {"B", "M"}
    y = np.array([int(r[1] == "M") for r in rows], dtype=np.int64)
    X = np.array([[float(v) for v in r[2:]] for r in rows], dtype=np.float64)
    assert X.shape == (569, 30) and np.isfinite(X).all(), "a measurement is missing"
    assert int(y.sum()) == 212, "the class distribution is not the 357 / 212 of wdbc.names"
    long = [i for i in ids if len(i) >= 8]
    assert all(i[-2:] in ("01", "02", "03") for i in long), "an eight-digit identifier without a record number"
    case = np.array([wdbc_case(i) for i in ids])
    assert not set(case[[len(i) >= 8 for i in ids]]) & {i for i in ids if len(i) < 8}, "an accession equals an identifier"
    records_per_case = np.unique(case, return_counts=True)[1]
    assert records_per_case.max() == 2
    part = split_units(case)
    split = np.array([part[c] for c in case])
    per = {}
    for sp in SPLITS:
        k = split == sp
        _save(out, sp, X=X[k], y=y[k], case=case[k], record=ids[k])
        per[sp] = {"n": int(k.sum()), "units": int(len(set(case[k]))), "positive": int(y[k].sum())}
    (out / "features.txt").write_text("\n".join(WDBC_FEATURES) + "\n")
    return {"task": "wdbc_diagnosis", "features": WDBC_FEATURES, "n_features": 30,
            "feature_train_p01_p50_p99": _percentiles(X[split == "train"], WDBC_FEATURES),
            "feature_units": {f: WDBC_DESC[f][1] for f in WDBC_FEATURES},
            "feature_descriptions_of_the_source": {f: WDBC_DESC[f][0] for f in WDBC_FEATURES},
            "feature_descriptions_note": "quoted from wdbc.names; they name the measurements and are not formulas "
                                         "for the stored numbers (compactness and concave points do not fit their "
                                         "descriptions)",
            "source": {"name": "Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository dataset 17 "
                               "(Wolberg, Mangasarian, Street; doi 10.24432/C5DW2B), CC BY 4.0: wdbc.data, 569 cases x "
                               "(ID, diagnosis, 30 measurements); definitions from wdbc.names"},
            "n_records": 569, "n": 569, "left_out": {}, "missing_values": 0, "split": per, "split_rule": SPLIT_RULE,
            "units": {"unit": "case", "records": 569, "cases": int(len(records_per_case)),
                      "cases_with_two_records": int((records_per_case == 2).sum()),
                      "rule": "an identifier of eight or nine digits is an accession number followed by a two-digit "
                              "record number; records of one accession are one case (read off the identifiers; "
                              "not documented by the source)"},
            "labels": "diagnosis as recorded in the data set: M = malignant (1), B = benign (0)",
            "inputs": "the source's 30 measurements in the source's column order, unscaled (four significant digits "
                      "as distributed); the identifier is dropped from the inputs and kept beside them",
            "seed": SEED, "versions": {"numpy": np.__version__}}


# ================================================================================================ PAT-03
MONUSAC_ARCHIVES = {  # archive: (Google Drive file id of the challenge's data page, sha256)
    "train": ("MoNuSAC_images_and_annotations.zip", "1lxMZaAPSpEHLSxGA9KKMt_r-4S8dwLhq",
              "5b7cbeb34817a8f880d3fddc28391e48d3329a91bf3adcbd131ea149a725cd92"),
    "test": ("MoNuSAC_Testing_Data_and_Annotations.zip", "1G54vsOdxWY1hG7dzmkeK3r0xz9s-heyQ",
             "bcbc38f6bf8b149230c90c29f3428cc7b2b76f8acd7766ce9fc908fc896c2674"),
}
MONUSAC_LAYERS = ("Epithelial", "Lymphocyte", "Neutrophil", "Macrophage")   # annotation layers, in class order
NOT_INSTANCES = ("Ambiguous",)                                              # a layer of the testing archive only
MONUSAC_CLASSES = ["epithelial", "lymphocyte", "neutrophil", "macrophage"]
MONUSAC_DESC = {
    "area_um2": ("area of the instance mask", "square micrometres"),
    "perimeter_um": ("length of the outline of the mask", "micrometres"),
    "major_axis_um": ("major axis of the ellipse with the same second moments as the mask", "micrometres"),
    "minor_axis_um": ("minor axis of that ellipse", "micrometres"),
    "eccentricity": ("eccentricity of that ellipse: 0 a circle, towards 1 elongated", "0 to 1"),
    "solidity": ("mask area / area of its convex hull: 1 convex, lower with indentations or lobes", "0 to 1"),
    "circularity": ("4 pi area / perimeter^2: about 1 for a disc, lower for an elongated or irregular outline",
                    "dimensionless"),
    "h_od_mean": ("mean haematoxylin optical density inside the mask", "OD"),
    "h_od_sd": ("standard deviation of the haematoxylin optical density inside the mask", "OD"),
    "e_od_mean": ("mean eosin optical density inside the mask", "OD"),
    "h_od_gradient": ("mean magnitude of the gradient of the haematoxylin optical density inside the mask",
                      "OD per micrometre"),
    "dark_fraction": ("share of the mask's pixels whose haematoxylin OD is above the Otsu threshold of the mask's "
                      "own pixels", "0 to 1"),
    "dark_blobs": ("number of connected blobs of those dark pixels that each hold at least 10% of them", "count"),
    "dark_contrast": ("mean haematoxylin OD of the dark pixels minus that of the other pixels of the mask", "OD"),
    "ring_h_od_mean": ("mean haematoxylin optical density in the ring of tissue up to 2.5 micrometres outside the "
                       "mask", "OD"),
    "ring_e_od_mean": ("mean eosin optical density in that ring", "OD"),
}
MONUSAC_FEATURES = list(MONUSAC_DESC)

# Optical density OD_c = -log10((I_c + 1) / 256) per 8-bit channel. Haematoxylin and eosin are the first two
# coordinates of the OD vector in the stain basis of Ruifrok and Johnston (Anal Quant Cytol Histol 2001;23:291-299),
# the matrix scikit-image ships as `skimage.color.rgb_from_hed`; values are not clipped.
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29],      # haematoxylin
                         [0.07, 0.99, 0.11],      # eosin
                         [0.27, 0.57, 0.78]])     # residual
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)
RING_UM = 2.5               # width of the ring of surrounding tissue, micrometres (about ten pixels at 40x)
DARK_BLOB_MIN_SHARE = 0.10  # a dark blob counts if it holds at least this share of the instance's dark pixels


def _gdrive(file_id: str, dest: Path, sha256: str) -> Path:
    """One public Google Drive file. A large file is not served by its link: the first response is a page whose
    form carries the confirmation fields, and that form is submitted as it stands."""
    if not dest.exists():
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "biowsp"})) as r:
            head = r.read(4)
            page = "" if head[:2] == b"PK" or head == b"%PDF" else (head + r.read()).decode("utf-8", "replace")
        if page:
            action = re.search(r'<form id="download-form" action="([^"]*)"', page)
            fields = re.findall(r'<input type="hidden" name="([^"]*)" value="([^"]*)"', page)
            if not action or not fields:
                raise RuntimeError(f"Google Drive did not offer file {file_id}. Download {dest.name} by hand from the "
                                   f"MoNuSAC2020 data page (https://monusac-2020.grand-challenge.org/Data/) and put "
                                   f"it at {dest}")
            url = action.group(1) + "?" + urllib.parse.urlencode(fields)
        fetch(url, dest)
    if sha256_file(dest) != sha256:
        raise ValueError(f"{dest}: sha256 differs from the published file ({sha256[:12]}...); re-download it")
    return dest


def download_monusac() -> Path:
    """The training (46 patients) and testing (25 patients) archives of MoNuSAC2020 -> $BIOWSP_RAW/pat/monusac/."""
    d = raw("pat", "monusac")
    for name, file_id, digest in MONUSAC_ARCHIVES.values():
        _gdrive(file_id, d / name, digest)
    return d


def read_annotation(xml_bytes: bytes) -> tuple[float, list[dict]]:
    """(micrometres per pixel, regions) of one ImageScope XML file. A region: its layer's class name (the layer's
    last top-level attribute, as the organisers' reader takes it) and its vertices (n, 2) [X, Y]."""
    root = ET.fromstring(xml_bytes)
    regions = []
    for layer in root.findall("./Annotation"):
        top = layer.findall("./Attributes/Attribute")
        label = top[-1].attrib.get("Name", "") if top else ""
        for reg in layer.findall("./Regions/Region"):
            v = np.array([[float(p.attrib["X"]), float(p.attrib["Y"])] for p in reg.findall("./Vertices/Vertex")],
                         dtype=np.float64).reshape(-1, 2)
            regions.append({"label": label, "vertices": v})
    return float(root.attrib["MicronsPerPixel"]), regions


def canonical_order(polygons: list[np.ndarray]) -> list[int]:
    """An order of the instances of one tile that depends on their geometry alone: by the mean of the vertices
    (row first), then by the vertices themselves. The XML lists regions class by class; this order does not."""
    def key(i: int):
        v = polygons[i]
        c = v.mean(axis=0) if len(v) else np.zeros(2)
        return (round(float(c[1]), 6), round(float(c[0]), 6), len(v), hashlib.sha256(v.astype("<f8").tobytes()).hexdigest())
    return sorted(range(len(polygons)), key=key)


def declassify(regions: list[dict]) -> tuple[list[np.ndarray], np.ndarray, int]:
    """(polygons of the instances in canonical order, their classes in the same order, number of ambiguous
    regions). The polygons are all the measurement ever gets."""
    unknown = sorted({r["label"] for r in regions} - set(MONUSAC_LAYERS) - set(NOT_INSTANCES))
    if unknown:
        raise ValueError(f"regions under unknown layer names {unknown}")
    inst = [r for r in regions if r["label"] in MONUSAC_LAYERS]
    order = canonical_order([r["vertices"] for r in inst])
    polys = [inst[i]["vertices"] for i in order]
    y = np.array([MONUSAC_LAYERS.index(inst[i]["label"]) for i in order], dtype=np.int8)
    return polys, y, sum(r["label"] in NOT_INSTANCES for r in regions)


def parse(d: Path) -> tuple[list[dict], list[list[np.ndarray]], list[np.ndarray]]:
    """Every tile of both archives: (tile records, the polygons of each tile, the classes of each tile)."""
    images, polys_all, ys = [], [], []
    for split, (name, _, _) in MONUSAC_ARCHIVES.items():
        with zipfile.ZipFile(d / name) as zf:
            for member in sorted(n for n in zf.namelist() if n.endswith(".xml")):
                slide, stem = member.split("/")[-2], member.split("/")[-1][:-4]
                assert re.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d{2}[A-Z]-\d{2}-DX\d", slide), slide
                mpp, regions = read_annotation(zf.read(member))
                polys, y, ambiguous = declassify(regions)
                images.append({"image": stem, "archive": split, "slide": slide, "patient": slide[:12],
                               "member": member[:-4], "mpp_xml": mpp, "regions": len(regions), "ambiguous": ambiguous})
                polys_all.append(polys)
                ys.append(y)
    assert len({i["image"] for i in images}) == len(images), "tile names are not unique"
    return images, polys_all, ys


def read_svs(data: bytes) -> tuple[np.ndarray, float]:
    """(RGB level 0, micrometres per pixel) of an Aperio .svs file held in memory."""
    import tifffile

    with tifffile.TiffFile(io.BytesIO(data)) as t:
        page = t.pages[0]
        rgb, desc = page.asarray(), page.description
    mpp = re.search(r"MPP = ([0-9.]+)", desc)
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8, f"unexpected pixel array {rgb.shape} {rgb.dtype}"
    return rgb, float(mpp.group(1))


def optical_density(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (H, W, 3) float64 optical density against full white."""
    rgb = np.asarray(rgb)
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8, f"need an 8-bit RGB image, got {rgb.shape} {rgb.dtype}"
    return -np.log10((rgb.astype(np.float64) + 1.0) / 256.0)


def unmix_he(od: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Haematoxylin and eosin amounts (OD units) of every pixel."""
    hed = od @ HED_FROM_RGB
    return hed[..., 0], hed[..., 1]


def gradient_magnitude(a: np.ndarray) -> np.ndarray:
    """Magnitude of the central-difference gradient, per pixel (exact for a linear ramp)."""
    if min(a.shape) < 2:
        return np.zeros_like(a, dtype=np.float64)
    gy, gx = np.gradient(a.astype(np.float64))
    return np.hypot(gx, gy)


def shape_of(mask: np.ndarray) -> dict:
    """Shape of one binary region, in pixels: area, Crofton perimeter, axes and eccentricity of the ellipse with the
    same second moments, solidity (area / convex hull area) and circularity (4 pi area / perimeter^2)."""
    from skimage import measure

    p = measure.regionprops(np.asarray(mask, dtype=np.uint8))[0]
    per = float(p.perimeter_crofton)
    return {"area": float(p.area), "perimeter": per, "major": float(p.major_axis_length),
            "minor": float(p.minor_axis_length), "eccentricity": float(p.eccentricity), "solidity": float(p.solidity),
            "circularity": float(4.0 * np.pi * p.area / per ** 2) if per > 0 else float("nan")}


def polygon_mask(vertices: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel rows and columns inside a polygon given as (n, 2) [X, Y] vertices, clipped to the image: the
    organisers' own fill (`skimage.draw.polygon(Y, X, shape)`)."""
    from skimage import draw

    v = np.asarray(vertices, dtype=np.float64)
    return draw.polygon(v[:, 1], v[:, 0], shape)


def measure_instances(rgb: np.ndarray, polygons: list, mpp: float) -> tuple[np.ndarray, np.ndarray]:
    """MONUSAC_FEATURES of every polygon on one tile -> ((n, F) float64, NaN where a value does not exist; pixel
    area of each mask). A row depends on its own polygon and the pixels only."""
    from scipy import ndimage as ndi
    from skimage import filters, measure

    H, W = rgb.shape[:2]
    h, e = unmix_he(optical_density(rgb))
    grad = gradient_magnitude(h)
    r_px = RING_UM / mpp
    pad = int(np.ceil(r_px)) + 1
    X = np.full((len(polygons), len(MONUSAC_FEATURES)), np.nan)
    area_px = np.zeros(len(polygons), dtype=np.int64)
    col = {f: i for i, f in enumerate(MONUSAC_FEATURES)}
    for k, poly in enumerate(polygons):
        rr, cc = polygon_mask(poly, (H, W))
        area_px[k] = len(rr)
        if len(rr) == 0:
            continue                                               # no pixel: not an instance
        y0, y1 = max(int(rr.min()) - pad, 0), min(int(rr.max()) + pad + 1, H)
        x0, x1 = max(int(cc.min()) - pad, 0), min(int(cc.max()) + pad + 1, W)
        m = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        m[rr - y0, cc - x0] = True
        s = shape_of(m)
        hv, ev = h[rr, cc], e[rr, cc]
        row = X[k]
        row[col["area_um2"]] = s["area"] * mpp ** 2
        row[col["perimeter_um"]] = s["perimeter"] * mpp
        row[col["major_axis_um"]] = s["major"] * mpp
        row[col["minor_axis_um"]] = s["minor"] * mpp
        row[col["eccentricity"]] = s["eccentricity"]
        row[col["solidity"]] = s["solidity"]
        row[col["circularity"]] = s["circularity"]
        row[col["h_od_mean"]] = hv.mean()
        row[col["h_od_sd"]] = hv.std()
        row[col["e_od_mean"]] = ev.mean()
        row[col["h_od_gradient"]] = grad[rr, cc].mean() / mpp
        if np.ptp(hv) > 1e-9:                                      # Otsu over the instance's own pixels
            dark = hv > filters.threshold_otsu(hv)
        else:
            dark = np.zeros(len(hv), dtype=bool)                   # uniform staining: no dark part
        nd = int(dark.sum())
        row[col["dark_fraction"]] = nd / len(hv)
        if nd:
            dm = np.zeros_like(m)
            dm[rr[dark] - y0, cc[dark] - x0] = True
            sizes = np.bincount(measure.label(dm, connectivity=2).ravel())[1:]
            row[col["dark_blobs"]] = float(np.sum(sizes >= DARK_BLOB_MIN_SHARE * nd))
            row[col["dark_contrast"]] = hv[dark].mean() - (hv[~dark].mean() if nd < len(hv) else hv[dark].mean())
        else:
            row[col["dark_blobs"]], row[col["dark_contrast"]] = 0.0, 0.0
        d = ndi.distance_transform_edt(~m)
        ring = (d > 0) & (d <= r_px)
        if ring.any():
            row[col["ring_h_od_mean"]] = h[y0:y1, x0:x1][ring].mean()
            row[col["ring_e_od_mean"]] = e[y0:y1, x0:x1][ring].mean()
    return X, area_px


def measure(d: Path, images: list[dict], polys: list[list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """(features of every instance in tile order, their pixel areas, the pixel size of every tile). Reads the
    level-0 pixels of each tile's .svs file (the .tif copies have red and blue exchanged); no class is read here."""
    X, area_px, mpps = [], [], {}
    for split, (name, _, _) in MONUSAC_ARCHIVES.items():
        with zipfile.ZipFile(d / name) as zf:
            for i, im in enumerate(images):
                if im["archive"] != split:
                    continue
                rgb, mpp = read_svs(zf.read(im["member"] + ".svs"))
                x, a = measure_instances(rgb, polys[i], mpp)
                X.append(x)
                area_px.append(a)
                mpps[i] = mpp
    X = np.concatenate(X) if X else np.zeros((0, len(MONUSAC_FEATURES)))
    return X, np.concatenate(area_px), [mpps[i] for i in range(len(images))]


def prepare_monusac_nucleus_type(out: Path) -> dict:
    d = download_monusac()
    images, polys, ys = parse(d)
    X, area_px, mpp = measure(d, images, polys)
    img = np.concatenate([np.full(len(p), i, dtype=np.int32) for i, p in enumerate(polys)] + [np.zeros(0, dtype=np.int32)])
    rank = np.concatenate([np.arange(len(p), dtype=np.int32) for p in polys] + [np.zeros(0, dtype=np.int32)])
    patient = np.array([i["patient"] for i in images])[img]
    archive = np.array([i["archive"] for i in images])[img]
    tile = np.array([i["image"] for i in images])[img]
    X, y = X.astype(np.float64), np.concatenate(ys + [np.zeros(0, dtype=np.int8)]).astype(np.int64)
    empty = area_px == 0                                           # a polygon that covers no pixel is not an instance
    assert np.isfinite(X[~empty]).all(), "an unexpected missing measurement"
    # The official test set is kept whole. Two slides are in both archives (one test tile lies inside a training
    # tile), so those patients are test units and their training-archive tiles are used nowhere.
    both = sorted({str(p) for p in patient[archive == "test"]} & {str(p) for p in patient[archive == "train"]})
    dup = (archive == "train") & np.isin(patient, both)
    keep = ~empty & ~dup
    left_out = {"the polygon covers no pixel of its tile": int(empty.sum()),
                "training-archive tiles of a patient of the official test set": int((dup & ~empty).sum())}
    part = split_units(patient[~dup], official_test=patient[archive == "test"])
    split = np.array([part[str(p)] for p in patient])
    split[dup] = ""
    per = {}
    for sp in SPLITS:
        k = keep & (split == sp)
        _save(out, sp, X=X[k], y=y[k], patient=patient[k], tile=tile[k], rank=rank[k])
        per[sp] = {"n": int(k.sum()), "units": int(len(set(patient[k]))), "tiles": int(len(set(tile[k]))),
                   "counts": np.bincount(y[k], minlength=4).tolist(),
                   "units_with_class": [int(len(set(patient[k & (y == c)]))) for c in range(4)]}
    (out / "features.txt").write_text("\n".join(MONUSAC_FEATURES) + "\n")
    ambiguous = {a: int(sum(i["ambiguous"] for i in images if i["archive"] == a)) for a in ("train", "test")}
    return {"task": "monusac_nucleus_type", "features": MONUSAC_FEATURES, "n_features": len(MONUSAC_FEATURES),
            "feature_train_p01_p50_p99": _percentiles(X[keep & (split == "train")], MONUSAC_FEATURES),
            "feature_units": {f: MONUSAC_DESC[f][1] for f in MONUSAC_FEATURES},
            "feature_definitions": {f: MONUSAC_DESC[f][0] for f in MONUSAC_FEATURES},
            "source": {"name": "MoNuSAC2020 (Verma et al., IEEE Trans Med Imaging 2021, doi 10.1109/TMI.2021.3085712), "
                               "CC BY-NC-SA 4.0: H&E tiles of TCGA slides scanned at 40x with ImageScope XML "
                               "annotations; the training archive (46 patients) and the testing archive (25 patients)"},
            "n_regions": int(sum(i["regions"] for i in images)), "n_instances_annotated": int(len(y)), "n": int(keep.sum()),
            "left_out": left_out | {"regions of the layer Ambiguous (test archive): not instances of a class":
                                    ambiguous["test"]},
            "split": per, "split_rule": SPLIT_RULE,
            "official_test": "the source's testing archive, whole: 25 patients",
            "units": {"unit": "patient (the first twelve characters of the TCGA slide barcode)",
                      "training_archive": int(len(set(patient[archive == "train"]))),
                      "testing_archive": int(len(set(patient[archive == "test"]))),
                      "distinct": int(len(set(patient))), "in_both_archives": both,
                      "training_archive_tiles_left_out": int(len(set(tile[dup])))},
            "labels": "the class of the annotation layer of each region, in the order " + ", ".join(MONUSAC_CLASSES),
            "pixel_size_um": [float(np.min(mpp)), float(np.median(mpp)), float(np.max(mpp))],
            "missing_values": 0, "seed": SEED, "versions": {"numpy": np.__version__}}


PREPARE = {"PAT-01": prepare_wdbc_diagnosis, "PAT-03": prepare_monusac_nucleus_type}
