"""Label-blind ECG measurements: one row per detected beat (ECG-01) or per 30-second window (ECG-02).

Only a record's header and signal are read; no annotation, no beat label and no beat position marked by a person or
by the database's own detector. One lead per record (MIT-BIH: the signal named MLII; AFDB: the first signal).

1. QRS detection: `wfdb.processing.gqrs_detect` on the raw samples, default parameters.
2. Zero-phase Butterworth band-pass, 0.67 to 40 Hz, for every measurement of shape.
3. Fiducial point: within `FID_WINDOW_S` of the GQRS mark, the largest deflection with the record's dominant
   polarity, unless the largest deflection of the other polarity is at least `FID_OVERRIDE` times as large. The
   dominant polarity is the sign of the median, over the record's detections, of the largest deflection.
4. Measurements: `BEAT_FEATURES` per beat, `WINDOW_FEATURES` per window.

The published splits were measured with wfdb 4.3.1, numpy 2.4.6 and scipy 1.17.1 on Linux x86-64. Elsewhere (e.g.
arm64) the detected beats, rows and labels are the same, and the measurements of the filtered signal can differ in
the last bits (absolute differences below 1e-10).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MITDB_PACED = ("102", "104", "107", "217")   # the database directory: the four records with paced beats
MITDB_LEAD = "MLII"
AFDB_NO_SIGNAL = ("00735", "03665")          # the database's notes.txt: "Signals unavailable"

# Band-pass: 0.67 Hz is the lowest cutoff the AHA/ACCF/HRS recommendations allow for a filter without phase
# distortion; 40 Hz the upper edge of the monitoring bandwidth. Order 2, applied forward and backward.
BAND_HZ = (0.67, 40.0)
BAND_ORDER = 2
# Fiducial search window relative to the GQRS mark (s): 200 ms centred 40 ms after the mark, which falls early in
# the QRS; and the polarity override.
FID_WINDOW_S = (-0.060, 0.140)
FID_OVERRIDE = 2.0
# Per-beat windows relative to the fiducial point (s)
QRS_WINDOW_S = (-0.100, 0.100)       # amplitude, area, slope and shape of the QRS complex
QRS_SEARCH_S = (-0.150, 0.150)       # where the onset and the end of the QRS are looked for
P_WINDOW_S = (-0.280, -0.100)        # where a P wave precedes a conducted beat (PR interval 120-200 ms)
STT_WINDOW_S = (0.120, 0.320)        # the ST segment and the first part of the T wave
BEAT_MARGIN_S = (0.300, 0.400)       # a beat is measured only if this much signal lies before and after it
SLOPE_SMOOTH_S = 0.020               # moving average of the absolute slope
SLOPE_FRACTION = 0.20                # QRS extent: where that average is at least this share of its maximum
HALF_HEIGHT = 0.50                   # width of the main deflection at this share of its peak
RR_NEIGHBOURS = 5                    # local RR: median of the 5 intervals before and the 5 after the beat
SHAPE_NEIGHBOURS = 10                # local shape: the 10 measured beats before and the 10 after
# Windows of the rhythm task: 30 s, not overlapping, counted from the first sample
WINDOW_S = 30.0
MIN_RR = 4                           # RR statistics need at least this many intervals (5 beats) in a window
MIN_P_BEATS = 5                      # P-wave consistency needs at least this many beats
NN_MS = (20.0, 50.0)                 # pNN20, pNN50
ENTROPY_BIN_MS = 50.0                # RR histogram bin of the entropy


def _ms(seconds: float) -> str:
    return f"{abs(1000.0 * seconds):.0f}"


_QRS, _P = f"within {_ms(QRS_WINDOW_S[1])} ms of the fiducial point", f"from {_ms(P_WINDOW_S[0])} to {_ms(P_WINDOW_S[1])} ms before"
BEAT_FEATURES = [
    ("rr_prev_ms", "ms", "interval from the previous detected beat to this one"),
    ("rr_next_ms", "ms", "interval from this beat to the next detected beat"),
    ("rr_local_ms", "ms", f"median of the {2 * RR_NEIGHBOURS} intervals around the beat (the {RR_NEIGHBOURS} before it and "
                          f"the {RR_NEIGHBOURS} after it)"),
    ("rr_prev_ratio", "ratio", "rr_prev_ms / rr_local_ms"),
    ("rr_next_ratio", "ratio", "rr_next_ms / rr_local_ms"),
    ("r_amp_mv", "mV", "signed amplitude of the main QRS deflection, at the beat's fiducial point"),
    ("qrs_ptp_mv", "mV", f"largest minus smallest value {_QRS}"),
    ("qrs_area_abs_mvms", "mV*ms", f"area under the absolute signal {_QRS}"),
    ("qrs_area_net_mvms", "mV*ms", f"signed area of the signal {_QRS}"),
    ("r_halfwidth_ms", "ms", f"width of the main deflection at {100 * HALF_HEIGHT:.0f}% of its peak amplitude"),
    ("qrs_width_ms", "ms", f"extent of the QRS complex: from the first to the last instant, within {_ms(QRS_SEARCH_S[1])} ms "
                           f"of the fiducial point, at which the absolute slope averaged over {_ms(SLOPE_SMOOTH_S)} ms is at "
                           f"least {100 * SLOPE_FRACTION:.0f}% of its maximum"),
    ("qrs_max_slope_mv_s", "mV/s", f"largest absolute slope {_QRS}"),
    ("qrs_corr_local", "correlation", f"Pearson correlation of the beat's QRS ({_QRS}) with the point-by-point median QRS "
                                      f"of the {2 * SHAPE_NEIGHBOURS} neighbouring beats"),
    ("qrs_width_ratio", "ratio", f"qrs_width_ms / the median qrs_width_ms of the {2 * SHAPE_NEIGHBOURS} neighbouring beats"),
    ("p_ptp_mv", "mV", f"largest minus smallest value in the window {_P} the fiducial point, after removing the window's "
                       f"straight-line trend"),
    ("p_corr_local", "correlation", f"Pearson correlation of that detrended window with the point-by-point median of the "
                                    f"same window of the {2 * SHAPE_NEIGHBOURS} neighbouring beats"),
    ("stt_mean_mv", "mV", f"mean of the signal from {_ms(STT_WINDOW_S[0])} to {_ms(STT_WINDOW_S[1])} ms after the fiducial point"),
]

WINDOW_FEATURES = [
    ("n_beats", "count", f"detected beats in the {WINDOW_S:.0f}-second window"),
    ("rr_mean_ms", "ms", "mean of the RR intervals between consecutive beats of the window"),
    ("rr_median_ms", "ms", "median RR interval"),
    ("rr_sd_ms", "ms", "standard deviation of the RR intervals"),
    ("rr_cv", "ratio", "rr_sd_ms / rr_mean_ms"),
    ("rr_mad_ms", "ms", "median absolute deviation of the RR intervals from their median"),
    ("rmssd_ms", "ms", "root mean square of the differences between successive RR intervals"),
    ("rmssd_norm", "ratio", "rmssd_ms / rr_mean_ms"),
    ("pnn20", "share", f"share of successive RR differences larger than {NN_MS[0]:.0f} ms in absolute value"),
    ("pnn50", "share", f"share of successive RR differences larger than {NN_MS[1]:.0f} ms in absolute value"),
    ("rr_entropy_bits", "bits", f"Shannon entropy of the RR intervals counted in {ENTROPY_BIN_MS:.0f} ms bins"),
    ("rr_tpr", "share", "turning-point ratio: share of interior RR intervals that are larger, or smaller, than "
                        "both of their neighbours"),
    ("p_avg_ptp_mv", "mV", f"largest minus smallest value of the beat-averaged signal in the window {_P} each beat, each "
                           f"beat's straight-line trend removed first"),
    ("p_corr_mean", "correlation", "mean Pearson correlation of each beat's detrended pre-beat window with the "
                                   "average of the other beats' windows"),
]


# ------------------------------------------------------------------------------------------------ signal
def bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase Butterworth band-pass `BAND_HZ` of a signal in mV."""
    from scipy import signal as sps

    sos = sps.butter(BAND_ORDER, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


def detect(d_sig: np.ndarray, fs: float, adc_gain: float, adc_zero: int) -> np.ndarray:
    """Sample indices of the QRS marks of GQRS at its default parameters."""
    from wfdb import processing

    return np.asarray(processing.gqrs_detect(d_sig=np.asarray(d_sig), fs=fs, adc_gain=float(adc_gain),
                                             adc_zero=int(adc_zero)), dtype=np.int64)


def fiducials(xf: np.ndarray, marks: np.ndarray, fs: float) -> tuple[np.ndarray, float]:
    """(fiducial sample of every beat, the record's dominant polarity)."""
    lo, hi = int(round(FID_WINDOW_S[0] * fs)), int(round(FID_WINDOW_S[1] * fs))
    marks = np.asarray(marks, dtype=np.int64)
    marks = marks[(marks + lo >= 0) & (marks + hi < len(xf))]
    if not len(marks):
        return np.zeros(0, dtype=np.int64), 1.0
    off = np.arange(lo, hi + 1)
    seg = xf[marks[:, None] + off[None, :]]
    row = np.arange(len(marks))
    a = np.abs(seg).argmax(axis=1)                               # the largest deflection of either polarity
    va = seg[row, a]
    pol = 1.0 if np.median(va) >= 0 else -1.0
    b = (pol * seg).argmax(axis=1)                               # the largest deflection of the dominant polarity
    vb = seg[row, b]
    take_a = (pol * vb <= 0) | (np.abs(va) >= FID_OVERRIDE * np.abs(vb))
    return np.unique(marks + off[np.where(take_a, a, b)]), pol


def _segments(xf: np.ndarray, r: np.ndarray, window_s: tuple[float, float], fs: float) -> np.ndarray:
    lo, hi = int(round(window_s[0] * fs)), int(round(window_s[1] * fs))
    return xf[np.asarray(r)[:, None] + np.arange(lo, hi + 1)[None, :]]


def _detrend(seg: np.ndarray) -> np.ndarray:
    """Each row minus its least-squares straight line."""
    t = np.arange(seg.shape[1], dtype=np.float64)
    t -= t.mean()
    slope = (seg @ t) / float(t @ t)
    return seg - seg.mean(axis=1, keepdims=True) - slope[:, None] * t[None, :]


def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of matching rows; 0 where either row does not vary."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.divide((a * b).sum(axis=1), den, out=np.zeros(len(a)), where=den > 0)


def _neighbour_index(n: int, k: int) -> np.ndarray:
    """(n, 2k) indices of the k items before and the k after each item; -1 where there is none."""
    i = np.arange(n)[:, None]
    j = i + np.concatenate([np.arange(-k, 0), np.arange(1, k + 1)])[None, :]
    return np.where((j >= 0) & (j < n), j, -1)


def _local_median(values: np.ndarray, k: int) -> np.ndarray:
    """Median over each item's neighbours (`_neighbour_index`), along axis 0; `values` is (n,) or (n, m)."""
    idx = _neighbour_index(len(values), k)
    v = np.asarray(values, dtype=np.float64)
    pad = np.concatenate([v, np.full((1,) + v.shape[1:], np.nan)], axis=0)       # index -1 -> NaN
    return np.nanmedian(pad[idx], axis=1)


def _half_width(seg: np.ndarray, centre: int, fs: float) -> np.ndarray:
    """Width (ms) of the deflection at `centre` at `HALF_HEIGHT` of its value, crossings interpolated linearly;
    it ends at the edge of the segment where the signal does not come down inside it."""
    out = np.zeros(len(seg))
    m = seg.shape[1]
    for i, s in enumerate(seg):
        peak = s[centre]
        if peak == 0:
            continue
        u = s / peak                                             # the peak is 1 whatever its sign
        left = centre
        while left > 0 and u[left - 1] >= HALF_HEIGHT:
            left -= 1
        right = centre
        while right < m - 1 and u[right + 1] >= HALF_HEIGHT:
            right += 1
        lpos = left - (u[left] - HALF_HEIGHT) / (u[left] - u[left - 1]) if left > 0 else 0.0
        rpos = right + (u[right] - HALF_HEIGHT) / (u[right] - u[right + 1]) if right < m - 1 else float(m - 1)
        out[i] = (rpos - lpos) / fs * 1000.0
    return out


def beat_table(xf: np.ndarray, r: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(index into `r` of every measured beat, their `BEAT_FEATURES` as an (n, F) array).

    A beat is measured when it has a detected beat before and after it and `BEAT_MARGIN_S` of signal on both sides.
    Local quantities use neighbours on both sides, fewer at the ends of a record. The local RR interval is the
    median of the ten surrounding intervals: one missed beat doubles an interval, and a median does not carry that
    into the reference level."""
    r = np.asarray(r, dtype=np.int64)
    n = len(r)
    pre, post = int(round(BEAT_MARGIN_S[0] * fs)), int(round(BEAT_MARGIN_S[1] * fs))
    i = np.arange(n)
    keep = np.flatnonzero((i > 0) & (i < n - 1) & (r - pre >= 0) & (r + post < len(xf))) if n >= 3 else np.zeros(0, int)
    if not len(keep):
        return keep, np.zeros((0, len(BEAT_FEATURES)))
    rr = np.diff(r) / fs * 1000.0                                # rr[j] = interval from beat j to beat j + 1
    k = RR_NEIGHBOURS
    j = keep[:, None] + np.arange(-k, k)[None, :]                # intervals keep-k .. keep+k-1: k before, k after
    rr_pad = np.concatenate([rr, [np.nan]])
    local = np.nanmedian(rr_pad[np.where((j >= 0) & (j < len(rr)), j, -1)], axis=1)
    rr_prev, rr_next = rr[keep - 1], rr[keep]

    rk = r[keep]
    qrs = _segments(xf, rk, QRS_WINDOW_S, fs)
    centre = -int(round(QRS_WINDOW_S[0] * fs))
    r_amp = xf[rk]
    dt_ms = 1000.0 / fs
    slope = np.abs(np.gradient(xf)) * fs                         # mV/s
    w = max(1, int(round(SLOPE_SMOOTH_S * fs)) | 1)              # odd number of samples
    smooth = np.convolve(slope, np.ones(w) / w, mode="same")
    env_q = _segments(smooth, rk, QRS_WINDOW_S, fs)
    env_s = _segments(smooth, rk, QRS_SEARCH_S, fs)
    above = env_s >= SLOPE_FRACTION * env_q.max(axis=1, keepdims=True)
    first = above.argmax(axis=1)
    last = above.shape[1] - 1 - above[:, ::-1].argmax(axis=1)
    width = np.where(above.any(axis=1), (last - first) * dt_ms, 0.0)

    p = _detrend(_segments(xf, rk, P_WINDOW_S, fs))
    stt = _segments(xf, rk, STT_WINDOW_S, fs)
    local_width = _local_median(width, SHAPE_NEIGHBOURS)
    cols = {
        "rr_prev_ms": rr_prev, "rr_next_ms": rr_next, "rr_local_ms": local,
        "rr_prev_ratio": rr_prev / local, "rr_next_ratio": rr_next / local,
        "r_amp_mv": r_amp, "qrs_ptp_mv": qrs.max(axis=1) - qrs.min(axis=1),
        "qrs_area_abs_mvms": np.abs(qrs).sum(axis=1) * dt_ms, "qrs_area_net_mvms": qrs.sum(axis=1) * dt_ms,
        "r_halfwidth_ms": _half_width(qrs, centre, fs), "qrs_width_ms": width,
        "qrs_max_slope_mv_s": _segments(slope, rk, QRS_WINDOW_S, fs).max(axis=1),
        "qrs_corr_local": _corr_rows(qrs, _local_median(qrs, SHAPE_NEIGHBOURS)),
        "qrs_width_ratio": np.divide(width, local_width, out=np.ones(len(width)), where=local_width > 0),
        "p_ptp_mv": p.max(axis=1) - p.min(axis=1),
        "p_corr_local": _corr_rows(p, _local_median(p, SHAPE_NEIGHBOURS)),
        "stt_mean_mv": stt.mean(axis=1),
    }
    return keep, np.stack([cols[name] for name, _, _ in BEAT_FEATURES], axis=1)


def rr_statistics(rr_ms: np.ndarray) -> dict:
    """The RR-interval measurements of one window from its intervals in ms; NaN where there are fewer than
    `MIN_RR` intervals. The standard deviation is the sample one (n - 1)."""
    rr = np.asarray(rr_ms, dtype=np.float64)
    names = [n for n, _, _ in WINDOW_FEATURES if n not in ("n_beats", "p_avg_ptp_mv", "p_corr_mean")]
    if len(rr) < MIN_RR:
        return dict.fromkeys(names, float("nan"))
    d = np.diff(rr)
    mean, med = float(rr.mean()), float(np.median(rr))
    sd = float(rr.std(ddof=1))
    rmssd = float(np.sqrt(np.mean(d * d)))
    counts = np.unique(np.floor(rr / ENTROPY_BIN_MS), return_counts=True)[1] / len(rr)
    mid, left, right = rr[1:-1], rr[:-2], rr[2:]
    turning = ((mid > left) & (mid > right)) | ((mid < left) & (mid < right))
    out = {"rr_mean_ms": mean, "rr_median_ms": med, "rr_sd_ms": sd, "rr_cv": sd / mean,
           "rr_mad_ms": float(np.median(np.abs(rr - med))), "rmssd_ms": rmssd, "rmssd_norm": rmssd / mean,
           "pnn20": float(np.mean(np.abs(d) > NN_MS[0])), "pnn50": float(np.mean(np.abs(d) > NN_MS[1])),
           "rr_entropy_bits": float(-(counts * np.log2(counts)).sum()) + 0.0, "rr_tpr": float(turning.mean())}
    assert list(out) == names
    return out


def p_wave_consistency(segments: np.ndarray) -> tuple[float, float]:
    """(p_avg_ptp_mv, p_corr_mean) of the pre-beat windows of one 30-second window, one row per beat; NaN where
    there are fewer than `MIN_P_BEATS` beats."""
    if len(segments) < MIN_P_BEATS:
        return float("nan"), float("nan")
    s = _detrend(np.asarray(segments, dtype=np.float64))
    avg = s.mean(axis=0)
    others = (avg[None, :] * len(s) - s) / (len(s) - 1)          # the average of the other beats, for each beat
    return float(avg.max() - avg.min()), float(_corr_rows(s, others).mean())


def window_table(xf: np.ndarray, r: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(first sample of every complete 30-second window, their `WINDOW_FEATURES` as an (n, F) array). A window holds
    the beats whose fiducial point lies in it; its RR intervals are those between consecutive beats of the window."""
    r = np.asarray(r, dtype=np.int64)
    size = int(round(WINDOW_S * fs))
    starts = np.arange(len(xf) // size, dtype=np.int64) * size
    lo = np.searchsorted(r, starts, side="left")
    hi = np.searchsorted(r, starts + size, side="left")
    first_p = int(np.searchsorted(r, -int(round(P_WINDOW_S[0] * fs)), side="left"))   # beats with a full pre-beat window
    names = [n for n, _, _ in WINDOW_FEATURES]
    X = np.full((len(starts), len(names)), np.nan)
    for w, (a, b) in enumerate(zip(lo, hi)):
        beats = r[a:b]
        row = {"n_beats": float(len(beats))} | rr_statistics(np.diff(beats) / fs * 1000.0)
        pb = r[max(a, first_p):b]
        ptp, corr = p_wave_consistency(_segments(xf, pb, P_WINDOW_S, fs)) if len(pb) else (float("nan"), float("nan"))
        row |= {"p_avg_ptp_mv": ptp, "p_corr_mean": corr}
        X[w] = [row[n] for n in names]
    return starts, X


# ------------------------------------------------------------------------------------------------ records
def _read(path: Path, lead: str | None) -> tuple[np.ndarray, float, float, int, int]:
    """(digital samples, fs, gain, ADC zero, baseline) of one signal of a record; header and .dat only."""
    import wfdb

    rec = wfdb.rdrecord(str(path), physical=False)
    ch = rec.sig_name.index(lead) if lead else 0
    return (np.asarray(rec.d_signal[:, ch], dtype=np.int64), float(rec.fs), float(rec.adc_gain[ch]),
            int(rec.adc_zero[ch]), int(rec.baseline[ch]))


def measure_record(args: tuple) -> dict:
    """One record: its detected beats and its rows (beats for "mitdb", windows for "afdb")."""
    kind, path, lead = args
    d, fs, gain, zero, baseline = _read(Path(path), lead)
    marks = detect(d, fs, gain, zero)
    xf = bandpass((d - baseline) / gain, fs)
    r, _ = fiducials(xf, marks, fs)
    out = {"record": Path(path).name, "fs": fs, "n_samples": int(len(d)), "beat_sample": r}
    if kind == "mitdb":
        keep, X = beat_table(xf, r, fs)
        out |= {"sample": r[keep], "X": X}
    else:
        starts, X = window_table(xf, r, fs)
        out |= {"start": starts, "X": X}
    return out


def measure_database(kind: str, raw: Path, jobs: int = 3) -> dict:
    """Every record of RECORDS that is used ("mitdb": the 44 without paced beats; "afdb": the 23 with a signal).
    Returns the rows of all records, the fiducial points of all records and, per record, fs and length."""
    from multiprocessing import Pool

    records = (raw / "RECORDS").read_text().split()
    left_out = MITDB_PACED if kind == "mitdb" else AFDB_NO_SIGNAL
    todo = [(kind, str(raw / rec), MITDB_LEAD if kind == "mitdb" else None) for rec in records if rec not in left_out]
    with Pool(jobs) as pool:
        res = pool.map(measure_record, todo, chunksize=1)
    feats = BEAT_FEATURES if kind == "mitdb" else WINDOW_FEATURES
    out = {"feature_names": np.array([n for n, _, _ in feats]), "feature_units": np.array([u for _, u, _ in feats]),
           "feature_descriptions": np.array([d for _, _, d in feats]),
           "X": np.concatenate([x["X"] for x in res]).astype(np.float64),
           "beats_record": np.concatenate([np.full(len(x["beat_sample"]), x["record"]) for x in res]),
           "beats_sample": np.concatenate([x["beat_sample"] for x in res]),
           "per_record": {x["record"]: {"fs": x["fs"], "n_samples": x["n_samples"]} for x in res}}
    key = "sample" if kind == "mitdb" else "start"
    out["record"] = np.concatenate([np.full(len(x[key]), x["record"]) for x in res])
    out[key] = np.concatenate([x[key] for x in res])
    return out
