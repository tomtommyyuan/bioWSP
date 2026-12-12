"""Label-blind EEG measurements of the three EEG tasks. Only EDF headers and ordinary signals are read here: no EDF+
annotation, hypnogram, seizure time or event code. The one thing EEG-03 takes from an annotation is where a trial
starts (the cue onset, without its code), which the caller passes in.

Conventions: signals in microvolts as the EDF header scales them; a power in decibels re 1 uV^2,
10 * log10(power), with powers below POWER_FLOOR (1e-4 uV^2, -40 dB) reported as the floor. A spectrum is Welch's
estimate (Hann segments, 50% overlap, each segment's mean removed, one-sided density in uV^2/Hz, segments averaged);
the power of a band is the density summed over the bins with lo <= f < hi, times the bin width.

The published splits were measured with pyedflib 0.1.42, numpy 2.4.6 and scipy 1.17.1.
"""
from __future__ import annotations

import warnings

import numpy as np

POWER_FLOOR = 1e-4                       # uV^2; 10 * log10 of it is -40 dB
FLOOR_DB = 10.0 * np.log10(POWER_FLOOR)

# ---- EEG-03: left or right fist imagery (EEG Motor Movement/Imagery Dataset) ----------------------------------
MMI_FS = 160.0
MMI_RUNS = (4, 8, 12)                    # "Task 2 (imagine opening and closing left or right fist)"
MMI_LABELS = ("FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3 CP1 CPZ CP2 CP4 CP6 FP1 FPZ FP2 AF7 AF3 AFZ "
              "AF4 AF8 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FT8 T7 T8 T9 T10 TP7 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO3 "
              "POZ PO4 PO8 O1 OZ O2 IZ").split()
MMI_SITES = ("FC3", "FCZ", "FC4", "C3", "CZ", "C4", "CP3", "CPZ", "CP4")
MMI_SITE_NAMES = ("FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4")
MMI_NEIGHBOURS = {                       # the four nearest electrodes of the 10-10 system: front, back, left, right
    "FC3": ("F3", "C3", "FC5", "FC1"), "FCZ": ("FZ", "CZ", "FC1", "FC2"), "FC4": ("F4", "C4", "FC2", "FC6"),
    "C3": ("FC3", "CP3", "C5", "C1"), "CZ": ("FCZ", "CPZ", "C1", "C2"), "C4": ("FC4", "CP4", "C2", "C6"),
    "CP3": ("C3", "P3", "CP5", "CP1"), "CPZ": ("CZ", "PZ", "CP1", "CP2"), "CP4": ("C4", "P4", "CP2", "CP6")}
MMI_PAIRS = (("FC3", "FC4"), ("C3", "C4"), ("CP3", "CP4"))       # left minus right
MMI_BANDS = (("mu", 8.0, 13.0), ("beta", 13.0, 30.0))
MMI_TASK_WINDOW = (0.5, 4.0)             # seconds after the cue onset
MMI_BASE_WINDOW = (-2.0, 0.0)            # seconds before the cue onset: the end of the preceding rest
MMI_SEG_S = 1.0                          # Welch segment: 1 Hz resolution

# ---- EEG-01: sleep stage (Sleep-EDF Expanded, sleep cassette) -------------------------------------------------
SLEEP_FS = 100.0
SLEEP_EPOCH_S = 30
SLEEP_CHANNELS = {"fpz": "EEG Fpz-Cz", "pz": "EEG Pz-Oz", "eog": "EOG horizontal", "emg": "EMG submental"}
SLEEP_EMG_FS = 1.0
SLEEP_BANDS = (("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0), ("sigma", 12.0, 16.0),
               ("beta", 16.0, 30.0))
SLEEP_SEG_S = 4.0                        # Welch segment: 0.25 Hz resolution
SW_BAND = (0.5, 2.0)                     # slow waves: 2 Hz or slower ...
SW_MIN_P2P_UV = 75.0                     # ... and more than 75 uV peak to peak (Rechtschaffen & Kales 1968)
SW_FILTER_ORDER = 2                      # Butterworth band-pass (2 poles per edge), applied forward and backward

# ---- EEG-02: ictal windows (CHB-MIT Scalp EEG Database) --------------------------------------------------------
CHB_FS = 256.0
CHB_WINDOW_S = 4
CHB_PAIRS = ("FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4",
             "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ")
CHB_ALIAS = {"01": "O1"}                 # chb12_28 and chb12_29 label the electrode O1 as "01" (zero-one)
CHB_BANDS = (("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0),
             ("gamma", 30.0, 45.0))
CHB_FILTER = (0.5, 45.0)                 # band of the time-domain measures: zero-phase Butterworth band-pass
CHB_FILTER_ORDER = 4                     # poles per edge
CHB_SEG_S = 2.0                          # Welch segment: 0.5 Hz resolution
CHB_ENTROPY_BAND = (0.5, 45.0)
CHB_CHUNK = 450                          # windows measured at a time (memory only; no effect on any value)


# ------------------------------------------------------------------------------------------------ EDF files
def edf_header(path: str) -> dict:
    """Labels, sampling rates, sample counts and physical units of the ordinary signals of an EDF file."""
    import pyedflib

    f = pyedflib.EdfReader(str(path))
    try:
        n = f.signals_in_file
        return {"labels": [f.getLabel(i) for i in range(n)],
                "fs": [float(f.getSampleFrequency(i)) for i in range(n)],
                "n_samples": [int(v) for v in f.getNSamples()],
                "unit": [f.getPhysicalDimension(i) for i in range(n)],
                "duration_s": float(f.file_duration)}
    finally:
        f.close()


def edf_signals(path: str, indices: list[int]) -> list[np.ndarray]:
    """The samples of the signals at `indices`, in the physical unit of the header (float64), each at its own rate."""
    import pyedflib

    f = pyedflib.EdfReader(str(path))
    try:
        return [np.asarray(f.readSignal(int(i)), dtype=np.float64) for i in indices]
    finally:
        f.close()


# ------------------------------------------------------------------------------------------------ primitives
def db10(power) -> np.ndarray:
    """10 * log10(power) with the floor: decibels re 1 uV^2 (or re 1 (uV/s)^2 for a squared line length)."""
    return 10.0 * np.log10(np.maximum(power, POWER_FLOOR))


def welch(x: np.ndarray, fs: float, seg_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(f, density) of the last axis: Welch's method, Hann segments of `seg_s` seconds, 50% overlap."""
    from scipy.signal import welch as _welch

    n = int(round(seg_s * fs))
    return _welch(x, fs=fs, window="hann", nperseg=n, noverlap=n // 2, detrend="constant", scaling="density",
                  average="mean", axis=-1)


def band_power(f: np.ndarray, density: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Power between lo (included) and hi (excluded): density summed over those bins times the bin width."""
    k = (f >= lo) & (f < hi)
    return density[..., k].sum(axis=-1) * (f[1] - f[0])


def spectral_entropy(f: np.ndarray, density: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Shannon entropy of the spectrum between lo and hi as a distribution over its bins, divided by the log of the
    number of bins: 1 for a flat spectrum, near 0 for a single line. NaN where the spectrum is empty."""
    k = (f >= lo) & (f < hi)
    p = density[..., k]
    tot = p.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = p / tot
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=-1) / np.log(k.sum())
    return np.where(tot[..., 0] > 0, h, np.nan)


def line_length(x: np.ndarray, fs: float) -> np.ndarray:
    """Mean absolute difference of consecutive samples times the sampling rate: uV per second of the last axis."""
    return np.abs(np.diff(x, axis=-1)).mean(axis=-1) * fs


def hjorth(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hjorth's activity (variance, uV^2), mobility in Hz (sqrt(var(dx) / var(x)) * fs / (2 pi)) and complexity
    (the mobility of dx over the mobility of x) of the last axis; NaN where a variance is zero."""
    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = x.var(axis=-1), d1.var(axis=-1), d2.var(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mob = np.sqrt(v1 / v0)
        comp = np.sqrt(v2 / v1) / mob
    return v0, mob * fs / (2 * np.pi), comp


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth band-pass along the last axis (`order` poles per edge, forward and backward)."""
    from scipy.signal import butter, sosfiltfilt

    return sosfiltfilt(butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos"), x, axis=-1)


# ------------------------------------------------------------------------------------------------ EEG-03
def mmi_feature_names() -> list[str]:
    out = [f"{b}_{s}_db" for b, _, _ in MMI_BANDS for s in MMI_SITE_NAMES]
    out += [f"{b}_{s}_erd_db" for b, _, _ in MMI_BANDS for s in MMI_SITE_NAMES]
    out += [f"{b}_{l}_minus_{r}_db" for b, _, _ in MMI_BANDS for l, r in MMI_PAIRS]
    out += [f"{b}_{l}_minus_{r}_erd_db" for b, _, _ in MMI_BANDS for l, r in MMI_PAIRS]
    return out


def mmi_norm(label: str) -> str:
    return label.strip().strip(".").upper()


def mmi_laplacian(x: np.ndarray, labels: list[str]) -> np.ndarray:
    """(9, n): each of the nine sensorimotor sites minus the mean of its four nearest neighbours."""
    idx = {mmi_norm(l): i for i, l in enumerate(labels)}
    return np.stack([x[idx[s]] - x[[idx[n] for n in MMI_NEIGHBOURS[s]]].mean(axis=0) for s in MMI_SITES])


def mmi_windows(onset: int, fs: float) -> tuple[int, int, int, int]:
    """Sample bounds (task start, task end, baseline start, baseline end) of the trial whose cue starts at `onset`."""
    r = lambda t: onset + int(round(t * fs))  # noqa: E731
    return r(MMI_TASK_WINDOW[0]), r(MMI_TASK_WINDOW[1]), r(MMI_BASE_WINDOW[0]), r(MMI_BASE_WINDOW[1])


def mmi_trial(lap: np.ndarray, fs: float, onset: int) -> np.ndarray:
    """The 48 measurements of one trial, in the order of `mmi_feature_names`. lap: (9, n) uV."""
    a0, a1, b0, b1 = mmi_windows(onset, fs)
    f, task = welch(lap[:, a0:a1], fs, MMI_SEG_S)
    _, base = welch(lap[:, b0:b1], fs, MMI_SEG_S)
    p = np.stack([db10(band_power(f, task, lo, hi)) for _, lo, hi in MMI_BANDS])          # (2, 9) dB, task window
    q = np.stack([db10(band_power(f, base, lo, hi)) for _, lo, hi in MMI_BANDS])          # (2, 9) dB, baseline
    erd = p - q
    site = {s: i for i, s in enumerate(MMI_SITES)}
    li, ri = [site[l] for l, _ in MMI_PAIRS], [site[r] for _, r in MMI_PAIRS]
    return np.concatenate([p.ravel(), erd.ravel(), (p[:, li] - p[:, ri]).ravel(), (erd[:, li] - erd[:, ri]).ravel()])


def measure_mmi_file(path: str, onsets: list[tuple[int, float]]) -> dict:
    """One imagery run: whether it has the documented format (`reason` empty) and the measurements of each trial
    whose windows lie inside the recording. `onsets`: (trial, cue onset in seconds)."""
    h = edf_header(path)
    eeg = [i for i, l in enumerate(h["labels"]) if mmi_norm(l) in MMI_LABELS]
    fs, unit = sorted(set(h["fs"][i] for i in eeg)), sorted(set(h["unit"][i] for i in eeg))
    out = {"reason": "", "trial": [], "X": []}
    if sorted(mmi_norm(h["labels"][i]) for i in eeg) != sorted(MMI_LABELS) or len(eeg) != 64:
        out["reason"] = "the 64 documented channels are not all present"
    elif fs != [MMI_FS]:
        out["reason"] = f"sampling rate {fs} Hz, documented {MMI_FS:g} Hz"
    elif unit != ["uV"]:
        out["reason"] = f"unit {unit}"
    if out["reason"]:
        return out
    lap = mmi_laplacian(np.stack(edf_signals(path, eeg)), [h["labels"][i] for i in eeg])
    n = lap.shape[1]
    for trial, onset_s in onsets:
        onset = int(round(onset_s * MMI_FS))
        a0, a1, b0, b1 = mmi_windows(onset, MMI_FS)
        if b0 < 0 or a1 > n:                       # a window that leaves the recording: not measured
            continue
        out["trial"].append(trial)
        out["X"].append(mmi_trial(lap, MMI_FS, onset))
    return out


# ------------------------------------------------------------------------------------------------ EEG-01
def sleep_feature_names() -> list[str]:
    out = []
    for ch in ("fpz", "pz"):
        out += [f"{ch}_{b}_db" for b, _, _ in SLEEP_BANDS] + [f"{ch}_{b}_share" for b, _, _ in SLEEP_BANDS]
    return out + ["fpz_slow_wave_share", "pz_slow_wave_share", "eog_db", "eog_mobility_hz", "eog_kurtosis", "emg_uv",
                  "emg_rel_uv", "emg_max_rel_uv"]


def slow_wave_mask(x: np.ndarray, fs: float) -> np.ndarray:
    """True for the samples that lie inside a slow wave. The signal is band-passed to SW_BAND; a wave is one cycle
    between two successive upward zero crossings; it counts when its period is between 1 / SW_BAND[1] and
    1 / SW_BAND[0] seconds and its peak-to-peak amplitude in the band-passed signal is at least SW_MIN_P2P_UV."""
    y = bandpass(x, fs, SW_BAND[0], SW_BAND[1], SW_FILTER_ORDER)
    up = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0)) + 1
    mask = np.zeros(len(y), dtype=bool)
    if len(up) < 2:
        return mask
    p2p = (np.maximum.reduceat(y, up) - np.minimum.reduceat(y, up))[:-1]
    period = np.diff(up) / fs
    ok = (period >= 1.0 / SW_BAND[1]) & (period <= 1.0 / SW_BAND[0]) & (p2p >= SW_MIN_P2P_UV)
    step = np.zeros(len(y) + 1, dtype=np.int64)
    np.add.at(step, up[:-1][ok], 1)
    np.add.at(step, up[1:][ok], -1)
    return np.cumsum(step[:-1]) > 0


def sleep_features(fpz: np.ndarray, pz: np.ndarray, eog: np.ndarray, emg: np.ndarray) -> tuple[np.ndarray, dict]:
    """(n_epochs, 28) measurements of consecutive 30-second epochs from the start of the recording, in the order
    of `sleep_feature_names`, and the fills that were needed. fpz, pz, eog: uV at 100 Hz; emg: uV rms at 1 Hz.
    The chin-EMG envelope is stored with an offset that differs between recordings, so its level relative to the
    recording is a difference in uV, not a ratio."""
    from scipy.stats import kurtosis

    L, Le = int(SLEEP_EPOCH_S * SLEEP_FS), int(SLEEP_EPOCH_S * SLEEP_EMG_FS)
    n = min(len(fpz) // L, len(pz) // L, len(eog) // L, len(emg) // Le)
    cols, fills, sw = [], {}, []
    for name, x in (("fpz", fpz), ("pz", pz)):
        f, dens = welch(x[: n * L].reshape(n, L), SLEEP_FS, SLEEP_SEG_S)
        bp = np.stack([band_power(f, dens, lo, hi) for _, lo, hi in SLEEP_BANDS], axis=1)      # (n, 5) uV^2
        tot = bp.sum(axis=1, keepdims=True)
        flat = tot[:, 0] < POWER_FLOOR
        share = np.where(flat[:, None], 1.0 / len(SLEEP_BANDS), bp / np.where(flat[:, None], 1.0, tot))
        fills[f"{name}_flat_epochs"] = int(flat.sum())
        cols += [db10(bp), share]
        sw.append(slow_wave_mask(x[: n * L], SLEEP_FS).reshape(n, L).mean(axis=1)[:, None])
    e = eog[: n * L].reshape(n, L)
    var, mob, _ = hjorth(e, SLEEP_FS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        kur = kurtosis(e, axis=1, fisher=True, bias=True)
    dead = ~(var > 0)
    fills["eog_flat_epochs"] = int(dead.sum())
    m = emg[: n * Le].reshape(n, Le)
    med, mx = np.median(m, axis=1), m.max(axis=1)
    ref = float(np.median(med)) if n else 0.0                   # the recording's typical level: all its epochs
    cols += sw + [db10(var)[:, None], np.where(dead, 0.0, np.nan_to_num(mob))[:, None],
                  np.where(dead, 0.0, np.nan_to_num(kur))[:, None], med[:, None], (med - ref)[:, None], (mx - ref)[:, None]]
    return np.concatenate(cols, axis=1), fills


def measure_sleep_recording(path: str) -> dict:
    """One PSG file: `reason` (empty when it has the four signals at the documented rates in uV), the float32
    table of its epochs and the fills."""
    h = edf_header(path)
    idx = {k: (h["labels"].index(v) if v in h["labels"] else -1) for k, v in SLEEP_CHANNELS.items()}
    out = {"reason": ""}
    if min(idx.values()) < 0:
        out["reason"] = "a required signal is missing: " + ", ".join(SLEEP_CHANNELS[k] for k, i in idx.items() if i < 0)
    elif any(h["fs"][idx[k]] != SLEEP_FS for k in ("fpz", "pz", "eog")) or h["fs"][idx["emg"]] != SLEEP_EMG_FS:
        out["reason"] = "sampling rates " + str([h["fs"][i] for i in idx.values()])
    elif any(h["unit"][i] != "uV" for i in idx.values()):
        out["reason"] = "units " + str([h["unit"][i] for i in idx.values()])
    if out["reason"]:
        return out
    fpz, pz, eog, emg = edf_signals(path, [idx[k] for k in ("fpz", "pz", "eog", "emg")])
    X, fills = sleep_features(fpz, pz, eog, emg)
    return out | {"X": X.astype(np.float32), "fills": fills}


# ------------------------------------------------------------------------------------------------ EEG-02
CHB_AMPLITUDE = ("line_length", "rms") + tuple(b for b, _, _ in CHB_BANDS)
CHB_SHAPE = (("mobility", "_hz"), ("complexity", ""), ("entropy", ""))


def chb_feature_names() -> list[str]:
    out = [f"{m}_{s}_db" for m in CHB_AMPLITUDE for s in ("mean", "max")]
    out += [f"{m}_{s}_rel_db" for m in CHB_AMPLITUDE for s in ("mean", "max")]
    return out + [f"{m}_{s}{u}" for m, u in CHB_SHAPE for s in ("mean", "min", "max")]


def chb_montage(labels: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """How the 18 bipolar channels of CHB_PAIRS are obtained from a file's signal labels.

    ("stored", [(i, -1), ...]): the file stores every pair under its own label (the first signal with that label).
    ("referential:REF", [(i, j), ...]): the file stores each electrode against one common reference REF instead;
    the pair A-B is then signal(A) - signal(B), in which the reference cancels.
    ("", []): neither, and the file cannot be measured."""
    up = [l.strip().upper() for l in labels]
    if all(p in up for p in CHB_PAIRS):
        return "stored", [(up.index(p), -1) for p in CHB_PAIRS]
    by_ref: dict = {}
    for i, l in enumerate(up):
        if l.strip("-.") == "":
            continue                                               # a dummy signal ("-" or ".")
        name, _, ref = l.partition("-")
        by_ref.setdefault(ref, {}).setdefault(CHB_ALIAS.get(name, name), i)
    need = [p.split("-") for p in CHB_PAIRS]
    for ref in sorted(by_ref):
        m = by_ref[ref]
        if all(a in m and b in m for a, b in need):
            return "referential:" + ref, [(m[a], m[b]) for a, b in need]
    return "", []


def chb_window_measures(raw: np.ndarray, filt: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Per window and channel. raw, filt: (n_windows, n_channels, samples) uV, the signal as recorded and
    band-passed to CHB_FILTER. Returns (values (n_windows, n_channels, 10), recording (n_windows, n_channels)):
    line length, RMS and five band powers in dB; Hjorth mobility (Hz) and complexity; spectral entropy.
    `recording` is false where the channel is flat in the window (variance below the floor)."""
    act, mob, comp = hjorth(filt, fs)
    f, dens = welch(raw, fs, CHB_SEG_S)
    cols = [db10(line_length(filt, fs) ** 2), db10(act)]
    cols += [db10(band_power(f, dens, lo, hi)) for _, lo, hi in CHB_BANDS]
    cols += [mob, comp, spectral_entropy(f, dens, *CHB_ENTROPY_BAND)]
    v = np.stack(cols, axis=-1)
    recording = (raw.var(axis=-1) > POWER_FLOOR) & np.isfinite(v).all(axis=-1)
    return v, recording


def chb_summaries(v: np.ndarray, recording: np.ndarray) -> np.ndarray:
    """(n_windows, 23): the across-channel summaries of one window. Amplitude measures: mean and maximum over the
    recording channels; shape measures: mean, minimum and maximum. A window with no recording channel gets the
    floor (-40 dB) for the amplitude summaries and 0 for the shape summaries."""
    vv = np.where(recording[..., None], v, np.nan)
    none = ~recording.any(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, mx, mn = np.nanmean(vv, axis=1), np.nanmax(vv, axis=1), np.nanmin(vv, axis=1)
    na = len(CHB_AMPLITUDE)
    amp = np.stack([mean[:, :na], mx[:, :na]], axis=-1).reshape(len(v), 2 * na)             # m0_mean, m0_max, m1_mean ...
    shape = np.stack([mean[:, na:], mn[:, na:], mx[:, na:]], axis=-1).reshape(len(v), 3 * len(CHB_SHAPE))
    amp[none], shape[none] = FLOOR_DB, 0.0
    return np.concatenate([amp, shape], axis=1)


def chb_features(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(features (n_windows, 37) in the order of `chb_feature_names`, number of recording channels per window)
    of one file. x: (18, n) uV, the bipolar channels of CHB_PAIRS. Windows are consecutive, non-overlapping and
    CHB_WINDOW_S seconds long from the first sample; a shorter remainder at the end is not a window."""
    L = int(CHB_WINDOW_S * fs)
    n = x.shape[1] // L
    filt = bandpass(x, fs, CHB_FILTER[0], CHB_FILTER[1], CHB_FILTER_ORDER)
    absolute, nrec = [], []
    for a in range(0, n, CHB_CHUNK):
        b = min(n, a + CHB_CHUNK)
        seg = lambda z: z[:, a * L: b * L].reshape(z.shape[0], b - a, L).transpose(1, 0, 2)  # noqa: E731
        v, rec = chb_window_measures(seg(x), seg(filt), fs)
        absolute.append(chb_summaries(v, rec))
        nrec.append(rec.sum(axis=1))
    A = np.concatenate(absolute) if absolute else np.zeros((0, 2 * len(CHB_AMPLITUDE) + 3 * len(CHB_SHAPE)))
    na = 2 * len(CHB_AMPLITUDE)
    rel = A[:, :na] - (np.median(A[:, :na], axis=0) if n else 0.0)     # relative to the file's median window
    return np.concatenate([A[:, :na], rel, A[:, na:]], axis=1), (np.concatenate(nrec) if nrec else np.zeros(0, int))


def measure_chb_file(path: str) -> dict:
    """One EDF file: `reason` (empty when the 18 bipolar channels are stored or derivable at 256 Hz in uV), its
    float32 table of windows, the montage, and how many windows have a flat channel."""
    h = edf_header(path)
    mode, pairs = chb_montage(h["labels"])
    used = sorted({i for p in pairs for i in p if i >= 0})
    out = {"reason": "", "montage": mode, "n_windows": 0, "windows_with_flat_channel": 0, "windows_all_flat": 0}
    if not mode:
        out["reason"] = "the 18 bipolar channels are neither stored nor derivable from one common reference"
    elif any(h["fs"][i] != CHB_FS for i in used):
        out["reason"] = f"sampling rate {sorted(set(h['fs'][i] for i in used))} Hz, documented {CHB_FS:g} Hz"
    elif any(h["unit"][i] != "uV" for i in used):
        out["reason"] = f"unit {sorted(set(h['unit'][i] for i in used))}"
    elif len({h["n_samples"][i] for i in used}) != 1:
        out["reason"] = "the channels differ in length"
    if out["reason"]:
        return out
    sig = dict(zip(used, edf_signals(path, used)))
    x = np.stack([sig[i] if j < 0 else sig[i] - sig[j] for i, j in pairs])
    X, nrec = chb_features(x, CHB_FS)
    return out | {"X": X.astype(np.float32), "n_windows": int(len(X)),
                  "windows_with_flat_channel": int((nrec < len(CHB_PAIRS)).sum()), "windows_all_flat": int((nrec == 0).sum())}
