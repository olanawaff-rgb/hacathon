"""
BASIRA (بصيرة) — signal analysis & closed-loop prototype
====================================================

What this script shows (for the hackathon prototype file):

  1. REAL-DATA CHECK  — our PPG heart-beat detector is tested on a real
                        recording (NeuroKit2 sample: simultaneous ECG + PPG),
                        and its heart rate / HRV is compared with the ECG.
  2. SIGNAL PIPELINE  — the same steps the headband runs in real time:
                        band-pass 0.5–45 Hz + 60 Hz notch, blink / motion
                        rejection (EEG amplitude + IMU), band powers
                        (theta / alpha / beta), theta/beta ratio, HR, RMSSD.
  3. PERSONAL BASELINE — 3-minute calibration, every feature becomes a
                        z-score relative to *this* user.
  3b. SIGNAL QUALITY (SQI) — every 2-s window gets a 0–1 quality score:
                        EEG per channel (mains hum = loose electrode, EMG,
                        flat/saturated, fraction rejected) and PPG per beat
                        (correlation with the user's own pulse template).
                        Low SQI -> no decision, no baseline update, no learning,
                        a bad channel is dropped, and the user is asked to
                        adjust the headband ("check_fit").
  4. STATE ENGINE     — fuses EEG + HRV into CALM / FOCUSED / DISTRACTED /
                        STRESS every 2 seconds.
  5. CLOSED LOOP      — measure → intervene → measure the result → adapt:
                        * Calm mode   : guided breathing when stress is found;
                                        learns which variant works for this user
                        * Focus mode  : one gentle haptic nudge when distracted
                        * Recovery    : after studying, 5–10 min session that
                                        only ends once HRV + EEG are back to
                                        baseline (otherwise it extends itself)

IMPORTANT — honesty note for the judges:
  The EEG/PPG in the closed-loop demo come from a *virtual user* (a simulator
  whose brain/heart respond to the interventions). This proves that the
  pipeline and the loop logic work end-to-end in real time. It is NOT a
  clinical validation. Part 1 uses a real recording. With a Muse headband
  you can replay a real session through the same pipeline (--muse file.csv).

Usage:
    pip install numpy scipy matplotlib pandas neurokit2
    python neuroband_analysis.py                 # full demo, figures in ./figures
    python neuroband_analysis.py --no-real       # skip the real-PPG download
    python neuroband_analysis.py --muse rec.csv  # replay a Mind Monitor CSV
    python neuroband_analysis.py --no-ablation   # skip the 'without SQI' comparison run
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FS_EEG = 256          # Hz (same as Muse / typical dry-EEG boards)
FS_PPG = 64           # Hz
FS_IMU = 32           # Hz
STEP_S = 2.0          # the device outputs a new state every 2 s
WIN_S = 4.0           # EEG analysis window
HRV_WIN_S = 60.0      # HRV (RMSSD) window
CALIB_S = 180.0       # 3-minute personal calibration
MAINS_HZ = 60.0       # Saudi grid frequency (use 50 in Europe)

# Signal-quality thresholds (SQI). Each sub-score is 1 = good ... 0 = unusable.
SQI_MIN = 0.5           # below this a window is not used for any decision
SQI_CALIB_MIN = 0.7     # calibration only learns from clearly good windows
LINE_RATIO = (1.0, 8.0)  # raw mains power / EEG power (1–45 Hz): good .. bad
EMG_RATIO = (0.15, 0.45)  # 30–45 Hz power / 1–45 Hz power: good .. bad
EEG_SD_UV = (0.5, 2.0)   # filtered EEG std: flat (bad) .. alive (good)
BEAT_CORR_MIN = 0.80    # a PPG beat counts as clean if it matches the template
CHECK_FIT_AFTER_S = 20  # ask the user to adjust the band after 20 s of bad signal

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
STATE_NAMES = ["CALM", "FOCUSED", "DISTRACTED", "STRESS"]
STATE_COLORS = {"CALM": "#4CAF50", "FOCUSED": "#2196F3",
                "DISTRACTED": "#FFB300", "STRESS": "#E53935"}

OUT_DIR = "figures"
RNG = np.random.default_rng(7)


# ---------------------------------------------------------------------------
# 1. Signal processing building blocks (used both on real and live data)
# ---------------------------------------------------------------------------
def design_eeg_filter(fs: int = FS_EEG):
    """Causal band-pass 0.5–45 Hz + mains notch, as second-order sections."""
    bp = signal.butter(4, [0.5, 45], btype="bandpass", fs=fs, output="sos")
    b, a = signal.iirnotch(MAINS_HZ, Q=30, fs=fs)
    return np.vstack([bp, signal.tf2sos(b, a)])


def design_ppg_filter(fs: int = FS_PPG):
    return signal.butter(3, [0.5, 8], btype="bandpass", fs=fs, output="sos")


class StreamingFilter:
    """Keeps filter state between chunks -> exactly what runs on the ESP32."""

    def __init__(self, sos, n_channels: int):
        self.sos = sos
        self.zi = np.stack([signal.sosfilt_zi(sos) * 0.0] * n_channels, axis=-1)

    def __call__(self, chunk: np.ndarray) -> np.ndarray:  # chunk: (n, ch)
        out, self.zi = signal.sosfilt(self.sos, chunk, axis=0, zi=self.zi)
        return out


def artifact_mask(eeg: np.ndarray, imu_mag: np.ndarray | None, fs: int,
                  thresh_uv: float = 80.0, imu_thresh: float = 0.15) -> np.ndarray:
    """True where a sample is contaminated (eye blink, jaw, head movement)."""
    bad = np.any(np.abs(eeg) > thresh_uv, axis=1)
    if imu_mag is not None:
        imu_up = np.repeat(imu_mag > imu_thresh, int(np.ceil(len(bad) / len(imu_mag))))[: len(bad)]
        bad |= imu_up
    pad = int(0.25 * fs)  # widen by 250 ms on each side
    return np.convolve(bad.astype(float), np.ones(2 * pad + 1), "same") > 0


# ---------------------------------------------------------------------------
# 1b. Signal Quality Index (SQI)
# ---------------------------------------------------------------------------
def _ramp(x, good, bad):
    """1 when x is at/better than `good`, 0 at/worse than `bad`, linear between."""
    return np.clip((bad - np.asarray(x, float)) / (bad - good), 0.0, 1.0)


def eeg_channel_sqi(raw: np.ndarray, filt: np.ndarray, fs: int = FS_EEG) -> dict:
    """Per-channel EEG quality on one window. raw/filt: (n, ch).

    * line  : mains hum in the RAW signal relative to EEG power. A loose or dry
              electrode has high impedance and picks up a lot of 60 Hz.
    * emg   : share of 30–45 Hz power -> jaw/forehead muscle tension.
    * alive : a flat line (disconnected / saturated amplifier) has ~0 variance.
    Returns the sub-scores and the channel score = their minimum."""
    f, p_raw = signal.welch(raw - raw.mean(axis=0), fs=fs, nperseg=fs, axis=0)
    eeg_pow = p_raw[(f >= 1) & (f <= 45)].sum(axis=0) + 1e-12
    line_ratio = p_raw[(f >= MAINS_HZ - 2) & (f <= MAINS_HZ + 2)].sum(axis=0) / eeg_pow
    f2, p = signal.welch(filt - filt.mean(axis=0), fs=fs, nperseg=fs, axis=0)
    emg_ratio = p[(f2 >= 30) & (f2 <= 45)].sum(axis=0) / (p[(f2 >= 1) & (f2 <= 45)].sum(axis=0) + 1e-12)
    q_line = _ramp(np.log10(line_ratio), np.log10(LINE_RATIO[0]), np.log10(LINE_RATIO[1]))
    q_emg = _ramp(emg_ratio, *EMG_RATIO)
    q_alive = _ramp(filt.std(axis=0), EEG_SD_UV[1], EEG_SD_UV[0])   # higher std = alive
    return {"line": q_line, "emg": q_emg, "alive": q_alive,
            "channel": np.minimum.reduce([q_line, q_emg, q_alive]),
            "line_ratio": line_ratio, "emg_ratio": emg_ratio}


def ppg_beat_quality(ppg_filt: np.ndarray, beat_times: np.ndarray, fs: int = FS_PPG) -> np.ndarray:
    """Correlation of every beat with the median pulse shape of the window
    (template matching, cf. Orphanidou 2015 / NeuroKit2 'templatematch').
    Clean beats on a real recording correlate > 0.9; motion and poor skin
    contact destroy the shape. Returns one value per beat (nan = no full beat)."""
    pre, post = int(0.25 * fs), int(0.5 * fs)
    idx = np.round(beat_times * fs).astype(int)
    corr = np.full(len(idx), np.nan)
    ok = (idx - pre >= 0) & (idx + post < len(ppg_filt))
    if ok.sum() < 3:
        return corr
    segs = np.array([ppg_filt[i - pre:i + post] for i in idx[ok]])
    segs = (segs - segs.mean(axis=1, keepdims=True)) / (segs.std(axis=1, keepdims=True) + 1e-9)
    tmpl = np.median(segs, axis=0)
    tmpl = (tmpl - tmpl.mean()) / (tmpl.std() + 1e-9)
    corr[ok] = segs @ tmpl / segs.shape[1]
    return corr


def ppg_sqi(corr: np.ndarray, min_beats: int = 5) -> float:
    """Window PPG quality = fraction of beats that look like a real pulse."""
    c = corr[~np.isnan(corr)]
    return float(np.mean(c >= BEAT_CORR_MIN)) if len(c) >= min_beats else 0.0


def band_powers(eeg: np.ndarray, mask: np.ndarray, fs: int = FS_EEG):
    """Welch PSD from 1-s clean sub-segments only (artifacts are skipped).

    Returns dict of relative band powers, the PSD and its frequency axis,
    or None if the window is too contaminated."""
    seg = fs
    hop = seg // 2
    win = signal.windows.hann(seg)
    psds = []
    for start in range(0, len(eeg) - seg + 1, hop):
        if mask[start:start + seg].any():
            continue
        x = eeg[start:start + seg] - eeg[start:start + seg].mean(axis=0)
        f, p = signal.periodogram(x, fs=fs, window=win, axis=0)
        psds.append(p.mean(axis=1))          # average the frontal channels
    if len(psds) < 3:                        # < 2 s of clean signal
        return None
    psd = np.mean(psds, axis=0)
    total = psd[(f >= 1) & (f <= 30)].sum()
    rel = {k: psd[(f >= lo) & (f < hi)].sum() / total for k, (lo, hi) in BANDS.items()}
    rel["tbr"] = rel["theta"] / rel["beta"]  # theta/beta ratio (attention index)
    return rel, f, psd


def detect_ppg_beats(ppg_filt: np.ndarray, fs: int = FS_PPG) -> np.ndarray:
    """Systolic peak detection -> beat times in seconds."""
    x = (ppg_filt - np.median(ppg_filt)) / (np.std(ppg_filt) + 1e-9)
    peaks, _ = signal.find_peaks(x, distance=int(0.33 * fs), prominence=0.5)
    peaks = peaks[(peaks > 0) & (peaks < len(x) - 1)]
    # parabolic interpolation -> sub-sample timing (at 64 Hz one sample = 15.6 ms,
    # too coarse for HRV without this step)
    y0, y1, y2 = x[peaks - 1], x[peaks], x[peaks + 1]
    denom = y0 - 2 * y1 + y2
    offset = np.where(np.abs(denom) > 1e-9, 0.5 * (y0 - y2) / denom, 0.0)
    return (peaks + np.clip(offset, -0.5, 0.5)) / fs


def clean_ibis(beat_times: np.ndarray) -> np.ndarray:
    """Inter-beat intervals with physiologically impossible / ectopic ones removed."""
    ibi = np.diff(beat_times)
    ok = (ibi > 0.33) & (ibi < 1.5)
    if ok.sum() > 3:
        med = np.median(ibi[ok])
        ok &= np.abs(ibi - med) < 0.25 * med
    return ibi[ok]


def hrv_features(ibi: np.ndarray):
    if len(ibi) < 10:
        return None
    rmssd = np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1000.0  # ms
    hr = 60.0 / np.mean(ibi)
    return {"hr": hr, "rmssd": rmssd}


# ---------------------------------------------------------------------------
# 2. Real-data check: PPG detector vs ECG on a real recording
# ---------------------------------------------------------------------------
def validate_on_real_ppg():
    import neurokit2 as nk

    print("\n[1] Real-data check: PPG vs ECG (NeuroKit2 resting 5-min sample)")
    df = nk.data("bio_resting_5min_100hz")
    fs_src = 100
    ppg = df["PPG"].to_numpy()
    ecg = df["ECG"].to_numpy()

    # our detector (resample to the headband's 64 Hz first)
    ppg64 = signal.resample_poly(ppg, FS_PPG, fs_src)
    ppg_f = signal.sosfiltfilt(design_ppg_filter(), ppg64)
    ppg_beats = detect_ppg_beats(ppg_f)

    # reference: ECG R-peaks (gold standard for heart timing)
    _, info = nk.ecg_peaks(nk.ecg_clean(ecg, sampling_rate=fs_src), sampling_rate=fs_src)
    ecg_beats = info["ECG_R_Peaks"] / fs_src

    # compare in 60-s windows sliding by 10 s
    rows = []
    dur = len(ecg) / fs_src
    for t0 in np.arange(0, dur - 60 + 1e-6, 10):
        sel_p = ppg_beats[(ppg_beats >= t0) & (ppg_beats < t0 + 60)]
        sel_e = ecg_beats[(ecg_beats >= t0) & (ecg_beats < t0 + 60)]
        fp, fe = hrv_features(clean_ibis(sel_p)), hrv_features(clean_ibis(sel_e))
        if fp and fe:
            rows.append((t0 + 60, fp["hr"], fe["hr"], fp["rmssd"], fe["rmssd"]))
    r = np.array(rows)
    hr_mae = np.mean(np.abs(r[:, 1] - r[:, 2]))
    rmssd_mae = np.mean(np.abs(r[:, 3] - r[:, 4]))
    whole_p = hrv_features(clean_ibis(ppg_beats))
    whole_e = hrv_features(clean_ibis(ecg_beats))
    print(f"    beats found  : PPG {len(ppg_beats)}  |  ECG {len(ecg_beats)}")
    print(f"    HR error     : {hr_mae:.2f} bpm (mean absolute)")
    print(f"    RMSSD (5 min): PPG {whole_p['rmssd']:.1f} ms vs ECG {whole_e['rmssd']:.1f} ms "
          f"(per-minute mean abs. error {rmssd_mae:.1f} ms)")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    t = np.arange(len(ppg_f)) / FS_PPG
    m = t < 10
    ax[0].plot(t[m], ppg_f[m], color="#7E57C2", lw=1.2, label="PPG (filtered)")
    pb = ppg_beats[ppg_beats < 10]
    ax[0].plot(pb, ppg_f[(pb * FS_PPG).astype(int)], "o", color="#E53935", label="detected beats")
    for eb in ecg_beats[ecg_beats < 10]:
        ax[0].axvline(eb, color="gray", lw=0.6, ls=":")
    ax[0].set(title="Beat detection on real PPG (dotted = ECG R-peaks)", xlabel="time (s)")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(r[:, 0], r[:, 2], "k-", label="ECG (reference)")
    ax[1].plot(r[:, 0], r[:, 1], "--", color="#7E57C2", label="our PPG")
    ax[1].set(title=f"Heart rate — mean error {hr_mae:.1f} bpm", xlabel="time (s)", ylabel="bpm")
    ax[1].legend(fontsize=8)
    ax[2].plot(r[:, 0], r[:, 4], "k-", label="ECG (reference)")
    ax[2].plot(r[:, 0], r[:, 3], "--", color="#7E57C2", label="our PPG")
    ax[2].set(title=f"HRV (RMSSD) — PPG {whole_p['rmssd']:.0f} ms vs ECG {whole_e['rmssd']:.0f} ms",
              xlabel="time (s)", ylabel="ms")
    ax[2].legend(fontsize=8)
    fig.suptitle("1 · Real-data check: our PPG pipeline vs ECG gold standard", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/1_real_ppg_vs_ecg.png", dpi=150)
    plt.close(fig)
    out = {"hr_mae_bpm": round(hr_mae, 2), "rmssd_mae_ms": round(rmssd_mae, 1),
           "rmssd_5min_ppg_ms": round(whole_p["rmssd"], 1),
           "rmssd_5min_ecg_ms": round(whole_e["rmssd"], 1)}
    out["sqi_test"] = validate_sqi_on_real_ppg(ppg64, ecg_beats, dur)
    return out


def validate_sqi_on_real_ppg(ppg64, ecg_beats, dur):
    """Does the SQI catch bad PPG, and does rejecting it make HR/HRV better?

    The NeuroKit2 recording is clean (resting), so we ADD realistic motion
    artifacts (slow 0.5–3 Hz swings, inside the PPG band, so the filter cannot
    remove them) on four 15-s stretches of the REAL signal. The ECG stays the
    untouched reference. Honest label: real PPG + synthetic artifacts."""
    rng = np.random.default_rng(3)
    fs = FS_PPG
    corrupted = ppg64.copy()
    art = [(40, 55), (110, 125), (180, 195), (250, 265)]
    sos_m = signal.butter(2, [0.5, 3.0], btype="bandpass", fs=fs, output="sos")
    for a, b in art:
        i, j = int(a * fs), int(b * fs)
        m = signal.sosfilt(sos_m, rng.standard_normal(j - i + 4 * fs))[4 * fs:]
        corrupted[i:j] += 3.0 * np.std(ppg64) * m / np.std(m) * signal.windows.tukey(j - i, 0.2)
    ppg_f = signal.sosfiltfilt(design_ppg_filter(), corrupted)
    beats = detect_ppg_beats(ppg_f)
    corr = ppg_beat_quality(ppg_f, beats)
    good = corr >= BEAT_CORR_MIN
    in_art = np.zeros(len(beats), bool)
    for a, b in art:
        in_art |= (beats >= a) & (beats < b)

    rows = []
    for t0 in np.arange(0, dur - 60 + 1e-6, 10):
        sel = (beats >= t0) & (beats < t0 + 60)
        se = ecg_beats[(ecg_beats >= t0) & (ecg_beats < t0 + 60)]
        fe = hrv_features(clean_ibis(se))
        f_raw = hrv_features(clean_ibis(beats[sel]))
        q = ppg_sqi(corr[sel])
        f_sqi = hrv_features(clean_ibis(beats[sel & good])) if q >= SQI_MIN else None
        if fe and f_raw:
            rows.append(dict(t=t0 + 60, sqi=q, hr_ecg=fe["hr"], rmssd_ecg=fe["rmssd"],
                             hr_raw=f_raw["hr"], rmssd_raw=f_raw["rmssd"],
                             hr_sqi=f_sqi["hr"] if f_sqi else np.nan,
                             rmssd_sqi=f_sqi["rmssd"] if f_sqi else np.nan))
    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    ok = ~np.isnan(R["hr_sqi"])
    res = {
        "note": "real NeuroKit2 PPG + synthetic motion artifacts on 4 x 15 s; ECG = reference",
        "beats_in_artifacts_flagged_bad": round(float(np.mean(~good[in_art])), 2),
        "clean_beats_wrongly_flagged_bad": round(float(np.mean(~good[~in_art])), 2),
        "hr_mae_without_sqi_bpm": round(float(np.mean(np.abs(R["hr_raw"] - R["hr_ecg"]))), 2),
        "hr_mae_with_sqi_bpm": round(float(np.mean(np.abs(R["hr_sqi"][ok] - R["hr_ecg"][ok]))), 2),
        "rmssd_mae_without_sqi_ms": round(float(np.mean(np.abs(R["rmssd_raw"] - R["rmssd_ecg"]))), 1),
        "rmssd_mae_with_sqi_ms": round(float(np.mean(np.abs(R["rmssd_sqi"][ok] - R["rmssd_ecg"][ok]))), 1),
        "windows_kept_with_sqi": f"{int(ok.sum())}/{len(ok)}",
    }
    print(f"    SQI test     : {res['beats_in_artifacts_flagged_bad']:.0%} of artifact beats flagged, "
          f"{res['clean_beats_wrongly_flagged_bad']:.0%} of clean beats wrongly flagged")
    print(f"                   HR error {res['hr_mae_without_sqi_bpm']} -> {res['hr_mae_with_sqi_bpm']} bpm, "
          f"RMSSD error {res['rmssd_mae_without_sqi_ms']} -> {res['rmssd_mae_with_sqi_ms']} ms")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1.3, 1.3, 0.8]})
    a0, b0 = art[1][0] - 6, art[1][1] + 6
    tt = np.arange(len(ppg_f)) / fs
    m = (tt >= a0) & (tt < b0)
    ax[0].plot(tt[m], ppg_f[m], color="#7E57C2", lw=1)
    sel = (beats >= a0) & (beats < b0)
    yb = ppg_f[np.round(beats[sel] * fs).astype(int)]
    ax[0].plot(beats[sel][good[sel]], yb[good[sel]], "o", color="#2E7D32", ms=5, label=f"clean beat (r ≥ {BEAT_CORR_MIN})")
    ax[0].plot(beats[sel][~good[sel]], yb[~good[sel]], "x", color="#E53935", ms=7, mew=2, label="rejected beat")
    ax[0].axvspan(*art[1], color="#E53935", alpha=0.08, label="added motion artifact")
    ax[0].set(title="Beat-level SQI: each beat vs the user's pulse template", xlabel="time (s)")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[1].plot(R["t"], R["hr_ecg"], "k-", lw=2, label="ECG (reference)")
    ax[1].plot(R["t"], R["hr_raw"], "--", color="#E53935", label=f"PPG, no SQI (err {res['hr_mae_without_sqi_bpm']} bpm)")
    ax[1].plot(R["t"], R["hr_sqi"], "-", color="#2E7D32", label=f"PPG + SQI (err {res['hr_mae_with_sqi_bpm']} bpm)")
    ax[1].set(title="Heart rate per 60-s window", xlabel="time (s)", ylabel="bpm")
    ax[1].legend(fontsize=8)
    lab = ["HR error\n(bpm)", "RMSSD error\n(ms)"]
    x = np.arange(2)
    ax[2].bar(x - 0.2, [res["hr_mae_without_sqi_bpm"], res["rmssd_mae_without_sqi_ms"]], 0.4,
              color="#E57373", label="no SQI")
    ax[2].bar(x + 0.2, [res["hr_mae_with_sqi_bpm"], res["rmssd_mae_with_sqi_ms"]], 0.4,
              color="#66BB6A", label="with SQI")
    ax[2].set_xticks(x, lab); ax[2].set_title("Error vs ECG"); ax[2].legend(fontsize=8)
    fig.suptitle("6 · Signal quality index on REAL PPG (with added motion artifacts)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/6_sqi_real_ppg.png", dpi=150)
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 3. Virtual user: a brain + heart that react to the headband's interventions
# ---------------------------------------------------------------------------
class Oscillator:
    """Continuous narrow-band EEG rhythm (filtered noise, state kept across chunks)."""

    def __init__(self, lo, hi, n_ch):
        self.sos = signal.butter(2, [lo, hi], btype="bandpass", fs=FS_EEG, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2, n_ch))
        test = signal.sosfilt(self.sos, RNG.standard_normal(FS_EEG * 60))
        self.gain = 1.0 / np.std(test[FS_EEG:])

    def __call__(self, n, n_ch):
        y, self.zi = signal.sosfilt(self.sos, RNG.standard_normal((n, n_ch)), axis=0, zi=self.zi)
        return y * self.gain


@dataclass
class VirtualUser:
    """Latent states in [0,1]: stress, focus, wander (mind-wandering), fatigue."""
    stress: float = 0.0
    focus: float = 0.0
    wander: float = 0.0
    fatigue: float = 0.0
    # how well each calming variant works for THIS person (unknown to the device)
    response: dict = field(default_factory=lambda: {"breath_haptic": 0.40,
                                                    "breath_haptic_audio": 0.85})
    nudge_until: float = -1.0

    def step(self, t, drive, intervention, dt=STEP_S):
        # stress: rises with the stressor, an active calming intervention lowers it
        target = drive["stress"]
        tau = 45.0 if target > self.stress else 200.0
        if intervention in self.response:
            target *= 1.0 - self.response[intervention]
            tau = 40.0
        if intervention == "recovery":
            target, tau = 0.0, 40.0
        self.stress += (target - self.stress) * (1 - np.exp(-dt / tau))

        self.focus += (drive["focus"] * (1 - 0.6 * self.stress) - self.focus) * (1 - np.exp(-dt / 20))
        w_target = drive["wander"] * (0.15 if t < self.nudge_until else 1.0)
        self.wander += (w_target - self.wander) * (1 - np.exp(-dt / 15))
        if intervention == "focus_nudge":
            self.nudge_until = t + 50.0     # a nudge brings attention back for ~50 s

        # mental fatigue accumulates with studying and stress, Recovery clears it
        if intervention == "recovery":
            self.fatigue *= np.exp(-dt / 460.0)
        else:
            self.fatigue = min(1.0, self.fatigue + dt * (0.0004 * self.focus + 0.0015 * self.stress))

    def physiology(self):
        s, f, w, F = self.stress, self.focus, self.wander, self.fatigue
        return {
            "alpha_uv": 11.0 * (1 - 0.55 * s) * (1 - 0.20 * f) * (1 - 0.25 * F) * (1 + 0.3 * w),
            "beta_uv": 3.0 * (1 + 1.4 * s) * (1 + 0.35 * f) * (1 - 0.45 * w),
            "theta_uv": 4.5 * (1 + 1.1 * w) * (1 + 0.35 * F),
            "hr": 70 + 24 * s + 2 * f + 1 * F,
            "rmssd_ms": 52 * (1 - 0.60 * s) * (1 - 0.20 * F),
        }


def scenario_drive(t):
    """A study session: calibration -> study -> mind-wandering -> two hard
    exam questions (stress) -> user ends the session at 26:00."""
    m = t / 60
    d = {"stress": 0.0, "focus": 0.0, "wander": 0.0, "studying": False}
    if 3 <= m < 26:
        d["focus"], d["studying"] = 0.8, True
    if 7 <= m < 9.5:
        d["wander"], d["focus"] = 0.9, 0.2
    if 12 <= m < 15.5 or 18 <= m < 21.5:
        d["stress"] = 0.9
    d["session_end"] = m >= 26
    return d


class SignalGenerator:
    """Writes 2-s chunks of EEG (AF7, AF8), PPG and IMU for the virtual user."""

    def __init__(self, max_s):
        n = int(max_s * FS_EEG)
        self.osc = {b: Oscillator(lo, hi, 2) for b, (lo, hi) in
                    {"theta": (4.5, 7.5), "alpha": (8.5, 12), "beta": (15, 26)}.items()}
        self.bg_zi = np.zeros((1, 2))
        # artifacts are independent of the user's state -> precompute
        self.blink = np.zeros(n)
        t_blink = np.cumsum(RNG.exponential(4.0, size=int(max_s / 2)))
        tt = np.arange(-0.4, 0.4, 1 / FS_EEG)
        shape = np.exp(-0.5 * (tt / 0.09) ** 2)
        for tb in t_blink[t_blink < max_s - 1]:
            i = int(tb * FS_EEG)
            self.blink[i:i + len(tt)] += RNG.uniform(120, 220) * shape
        self.motion_events = [(sec, RNG.uniform(1.5, 3.5)) for sec in
                              sorted(RNG.uniform(200, max_s - 30, size=6))]
        # the headband slips during the study session: the AF8 electrode loses
        # contact (high impedance -> mains hum, noise, drift) and the PPG sensor
        # lifts off the skin (weak pulse, ambient-light noise). AF7 stays fine.
        self.slip = (24.0 * 60, 25.5 * 60)
        self.slip_rng = np.random.default_rng(11)   # keeps the rest of the run unchanged
        self.ppg = np.zeros(int(max_s * FS_PPG) + FS_PPG * 2)
        self.next_beat = 0.5
        self.prev_ibi = 60 / 70

    def _moving(self, t0, t1):
        return [(s, d) for s, d in self.motion_events if s < t1 and s + d > t0]

    def chunk(self, t0, phys):
        n = int(STEP_S * FS_EEG)
        i0 = int(t0 * FS_EEG)
        bg_white = RNG.standard_normal((n, 2))
        bg, self.bg_zi = signal.lfilter([1.0], [1, -0.96], bg_white, axis=0, zi=self.bg_zi)
        eeg = 1.6 * bg + 2.0 * RNG.standard_normal((n, 2))
        for b in ("theta", "alpha", "beta"):
            eeg += phys[f"{b}_uv"] * self.osc[b](n, 2)
        eeg += self.blink[i0:i0 + n, None] * np.array([1.0, 0.9])
        eeg += 8 * np.sin(2 * np.pi * MAINS_HZ * (np.arange(n) / FS_EEG + t0))[:, None]  # mains hum
        slip = self.slip[0] <= t0 < self.slip[1]
        if slip:
            tt = np.arange(n) / FS_EEG + t0
            eeg[:, 1] += (120 * np.sin(2 * np.pi * MAINS_HZ * tt)
                          + 14 * self.slip_rng.standard_normal(n)
                          + 40 * np.sin(2 * np.pi * 0.3 * tt))

        n_imu = int(STEP_S * FS_IMU)
        imu = 0.02 * RNG.standard_normal(n_imu)
        for s, d in self._moving(t0, t0 + STEP_S):
            a, b = max(s, t0), min(s + d, t0 + STEP_S)
            ia, ib = int((a - t0) * FS_EEG), int((b - t0) * FS_EEG)
            eeg[ia:ib] += 90 * RNG.standard_normal((ib - ia, 2)) + 150
            ja, jb = int((a - t0) * FS_IMU), int((b - t0) * FS_IMU)
            imu[ja:jb] += 0.3 + 0.4 * np.abs(RNG.standard_normal(jb - ja))

        # PPG: schedule beats with the current HR and HRV
        mean_ibi = 60.0 / phys["hr"]
        sd = phys["rmssd_ms"] / 1000 / np.sqrt(2)
        tp = np.arange(-0.2, 0.9, 1 / FS_PPG)
        pulse = np.exp(-0.5 * ((tp - 0.15) / 0.07) ** 2) + 0.35 * np.exp(-0.5 * ((tp - 0.42) / 0.10) ** 2)
        while self.next_beat < t0 + STEP_S:
            j = int(self.next_beat * FS_PPG)
            self.ppg[j:j + len(tp)] += pulse[: len(self.ppg[j:j + len(tp)])]
            ibi = mean_ibi + sd * RNG.standard_normal() + 0.02 * np.sin(2 * np.pi * 0.25 * self.next_beat)
            self.next_beat += float(np.clip(ibi, 0.35, 1.4))
        k0, k1 = int(t0 * FS_PPG), int((t0 + STEP_S) * FS_PPG)
        ppg = self.ppg[k0:k1] + 0.05 * RNG.standard_normal(k1 - k0) + 0.3 * np.sin(2 * np.pi * 0.1 * np.arange(k0, k1) / FS_PPG)
        if slip:
            ppg = 0.15 * ppg + 0.35 * self.slip_rng.standard_normal(k1 - k0)
        for s, d in self._moving(t0, t0 + STEP_S):
            a, b = int((max(s, t0) - t0) * FS_PPG), int((min(s + d, t0 + STEP_S) - t0) * FS_PPG)
            ppg[a:b] += 1.5 * RNG.standard_normal(b - a)
        return eeg, ppg, imu


# ---------------------------------------------------------------------------
# 4. The headband's real-time brain: baseline, state engine, closed loop
# ---------------------------------------------------------------------------
class Baseline:
    def __init__(self):
        self.vals = {k: [] for k in ("alpha", "beta", "theta", "tbr", "hr", "rmssd")}
        self.mu, self.sd = {}, {}

    def add(self, feat):
        for k in self.vals:
            if feat.get(k) is not None:
                self.vals[k].append(feat[k])

    def finalize(self):
        for k, v in self.vals.items():
            v = np.array(v)
            self.mu[k] = float(np.median(v))
            self.sd[k] = float(1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9)  # robust SD
        # floors: a very steady calibration must not make the device hypersensitive
        for k in ("alpha", "beta", "theta", "tbr"):
            self.sd[k] = max(self.sd[k], 0.12 * abs(self.mu[k]))
        self.sd["hr"] = max(self.sd["hr"], 4.0)
        self.sd["rmssd"] = max(self.sd["rmssd"], 0.15 * self.mu["rmssd"])

    def z(self, feat):
        return {k: (feat[k] - self.mu[k]) / self.sd[k] for k in self.mu if feat.get(k) is not None}


def classify(z):
    """Rule-based fusion of EEG + HRV (personal z-scores).
    stress  = high beta + low alpha + high HR + low HRV  (needs BOTH brain and heart)
    distracted = high theta/beta ratio"""
    eeg_stress = 0.5 * (z["beta"] - z["alpha"])
    heart_stress = 0.5 * (z.get("hr", 0) - z.get("rmssd", 0))
    stress_score = 0.5 * eeg_stress + 0.5 * heart_stress
    if stress_score > 2.0 and eeg_stress > 1.0 and heart_stress > 1.5:
        return "STRESS", stress_score
    if z["tbr"] > 2.0:
        return "DISTRACTED", stress_score
    if z["beta"] > 0.8 and z["tbr"] < 0.5:
        return "FOCUSED", stress_score
    return "CALM", stress_score


class InterventionLearner:
    """Learns which calming variant works best for this user.
    Reward = how fast the stress score drops (per minute) after starting."""

    def __init__(self, arms=("breath_haptic", "breath_haptic_audio"), eps=0.1):
        self.arms, self.eps = list(arms), eps
        self.n = {a: 0 for a in arms}
        self.value = {a: 0.0 for a in arms}

    def choose(self):
        untried = [a for a in self.arms if self.n[a] == 0]
        if untried:
            return untried[0]
        if RNG.random() < self.eps:
            return RNG.choice(self.arms)
        return max(self.arms, key=lambda a: self.value[a])

    def update(self, arm, reward):
        self.n[arm] += 1
        self.value[arm] += (reward - self.value[arm]) / self.n[arm]


def send_to_device(t, cmd, quiet=False, **kw):
    """In the real prototype this is a BLE write to the ESP32
    (haptic driver DRV2605L, WS2812 LED, bone-conduction audio)."""
    msg = {"t": round(t, 1), "cmd": cmd, **kw}
    if not quiet:
        print("    -> device", json.dumps(msg))
    return msg


def run_closed_loop(max_s=36 * 60, use_sqi=True, verbose=True):
    global RNG
    RNG = np.random.default_rng(7)      # identical virtual session for every run
    if verbose:
        print(f"\n[2] Closed-loop session with a virtual user (36 min max, SQI {'on' if use_sqi else 'OFF'})")
    user, gen = VirtualUser(), SignalGenerator(max_s + 10)
    eeg_filt = StreamingFilter(design_eeg_filter(), 2)
    ppg_filt = StreamingFilter(design_ppg_filter(), 1)
    n_max = int(max_s * FS_EEG)
    EEG = np.zeros((n_max, 2)); EEGr = np.zeros((n_max, 2))
    PPG = np.zeros(int(max_s * FS_PPG)); IMU = np.zeros(int(max_s * FS_IMU))
    base, learner = Baseline(), InterventionLearner()

    log, commands, episodes = [], [], []
    mode, mode_start, active_arm, ep_start_score = "MONITOR", 0.0, None, None
    streak, last_state, last_nudge, ema, measured = 0, "CALM", -999.0, {}, False
    recovery_len, recovery_checks = 300.0, []
    low_since, fit_alert = None, False
    psd_by_state = {s: [] for s in STATE_NAMES}

    t = 0.0
    while t < max_s:
        drive = scenario_drive(t)
        intervention = {"CALM_SESSION": active_arm, "RECOVERY": "recovery"}.get(mode)
        user.step(t, drive, intervention)
        eeg_raw, ppg_raw, imu = gen.chunk(t, user.physiology())

        i0, i1 = int(t * FS_EEG), int((t + STEP_S) * FS_EEG)
        EEGr[i0:i1] = eeg_raw
        EEG[i0:i1] = eeg_filt(eeg_raw)
        k0, k1 = int(t * FS_PPG), int((t + STEP_S) * FS_PPG)
        PPG[k0:k1] = ppg_filt(ppg_raw[:, None])[:, 0]
        m0 = int(t * FS_IMU); IMU[m0:m0 + len(imu)] = imu
        t += STEP_S
        if t < WIN_S + 2:
            continue

        # ---- features on the latest window ---------------------------------
        w0 = int((t - WIN_S) * FS_EEG)
        win = EEG[w0:int(t * FS_EEG)]
        imu_w = IMU[int((t - WIN_S) * FS_IMU):int(t * FS_IMU)]

        # ---- signal quality: EEG channels -----------------------------------
        cq = eeg_channel_sqi(EEGr[w0:int(t * FS_EEG)], win)
        chans = np.where(cq["channel"] >= SQI_MIN)[0] if use_sqi else np.arange(2)
        if len(chans):
            mask = artifact_mask(win[:, chans], imu_w, FS_EEG)
            bp = band_powers(win[:, chans], mask)
            eeg_q = float((1.0 - mask.mean()) * cq["channel"][chans].max())
        else:                                    # both electrodes unusable
            mask, bp, eeg_q = np.ones(len(win), bool), None, 0.0

        h0 = max(0, int((t - HRV_WIN_S) * FS_PPG))
        ppg_w = PPG[h0:int(t * FS_PPG)]
        imu_h = IMU[max(0, int((t - HRV_WIN_S) * FS_IMU)):int(t * FS_IMU)]
        beats = detect_ppg_beats(ppg_w) + h0 / FS_PPG
        # drop beats that fall in movement periods
        moving_t = np.where(imu_h > 0.15)[0] / FS_IMU + max(0, t - HRV_WIN_S)
        if len(moving_t):
            beats = beats[np.min(np.abs(beats[:, None] - moving_t[None, :]), axis=1) > 1.0]

        # ---- signal quality: PPG beats --------------------------------------
        corr = ppg_beat_quality(ppg_w, beats - h0 / FS_PPG)
        recent = beats > t - 10.0
        ppg_q = ppg_sqi(corr[recent])            # last 10 s -> reacts quickly
        ppg_q60 = ppg_sqi(corr)                  # whole HRV window
        if use_sqi:
            beats = beats[corr >= BEAT_CORR_MIN]  # beat-level rejection
            hrv = hrv_features(clean_ibis(beats)) if t > 30 and ppg_q60 >= SQI_MIN else None
        else:
            hrv = hrv_features(clean_ibis(beats)) if t > 30 else None
        sqi = min(eeg_q, ppg_q)

        row = {"t": t, "truth": truth_state(user), "artifact_frac": float(mask.mean()),
               "stress_lat": user.stress, "fatigue_lat": user.fatigue, "mode": mode,
               "sqi": sqi, "sqi_eeg": eeg_q, "sqi_ppg": ppg_q,
               "sqi_af7": float(cq["channel"][0]), "sqi_af8": float(cq["channel"][1]),
               "channels_used": int(len(chans))}

        # ---- tell the user when the band sits badly --------------------------
        if use_sqi:
            if sqi < SQI_MIN:
                low_since = t if low_since is None else low_since
                if not fit_alert and t - low_since >= CHECK_FIT_AFTER_S:
                    fit_alert = True
                    bad = [n for n, q in (("AF7", cq["channel"][0]), ("AF8", cq["channel"][1]))
                           if q < SQI_MIN] + (["PPG"] if ppg_q < SQI_MIN else [])
                    commands.append(send_to_device(t, "check_fit", led="amber", haptic="double_pulse",
                                                   sensors=bad, quiet=not verbose))
            elif sqi >= SQI_CALIB_MIN:
                if fit_alert:
                    commands.append(send_to_device(t, "fit_ok", led="off", quiet=not verbose))
                low_since, fit_alert = None, False

        if bp is None or (use_sqi and eeg_q < SQI_MIN):
            row.update(state=last_state, valid=False)
            log.append(row)
            continue
        rel, f_ax, psd = bp
        feat = {**{k: rel[k] for k in ("alpha", "beta", "theta", "tbr")},
                **(hrv or {"hr": None, "rmssd": None})}
        # light smoothing (~10 s) so a single noisy window cannot flip the state
        for k, v in feat.items():
            if v is not None:
                ema[k] = v if ema.get(k) is None else 0.7 * ema[k] + 0.3 * v
                feat[k] = ema[k]
        row.update(feat, valid=True)

        # ---- 3-min calibration ---------------------------------------------
        if not base.mu and t > CALIB_S:
            base.finalize()
            if verbose:
                print(f"    calibration done: baseline alpha={base.mu['alpha']:.2f} "
                      f"beta={base.mu['beta']:.2f} HR={base.mu['hr']:.0f} RMSSD={base.mu['rmssd']:.0f} ms")
            commands.append(send_to_device(t, "calibration_done", quiet=not verbose, led="soft_white"))
        if t <= CALIB_S:
            if t > 40 and (not use_sqi or sqi >= SQI_CALIB_MIN):
                base.add(feat)
            row["state"] = "CALIB"
            log.append(row)
            continue

        z = base.z(feat)
        raw_state, score = classify(z)
        streak = streak + 1 if raw_state == last_state else 1
        last_state = raw_state
        state = raw_state if streak >= 3 else (log[-1].get("state", "CALM") if log else "CALM")
        if state == "CALIB":
            state = raw_state
        row.update(state=state, raw=raw_state, stress_score=score, z_rmssd=z.get("rmssd"), z_alpha=z["alpha"])
        psd_by_state[row["truth"]].append(psd)

        # ---- closed loop -----------------------------------------------------
        if mode == "MONITOR":
            if drive["session_end"]:
                mode, mode_start = "RECOVERY", t
                commands.append(send_to_device(t, "recovery_start", quiet=not verbose, haptic="breath_6bpm",
                                               led="dim_purple", audio="calm_soundscape"))
            elif state == "STRESS" and raw_state == "STRESS":
                active_arm = learner.choose()
                mode, mode_start = "CALM_SESSION", t
                measured = False
                ep_start_score = np.mean([r.get("stress_score", score) for r in log[-5:]] + [score])
                commands.append(send_to_device(t, "calm_start", quiet=not verbose, variant=active_arm,
                                               haptic="breath_6bpm", audio="audio" in active_arm))
            elif (state == "DISTRACTED" and drive["studying"] and t - last_nudge > 60):
                last_nudge = t
                user.step(t, drive, "focus_nudge", dt=0.0)
                commands.append(send_to_device(t, "focus_nudge", quiet=not verbose, haptic="single_soft_pulse"))
        elif mode == "CALM_SESSION":
            elapsed = t - mode_start
            # measure the effect of THIS intervention at a fixed horizon (90 s)
            if elapsed >= 90 and not measured:
                measured = True
                after = np.mean([r["stress_score"] for r in log[-10:] if "stress_score" in r] + [score])
                reward = (ep_start_score - after) / 1.5          # z-units per minute
                # only learn from episodes we could actually measure
                ep_rows = [r for r in log if r["t"] >= mode_start] + [row]
                low_frac = float(np.mean([r["sqi"] < SQI_MIN for r in ep_rows]))
                learned = not use_sqi or low_frac <= 0.3
                if learned:
                    learner.update(active_arm, reward)
                episodes.append({"start": mode_start, "arm": active_arm,
                                 "score_before": round(float(ep_start_score), 2),
                                 "score_after_90s": round(float(after), 2),
                                 "reward_per_min": round(float(reward), 2),
                                 "low_sqi_fraction": round(low_frac, 2), "learned": learned})
            calm_for = sum(1 for r in log[-15:] if r.get("raw") != "STRESS") == 15
            if elapsed >= 90 and (calm_for or elapsed >= 240):
                episodes[-1]["end"] = t
                commands.append(send_to_device(t, "calm_end", quiet=not verbose, variant=active_arm,
                                               learned_value=round(learner.value[active_arm], 2)))
                mode = "MONITOR"
        elif mode == "RECOVERY":
            elapsed = t - mode_start
            if elapsed >= recovery_len:
                last = [r for r in log[-30:] if r.get("valid") and "stress_score" in r]
                z_r = np.median([r["z_rmssd"] for r in last if r.get("z_rmssd") is not None])
                z_a = np.median([r["z_alpha"] for r in last])
                s_s = np.median([r["stress_score"] for r in last])
                ok = (z_r > -1.0) and (z_a > -0.8) and (s_s < 0.5)
                recovery_checks.append({"t": t, "z_rmssd": round(float(z_r), 2),
                                        "z_alpha": round(float(z_a), 2),
                                        "stress_score": round(float(s_s), 2), "recovered": bool(ok)})
                if ok or recovery_len >= 600:
                    commands.append(send_to_device(t, "recovery_end", quiet=not verbose, recovered=bool(ok),
                                                   minutes=round(elapsed / 60, 1)))
                    log.append(row)
                    break
                recovery_len += 120
                commands.append(send_to_device(t, "recovery_extend", quiet=not verbose, extra_min=2,
                                               reason="HRV/EEG not yet at baseline"))
        log.append(row)

    end = int(t * FS_EEG)
    return dict(log=log, commands=commands, episodes=episodes, learner=learner,
                recovery_checks=recovery_checks, base=base, psd_by_state=psd_by_state,
                f_ax=f_ax, EEG=EEG[:end], EEGr=EEGr[:end], IMU=IMU[:int(t * FS_IMU)])


def truth_state(u: VirtualUser):
    if u.stress > 0.35:
        return "STRESS"
    if u.wander > 0.5:
        return "DISTRACTED"
    if u.focus > 0.5:
        return "FOCUSED"
    return "CALM"


# ---------------------------------------------------------------------------
# 5. Figures & report
# ---------------------------------------------------------------------------
def fig_cleaning(res):
    EEGr, EEG, IMU = res["EEGr"], res["EEG"], res["IMU"]
    # pick a 12-s stretch that contains a movement and blinks
    moving = np.where(IMU[200 * FS_IMU:] > 0.15)[0]
    t_mid = (200 + moving[0] / FS_IMU - 7) if len(moving) else 200
    a, b = int(t_mid * FS_EEG), int((t_mid + 12) * FS_EEG)
    tt = np.arange(a, b) / FS_EEG
    imu_seg = IMU[int(t_mid * FS_IMU):int((t_mid + 12) * FS_IMU)]
    mask = artifact_mask(EEG[a:b], imu_seg, FS_EEG)

    fig, ax = plt.subplots(3, 1, figsize=(14, 7.5), sharex=True)
    ax[0].plot(tt, EEGr[a:b, 0], color="gray", lw=0.7)
    ax[0].set(title="Raw frontal EEG (AF7): drift + 60 Hz hum + blinks + head movement", ylabel="µV")
    ax[1].plot(tt, EEG[a:b, 0], color="#1565C0", lw=0.7)
    ax[1].fill_between(tt, -250, 250, where=mask, color="#E53935", alpha=0.15, label="rejected (blink / motion)")
    ax[1].set(title="After band-pass 0.5–45 Hz + 60 Hz notch; red = segments excluded from analysis",
              ylabel="µV", ylim=(-250, 250))
    ax[1].legend(loc="upper right", fontsize=8)
    ax[2].plot(np.arange(len(imu_seg)) / FS_IMU + t_mid, imu_seg, color="#6D4C41")
    ax[2].axhline(0.15, color="k", ls="--", lw=0.8)
    ax[2].set(title="IMU (accelerometer) — tells real brain activity apart from movement",
              ylabel="g", xlabel="session time (s)")
    fig.suptitle("2 · Signal cleaning pipeline", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/2_signal_cleaning.png", dpi=150)
    plt.close(fig)


def fig_spectra(res):
    f = res["f_ax"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for s in STATE_NAMES:
        P = res["psd_by_state"][s]
        if len(P) > 5:
            m = np.median(P, axis=0)
            sel = (f >= 1) & (f <= 40)
            ax.semilogy(f[sel], m[sel], lw=2, color=STATE_COLORS[s], label=f"{s} (n={len(P)} windows)")
    for name, (lo, hi) in BANDS.items():
        if name != "delta":
            ax.axvspan(lo, hi, color="gray", alpha=0.06)
            ax.text((lo + hi) / 2, ax.get_ylim()[1] * 0.6, name, ha="center", fontsize=9, color="gray")
    ax.set(xlabel="frequency (Hz)", ylabel="power (µV²/Hz)",
           title="3 · EEG spectrum per mental state (stress: alpha ↓ beta ↑, distraction: theta ↑)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/3_spectra_by_state.png", dpi=150)
    plt.close(fig)


def fig_timeline(res):
    log = [r for r in res["log"] if r.get("state") not in (None,)]
    t = np.array([r["t"] for r in log]) / 60
    fig, ax = plt.subplots(6, 1, figsize=(15, 14), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1, 1.0, 1.4, 1.4, 1.4]})

    def band(axis, key, title):
        for i, r in enumerate(log[:-1]):
            s = r[key]
            if s in STATE_COLORS:
                axis.axvspan(t[i], t[i + 1], color=STATE_COLORS[s], lw=0)
            elif s == "CALIB":
                axis.axvspan(t[i], t[i + 1], color="#BDBDBD", lw=0)
        axis.set_yticks([]); axis.set_ylabel(title, rotation=0, ha="right", va="center")

    band(ax[0], "truth", "true state\n(virtual user)")
    band(ax[1], "state", "detected by\nheadband")
    ax[0].legend(handles=[Patch(color=c, label=s) for s, c in STATE_COLORS.items()]
                 + [Patch(color="#BDBDBD", label="CALIBRATION")],
                 ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=9)

    def series(key):
        return np.array([r.get(key) if r.get(key) is not None else np.nan for r in log], dtype=float)

    q = series("sqi")
    ax[2].plot(t, series("sqi_af8"), color="#90A4AE", lw=0.8, label="AF8 electrode")
    ax[2].plot(t, series("sqi_ppg"), color="#7E57C2", lw=1.0, label="PPG")
    ax[2].plot(t, q, color="k", lw=1.2, label="overall SQI")
    ax[2].fill_between(t, 0, 1, where=q < SQI_MIN, color="#E53935", alpha=0.12, lw=0,
                       label="SQI < 0.5: no decision")
    ax[2].axhline(SQI_MIN, color="#E53935", ls="--", lw=0.8)
    ax[2].set(ylim=(-0.05, 1.1), ylabel="signal\nquality")
    ax[2].legend(loc="lower left", fontsize=7, ncol=4)

    ax[3].plot(t, series("alpha"), color="#43A047", label="alpha (relative)")
    ax[3].plot(t, series("beta"), color="#E53935", label="beta (relative)")
    ax2b = ax[3].twinx()
    ax2b.plot(t, series("tbr"), color="#FFB300", alpha=0.8, label="theta/beta")
    ax2b.set_ylabel("theta/beta")
    ax[3].set_ylabel("relative power")
    ax[3].legend(loc="upper left", fontsize=8); ax2b.legend(loc="upper right", fontsize=8)

    ax[4].plot(t, series("hr"), color="#C62828", label="heart rate (bpm)")
    ax3b = ax[4].twinx()
    ax3b.plot(t, series("rmssd"), color="#6A1B9A", label="HRV RMSSD (ms)")
    ax[4].set_ylabel("bpm"); ax3b.set_ylabel("ms")
    ax[4].legend(loc="upper left", fontsize=8); ax3b.legend(loc="upper right", fontsize=8)

    ax[5].plot(t, series("stress_score"), color="k", label="fused stress score (EEG + HRV)")
    ax[5].plot(t, series("fatigue_lat") * 3, color="#8D6E63", ls=":", label="hidden mental fatigue (×3)")
    ax[5].axhline(1.5, color="#E53935", ls="--", lw=0.8)
    ax[5].set_ylabel("z-score"); ax[5].set_xlabel("session time (minutes)")

    for c in res["commands"]:
        x = c["t"] / 60
        lbl = {"calm_start": "Calm ▶", "calm_end": "■", "focus_nudge": "nudge",
               "recovery_start": "Recovery ▶", "recovery_extend": "+2 min", "recovery_end": "done ✓",
               "calibration_done": "baseline ✓", "check_fit": "adjust band!",
               "fit_ok": "fit ok"}.get(c["cmd"], c["cmd"])
        col = {"calm_start": "#2E7D32", "focus_nudge": "#F57F17", "recovery_start": "#6A1B9A",
               "recovery_extend": "#6A1B9A", "recovery_end": "#6A1B9A",
               "check_fit": "#E65100", "fit_ok": "#E65100"}.get(c["cmd"], "gray")
        ax[5].axvline(x, color=col, lw=1, alpha=0.7)
        txt = lbl + (f"\n{c['variant'].replace('breath_', '')}" if "variant" in c and c["cmd"] == "calm_start" else "")
        ax[5].text(x, ax[5].get_ylim()[1] * 0.95, txt, rotation=90, va="top", ha="right", fontsize=7, color=col)
    ax[5].legend(loc="lower left", fontsize=8)
    fig.suptitle("4 · Closed loop in action: measure → intervene → measure the result → adapt",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/4_closed_loop_timeline.png", dpi=150)
    plt.close(fig)


def fig_learning(res):
    ep, rc = res["episodes"], res["recovery_checks"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    if ep:
        names = [f"episode {i + 1}\n{e['arm'].replace('breath_', '')}" for i, e in enumerate(ep)]
        vals = [e["reward_per_min"] for e in ep]
        cols = ["#90CAF9" if "audio" not in e["arm"] else "#1565C0" for e in ep]
        ax[0].bar(names, vals, color=cols)
        ax[0].set(ylabel="stress drop per minute (z)",
                  title="Personalisation: which calming variant works for THIS user")
        best = max(res["learner"].value, key=res["learner"].value.get)
        ax[0].text(0.02, 0.95, f"learned best: {best.replace('breath_', '')}", transform=ax[0].transAxes,
                   va="top", fontsize=10, fontweight="bold")
    if rc:
        x = [f"check @ {c['t'] / 60:.0f} min" for c in rc]
        ax[1].plot(x, [c["z_rmssd"] for c in rc], "o-", color="#6A1B9A", label="HRV vs baseline (z)")
        ax[1].plot(x, [c["z_alpha"] for c in rc], "s-", color="#43A047", label="alpha vs baseline (z)")
        ax[1].axhline(-0.8, color="k", ls="--", lw=0.8, label="'back to normal' threshold (alpha)")
        for xi, c in zip(x, rc):
            ax[1].annotate("recovered ✓" if c["recovered"] else "not yet → +2 min",
                           (xi, max(c["z_rmssd"], c["z_alpha"])), textcoords="offset points",
                           xytext=(0, 10), ha="center", fontsize=9)
        ax[1].set(title="Recovery mode checks itself before ending", ylabel="z-score")
        ax[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("5 · What makes the loop 'closed'", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/5_personalisation_and_recovery.png", dpi=150)
    plt.close(fig)


def fig_sqi_ablation(res, res_off):
    """Same virtual session, same headband slip — with and without SQI."""
    a, b = 22.5, 27.0
    fig, ax = plt.subplots(3, 1, figsize=(14, 7), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1, 1.6]})
    for axis, r, name in ((ax[0], res_off, "without SQI"), (ax[1], res, "with SQI")):
        log = [x for x in r["log"] if a * 60 <= x["t"] <= b * 60]
        tt = np.array([x["t"] for x in log]) / 60
        for i, x in enumerate(log[:-1]):
            if x.get("state") in STATE_COLORS:
                axis.axvspan(tt[i], tt[i + 1], color=STATE_COLORS[x["state"]], lw=0)
        for c in r["commands"]:
            if a * 60 <= c["t"] <= b * 60 and c["cmd"] in ("calm_start", "check_fit", "focus_nudge"):
                axis.axvline(c["t"] / 60, color="k", lw=1.5)
                axis.text(c["t"] / 60, {"calm_start": 0.5, "check_fit": 0.2, "focus_nudge": 0.8}[c["cmd"]],
                          {"calm_start": " Calm ▶ (false)", "check_fit": " adjust band!",
                                             "focus_nudge": " nudge"}[c["cmd"]], fontsize=8, va="center",
                          transform=axis.get_xaxis_transform(), fontweight="bold")
        axis.set_yticks([]); axis.set_ylabel(f"detected\n{name}", rotation=0, ha="right", va="center")
    ax[0].legend(handles=[Patch(color=c, label=s) for s, c in STATE_COLORS.items()],
                 ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=9)
    for r, col, name in ((res_off, "#E53935", "heart rate without SQI"), (res, "#2E7D32", "heart rate with SQI")):
        log = [x for x in r["log"] if a * 60 <= x["t"] <= b * 60]
        ax[2].plot([x["t"] / 60 for x in log], [x.get("hr") if x.get("hr") is not None else np.nan for x in log],
                   color=col, lw=2, label=name)
    for axis in ax:
        axis.axvspan(24.0, 25.5, color="gray", alpha=0.12, lw=0)
    ax[2].text(24.75, ax[2].get_ylim()[1] * 0.97, "headband slipped\n(AF8 + PPG lose contact;\ntrue state: FOCUSED)",
               ha="center", va="top", fontsize=8)
    ax[2].set(ylabel="bpm", xlabel="session time (minutes)")
    ax[2].legend(fontsize=8, loc="upper left")
    fig.suptitle("7 · Why the SQI matters: same session, same slip", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/7_sqi_with_vs_without.png", dpi=150)
    plt.close(fig)


def slip_report(res):
    sl = [x for x in res["log"] if 24 * 60 <= x["t"] < 25.5 * 60]
    states = [x["state"] for x in sl if x.get("state") in STATE_NAMES]
    hrs = [x["hr"] for x in sl if x.get("hr") is not None]
    cm = [c for c in res["commands"] if 24 * 60 <= c["t"] < 26 * 60]
    return {"windows_labelled_stress": int(sum(s == "STRESS" for s in states)),
            "windows_total": len(sl),
            "max_heart_rate_bpm": round(float(max(hrs)), 0) if hrs else None,
            "false_calm_sessions": sum(c["cmd"] == "calm_start" for c in cm),
            "check_fit_alerts": sum(c["cmd"] == "check_fit" for c in cm)}


def sqi_report(res):
    log = res["log"]
    q = np.array([r["sqi"] for r in log])
    fit = [c for c in res["commands"] if c["cmd"] == "check_fit"]
    return {"mean_sqi": round(float(q.mean()), 2),
            "fraction_of_windows_below_threshold": round(float(np.mean(q < SQI_MIN)), 2),
            "windows_with_a_dropped_eeg_channel": int(sum(r["channels_used"] < 2 for r in log)),
            "check_fit_alerts": [{"t_min": round(c["t"] / 60, 1), "sensors": c["sensors"]} for c in fit],
            "calm_episodes_not_learned_from": sum(not e["learned"] for e in res["episodes"])}


def event_report(res):
    """Event-level view (what the user actually experiences)."""
    cmds = res["commands"]
    stress_windows = [(12 * 60, 15.5 * 60), (18 * 60, 21.5 * 60)]
    wander_window = (7 * 60, 9.5 * 60)
    calm = [c["t"] for c in cmds if c["cmd"] == "calm_start"]
    nudges = [c["t"] for c in cmds if c["cmd"] == "focus_nudge"]
    out = {"stress_episodes": []}
    for a, b in stress_windows:
        hits = [t for t in calm if a <= t <= b]
        out["stress_episodes"].append({"window_min": [a / 60, b / 60],
                                       "detected": bool(hits),
                                       "delay_s": round(hits[0] - a) if hits else None})
    out["calm_sessions_outside_stress_windows"] = sum(
        1 for t in calm if not any(a <= t <= b + 120 for a, b in stress_windows))
    first = [t for t in nudges if wander_window[0] <= t <= wander_window[1]]
    out["mind_wandering_detected_after_s"] = round(first[0] - wander_window[0]) if first else None
    out["nudges_during_wandering"] = len(first)
    out["nudges_elsewhere_while_studying"] = len(nudges) - len(first)
    return out


def accuracy_report(res):
    rows = [r for r in res["log"] if r.get("state") in STATE_NAMES]
    truth = np.array([r["truth"] for r in rows]); pred = np.array([r["state"] for r in rows])
    acc = float(np.mean(truth == pred))
    per = {}
    for s in STATE_NAMES:
        m = truth == s
        if m.any():
            per[s] = round(float(np.mean(pred[m] == s)), 2)
    rej = float(np.mean([r["artifact_frac"] for r in res["log"]]))
    return {"agreement_with_virtual_truth": round(acc, 2), "per_state_recall": per,
            "mean_fraction_of_signal_rejected_as_artifact": round(rej, 2)}


# ---------------------------------------------------------------------------
# 6. Optional: replay a real Muse recording (Mind Monitor CSV export)
# ---------------------------------------------------------------------------
def replay_muse_csv(path):
    import pandas as pd
    df = pd.read_csv(path)
    cols = [c for c in ("RAW_AF7", "RAW_AF8") if c in df.columns]
    if not cols:
        raise SystemExit("CSV needs RAW_AF7 / RAW_AF8 columns (Mind Monitor export).")
    eeg = df[cols].interpolate().to_numpy(dtype=float)
    eeg -= np.nanmedian(eeg, axis=0)
    eeg = signal.sosfilt(design_eeg_filter(), eeg, axis=0)
    out = []
    for t in np.arange(WIN_S, len(eeg) / FS_EEG, STEP_S):
        w = eeg[int((t - WIN_S) * FS_EEG):int(t * FS_EEG)]
        bp = band_powers(w, artifact_mask(w, None, FS_EEG))
        if bp:
            out.append({"t": t, **{k: bp[0][k] for k in ("alpha", "beta", "theta", "tbr")}})
    import pandas as pd
    res = pd.DataFrame(out)
    res.to_csv(f"{OUT_DIR}/muse_features.csv", index=False)
    print(res.describe())


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-real", action="store_true", help="skip the real PPG/ECG check")
    ap.add_argument("--muse", help="replay a Mind Monitor CSV instead of the demo")
    ap.add_argument("--no-ablation", action="store_true",
                    help="skip the second run without SQI (comparison figure 7)")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.muse:
        replay_muse_csv(args.muse)
        return

    summary = {}
    if not args.no_real:
        try:
            summary["real_ppg_check"] = validate_on_real_ppg()
        except Exception as e:  # no internet / neurokit missing
            print("    real-data check skipped:", e)

    res = run_closed_loop()
    fig_cleaning(res); fig_spectra(res); fig_timeline(res); fig_learning(res)
    summary["events"] = event_report(res)
    summary["window_level_agreement_note"] = ("2-s windows vs the simulator's hidden state; "
                                              "transitions and fatigue blur the labels")
    summary["window_level"] = accuracy_report(res)
    summary["calm_episodes"] = res["episodes"]
    summary["learned_intervention_values"] = {k: round(v, 2) for k, v in res["learner"].value.items()}
    summary["recovery_checks"] = res["recovery_checks"]
    summary["device_commands"] = len(res["commands"])
    summary["signal_quality"] = sqi_report(res)
    if not args.no_ablation:
        print("\n[2b] Same session again WITHOUT the SQI (for comparison)")
        res_off = run_closed_loop(use_sqi=False, verbose=False)
        fig_sqi_ablation(res, res_off)
        summary["headband_slip_24_to_25.5_min"] = {"with_sqi": slip_report(res),
                                                   "without_sqi": slip_report(res_off)}
        summary["learned_intervention_values_without_sqi"] = {
            k: round(v, 2) for k, v in res_off["learner"].value.items()}
    with open(f"{OUT_DIR}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[3] Summary")
    print(json.dumps(summary, indent=2))
    print(f"\nFigures written to ./{OUT_DIR}/")


def _running_in_streamlit():
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if __name__ == "__main__":
    if _running_in_streamlit():
        # Deployed with this file as the Streamlit entry point: show the dashboard
        # instead of running the slow command-line pipeline.
        import runpy
        runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py"), run_name="__main__")
    else:
        main()
