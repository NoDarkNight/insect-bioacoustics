"""
Poster figures for the insect bioacoustics project.

  fig3  mel vs. linear spectrogram pair (one ultrasonic clip, 22.05 kHz line)
  fig4  sample-rate histogram (> 44.1 kHz highlighted)
  fig5  pipeline diagram (waveform -> STFT -> spectrogram -> frozen encoder -> head)
  fig6  configuration grid (3 frequency strategies x 2 frontends, real thumbnails)
  fig7  multi-band slicing diagram (0-96 kHz cut into 22.05 kHz bands -> MoE)
  fig9  macro-F1 vs. number of species (from the probe runs)

Figures 8 and 10 need full-band probe results, which don't exist yet.

Run from the repo root:
  python scripts/poster_figures.py --headers outputs/audit/headers.csv \
      --runs outputs/probe_runs --out outputs/poster
  (add --clip /path/to/file.wav to choose the example recording yourself,
   or --only fig6 fig7 to make just some figures)
"""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Arc
from scipy.signal import spectrogram, welch

# ----------------------------------------------------------------------------
# Shared settings
# ----------------------------------------------------------------------------
BASE_SR = 44_100            # baseband model input rate
BAND = BASE_SR / 2          # 22.05 kHz: width of one multi-band slice
RESAMPLE_SR = 96_000        # "resampling" configuration
CLIP_S = 5.0                # length of the example clip
N_MELS = 128
TOP_DB = 80.0
CMAP = "magma"

MEL_COLOR, LIN_COLOR = "#2a6fbb", "#e07b1a"   # mel = blue, linear = orange
HILITE = "#d1495b"                             # 22.05 kHz line / highlights

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  saved {name}.png / .pdf")


# ----------------------------------------------------------------------------
# Signal helpers
# ----------------------------------------------------------------------------
def load_mono(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def loudest_window(x, sr, seconds=CLIP_S, weight_above=None):
    """Start of the loudest `seconds` window. If weight_above is given, rank
    windows by energy ABOVE that frequency (finds the ultrasonic part)."""
    n = int(seconds * sr)
    if len(x) <= n:
        return np.pad(x, (0, n - len(x)))
    y = x
    if weight_above is not None:          # crude high-pass via FFT
        X = np.fft.rfft(x)
        X[: int(weight_above * len(x) / sr)] = 0
        y = np.fft.irfft(X, len(x))
    step = sr // 4
    starts = np.arange(0, len(x) - n + 1, step)
    csum = np.concatenate([[0], np.cumsum(y.astype(np.float64) ** 2)])
    energy = csum[starts + n] - csum[starts]
    s = int(starts[np.argmax(energy)])
    return x[s:s + n]


def band_shift(x, sr, f_lo, f_hi, sr_out):
    """Keep only [f_lo, f_hi) of x, move it down so f_lo -> 0 Hz, and return
    the result sampled at sr_out. Done in the frequency domain, so it is an
    ideal band-pass + heterodyne + resample in one step.
      f_lo = 0, f_hi = sr_out/2   -> ordinary (ideal) resampling
      f_lo = k*22.05 kHz          -> band k heterodyned to baseband
    """
    N = len(x)
    T = N / sr
    X = np.fft.rfft(x)
    M = int(round(T * sr_out))
    Y = np.zeros(M // 2 + 1, dtype=complex)
    k0 = int(round(f_lo * T))
    k1 = min(int(round(f_hi * T)), len(X))
    n = min(k1 - k0, len(Y))
    if n > 0:
        Y[:n] = X[k0:k0 + n]
    return np.fft.irfft(Y, M) * (M / N)


def power_spec(x, sr, win_s=0.046):
    """Linear power spectrogram with ~46 ms Hann windows, 75% overlap."""
    nper = int(2 ** round(np.log2(win_s * sr)))
    f, t, S = spectrogram(x, fs=sr, window="hann", nperseg=nper,
                          noverlap=nper - nper // 4, mode="psd")
    return f, t, S


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)


def mel_spec(f, S, f_max, n_mels=N_MELS):
    """Triangular HTK mel filterbank applied to a linear power spectrogram.
    Returns (mel band centres in mel units, mel power)."""
    m_pts = np.linspace(0, hz_to_mel(f_max), n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    fb = np.zeros((n_mels, len(f)))
    for i in range(n_mels):
        lo, c, hi = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (f - lo) / max(c - lo, 1e-9)
        down = (hi - f) / max(hi - c, 1e-9)
        fb[i] = np.clip(np.minimum(up, down), 0, None)
    return m_pts[1:-1], fb @ S


def to_db(S, ref_db=None):
    """dB relative to ref_db (default: this image's own max), clipped to TOP_DB."""
    db = 10 * np.log10(S + 1e-12)
    ref = db.max() if ref_db is None else ref_db
    return np.clip(db - ref, -TOP_DB, 0)


def show(ax, img, extent, **kw):
    return ax.imshow(img, origin="lower", aspect="auto", extent=extent,
                     cmap=CMAP, vmin=-TOP_DB, vmax=0, interpolation="nearest", **kw)


def lin_power(x, sr):
    return power_spec(x, sr)


def mel_power(x, sr):
    f, t, S = power_spec(x, sr)
    centres, M = mel_spec(f, S, sr / 2)
    return centres, t, M


def lin_image(x, sr, f_max=None, ref_db=None):
    f, t, S = power_spec(x, sr)
    if f_max is not None:
        keep = f <= f_max
        f, S = f[keep], S[keep]
    return f, t, to_db(S, ref_db)


def mel_image(x, sr, f_max=None, ref_db=None):
    f, t, S = power_spec(x, sr)
    f_max = f_max or sr / 2
    centres, M = mel_spec(f, S, f_max)
    return centres, t, to_db(M, ref_db)


def shared_ref(bands, frontend):
    """Loudest dB value across ALL band images, so they share one colour scale."""
    get = mel_power if frontend == "mel" else lin_power
    return max(10 * np.log10(get(xb, BASE_SR)[2].max() + 1e-12) for _, _, xb in bands)


def mel_axis(ax, f_max, ticks_khz):
    ticks_khz = [k for k in ticks_khz if k * 1000 <= f_max]
    ax.set_yticks(hz_to_mel(np.array(ticks_khz) * 1000))
    ax.set_yticklabels([f"{k:g}" for k in ticks_khz])


# ----------------------------------------------------------------------------
# Example clip
# ----------------------------------------------------------------------------
def pick_clip(headers, n_candidates=40, seed=0):
    """Among 192 kHz recordings (fallback: >= 96 kHz), find the one whose
    loudest window has the most prominent spectral peak above 22.05 kHz."""
    h = headers[headers["error"].isna() & headers["subset"].isin(["Train", "Validation"])]
    cand = h[h["samplerate"] == 192_000]
    if len(cand) == 0:
        cand = h[h["samplerate"] >= 96_000]
    cand = cand.sample(min(n_candidates, len(cand)), random_state=seed)

    scores = []
    for _, row in cand.iterrows():
        try:
            x, sr = load_mono(row["path"])
            w = loudest_window(x, sr, weight_above=BAND)
            f, P = welch(w, fs=sr, nperseg=4096)
            hi = f > BAND + 1000
            if not hi.any():
                continue
            peak_f = f[hi][np.argmax(P[hi])]
            prominence = P[hi].max() / (np.median(P[hi]) + 1e-20)
            frac_hi = P[f > BAND].sum() / P.sum()
            scores.append({"path": row["path"], "species": row["species_name"],
                           "sr": sr, "peak_khz": peak_f / 1000,
                           "frac_above_22k": frac_hi,
                           "score": np.log10(prominence) * frac_hi})
        except Exception as e:
            print(f"  ! skip {row['path']}: {e}")
    if not scores:
        raise RuntimeError("No usable high-sample-rate recordings found.")
    ranked = pd.DataFrame(scores).sort_values("score", ascending=False)
    print("  Top candidates (use --clip to pick another):")
    print(ranked.head(5)[["species", "sr", "peak_khz", "frac_above_22k", "path"]]
          .to_string(index=False))
    return ranked.iloc[0].to_dict()


def prepare_clip(headers, clip_path, out):
    if clip_path:
        row = headers[headers["path"].astype(str) == str(clip_path)]
        species = row["species_name"].iloc[0] if len(row) else Path(clip_path).stem
        info = {"path": str(clip_path), "species": species}
    else:
        info = pick_clip(headers)
    x, sr = load_mono(info["path"])
    x = loudest_window(x, sr, weight_above=BAND if sr > BASE_SR else None)
    info["sr"] = int(sr)
    (out / "example_clip.json").write_text(json.dumps(
        {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in info.items()},
        indent=2, default=str))
    print(f"  Example clip: {info['species']} @ {sr/1000:g} kHz  ({info['path']})")
    return x, sr, info


def nice_species(name):
    return str(name).replace("_", " ")


# ----------------------------------------------------------------------------
# Figure 3: mel vs. linear pair
# ----------------------------------------------------------------------------
def fig3(x, sr, info, out):
    nyq = sr / 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharex=True,
                             gridspec_kw={"wspace": 0.28})

    f, t, L = lin_image(x, sr)
    ax = axes[0]
    im = show(ax, L, [0, t[-1], 0, f[-1] / 1000])
    ax.axhline(BAND / 1000, color="white", ls="--", lw=1.6)
    ax.axhspan(BAND / 1000, nyq / 1000, color="white", alpha=0.12)
    ax.text(0.02 * t[-1], BAND / 1000 + 0.02 * nyq / 1000,
            "discarded by a 44.1 kHz pipeline", color="white", fontsize=10, va="bottom")
    ax.set_title("Linear spectrogram")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_xlabel("Time (s)")

    c, t, M = mel_image(x, sr)
    ax = axes[1]
    show(ax, M, [0, t[-1], 0, hz_to_mel(nyq)])
    ax.axhline(hz_to_mel(BAND), color="white", ls="--", lw=1.6)
    mel_axis(ax, nyq, [0, 1, 2, 5, 10, 22.05, 40, 60, 90])
    frac = 1 - hz_to_mel(BAND) / hz_to_mel(nyq)
    frac_lin = 1 - BAND / nyq
    ax.text(0.02 * t[-1], hz_to_mel(BAND) * 1.01,
            f"{BAND/1000:g}–{nyq/1000:g} kHz: {frac:.0%} of rows\n(linear: {frac_lin:.0%})",
            color="white", fontsize=10, va="bottom")
    ax.set_title("Mel spectrogram")
    ax.set_ylabel("Frequency (kHz, mel-spaced)")
    ax.set_xlabel("Time (s)")

    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("dB (re. max)")
    fig.suptitle(f"{nice_species(info['species'])}, recorded at {sr/1000:g} kHz",
                 y=1.03, fontsize=14, style="italic")
    save(fig, out, "fig3_mel_vs_linear")


# ----------------------------------------------------------------------------
# Figure 4: sample-rate histogram
# ----------------------------------------------------------------------------
def fig4(headers, out):
    sr = headers.loc[headers["error"].isna(), "samplerate"].astype(float)
    counts = sr.value_counts().sort_index()
    above = counts.index > BASE_SR
    pct = (sr > BASE_SR).mean() * 100

    fig, ax = plt.subplots(figsize=(5, 3))
    widths = counts.index * 0.07            # same width on a log axis
    ax.bar(counts.index, counts.values, width=widths,
           color=np.where(above, HILITE, "#9aa5b1"), edgecolor="none")
    ax.axvline(BASE_SR, color="black", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [8, 16, 44.1, 96, 192, 500]
    ax.set_xticks([k * 1000 for k in ticks])
    ax.set_xticklabels([f"{k:g}" for k in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Sample rate (kHz)")
    ax.set_ylabel("Recordings (log scale)")
    ax.text(0.98, 0.95, f"{pct:.0f}% of recordings\nabove 44.1 kHz",
            transform=ax.transAxes, ha="right", va="top", color=HILITE,
            fontsize=12, fontweight="bold")
    ax.set_title("InsectSet459 sample rates", fontsize=13)
    save(fig, out, "fig4_samplerate_hist")


# ----------------------------------------------------------------------------
# Figure 5: pipeline diagram
# ----------------------------------------------------------------------------
def draw_lock(ax, cx, cy, s, color="#333333"):
    """Small padlock centred at (cx, cy) in axes-fraction units, height ~s."""
    ax.add_patch(Rectangle((cx - 0.5 * s, cy - 0.55 * s), s, 0.6 * s,
                           transform=ax.transAxes, color=color, zorder=5))
    ax.add_patch(Arc((cx, cy + 0.05 * s), 0.7 * s, 0.9 * s, theta1=0, theta2=180,
                     transform=ax.transAxes, color=color, lw=2.5, zorder=5))


def fig5(x, sr, info, out):
    fig = plt.figure(figsize=(15, 2.5))
    W, H = 15, 2.5
    stages = [  # (label, sublabel, kind)
        ("Audio", "resampled to 44.1 kHz", "wave"),
        ("STFT", "46 ms Hann window", "text"),
        ("Spectrogram", "mel or linear, 384×384", "spec"),
        ("EfficientNetV2-S", "ImageNet weights · frozen", "encoder"),
        ("Classifier head", "log. regression / MLP", "head"),
        ("Species", "1 of 459", "out"),
    ]
    n = len(stages)
    box_w, gap = 0.135, (1 - 0.02 - 6 * 0.135) / 5
    xb = band_shift(x, sr, 0, BAND, BASE_SR)

    for i, (label, sub, kind) in enumerate(stages):
        x0 = 0.01 + i * (box_w + gap)
        face = {"encoder": "#e8eef7", "head": "#fdf0e2"}.get(kind, "#f4f4f4")
        fig.patches.append(FancyBboxPatch(
            (x0, 0.08), box_w, 0.84, boxstyle="round,pad=0.005,rounding_size=0.02",
            transform=fig.transFigure, fc=face, ec="#555555", lw=1.2, zorder=-10))
        fig.text(x0 + box_w / 2, 0.84, label, ha="center", va="center",
                 fontsize=14, fontweight="bold")
        inner = [x0 + 0.012, 0.16, box_w - 0.024, 0.56]

        if kind == "wave":
            ax = fig.add_axes(inner)
            tt = np.arange(len(xb)) / BASE_SR
            ax.plot(tt, xb / (np.abs(xb).max() + 1e-12), color="#333333", lw=0.4)
            ax.axis("off")
        elif kind == "text":
            ax = fig.add_axes(inner)
            ax.axis("off")
            ax.text(0.5, 0.5, "|FFT|²\nper frame", ha="center", va="center",
                    fontsize=13, transform=ax.transAxes)
        elif kind == "spec":
            ax = fig.add_axes(inner)
            c, t, M = mel_image(xb, BASE_SR)
            show(ax, M, [0, t[-1], 0, 1])
            ax.set_xticks([]); ax.set_yticks([])
        elif kind == "encoder":
            ax = fig.add_axes(inner)
            ax.axis("off")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            # stack of shrinking layers = CNN
            for j, (w_, h_) in enumerate([(0.09, 0.9), (0.09, 0.75), (0.09, 0.6),
                                          (0.09, 0.45), (0.09, 0.3)]):
                ax.add_patch(Rectangle((0.175 + j * 0.14, 0.5 - h_ / 2), w_, h_,
                                       fc="#8fb0d9", ec="#2a4f80", lw=1))
        elif kind == "head":
            ax = fig.add_axes(inner)
            ax.axis("off")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ys_in, ys_out = np.linspace(0.1, 0.9, 6), np.linspace(0.25, 0.75, 3)
            for yi in ys_in:
                for yo in ys_out:
                    ax.plot([0.25, 0.75], [yi, yo], color="#c9a27a", lw=0.6)
            ax.scatter([0.25] * 6, ys_in, s=40, color="#e07b1a", zorder=3)
            ax.scatter([0.75] * 3, ys_out, s=40, color="#a0521a", zorder=3)
            ax.text(0.08, 0.5, "1280-d", ha="right", va="center", fontsize=9, rotation=90)
        elif kind == "out":
            fig.text(x0 + box_w / 2, 0.5, nice_species(info["species"]).replace(" ", "\n", 1),
                     ha="center", va="center", fontsize=13, style="italic")

        if i < n - 1:
            fig.patches.append(FancyArrowPatch(
                (x0 + box_w + 0.004, 0.5), (x0 + box_w + gap - 0.004, 0.5),
                transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18,
                lw=1.8, color="#333333"))
    save(fig, out, "fig5_pipeline")


# ----------------------------------------------------------------------------
# Figure 6: configuration grid
# ----------------------------------------------------------------------------
def band_signals(x, sr):
    """Heterodyned 22.05 kHz bands up to the recording's Nyquist."""
    nyq = sr / 2
    n_bands = int(np.ceil(nyq / BAND - 1e-9))
    return [(k * BAND, min((k + 1) * BAND, nyq),
             band_shift(x, sr, k * BAND, (k + 1) * BAND, BASE_SR))
            for k in range(n_bands)]


def draw_bands(ax, bands, frontend):
    """All band images side by side in one axes, separated by white gaps."""
    gap = 0.06
    ref = shared_ref(bands, frontend)      # one colour scale for all bands
    for k, (lo, hi, xb) in enumerate(bands):
        if frontend == "mel":
            c, t, img = mel_image(xb, BASE_SR, ref_db=ref)
        else:
            f, t, img = lin_image(xb, BASE_SR, ref_db=ref)
        x0 = k * (1 + gap)
        show(ax, img, [x0, x0 + 1, 0, 1])
        ax.text(x0 + 0.5, -0.04, f"{lo/1000:.0f}–{hi/1000:.0f}", ha="center",
                va="top", fontsize=8.5, transform=ax.get_xaxis_transform())
    ax.set_xlim(0, len(bands) * (1 + gap) - gap)
    ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def fig6(x, sr, out):
    rows = [("Baseband only", "44.1 kHz"),
            ("Resampling", "96 kHz"),
            ("Multi-band fusion", "22.05 kHz bands")]
    cols = [("Mel", MEL_COLOR), ("Linear", LIN_COLOR)]

    fig = plt.figure(figsize=(9, 6))
    gs = fig.add_gridspec(3, 2, left=0.25, right=0.98, top=0.9, bottom=0.07,
                          hspace=0.45, wspace=0.12)
    base = band_shift(x, sr, 0, BAND, BASE_SR)
    res96 = band_shift(x, sr, 0, min(RESAMPLE_SR / 2, sr / 2), RESAMPLE_SR)
    bands = band_signals(x, sr)

    for r, (rname, rsub) in enumerate(rows):
        for c, (cname, ccolor) in enumerate(cols):
            ax = fig.add_subplot(gs[r, c])
            fe = cname.lower()
            if r == 0 or r == 1:
                sig, rate = (base, BASE_SR) if r == 0 else (res96, RESAMPLE_SR)
                nyq = rate / 2
                if fe == "mel":
                    cc, t, img = mel_image(sig, rate)
                    show(ax, img, [0, t[-1], 0, hz_to_mel(nyq)])
                    mel_axis(ax, nyq, [0, 2, 10, 22, 48] if r == 1 else [0, 1, 5, 22])
                    if r == 1:
                        ax.axhline(hz_to_mel(BAND), color="white", ls="--", lw=1)
                else:
                    f, t, img = lin_image(sig, rate)
                    show(ax, img, [0, t[-1], 0, f[-1] / 1000])
                    ax.set_yticks([0, 22, 48] if r == 1 else [0, 10, 22])
                    if r == 1:
                        ax.axhline(BAND / 1000, color="white", ls="--", lw=1)
                ax.set_xticks([])
                ax.tick_params(labelsize=9)
            else:
                draw_bands(ax, bands, fe)

            if r == 0:
                ax.set_title(cname, color=ccolor, fontsize=16, fontweight="bold", pad=10)
            if r == 0 and c == 0:   # control cell
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_edgecolor("black")
                    s.set_linewidth(3.5)
                ax.text(0.98, 0.05, "Control\n(InsectSet459 baseline)",
                        transform=ax.transAxes, color="white", fontsize=9.5,
                        fontweight="bold", va="bottom", ha="right",
                        bbox=dict(fc="black", ec="none", alpha=0.6, pad=2))

            if c == 0:
                pos = ax.get_position()
                yc = (pos.y0 + pos.y1) / 2
                fig.text(0.01, yc + 0.02, rname, fontsize=13, fontweight="bold", va="center")
                fig.text(0.01, yc - 0.03, rsub, fontsize=10.5, color="#555555", va="center")

    save(fig, out, "fig6_config_grid")


# ----------------------------------------------------------------------------
# Figure 7: multi-band slicing diagram
# ----------------------------------------------------------------------------
def fig7(x, sr, out):
    nyq = sr / 2
    bands = band_signals(x, sr)
    K = len(bands)
    fig = plt.figure(figsize=(6, 6))

    # Left: full-band linear spectrogram with band boundaries
    axL = fig.add_axes([0.1, 0.08, 0.26, 0.82])
    f, t, L = lin_image(x, sr)
    show(axL, L, [0, t[-1], 0, f[-1] / 1000])
    for k in range(1, K):
        axL.axhline(k * BAND / 1000, color="white", ls="--", lw=1.3)
    axL.set_ylabel("Frequency (kHz)")
    axL.set_xlabel("Time (s)")
    axL.set_title(f"Full band\n0–{nyq/1000:g} kHz", fontsize=12)

    # Middle: each band heterodyned to its own 0–22.05 kHz image
    top, bot = 0.9, 0.08
    slot = (top - bot) / K
    band_axes = []
    ref = shared_ref(bands, "linear")      # one colour scale for all bands
    for k, (lo, hi, xb) in enumerate(bands):
        y0 = bot + k * slot + 0.012           # band 0 at the bottom, like the left plot
        ax = fig.add_axes([0.5, y0, 0.2, slot - 0.024])
        ff, tt, img = lin_image(xb, BASE_SR, ref_db=ref)
        show(ax, img, [0, tt[-1], 0, ff[-1] / 1000])
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(1.04, 0.5, f"B{k+1}", transform=ax.transAxes, va="center",
                fontsize=10, fontweight="bold")
        band_axes.append(ax)

        # arrow from the band's region on the left plot to its image
        y_left = bot + (top - bot) * ((lo + hi) / 2) / nyq
        fig.patches.append(FancyArrowPatch(
            (0.37, y_left), (0.495, y0 + (slot - 0.024) / 2),
            transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12,
            lw=1.2, color="#555555", connectionstyle="arc3,rad=0.0"))
        label = f"−{round(lo/1000, 2):g} kHz" if lo > 0 else "low-pass"
        fig.text(0.435, max(y_left, y0 + (slot - 0.024) / 2) + 0.018, label,
                 ha="center", fontsize=8, color="#333333")

    fig.text(0.6, 0.93, "Each band shifted\nto 0–22.05 kHz", ha="center",
             fontsize=11, va="bottom")

    # Right: shared encoder + mixture-of-experts fusion
    fig.patches.append(FancyBboxPatch(
        (0.8, 0.3), 0.17, 0.4, boxstyle="round,pad=0.01,rounding_size=0.02",
        transform=fig.transFigure, fc="#e8eef7", ec="#2a4f80", lw=1.5))
    fig.text(0.885, 0.5, "Shared\nEffNetV2-S\n+\nMixture\nof Experts\nfusion",
             ha="center", va="center", fontsize=10.5, fontweight="bold")
    for k in range(K):
        y = bot + k * slot + slot / 2
        fig.patches.append(FancyArrowPatch(
            (0.76, y), (0.797, 0.3 + 0.4 * (k + 0.5) / K),
            transform=fig.transFigure, arrowstyle="-|>", mutation_scale=10,
            lw=1, color="#555555"))
    fig.patches.append(FancyArrowPatch(
        (0.885, 0.295), (0.885, 0.17), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=14, lw=1.6, color="#333333"))
    fig.text(0.885, 0.13, "species", ha="center", va="center", fontsize=12,
             fontweight="bold")
    save(fig, out, "fig7_multiband")


# ----------------------------------------------------------------------------
# Figure 9: macro-F1 vs. number of species
# ----------------------------------------------------------------------------
def fig9(runs, out):
    files = sorted(Path(runs).glob("*/results.csv"))
    if not files:
        print(f"  ! no results.csv under {runs}; skipping fig9")
        return
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    per_run = (res.groupby(["n_species", "species_seed", "head", "frontend"])
               ["macro_f1"].mean().reset_index())
    summ = (per_run.groupby(["head", "frontend", "n_species"])["macro_f1"]
            .agg(["mean", "std", "count"]).reset_index())

    fig, ax = plt.subplots(figsize=(8, 6))
    ns = sorted(summ["n_species"].unique())
    colors = {"mel": MEL_COLOR, "linear": LIN_COLOR}
    styles = {"logreg": ("-", "o", "logistic regression", 1.0),
              "mlp": ("--", "s", "MLP", 0.55)}
    offsets = {"mel": 0.97, "linear": 1.03}   # nudge so error bars don't overlap

    for (head, fe), g in summ.groupby(["head", "frontend"]):
        g = g.sort_values("n_species")
        ls, mk, hname, alpha = styles[head]
        ax.errorbar(g["n_species"] * offsets[fe], g["mean"], yerr=g["std"].fillna(0),
                    color=colors[fe], ls=ls, marker=mk, ms=8, lw=2.2, capsize=4,
                    alpha=alpha, label=f"{fe.capitalize()}, {hname}")
    ax.plot(ns, [1 / n for n in ns], color="gray", ls=":", lw=1.5, label="Chance")

    counts = summ.groupby("n_species")["count"].max()
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n}\n(n = {counts[n]} draw{'s' if counts[n] > 1 else ''})"
                        for n in ns])
    ax.set_xlim(min(ns) * 0.75, max(ns) * 1.3)
    top = (summ["mean"] + summ["std"].fillna(0)).max()
    ax.set_ylim(0, min(1.0, top * 1.15))
    ax.set_xlabel("Number of species", fontsize=15)
    ax.set_ylabel("Validation macro-F1", fontsize=15)
    ax.tick_params(labelsize=13)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=12, frameon=False, loc="upper right")
    ax.set_title("Macro-F1 vs. number of species", fontsize=17,
                 fontweight="bold", loc="left", pad=26)
    ax.text(0, 1.02, "Error bars = std across species draws",
            transform=ax.transAxes, fontsize=11, color="#555555", va="bottom")
    summ.to_csv(out / "fig9_data.csv", index=False)
    save(fig, out, "fig9_f1_vs_species")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--headers", required=True)
    p.add_argument("--runs", default="outputs/probe_runs")
    p.add_argument("--out", default="outputs/poster")
    p.add_argument("--clip", default=None, help="path of the example recording")
    p.add_argument("--only", nargs="+", default=None,
                   help="subset of: fig3 fig4 fig5 fig6 fig7 fig9")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    want = set(args.only or ["fig3", "fig4", "fig5", "fig6", "fig7", "fig9"])
    headers = pd.read_csv(args.headers)

    if want & {"fig3", "fig5", "fig6", "fig7"}:
        x, sr, info = prepare_clip(headers, args.clip, out)
        if "fig3" in want: fig3(x, sr, info, out)
        if "fig5" in want: fig5(x, sr, info, out)
        if "fig6" in want: fig6(x, sr, out)
        if "fig7" in want: fig7(x, sr, out)
    if "fig4" in want: fig4(headers, out)
    if "fig9" in want: fig9(args.runs, out)


if __name__ == "__main__":
    main()