"""Report figures from cached data and results (no training). Writes PNG + PDF to docs/figures/.

    python scripts/make_figures.py                      # all figures
    python scripts/make_figures.py --only overhead

Figures:
  overhead   served dB loss vs beams measured (outputs/crossval/overhead.json)
  beamwidth  how much power a beam k positions off the best one loses (power vectors)
  radar      one frame: camera, range-angle and range-velocity maps; plus the radar
             peak angle vs measured best beam over 400 random frames
  camera     Scenario 9: top-1 and dB loss at 1 and 5 steps, cross-fitted camera vs frozen
             camera vs beam history (results_v2 + results_camprob_*.jsonl)
  s31        Scenario 31: top-1 on all frames vs link-present frames (SNR >= 3 dB), from
             outputs/crossval_s31/rescored{,_camprob,_lidprob,_camlidprob}.jsonl

Colours: reference palette slots 1-3 (blue, orange, aqua; validated all-pairs, light
mode) for models, neutral greys for the non-learned baselines; every line is labelled
directly at its end, so identity never relies on colour alone.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io as sio  # noqa: E402
from PIL import Image  # noqa: E402

from beammgmt.data.radar import log_compress, range_angle_map, range_velocity_map  # noqa: E402

OUT = Path("docs/figures")
SCENARIO = Path("data/raw/deepsense6g/scenario9")
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BASE_1, BASE_2 = "#8a8984", "#b5b4ae"  # baselines: neutral, never a categorical hue

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.png/.pdf")


def overhead():
    results = json.loads(Path("outputs/crossval/overhead.json").read_text())
    series = [  # key, label, colour, linestyle
        ("tf_all", "Transformer (beam+GPS+camera)", BLUE, "-"),
        ("lstm_all", "LSTM (same inputs)", ORANGE, "-"),
        ("linear", "Constant-velocity extrapolation", BASE_1, "--"),
        ("persistence", "Persistence (repeat last beam)", BASE_2, ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, horizon in zip(axes, ("1", "5")):
        for key, label, colour, style in series:
            rows = [r for r in results[horizon][key]["fixed"] if r["k"] <= 12]
            k = [r["k"] for r in rows]
            loss = [r["loss_db"] for r in rows]
            ax.plot(k, loss, color=colour, linestyle=style, linewidth=2, marker="o", markersize=4, label=label)
            # direct label on the K=1 point, where the curves are furthest apart
            dy = {"tf_all": -13, "lstm_all": 8}.get(key, 6)
            ax.annotate(label.split(" (")[0], (k[0], loss[0]), xytext=(8, dy), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK_2)
        ax.axhline(1.0, color=INK_2, linewidth=0.8, linestyle=(0, (1, 2)))
        ax.text(12.9, 1.0, "1 dB", fontsize=8, color=INK_2, va="bottom", ha="right")
        ax.legend(loc="center right" if horizon == "1" else "upper right", fontsize=8.5, frameon=False)
        step = "~0.11 s" if horizon == "1" else "~0.55 s"
        ax.set_title(f"{horizon} step ahead ({step})")
        ax.set_xlabel("Beams measured K (of 64)   ·   overhead saved = 1 − K/64")
        ax.set_xlim(0.5, 13)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Mean served L1-RSRP loss vs best beam (dB)")
    fig.suptitle("Measure only the model's top-K beams: sweep overhead vs link loss "
                 "(DeepSense6G Scenario 9, 5-fold × 3-seed CV)", x=0.01, ha="left", fontsize=11.5)
    fig.text(0.01, -0.02, "Serve the best of the K measured beams. Exact measurements assumed (3GPP BM-Case2 evaluation "
             "assumption). Mean over 15 runs per model; baselines are deterministic (5 folds).", fontsize=8, color=INK_2)
    fig.tight_layout()
    save(fig, "overhead_curve")


def beamwidth():
    powers = np.load("data/processed/deepsense6g/scenario9_arrays.npz")["powers"]
    db = 10 * np.log10(powers.max(1, keepdims=True) / powers)
    best = powers.argmax(1)
    offsets = np.arange(0, 11)
    med, q25, q75 = [], [], []
    for k in offsets:
        vals = np.concatenate([db[np.arange(len(db)), np.clip(best + s * k, 0, 63)][(best + s * k >= 0) & (best + s * k <= 63)]
                               for s in (-1, 1)])
        med.append(np.median(vals)); q25.append(np.percentile(vals, 25)); q75.append(np.percentile(vals, 75))
    within1 = (db < 1).sum(1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    ax.fill_between(offsets, q25, q75, color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(offsets, med, color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.annotate("median", (offsets[-1], med[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK_2)
    ax.annotate("interquartile range", (offsets[6], q75[6]), xytext=(4, 6), textcoords="offset points", fontsize=8.5, color=INK_2)
    for level in (1, 3):
        ax.axhline(level, color=INK_2, linewidth=0.8, linestyle=(0, (1, 2)))
        ax.text(10.6, level, f"{level} dB", fontsize=8, va="center", color=INK_2)
    ax.set_xlabel("Beams away from the measured best beam")
    ax.set_ylabel("Received power below best (dB)")
    ax.set_title("Neighbouring beams lose little power")
    ax.set_xlim(-0.3, 11.5)

    ax = axes[1]
    counts = np.bincount(within1)
    ax.bar(np.arange(len(counts)), counts / counts.sum() * 100, color=BLUE, width=0.8, edgecolor=SURFACE, linewidth=2)
    ax.set_xlabel("Beams within 1 dB of the best (per sample)")
    ax.set_ylabel("Share of samples (%)")
    ax.set_title(f"Median sample: {int(np.median(within1))} beams within 1 dB")
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, 12.5)
    fig.suptitle("Why top-1 accuracy understates link quality: a 16-element array with a 4× over-sampled "
                 "64-beam codebook (5,964 measured samples)", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "beam_width")


def radar():
    df = pd.read_csv(SCENARIO / "scenario9.csv").sort_values("index").reset_index(drop=True)
    maps = np.load("data/processed/deepsense6g/scenario9_radar_ra64_r128.npy").astype(np.float32)
    beams = df["unit1_beam_index"].to_numpy() - 1
    i = int(np.flatnonzero((beams > 40) & (beams < 50))[10])  # a frame with the car off boresight
    cube = sio.loadmat(SCENARIO / df["unit1_radar"][i])["data"]
    ra = log_compress(range_angle_map(cube))[:128]
    rv = log_compress(range_velocity_map(cube))[:128]

    fig = plt.figure(figsize=(12, 7.2))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(Image.open(SCENARIO / df["unit1_rgb"][i]))
    ax.set_title(f"Camera, sample {i} (best beam {beams[i]})")
    ax.axis("off")
    for j, (img, title, xlabel, extent) in enumerate((
        (ra, "Range-angle map", "Angle bin (64-pt FFT, sin-spaced)", [0, 64, 128 * 0.25, 0]),
        (rv, "Range-velocity map", "Doppler bin (zero velocity at 64)", [0, 128, 128 * 0.25, 0]),
    )):
        ax = fig.add_subplot(grid[0, j + 1])
        lo = np.percentile(img, 50)
        ax.imshow(img, aspect="auto", cmap="Blues", vmin=lo, vmax=img.max(), extent=extent)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Range (m, ~0.25 m/bin)")
        ax.grid(False)

    rng = np.random.default_rng(0)
    idx = rng.choice(len(df), 400, replace=False)
    peak_angle = maps[idx].reshape(len(idx), -1).argmax(1) % 64
    ax = fig.add_subplot(grid[1, :2])
    ax.scatter(peak_angle, beams[idx], s=14, color=BLUE, alpha=0.6, edgecolors=SURFACE, linewidths=0.5)
    from scipy.stats import spearmanr
    rho = spearmanr(peak_angle, beams[idx]).statistic
    ax.set_xlabel("Angle bin of the strongest radar reflection (clutter removed)")
    ax.set_ylabel("Measured best beam index")
    ax.set_title(f"Radar sees the vehicle: Spearman ρ = {rho:.2f} over 400 random frames")
    ax = fig.add_subplot(grid[1, 2])
    ax.axis("off")
    ax.text(0, 0.95, "Preprocessing (arXiv:2111.09676, eqs. 12-13)", fontsize=10, weight="semibold", va="top")
    ax.text(0, 0.8, "Raw cube: 4 Rx × 256 samples × 128 chirps\n\n"
            "1. Range FFT over samples\n2. Clutter removal: subtract mean over chirps\n"
            "3. Angle FFT over antennas, zero-padded to 64\n4. |·|, summed over chirps; log; keep 128 range bins\n\n"
            "Range-velocity: range FFT, Doppler FFT over\nchirps, |·| summed over antennas.",
            fontsize=9, color=INK_2, va="top", linespacing=1.4)
    fig.suptitle("FMCW radar input, DeepSense6G Scenario 9 (76-81 GHz, TI AWR2243)", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "radar_input")


def _runs(paths, label, horizon, key="top1"):
    vals = []
    for path in paths:
        for line in Path(path).open():
            r = json.loads(line)
            if r["config"] == label and r["horizon"] == horizon:
                vals.append(r[key])
    return np.array(vals)


def camera():
    files = ["outputs/crossval/results_v2.jsonl", "outputs/crossval/results_camprob_a.jsonl",
             "outputs/crossval/results_camprob_b.jsonl"]
    models = [  # (label, config, colour): blue = the cross-fitted camera, greys = references
        ("Beam history only", "tf_beam", BASE_2),
        ("All inputs, frozen camera", "tf_all", BASE_1),
        ("All inputs, cross-fitted camera", "tf_all_camprob", BLUE),
        ("Camera only, cross-fitted", "tf_image_camprob", BLUE),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.4), sharey=True)
    for col, horizon in enumerate((1, 5)):
        for row, (key, xlabel, scale) in enumerate((("top1", "top-1 accuracy (%)", 100), ("rsrp_diff_db", "L1-RSRP difference (dB), lower is better", 1))):
            ax = axes[row, col]
            for i, (name, cfg, colour) in enumerate(models):
                v = _runs(files, cfg, horizon, key) * scale
                assert len(v) == 15, (cfg, horizon, len(v))
                y = len(models) - 1 - i
                # dot + whisker: an axis that does not start at zero is honest for points, not for bars
                ax.errorbar(v.mean(), y, xerr=v.std(), color=INK_2, linewidth=1, capsize=3, zorder=2)
                ax.plot(v.mean(), y, "o", markersize=9, color=colour, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
                ax.text(v.mean() + v.std() + (0.6 if scale == 100 else 0.012), y,
                        f"{v.mean():.1f}" if scale == 100 else f"{v.mean():.2f}", va="center", fontsize=8.5, color=INK)
            ax.set_yticks(range(len(models)), [m[0] for m in reversed(models)])
            ax.grid(axis="y", visible=False)
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_axisbelow(True)
            ax.set_ylim(-0.6, len(models) - 0.4)
            ax.set_xlim((40, 62) if scale == 100 else (0.1, 0.68))
            if row == 0:
                ax.set_title(f"{horizon} step{'s' if horizon > 1 else ''} ahead")
    fig.suptitle("Scenario 9: the leak-free (cross-fitted) camera is the strongest input",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.01, -0.02, "Transformer, 5-fold cross-validation by pass x 3 seeds (15 runs per point; whisker = 1 s.d.). "
             "Cross-fitted vs frozen camera, all inputs: +2.9 / +5.7 pts top-1, better in 5/5 folds.",
             fontsize=8, color=INK_2)
    fig.tight_layout()
    save(fig, "camera_crossfit")


def s31():
    rows = [json.loads(line) for name in ("rescored", "rescored_camprob", "rescored_lidprob", "rescored_camlidprob")
            for line in Path(f"outputs/crossval_s31/{name}.jsonl").open()]
    models = [("Beam history", "tf_beam"), ("GPS only", "tf_gps"), ("All inputs, frozen camera", "tf_all"),
              ("All inputs, cross-fitted camera", "tf_all_camprob"), ("  + cross-fitted LiDAR", "tf_all_camlidprob"),
              ("Camera only, cross-fitted", "tf_image_camprob"), ("LiDAR only, cross-fitted", "tf_image_lidprob"),
              ("Radar only", "tf_radar")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, horizon in zip(axes, (1, 5)):
        for i, (name, cfg) in enumerate(models):
            y = len(models) - 1 - i
            for off, stratum, colour in ((0.19, "all", BLUE), (-0.19, "link", ORANGE)):
                v = np.array([r[stratum]["top1"] for r in rows if r["config"] == cfg and r["horizon"] == horizon]) * 100
                assert len(v) == 15, (cfg, horizon, stratum, len(v))
                ax.barh(y + off, v.mean(), height=0.36, color=colour, edgecolor=SURFACE, linewidth=2,
                        label={"all": "all frames", "link": "link-present frames (SNR >= 3 dB, 19%)"}[stratum] if i == 0 and horizon == 1 else None)
                ax.text(v.mean() + 0.8, y + off, f"{v.mean():.1f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(models)), [m[0] for m in reversed(models)])
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 66)
        ax.set_axisbelow(True)
        ax.set_xlabel("top-1 accuracy (%)", fontsize=9)
        ax.set_title(f"{horizon} step{'s' if horizon > 1 else ''} ahead")
    fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("Scenario 31 (low SNR): the cross-fitted camera leads where the link is present",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.01, -0.03, "Transformer, 5-fold cross-validation by pass x 3 seeds, mean of 15 runs, rescored per frame "
             "from the saved checkpoints (scripts/rescore_checkpoints.py).", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "s31_link_strata")


def main():
    figures = {"overhead": overhead, "beamwidth": beamwidth, "radar": radar, "camera": camera, "s31": s31}
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=list(figures), default=list(figures))
    for name in parser.parse_args().only:
        figures[name]()


if __name__ == "__main__":
    main()
