"""Figures for the project report (docs/report). Every number plotted here is copied from a committed results
document; the source is named next to each dataset. Run: python docs/report/make_figures.py"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Wedge
import matplotlib.dates as mdates
from datetime import date, timedelta

OUT = Path(__file__).parent / "figs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 12,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 220, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


NL = chr(10)
FS_SCALE = 1.15  # diagrams are drawn about 7 in wide and printed at 5.8 in


def box(ax, x, y, w, h, text, fc="#eef4fc", ec=BLUE, fs=10, bold=False, tc=INK, r=0.02):
    """Rounded box with its text re-wrapped to fit the box at print size (shrinks the font only if needed)."""
    import textwrap
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}", fc=fc, ec=ec, lw=1.2))
    fig = ax.figure
    pos = ax.get_position()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    w_pt = w / (x1 - x0) * pos.width * fig.get_figwidth() * 72 - 8
    h_pt = h / (y1 - y0) * pos.height * fig.get_figheight() * 72 - 4
    fs = fs * FS_SCALE
    while True:
        per = max(8, int(w_pt / (0.48 * fs)))
        lines = []
        for para in text.split(NL + NL):
            for ln in para.split(NL + "|"):  # "\n|" forces a line break; a single "\n" is a soft space
                ln = ln.replace(NL, " ")
                lines.extend(textwrap.wrap(ln, per) if ln.strip() else [""])
            lines.append("")
        lines = lines[:-1]
        if len(lines) * fs * 1.22 <= h_pt or fs <= 8.0:
            break
        fs -= 0.25
    if len(lines) * fs * 1.22 > h_pt + 1:
        print(f"  WARN box overflow: {text[:40]!r}")
    ax.text(x + w / 2, y + h / 2, NL.join(lines), ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, color=INK2, lw=1.3, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------ 1. system model: full sweep vs prediction
def fig_system_model():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, mode in zip(axes, ("sweep", "predict")):
        ax.set_xlim(-1.2, 10.5)
        ax.set_ylim(-1.0, 7.4)
        ax.set_aspect("equal")
        ax.axis("off")
        # road
        ax.add_patch(Polygon([[-1, 5.2], [10.4, 5.2], [10.4, 6.6], [-1, 6.6]], closed=True, fc="#f1f1f1", ec="none"))
        ax.plot([-1, 10.4], [5.9, 5.9], ls=(0, (6, 5)), color="#c9c9c9", lw=1.2)
        # base station
        bs = (4.6, 0.0)
        ax.add_patch(Polygon([[bs[0] - 0.35, bs[1] - 0.6], [bs[0] + 0.35, bs[1] - 0.6], [bs[0], bs[1] + 0.25]],
                             fc=INK2, ec="none"))
        ax.text(bs[0] + 0.55, bs[1] - 0.55, "gNB, 60 GHz\n64-beam codebook", fontsize=9, color=INK, va="center")
        car = (6.9, 5.9)
        best = math.degrees(math.atan2(car[1] - bs[1], car[0] - bs[0]))
        n = 64
        angles = [45 + 90 * i / (n - 1) for i in range(n)]
        if mode == "sweep":
            for a in angles:
                ax.add_patch(Wedge(bs, 6.3, a - 0.7, a + 0.7, fc=BLUE, alpha=0.16, ec="none"))
            ax.add_patch(Wedge(bs, 6.3, best - 0.9, best + 0.9, fc=BLUE, alpha=0.95, ec="none"))
            ax.set_title("(a) Exhaustive sweep: 64 beams", fontsize=11)
        else:
            near = sorted(angles, key=lambda a: abs(a - best))[:3]
            for a in near:
                ax.add_patch(Wedge(bs, 6.3, a - 0.7, a + 0.7, fc=ORANGE, alpha=0.85, ec="none"))
            ax.add_patch(Wedge(bs, 6.3, best - 0.9, best + 0.9, fc=BLUE, alpha=0.95, ec="none"))
            ax.set_title("(b) Prediction: K = 3 beams", fontsize=11)
            # history dots
            for i, x in enumerate((2.0, 3.1, 4.2, 5.3)):
                ax.plot(x, 5.9, "o", ms=5, color=NEUTRAL, alpha=0.4 + 0.15 * i)
            ax.text(2.3, 6.9, "past positions (GPS) and served beams", fontsize=9, color=INK2)
        # car
        ax.add_patch(FancyBboxPatch((car[0] - 0.45, car[1] - 0.22), 0.9, 0.44, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=INK, ec="none"))
        arrow(ax, car[0] + 0.6, car[1], car[0] + 1.6, car[1], color=INK, lw=1.4)
        ax.text(car[0] + 1.8, car[1] + 0.25, "UE (vehicle)", fontsize=9, color=INK)
    fig.text(0.5, 0.0, "Dark blue: the best beam.  Orange: the short list chosen by the predictor.  Overhead saved = 1 − K/64.",
             ha="center", fontsize=9.5, color=INK2)
    save(fig, "fig_system_model")


# ------------------------------------------------------------------ 2. work breakdown structure
def fig_wbs():
    fig, ax = canvas(7.4, 5.4)
    ax.set_xlim(-0.01, 1.01)
    box(ax, 0.33, 0.86, 0.34, 0.11, "Predictive beam management for\n5G-Advanced mmWave (B.Tech major project)", fc="#dbe9fb",
        bold=True, fs=10)
    cols = [
        ("1. Study and\nplanning", ["1.1 Literature and 3GPP\nTR 38.843 study", "1.2 Problem definition\nand synopsis",
                                     "1.3 Dataset access\n(DeepMIMO, DeepSense 6G)"]),
        ("2. Data\nplatform", ["2.1 Loaders for 13\nscenarios, 8 sites", "2.2 Pass-grouped splits\nand leakage checks",
                               "2.3 Data cards and\nsite clustering"]),
        ("3. Models", ["3.1 Transformer and\nLSTM predictors", "3.2 Multimodal inputs\n(GPS, camera, radar, LiDAR)",
                       "3.3 GPS tracker and\nunion hybrid"]),
        ("4. Evaluation", ["4.1 3GPP KPIs and\nstatistics (bootstrap, Holm)", "4.2 Pre-registered tests\n(v1 confirmatory, E1-E13)",
                           "4.3 Closed-loop replay\nwith NR measurement model"]),
        ("5. Deployment and\ndocumentation", ["5.1 ONNX/INT8 export,\nFastAPI service, Docker", "5.2 Demo, tests (CI),\nmodel card",
                                             "5.3 Report, paper draft,\nviva"]),
    ]
    w, gap = 0.188, 0.01
    x0 = (1 - (5 * w + 4 * gap)) / 2
    for i, (head, items) in enumerate(cols):
        x = x0 + i * (w + gap)
        arrow(ax, 0.5, 0.86, x + w / 2, 0.75, color="#9db8da", lw=1.0, style="-")
        box(ax, x, 0.64, w, 0.11, head, fc="#eef4fc", bold=True, fs=9.5)
        for j, it in enumerate(items):
            y = 0.47 - j * 0.18
            arrow(ax, x + 0.012, 0.64, x + 0.012, y + 0.065, color="#c3c3c3", lw=0.9, style="-")
            arrow(ax, x + 0.012, y + 0.065, x + 0.025, y + 0.065, color="#c3c3c3", lw=0.9, style="-")
            box(ax, x + 0.025, y, w - 0.025, 0.13, it, fc="white", ec="#9db8da", fs=8.2)
    save(fig, "fig_wbs")


# ------------------------------------------------------------------ 3. Gantt chart (dates from the git history)
def fig_gantt():
    tasks = [  # (label, start, end, kind) kind: done / doc / planned
        ("Literature study and problem definition (approx.)", date(2026, 9, 1), date(2026, 9, 27), "doc"),
        ("Scaffold, DeepMIMO pipeline, Scenario 9 multimodal models", date(2026, 9, 28), date(2026, 9, 30), "done"),
        ("Synopsis and dataset access (no code commits)", date(2026, 10, 1), date(2026, 11, 3), "doc"),
        ("3GPP KPIs, BM-Case1/Case2, radar, Scenario 31, camera fix", date(2026, 11, 4), date(2026, 11, 6), "done"),
        ("LiDAR, audit, pre-registration, confirmatory test (S32-S34)", date(2026, 11, 6), date(2026, 11, 8), "done"),
        ("v2 platform: data registry, LOSO, batched training engine", date(2026, 11, 8), date(2026, 11, 9), "done"),
        ("v2 experiments E1-E13, external review, fixes", date(2026, 11, 8), date(2026, 11, 10), "done"),
        ("Deployment: ONNX/INT8, FastAPI, Docker, MLflow, CI", date(2026, 11, 9), date(2026, 11, 10), "done"),
        ("Demo redesign, viva deck, paper draft", date(2026, 11, 10), date(2026, 11, 22), "done"),
        ("Six-month build-list research review", date(2026, 11, 23), date(2026, 11, 24), "done"),
        ("Project report", date(2026, 11, 25), date(2026, 11, 30), "done"),
        ("Viva (date to be announced)", date(2026, 12, 1), date(2026, 12, 12), "planned"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    col = {"done": BLUE, "doc": "#84b9f3", "planned": "#d0d0d0"}
    for i, (lab, s, e, k) in enumerate(tasks):
        ax.barh(i, (e - s).days + 1, left=mdates.date2num(s), height=0.62, color=col[k], edgecolor="white", lw=1.5)
    ax.set_yticks(range(len(tasks)), [t[0] for t in tasks], fontsize=9.5)
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    plt.setp(ax.get_xticklabels(), rotation=60, fontsize=8.5)
    ax.set_xlim(mdates.date2num(date(2026, 8, 31)), mdates.date2num(date(2026, 12, 14)))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="engineering work (dated by git commits)"),
                       Patch(color="#84b9f3", label="study and documentation"),
                       Patch(color="#d0d0d0", label="planned")], loc="lower left", fontsize=8.5, frameon=False,
              bbox_to_anchor=(0, -0.3), ncol=3)
    save(fig, "fig_gantt")


# ------------------------------------------------------------------ 4. dataset overview (data cards)
def fig_dataset():
    # docs/v2/data_cards/*.json: frames, passes, link fraction
    rows = [("S1", "S1/S2/S31", 2411, 29, .942), ("S2", "S1/S2/S31", 2974, 34, .939), ("S31", "S1/S2/S31", 7012, 52, .194),
            ("S3", "S3/S4", 1487, 52, .718), ("S4", "S3/S4", 1867, 72, .573), ("S5", "S5", 2300, 29, .957),
            ("S6", "S6", 915, 12, .616), ("S7", "S7", 854, 63, .356), ("S8", "S8/S9", 4043, 83, .776),
            ("S9", "S8/S9", 5964, 136, .922), ("S32", "S32/S33", 3235, 15, .358), ("S33", "S32/S33", 3981, 18, .810),
            ("S34", "S34", 4439, 31, .890)]
    sites = list(dict.fromkeys(r[1] for r in rows))
    pal = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17", "#6a4ce2", "#ec4647"]
    c = {s: pal[i] for i, s in enumerate(sites)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 4.6), sharey=True)
    y = range(len(rows))
    a1.barh(y, [r[2] for r in rows], color=[c[r[1]] for r in rows], height=0.7, edgecolor="white", lw=1.5)
    for i, r in enumerate(rows):
        a1.text(r[2] + 80, i, f"{r[2]:,} / {r[3]}", va="center", fontsize=8.5, color=INK2)
    a1.set_yticks(list(y), [f"{r[0]}  ({r[1]})" for r in rows], fontsize=9)
    a1.invert_yaxis()
    a1.set_xlim(0, 11000)
    a1.set_title("Frames / drives per scenario")
    a2.barh(y, [100 * r[4] for r in rows], color=[c[r[1]] for r in rows], height=0.7, edgecolor="white", lw=1.5)
    for i, r in enumerate(rows):
        a2.text(100 * r[4] + 1.5, i, f"{100 * r[4]:.0f}%", va="center", fontsize=8.5, color=INK2)
    a2.set_xlim(0, 112)
    a2.set_title("Share of link frames")
    for a in (a1, a2):
        a.grid(axis="x", color=GRID)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.text(0.5, -0.02, "Total: 41,482 frames in 626 drive passes, 13 scenarios, 8 base-station sites (DeepSense 6G, 60 GHz).",
             ha="center", fontsize=9.5, color=INK2)
    save(fig, "fig_dataset")


# ------------------------------------------------------------------ 5. system architecture
def fig_architecture():
    fig, ax = canvas(7.4, 6.6)
    lanes = [("Data layer", 0.80), ("Learning layer", 0.555), ("Evaluation layer", 0.31), ("Deployment layer", 0.065)]
    for name, y in lanes:
        ax.add_patch(FancyBboxPatch((0.0, y - 0.015), 1.0, 0.2, boxstyle="round,pad=0,rounding_size=0.01",
                                    fc="#fafafa", ec="#e3e3e3", lw=1))
        ax.text(0.012, y + 0.165, name, fontsize=9.5, color=INK2, fontweight="bold")
    # data
    box(ax, 0.03, 0.80, 0.17, 0.12, "DeepSense 6G raw data\n13 scenarios (CSV,\npower vectors, GPS)", fs=8.6, fc="white")
    box(ax, 0.25, 0.80, 0.17, 0.12, "Registry + data cards\n(hashes, sites, noise\nfloor, link fraction)", fs=8.6)
    box(ax, 0.47, 0.80, 0.17, 0.12, "Windowing: 8 frames\nwithin 1 s, horizon Δ,\nnever across a pass", fs=8.6)
    box(ax, 0.69, 0.80, 0.27, 0.12, "Splits: leave-one-site-out, inner\npass split, A₂ fine-tune passes,\nunused passes 3-4 for confirmation", fs=8.6)
    # learning
    box(ax, 0.03, 0.555, 0.2, 0.12, "Transformer tf_beam_gps\n(164 k parameters)", fs=8.8, fc="#fff1e9", ec=ORANGE)
    box(ax, 0.27, 0.555, 0.2, 0.12, "Baselines: hold, hold +\nrefresh, GBM, LSTM,\nGPS tracker, Set B", fs=8.6, fc="#fff1e9", ec=ORANGE)
    box(ax, 0.51, 0.555, 0.2, 0.12, "Batched training engine\n(AdamW, cosine, 3 seeds,\nepoch budget by inner split)", fs=8.6, fc="#fff1e9", ec=ORANGE)
    box(ax, 0.75, 0.555, 0.21, 0.12, "Site adaptation: calibrate\nboresight, fine-tune on\n2 passes (lr 1e-4, 200 steps)", fs=8.6, fc="#fff1e9", ec=ORANGE)
    # evaluation
    box(ax, 0.03, 0.31, 0.22, 0.12, "Closed-loop replay\n(C0 exact, C1 1 dB error +\nNR L1-RSRP quantisation)", fs=8.6, fc="#e6f8f3", ec=AQUA)
    box(ax, 0.29, 0.31, 0.2, 0.12, "3GPP KPIs: dB loss,\ntop-K, within 1 dB,\noverhead 1 − K/64", fs=8.6, fc="#e6f8f3", ec=AQUA)
    box(ax, 0.53, 0.31, 0.2, 0.12, "Statistics: pass bootstrap,\nsign-flip p, Holm,\nδ = 0.1 dB verdicts", fs=8.6, fc="#e6f8f3", ec=AQUA)
    box(ax, 0.77, 0.31, 0.19, 0.12, "Pre-registered\nreading rules\n(docs/v2/experiments)", fs=8.6, fc="#e6f8f3", ec=AQUA)
    # deployment
    box(ax, 0.03, 0.065, 0.2, 0.12, "ONNX export,\ndynamic INT8\n(328 KB)", fs=8.6, fc="#fef6e0", ec=YELLOW)
    box(ax, 0.27, 0.065, 0.22, 0.12, "Per-UE session: union\nhybrid (tracker beam +\nmodel top 2)", fs=8.6, fc="#fef6e0", ec=YELLOW)
    box(ax, 0.53, 0.065, 0.2, 0.12, "FastAPI service + LCM\nsidecar, fallback ladder,\nDocker image", fs=8.6, fc="#fef6e0", ec=YELLOW)
    box(ax, 0.77, 0.065, 0.19, 0.12, "Web demo: replay\nand live mode", fs=8.6, fc="#fef6e0", ec=YELLOW)
    for x1, x2, y in [(0.2, 0.25, 0.86), (0.42, 0.47, 0.86), (0.64, 0.69, 0.86), (0.23, 0.27, 0.615), (0.47, 0.51, 0.615),
                      (0.71, 0.75, 0.615), (0.25, 0.29, 0.37), (0.49, 0.53, 0.37), (0.73, 0.77, 0.37), (0.23, 0.27, 0.125),
                      (0.49, 0.53, 0.125), (0.73, 0.77, 0.125)]:
        arrow(ax, x1, y, x2, y)
    arrow(ax, 0.82, 0.80, 0.62, 0.675)
    arrow(ax, 0.85, 0.555, 0.14, 0.43)
    arrow(ax, 0.14, 0.31, 0.13, 0.185)
    save(fig, "fig_architecture")


# ------------------------------------------------------------------ 6. transformer model
def fig_transformer():
    fig, ax = canvas(7.4, 4.6)
    # inputs
    for i in range(4):
        y = 0.80 - i * 0.09
        box(ax, 0.01, y, 0.15, 0.07, f"served beam b(t−{3 - i})" if i < 3 else "served beam b(t)", fs=8.5, fc="white")
        box(ax, 0.01, y - 0.44, 0.15, 0.07, f"GPS g(t−{3 - i})" if i < 3 else "GPS g(t)", fs=8.5, fc="white",
            ec=ORANGE)
    ax.text(0.085, 0.92, "last ≤ 8 frames within 1 s", ha="center", fontsize=9, color=INK2)
    box(ax, 0.2, 0.64, 0.15, 0.2, "Beam embedding\n64 → d = 64", fs=8.8)
    box(ax, 0.2, 0.2, 0.15, 0.2, "GPS MLP +\nLayerNorm\n18 → 64", fs=8.8, fc="#fff1e9", ec=ORANGE)
    for y in (0.72, 0.30):
        arrow(ax, 0.16, y, 0.2, y)
    box(ax, 0.39, 0.38, 0.15, 0.26, "+ sinusoidal time\nencoding\n+ modality\nembedding\n[CLS] token first", fs=8.6, fc="#f4f4f4", ec=NEUTRAL)
    arrow(ax, 0.35, 0.72, 0.39, 0.56)
    arrow(ax, 0.35, 0.30, 0.39, 0.46)
    box(ax, 0.58, 0.28, 0.17, 0.46, "Transformer encoder\n\n3 pre-LN layers\n|4 attention heads\n|feed-forward 256\n|GELU, dropout 0.1\n\nattends across time and modality", fs=8.6,
        fc="#dbe9fb", bold=False)
    arrow(ax, 0.54, 0.51, 0.58, 0.51)
    box(ax, 0.79, 0.43, 0.08, 0.16, "[CLS]\n→ linear\nhead", fs=8.5)
    arrow(ax, 0.75, 0.51, 0.79, 0.51)
    box(ax, 0.9, 0.36, 0.095, 0.3, "64 beam logits for frame t + Δ\n\n→ sweep top K", fs=8.5, fc="#e6f8f3", ec=AQUA)
    arrow(ax, 0.87, 0.51, 0.9, 0.51)
    ax.text(0.665, 0.17, "164,032 parameters; 328 KB as INT8 ONNX; about 0.3 ms per CPU inference", ha="center", fontsize=9,
            color=INK2)
    save(fig, "fig_transformer")


# ------------------------------------------------------------------ 7. closed-loop replay flowchart
def fig_closed_loop():
    fig, ax = canvas(7.4, 5.4)
    steps = [
        (0.04, 0.78, "Frame j arrives:\nGPS fixes and served\nbeams up to j−1"),
        (0.28, 0.78, "Strategy chooses K beams\n(hold, tracker, model,\nunion hybrid, Set B, ACI)"),
        (0.52, 0.78, "Sweep the K beams:\nobserved power = true\npower + measurement model"),
        (0.76, 0.78, "Serve the strongest\nobserved beam"),
    ]
    for x, y, t in steps:
        box(ax, x, y, 0.2, 0.15, t, fs=8.8)
    for x in (0.24, 0.48, 0.72):
        arrow(ax, x, 0.855, x + 0.04, 0.855)
    box(ax, 0.76, 0.48, 0.2, 0.15, "Score on TRUE powers:\nloss = P(best) − P(served)\nin dB, link frames only", fs=8.8,
        fc="#e6f8f3", ec=AQUA)
    arrow(ax, 0.86, 0.78, 0.86, 0.63)
    box(ax, 0.40, 0.48, 0.3, 0.15, "Feedback: served beam joins the\nhistory (the model sees its OWN\nchoices, not the genie best beam)", fs=8.8,
        fc="#fff1e9", ec=ORANGE)
    arrow(ax, 0.76, 0.555, 0.70, 0.555)
    arrow(ax, 0.40, 0.555, 0.14, 0.555, style="-")
    arrow(ax, 0.14, 0.555, 0.14, 0.78)
    ax.text(0.16, 0.64, "next frame j+1", fontsize=9, color=INK2)
    box(ax, 0.04, 0.08, 0.42, 0.26, "Measurement conditions\n\nC0: exact powers.\n|C1: + Gaussian error σ = 1 dB per beam and NR L1-RSRP report quantisation (1 dB absolute, 2 dB differential, 30 dB range).",
        fs=8.8, fc="#f7f7f7", ec=NEUTRAL)
    box(ax, 0.52, 0.08, 0.44, 0.26, "Open loop (genie) vs closed loop\n\nOpen loop: history = true past best beams (needs a full sweep, so an upper bound).\n|Closed loop: history = served beams. Only the closed loop measures deployable overhead.",
        fs=8.8, fc="#f7f7f7", ec=NEUTRAL)
    save(fig, "fig_closed_loop")


# ------------------------------------------------------------------ 8. union hybrid
def fig_union():
    fig, ax = canvas(7.4, 3.9)
    box(ax, 0.02, 0.62, 0.22, 0.25, "GPS fixes → self-calibrating\ntracker: beam pointing\nat the extrapolated position\nc = a·sin(β − θ) + b + offset", fs=8.6,
        fc="#fff1e9", ec=ORANGE)
    box(ax, 0.02, 0.13, 0.22, 0.25, "Served beams + GPS →\nfine-tuned transformer\n(ft_2): 64 beam scores", fs=8.8)
    box(ax, 0.32, 0.62, 0.24, 0.25, "Head: the tracker's nearest\nceil(K/3) beams to c\n(K = 3: one beam)", fs=8.8, fc="#fff1e9",
        ec=ORANGE)
    box(ax, 0.32, 0.13, 0.24, 0.25, "Rest: the model's ranking,\nduplicates removed", fs=8.8)
    arrow(ax, 0.24, 0.745, 0.32, 0.745)
    arrow(ax, 0.24, 0.255, 0.32, 0.255)
    box(ax, 0.64, 0.38, 0.15, 0.25, "Sweep the first\nK beams of\nhead + rest", fs=8.8, fc="#e6f8f3", ec=AQUA)
    arrow(ax, 0.56, 0.745, 0.64, 0.56)
    arrow(ax, 0.56, 0.255, 0.64, 0.45)
    box(ax, 0.85, 0.38, 0.14, 0.25, "Serve the best\nobserved beam;\nupdate the\ntracker offset", fs=8.6)
    arrow(ax, 0.79, 0.505, 0.85, 0.505)
    ax.text(0.5, 0.0, "No parameters are fitted for the combination. If the position is unusable, the model's ranking alone is used;"
            " if the model input is invalid, a full sweep.", ha="center", fontsize=9, color=INK2)
    save(fig, "fig_union")


# ------------------------------------------------------------------ 9. evaluation protocol
def fig_protocol():
    fig, ax = canvas(7.4, 3.6)
    sites = ["S1/S2/S31", "S3/S4", "S5", "S6", "S7", "S8/S9", "S32/S33", "S34"]
    w = 0.105
    for i, s in enumerate(sites):
        x = 0.06 + i * (w + 0.008)
        held = i == 7
        box(ax, x, 0.72, w, 0.12, s, fs=8.6, fc="#fff1e9" if held else "#dbe9fb", ec=ORANGE if held else BLUE)
    ax.text(0.06, 0.9, "Leave one site out: train on 7 sites (blue), test on the held-out site (orange); repeated for all 8.",
            fontsize=9.5, color=INK)
    x0 = 0.06 + 7 * (w + 0.008)
    arrow(ax, x0 + w / 2, 0.72, 0.55, 0.52)
    segs = [(0.06, 0.16, "passes 1-2 (A₂)\ncalibrate + fine-tune", "#fff1e9", ORANGE),
            (0.23, 0.14, "passes 3-4\nkept unused (E8b)", "#f4f4f4", NEUTRAL),
            (0.38, 0.56, "all later passes: closed-loop test drives (555 in total over the 8 sites)", "#e6f8f3", AQUA)]
    for x, ww, t, fc, ec in segs:
        box(ax, x, 0.34, ww, 0.16, t, fs=8.8, fc=fc, ec=ec)
    ax.text(0.06, 0.56, "Within the held-out site, ordered by time:", fontsize=9.5, color=INK)
    ax.text(0.06, 0.13, "Statistics: paired per-frame contrasts, seeds averaged; 95% CI from a bootstrap over whole drives (5,000 resamples);\n"
            "sign-flip p-values; Holm within each pre-registered family; verdicts against δ = 0.1 dB.", fontsize=9.2, color=INK2)
    save(fig, "fig_protocol")


# ------------------------------------------------------------------ 10. Scenario 9 cross-validation (phase 1)
def fig_s9_cv():
    # README "Status (2026-09-30)" cross-validated table; synopsis section 8b. 5 folds x 3 seeds.
    labels = ["Persistence", "Beam, LSTM", "Beam, transformer", "GPS, transformer", "Camera, transformer",
              "Beam + camera, transformer", "All three, transformer"]
    t1 = [22.7, 53.8, 53.6, 34.6, 53.9, 54.5, 54.5]
    t5 = [1.9, 44.1, 44.9, 33.7, 44.9, 44.9, 44.0]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = range(len(labels))
    h = 0.36
    ax.barh([i - h / 2 - 0.02 for i in y], t1, height=h, color=BLUE, label="1 step ahead (0.11 s)")
    ax.barh([i + h / 2 + 0.02 for i in y], t5, height=h, color=ORANGE, label="5 steps ahead (0.55 s)")
    for i in y:
        ax.text(t1[i] + 0.6, i - h / 2 - 0.02, f"{t1[i]:.1f}", va="center", fontsize=8.5, color=INK2)
        ax.text(t5[i] + 0.6, i + h / 2 + 0.02, f"{t5[i]:.1f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel("top-1 accuracy (%), mean of 5 pass-grouped folds × 3 seeds")
    ax.set_xlim(0, 64)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=10)
    save(fig, "fig_s9_cv")


# ------------------------------------------------------------------ 11. confirmatory test (v1)
def fig_confirm():
    # docs/CONFIRMATORY_RESULTS.md, verdict table (A - B in dB, 95% pass-bootstrap CI)
    data = {
        "P1  GPS − beam history": [(-0.172, -0.314, -0.102), (-0.066, -0.122, -0.027), (-0.050, -0.064, -0.037)],
        "P2  camera + beam on top of GPS": [(0.026, 0.010, 0.049), (0.010, -0.001, 0.022), (0.018, 0.009, 0.028)],
        "P3  BM-Case2 − Set-B sweep (10 beams)": [(-0.331, -0.372, -0.271), (-0.131, -0.156, -0.111), (-0.181, -0.204, -0.161)],
        "P4  BM-Case2 − refinement (~16 beams)": [(-0.021, -0.035, -0.008), (-0.016, -0.026, -0.008), (-0.030, -0.041, -0.020)],
    }
    scen = ["S32", "S33", "S34"]
    cols = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    yt, yl = [], []
    for i, (name, vals) in enumerate(data.items()):
        for j, (m, lo, hi) in enumerate(vals):
            y = i * 1.0 + (j - 1) * 0.22
            ax.plot([lo, hi], [y, y], color=cols[j], lw=2)
            ax.plot(m, y, "o", color=cols[j], ms=7, mec="white", mew=1.5, label=scen[j] if i == 0 else None)
        yt.append(i)
        yl.append(name)
    ax.axvline(0, color=INK2, lw=1, ls=":")
    ax.set_yticks(yt, yl)
    ax.invert_yaxis()
    ax.set_xlabel("difference in mean dB loss, A − B (negative = A better); 95% CI over drive passes")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=9.5, ncol=3)
    save(fig, "fig_confirm")


# ------------------------------------------------------------------ 12. closed-loop table as grouped dots (paper Table 1)
def fig_c1_table():
    sites = ["S1/S2/S31", "S3/S4", "S5", "S6", "S7", "S8/S9", "S32/S33", "S34"]
    arms = {  # docs/v2/paper/DRAFT_workshop_paper.md Table 1 (C1, K=3)
        "Full sweep (noisy, 64 beams)": [0.51, 0.59, 0.50, 0.62, 0.67, 0.51, 0.62, 0.60],
        "GPS tracker": [0.75, 2.00, 0.90, 1.64, 2.35, 1.26, 0.81, 0.88],
        "Fine-tuned model ft_2": [0.76, 1.53, 0.67, 1.35, 2.96, 0.65, 0.36, 0.23],
        "Union hybrid": [0.50, 1.35, 0.49, 1.23, 1.95, 0.59, 0.32, 0.24],
    }
    cols = [NEUTRAL, ORANGE, BLUE, AQUA]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    n = len(arms)
    w = 0.19
    for k, (name, v) in enumerate(arms.items()):
        xs = [i + (k - (n - 1) / 2) * w for i in range(len(sites))]
        ax.bar(xs, v, width=w - 0.02, color=cols[k], label=name, edgecolor="white", lw=1)
    ax.set_xticks(range(len(sites)), sites)
    ax.set_ylabel("mean loss of the served beam (dB)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, "fig_c1_bars")


if __name__ == "__main__":
    for f in (fig_system_model, fig_wbs, fig_gantt, fig_dataset, fig_architecture, fig_transformer, fig_closed_loop,
              fig_union, fig_protocol, fig_s9_cv, fig_confirm, fig_c1_table):
        f()
        print("ok", f.__name__)
