"""v2 figures from the committed results files (docs/v2/figures/*.png and *.pdf).

    python scripts/v2_make_figures.py

Every number is read from outputs/v2/<exp>/<exp>_results.json; nothing is recomputed. Colours: the validated
categorical order (blue, orange, aqua) for compared policies, neutral grey for baselines and references.
"""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "v2"
FIG = ROOT / "docs" / "v2" / "figures"
SITES = ["tempe_s31", "tempe_s3_s4", "tempe_s5", "tempe_s6", "az_s7", "tempe_mcallister_s8s9", "S32+S33", "S34"]
SHORT = {"tempe_s31": "S1/S2/S31", "tempe_s3_s4": "S3/S4", "tempe_s5": "S5", "tempe_s6": "S6", "az_s7": "S7",
         "tempe_mcallister_s8s9": "S8/S9", "S32+S33": "S32/S33", "S34": "S34"}
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, MUTED, GRID = "#8f8e88", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def load(exp: str) -> dict[str, Any]:
    return dict(json.loads((OUT / exp / f"{exp}_results.json").read_text()))


def save(fig: Any, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def dots(ax: Any, ys: list[float], vals: list[float], color: str, label: str, marker: str = "o", size: float = 36) -> None:
    ax.scatter(vals, ys, s=size, color=color, edgecolor="#fcfcfb", linewidth=1.2, zorder=3, label=label, marker=marker)


def fig_closed_loop() -> None:
    """C1 closed-loop loss per site: hold +/-1 + refresh 10, tracker, ft_2, union hybrid (all K=3 except hold)."""
    e7, e8 = load("e7"), load("e8")
    rows = []
    for s in SITES:
        p7 = e7["sites"][s]["conds"]["C1"]["pooled"]
        p8 = e8["sites"][s]["conds"]["C1"]["pooled"]
        rows.append((s, p7["hold_local_n1+refresh10"]["loss_db"], p8["trk:K3"]["loss_db"], p8["ft_2:K3"]["loss_db"],
                     p8["hybu:K3"]["loss_db"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows, strict=True):
        ax.plot([min(r[1:]), max(r[1:])], [y, y], color=GRID, linewidth=2, zorder=1)
    off = (0.18, 0.06, -0.06, -0.18)  # small row offsets so equal losses stay visible
    dots(ax, [y + off[0] for y in ys], [r[1] for r in rows], GREY, "hold ±1 + full sweep every 10 frames", marker="s", size=30)
    dots(ax, [y + off[1] for y in ys], [r[2] for r in rows], C2, "GPS tracker, K=3")
    dots(ax, [y + off[2] for y in ys], [r[3] for r in rows], C1, "fine-tuned model ft_2, K=3")
    dots(ax, [y + off[3] for y in ys], [r[4] for r in rows], C3, "union hybrid, K=3 (default)", marker="D", size=32)
    ax.set_yticks(ys, [SHORT[r[0]] for r in rows])
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(-0.005, 4)
    ax.set_xticks([0, 0.1, 0.3, 1, 3], ["0", "0.1", "0.3", "1", "3"])
    ax.set_xlabel("mean loss of the served beam vs the best beam (dB, symlog)")
    ax.set_title("Closed loop, realistic measurement (C1): loss per site")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, handletextpad=0.3)
    save(fig, "closed_loop_c1_per_site")


def fig_exposure_bias() -> None:
    """E10: K=1 loss open loop (genie history) vs closed loop (own served history), ft_2 vs the GPS-only gps_2."""
    e10 = load("e10")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), sharey=True)
    ys = list(range(len(SITES)))[::-1]
    for ax, arm, col, title in ((axes[0], "ft_2", C1, "ft_2 (beam history + GPS)"), (axes[1], "gps_2", C2, "gps_2 (GPS only)")):
        for y, s in zip(ys, SITES, strict=True):
            o = e10["sites"][s]["open_loop"][arm]["K1"]
            ax.plot([o["open"], o["closed"]], [y, y], color=col, linewidth=1.6, alpha=0.6, zorder=2)
            ax.scatter([o["open"]], [y], s=22, color="#fcfcfb", edgecolor=col, linewidth=1.4, zorder=3)
            ax.scatter([o["closed"]], [y], s=26, color=col, edgecolor="#fcfcfb", linewidth=1.0, zorder=3)
        ax.set_title(title, fontsize=9)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xticks([0, 0.1, 0.3, 1, 3], ["0", "0.1", "0.3", "1", "3"])
        ax.set_xlim(-0.005, 6)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [SHORT[s] for s in SITES])
    fig.supxlabel("K=1 loss (dB, symlog): hollow = open loop (true past beams), filled = closed loop (own past beams)",
                  fontsize=8, color=MUTED)
    fig.suptitle("Exposure bias (E10, C0): beam history helps open loop, hurts once the loop is closed",
                 fontsize=10, fontweight="bold", color=INK)
    save(fig, "exposure_bias_k1")


def fig_conformal() -> None:
    """E11: realised coverage per site, fixed K=3 vs ACI (alpha 0.10, audit every 20 frames)."""
    e11 = load("e11")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ys = list(range(len(SITES)))[::-1]
    for y, s in zip(ys, SITES, strict=True):
        a = e11["sites"][s]["arms"]
        k3, aci = a["ft_2m:K3"]["coverage"], a["aci:a10:R20"]["coverage"]
        ax.plot([k3, aci], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.text(1.005, y, f"{100 * a['aci:a10:R20']['overhead']:.0f}% beams", va="center", fontsize=7, color=MUTED)
    dots(ax, ys, [e11["sites"][s]["arms"]["ft_2m:K3"]["coverage"] for s in SITES], GREY, "fixed K=3 (3 beams + fallbacks)", "s", 30)
    dots(ax, ys, [e11["sites"][s]["arms"]["aci:a10:R20"]["coverage"] for s in SITES], C1, "conformal shortlist (ACI, target 90%)")
    ax.axvline(0.88, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(0.875, ys[-1] - 0.35, "validity line 88% (target − 2 pp)", ha="right", fontsize=7, color=MUTED)
    ax.set_yticks(ys, [SHORT[s] for s in SITES])
    ax.set_xlim(0.2, 1.0)
    ax.set_xlabel("coverage: a swept beam within 1 dB of the best (C1)")
    ax.set_title("Conformal shortlist (E11): valid at 8/8 sites, at a beam cost (right)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    save(fig, "conformal_coverage")


def main() -> None:
    fig_closed_loop()
    fig_exposure_bias()
    fig_conformal()


if __name__ == "__main__":
    main()
