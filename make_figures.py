"""Generate all report figures in monochrome (black, white, greys)."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIG, exist_ok=True)

R = json.load(open(os.path.join(RES, "results.json")))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "text.color": "black",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": True,
    "legend.edgecolor": "black",
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "grid.color": "0.75",
    "grid.linewidth": 0.5,
    "grid.linestyle": ":",
})

GREYS = ["#000000", "#555555", "#999999", "#cccccc"]
HATCH = ["", "///", "...", "\\\\\\"]


# ---------------------------------------------------------------- figure 1
def fig_flow():
    fig, ax = plt.subplots(figsize=(6.7, 2.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x, y, w, h, label, sub=None, dashed=False, fs=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.15,rounding_size=0.7",
                                    linewidth=0.9, edgecolor="black",
                                    facecolor="white",
                                    linestyle="--" if dashed else "-"))
        ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), label,
                ha="center", va="center", fontsize=fs, fontweight="bold")
        if sub:
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=5.9, linespacing=1.05)

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=7.5, linewidth=0.8,
                                     color="black", linestyle=ls,
                                     shrinkA=0, shrinkB=0))

    Y = 15.5
    H = 8.0
    box(0.5, 23.0, 11.5, H, "Walk-in", "time-varying\nPoisson")
    box(0.5, 8.0, 11.5, H, "Booked", "advance or\nsame-day")
    box(15.0, Y, 10.0, H, "Check-in", "3 min")
    box(28.0, Y, 11.0, H, "Triage\nqueue")
    box(42.0, Y, 11.0, H, "Triage\nnurse", "1 or 2")
    box(56.0, Y, 11.0, H, "Consult\nqueue")
    box(70.0, Y, 12.0, H, "Physician\n+ room", "4 physicians")
    box(85.5, 23.0, 12.0, H, "Diagnostics", "25% of visits")
    box(85.5, 8.0, 12.0, H, "Exit", "discharge")

    arrow(12.0, 27.0, 15.0, 21.5)
    arrow(12.0, 12.0, 15.0, 17.5)
    arrow(25.0, 19.5, 28.0, 19.5)
    arrow(39.0, 19.5, 42.0, 19.5)
    arrow(53.0, 19.5, 56.0, 19.5)
    arrow(67.0, 19.5, 70.0, 19.5)
    arrow(82.0, 25.5, 85.5, 25.5)
    arrow(82.0, 13.5, 85.5, 13.5)

    # re-entrant second consultation, routed below the row
    ax.plot([91.5, 91.5, 61.5], [23.0, 3.0, 3.0], color="black", linewidth=0.8,
            linestyle="--")
    arrow(61.5, 3.0, 61.5, 15.5, ls="--")
    ax.text(76.0, 1.4, "second consultation after diagnostics", fontsize=5.9,
            ha="center", style="italic")

    for x, y, txt in [(6.25, 32.6, "A"), (47.5, 25.8, "B"),
                      (61.5, 25.8, "D"), (76.0, 25.8, "C")]:
        ax.add_patch(plt.Circle((x, y), 1.45, facecolor="white", edgecolor="black",
                                linewidth=0.9, zorder=5))
        ax.text(x, y, txt, ha="center", va="center", fontsize=6.2,
                fontweight="bold", zorder=6)

    ax.text(0.5, 36.4,
            "A same-day quota     B peak triage staffing     "
            "C physician shifts     D queue discipline",
            fontsize=6.1)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(os.path.join(FIG, "fig1_flow.png"), dpi=400)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_arrivals():
    hb = R["hourly"]["base"]
    hrs = sorted(int(k) for k in hb["arrivals"])
    labels = [f"{8 + (30 + h * 60) // 60:02d}:{(30 + h * 60) % 60:02d}" for h in hrs]
    vals = [hb["arrivals"][str(h)] for h in hrs]

    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    x = np.arange(len(hrs))
    ax.bar(x, vals, width=0.72, facecolor="white", edgecolor="black", linewidth=0.8,
           hatch="///")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Patients arriving per hour")
    ax.set_xlabel("Clock time (hour beginning)")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    peak = int(np.argmax(vals))
    ax.text(x[peak], vals[peak] * 1.02, f"peak {vals[peak]:.1f}/h",
            ha="center", va="bottom", fontsize=6.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig2_arrivals.png"), dpi=400)
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_wait_ecdf():
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for i, (tag, lab) in enumerate([("base", "Baseline"), ("rec", "Recommended")]):
        q = R["dist"][tag]["q"]
        xs = list(range(0, 101, 5))
        ax.plot(q, [v / 100 for v in xs], color=GREYS[i],
                linewidth=1.3 if i == 0 else 1.3,
                linestyle="-" if i == 0 else "--", label=lab)
    ax.axvline(30, color="0.35", linewidth=0.7, linestyle=":")
    ax.text(30.8, 0.06, "30 min target", fontsize=6.5, rotation=90, va="bottom")
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Door-to-doctor wait (minutes)")
    ax.set_ylabel("Cumulative share of patients")
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig3_ecdf.png"), dpi=400)
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def fig_hourly():
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    hb = R["hourly"]["base"]["wait"]
    hr = R["hourly"]["rec"]["wait"]
    hrs = sorted(set(int(k) for k in hb) | set(int(k) for k in hr))
    labels = [f"{8 + (30 + h * 60) // 60:02d}" for h in hrs]
    x = np.arange(len(hrs))
    w = 0.38
    ax.bar(x - w / 2, [hb.get(str(h), 0.0) for h in hrs], width=w, facecolor="white",
           edgecolor="black", linewidth=0.8, label="Baseline")
    ax.bar(x + w / 2, [hr.get(str(h), 0.0) for h in hrs], width=w, facecolor="0.55",
           edgecolor="black", linewidth=0.8, label="Recommended")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("Hour beginning (08 = 08:30-09:30)")
    ax.set_ylabel("Mean door-to-doctor wait (min)")
    ax.legend(fontsize=7)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig4_hourly.png"), dpi=400)
    plt.close(fig)


# ---------------------------------------------------------------- figure 5
def fig_effects():
    eff = R["effects"]["p90_all"]
    keys = ["A", "B", "C", "AB", "AC", "BC", "ABC"]
    labels = ["A\nquota", "B\ntriage", "C\nshifts", "A×B", "A×C", "B×C", "A×B×C"]
    est = [eff[k]["est"] for k in keys]
    lo = [eff[k]["lo"] for k in keys]
    hi = [eff[k]["hi"] for k in keys]

    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    x = np.arange(len(keys))
    colors = ["black" if eff[k]["sig"] else "white" for k in keys]
    ax.bar(x, est, width=0.55, facecolor="white", edgecolor="black", linewidth=0.9)
    for i, k in enumerate(keys):
        if eff[k]["sig"]:
            ax.bar(x[i], est[i], width=0.55, facecolor="0.35", edgecolor="black",
                   linewidth=0.9)
    ax.errorbar(x, est, yerr=[np.array(est) - np.array(lo), np.array(hi) - np.array(est)],
                fmt="none", ecolor="black", elinewidth=0.8, capsize=2.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Effect on p90 wait (min)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.99, 0.03, "filled = 95% CI excludes zero", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.3, style="italic")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig5_effects.png"), dpi=400)
    plt.close(fig)


# ---------------------------------------------------------------- figure 6
def fig_threshold():
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    sc = [r["scale"] * 100 for r in R["threshold"]]
    b = [r["base"]["p90_all"] for r in R["threshold"]]
    rc = [r["rec"]["p90_all"] for r in R["threshold"]]
    ax.plot(sc, b, marker="o", markersize=3.4, color="black", linewidth=1.1,
            linestyle="-", label="Baseline")
    ax.plot(sc, rc, marker="s", markersize=3.4, color="black", linewidth=1.1,
            linestyle="--", label="Recommended")
    ax.axhline(30, color="0.4", linestyle=":", linewidth=0.8)
    ax.text(80.5, 31.5, "30 min target", fontsize=6.5)
    ax.set_xlabel("Demand relative to the base day (%)")
    ax.set_ylabel("p90 door-to-doctor wait (min)")
    ax.legend(fontsize=7)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(78, 142)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig6_threshold.png"), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    fig_flow()
    fig_arrivals()
    fig_wait_ecdf()
    fig_hourly()
    fig_effects()
    fig_threshold()
    print("figures written:", sorted(os.listdir(FIG)))
