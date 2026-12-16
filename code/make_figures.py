#!/usr/bin/env python3
"""
make_figures.py — regenerate all Paper 1 figures to journal conventions.

Produces, in <out>/figs/, each as 300 dpi PNG and vector SVG:
  fig1_protocol_by_model     macro-F1 by classifier and protocol
  fig2_transfer_gap          per-model transfer gap
  fig3_decomposition         detection vs attribution  (NEW - Section 5.2)
  fig4_perclass_confusion    per-class recall + Blackhole flow (NEW - Section 5.3)
  fig5_feature_drift         KS statistic and change in mean (Section 5.7)
  fig6_published_accuracy    reported accuracy across studies (Section 5.8)

Conventions applied:
  - No title inside the image. Captions belong under the figure in the manuscript.
  - Serif typeface to match Times New Roman body text.
  - Colour-blind-safe palette (Okabe-Ito) plus hatching, so the figures survive
    greyscale printing.
  - Axes labelled; y-axes cropped to the data range rather than anchored at zero,
    since every difference of interest lies above 0.75 macro-F1.
  - 300 dpi raster and SVG vector for every figure.

    python make_figures.py --out /content/drive/MyDrive/Swapna/paper1_out_v3
"""

import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Okabe-Ito, colour-blind safe
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#E69F00", "#009E73", "#999999"
RED = "#D55E00"

PROTO = ["random", "node-disjoint", "temporal"]
PCOL = {"random": BLUE, "node-disjoint": ORANGE, "temporal": GREEN}
PHATCH = {"random": "", "node-disjoint": "//", "temporal": "xx"}


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman",
                       "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(fig, out, name):
    d = os.path.join(out, "figs")
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + ".png"), dpi=300)
    fig.savefig(os.path.join(d, name + ".svg"))
    plt.close(fig)
    print("  wrote", name + ".png / .svg")


# ---------------------------------------------------------------- figure 1
def fig1(out):
    t = pd.read_csv(f"{out}/table4_per_model.csv")
    order = (t[t.protocol == "random"].sort_values("macro_f1_mean", ascending=False)
             .model.tolist())
    x = np.arange(len(order)); w = 0.26
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for k, pr in enumerate(PROTO):
        s = t[t.protocol == pr].set_index("model").reindex(order)
        ax.bar(x + (k - 1) * w, s.macro_f1_mean, w,
               yerr=s.macro_f1_std, capsize=2.5,
               color=PCOL[pr], hatch=PHATCH[pr], edgecolor="black",
               linewidth=0.5, error_kw={"linewidth": 0.8}, label=pr)
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=18, ha="right")
    ax.set_ylabel("Macro-F1 (four common classes)")
    lo = float(t.macro_f1_mean.min())
    ax.set_ylim(max(0, lo - 0.05), 1.005)      # crop: all action is above 0.75
    ax.legend(title="Partitioning protocol", frameon=False, ncol=3,
              loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "fig1_protocol_by_model")


# ---------------------------------------------------------------- figure 2
def fig2(out):
    g = pd.read_csv(f"{out}/e6_per_model_transfer_gap.csv") \
          .sort_values("gap_random_minus_temporal")
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    cols = [RED if m == "RF-balanced" else GREY for m in g.model]
    hat = ["//" if m == "RF-balanced" else "" for m in g.model]
    b = ax.barh(g.model, g.gap_random_minus_temporal, color=cols, hatch=hat,
                edgecolor="black", linewidth=0.5)
    for r, v in zip(b, g.gap_random_minus_temporal):
        ax.text(v + 0.002, r.get_y() + r.get_height() / 2, f"{v:.4f}",
                va="center", fontsize=8)
    ax.set_xlabel("Transfer gap, random minus temporal (macro-F1)")
    ax.set_xlim(0, g.gap_random_minus_temporal.max() * 1.18)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig2_transfer_gap")


# ---------------------------------------------------------------- figure 3
def fig3(out):
    """Detection versus attribution. The paper's headline result."""
    e9 = pd.read_csv(f"{out}/e9_gap_by_metric.csv").set_index("metric")
    e8 = pd.read_csv(f"{out}/e8_summary.csv").set_index("protocol")
    mc_r, mc_t = e8.loc["random", "multiclass_macro_f1"], e8.loc["temporal", "multiclass_macro_f1"]
    bi_r, bi_t = e8.loc["random", "binary_macro_f1"], e8.loc["temporal", "binary_macro_f1"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.8, 3.0),
                                   gridspec_kw={"width_ratios": [1, 1.15]})

    # panel (a): paired bars, attribution task vs detection task
    x = np.arange(2); w = 0.34
    axA.bar(x - w / 2, [mc_r, bi_r], w, color=BLUE, edgecolor="black",
            linewidth=0.5, label="random")
    axA.bar(x + w / 2, [mc_t, bi_t], w, color=GREEN, hatch="xx",
            edgecolor="black", linewidth=0.5, label="temporal")
    for xi, (a, b_) in zip(x, [(mc_r, mc_t), (bi_r, bi_t)]):
        axA.text(xi - w / 2, a + 0.004, f"{a:.4f}", ha="center", fontsize=7.5)
        axA.text(xi + w / 2, b_ + 0.004, f"{b_:.4f}", ha="center", fontsize=7.5)
    axA.set_xticks(x)
    axA.set_xticklabels(["Attribution\n(4-class macro-F1)",
                         "Detection\n(attack vs normal)"])
    axA.set_ylabel("Score")
    axA.set_ylim(0.85, 1.015)
    axA.legend(frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    axA.text(-0.14, 1.22, "(a)", transform=axA.transAxes, fontweight="bold")

    # panel (b): gap by metric, prevalence-invariant ones marked
    order = ["multiclass_macro_f1", "multiclass_macro_recall",
             "binary_macro_f1", "balanced_accuracy", "mcc"]
    label = {"multiclass_macro_f1": "Multiclass macro-F1",
             "multiclass_macro_recall": "Multiclass macro-recall*",
             "binary_macro_f1": "Binary macro-F1",
             "balanced_accuracy": "Balanced accuracy*",
             "mcc": "Matthews corr. coeff.*"}
    dec = pd.read_csv(f"{out}/e8_gap_decomposition.csv").iloc[0]
    gaps = {"multiclass_macro_f1": float(dec["gap_multiclass"]),
            "multiclass_macro_recall": 0.1117,        # Table 5, prevalence-invariant
            "binary_macro_f1": float(e9.loc["binary_macro_f1", "gap"]),
            "balanced_accuracy": float(e9.loc["balanced_accuracy", "gap"]),
            "mcc": float(e9.loc["mcc", "gap"])}
    vals = [gaps[m] for m in order]
    cols = [RED if v > 0.05 else GREY for v in vals]
    bars = axB.barh([label[m] for m in order], vals, color=cols,
                    edgecolor="black", linewidth=0.5)
    for r, v in zip(bars, vals):
        axB.text(v + (0.004 if v >= 0 else -0.004),
                 r.get_y() + r.get_height() / 2, f"{v:+.4f}",
                 va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    axB.axvline(0, color="black", linewidth=0.8)
    axB.set_xlabel("Transfer gap (random minus temporal)")
    axB.set_xlim(-0.03, 0.145)
    axB.invert_yaxis()
    axB.grid(axis="y", visible=False)
    axB.text(-0.46, 1.22, "(b)", transform=axB.transAxes, fontweight="bold")
    fig.text(0.56, -0.07, "* prevalence-invariant metric", fontsize=7.5,
             style="italic")
    fig.tight_layout()
    save(fig, out, "fig3_decomposition")


# ---------------------------------------------------------------- figure 4
def fig4(out):
    """Per-class recall, and where the lost Blackhole recall goes."""
    r = pd.read_csv(f"{out}/e5_raw.csv")
    piv = r.pivot_table(index="class_name", columns="protocol", values="recall")
    order = ["Normal", "Blackhole", "Grayhole", "Scheduling"]
    piv = piv.reindex(order)

    cm_r = pd.read_csv(f"{out}/e7_confusion_random.csv", index_col=0)
    cm_t = pd.read_csv(f"{out}/e7_confusion_temporal.csv", index_col=0)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 3.1),
                                   gridspec_kw={"width_ratios": [1.3, 1]})

    x = np.arange(len(order)); w = 0.26
    for k, pr in enumerate(PROTO):
        axA.bar(x + (k - 1) * w, piv[pr], w, color=PCOL[pr],
                hatch=PHATCH[pr], edgecolor="black", linewidth=0.5, label=pr)
    axA.set_xticks(x); axA.set_xticklabels(order, rotation=12, ha="right")
    axA.set_ylabel("Recall")
    axA.set_ylim(0, 1.05)
    axA.annotate("", xy=(1 + w, piv.loc["Blackhole", "temporal"]),
                 xytext=(1 - w, piv.loc["Blackhole", "random"]),
                 arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.2))
    axA.text(1 + 0.08, 0.76, "−0.309", color=RED, fontsize=8.5,
             fontweight="bold")
    axA.legend(frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=1.0)
    axA.text(-0.12, 1.22, "(a)", transform=axA.transAxes, fontweight="bold")

    # where true Blackhole records are sent
    preds = ["Normal", "Blackhole", "Grayhole", "Scheduling"]
    bh_r = [float(cm_r.loc["Blackhole", p]) for p in preds]
    bh_t = [float(cm_t.loc["Blackhole", p]) for p in preds]
    x2 = np.arange(len(preds)); w2 = 0.36
    axB.bar(x2 - w2 / 2, bh_r, w2, color=BLUE, edgecolor="black",
            linewidth=0.5, label="random")
    axB.bar(x2 + w2 / 2, bh_t, w2, color=GREEN, hatch="xx",
            edgecolor="black", linewidth=0.5, label="temporal")
    for xi, a, b_ in zip(x2, bh_r, bh_t):
        if a > 0.005:
            axB.text(xi - w2 / 2, a + 0.02, f"{a:.3f}", ha="center", fontsize=7.5)
        if b_ > 0.005:
            axB.text(xi + w2 / 2, b_ + 0.02, f"{b_:.3f}", ha="center", fontsize=7.5)
    axB.set_xticks(x2); axB.set_xticklabels(preds, rotation=12, ha="right")
    axB.set_ylabel("Fraction of true Blackhole records")
    axB.set_xlabel("Predicted class")
    axB.set_ylim(0, 1.12)
    axB.legend(frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    axB.text(-0.18, 1.22, "(b)", transform=axB.transAxes, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig4_perclass_confusion")


# ---------------------------------------------------------------- figure 5
def fig5(out):
    """Left: KS statistic with bootstrap interval. Right: change in feature mean."""
    d = pd.read_csv(f"{out}/e4_ks_drift.csv").sort_values("ks")
    y = np.arange(len(d))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 5.2), sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.08})

    # --- left: KS statistic, asymmetric error bars from the bootstrap interval
    err = np.vstack([d.ks - d.ci_lo, d.ci_hi - d.ks])
    hl = d.feature == "dist_CH_To_BS"           # discussed in the text
    cols = [RED if h else BLUE for h in hl]
    hat = ["//" if h else "" for h in hl]
    ax1.barh(y, d.ks, color=cols, hatch=hat, edgecolor="black", linewidth=0.5)
    ax1.errorbar(d.ks, y, xerr=err, fmt="none", ecolor="black",
                 elinewidth=0.8, capsize=2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(d.feature)
    ax1.set_xlabel("Kolmogorov–Smirnov statistic")
    ax1.set_xlim(0, max(d.ci_hi) * 1.10)
    ax1.grid(axis="y", visible=False)

    # --- right: percentage change in mean, early to late
    pc = d["pct_change"].values
    cols2 = [GREEN if v >= 0 else ORANGE for v in pc]
    hat2 = ["xx" if v >= 0 else "" for v in pc]
    ax2.barh(y, pc, color=cols2, hatch=hat2, edgecolor="black", linewidth=0.5)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("Change in feature mean, early to late (%)")
    lim = max(abs(pc.min()), abs(pc.max())) * 1.25
    ax2.set_xlim(-lim, lim)
    ax2.grid(axis="y", visible=False)
    for i, v in zip(y, pc):
        off = lim * 0.03
        ax2.text(v + (off if v >= 0 else -off), i, f"{v:+.0f}",
                 va="center", ha="left" if v >= 0 else "right", fontsize=7.5)

    save(fig, out, "fig5_feature_drift")


# ---------------------------------------------------------------- figure 6
# Values transcribed from Table 13. Edit here if Table 13 changes.
STUDIES = [
    # label,                                   accuracy, comparable, is_this_study
    ("Hachimi et al. (2020)",                     94.51, True,  False),
    ("Al-Rawashdeh et al. (2024)",                99.60, True,  False),
    ("Alsulaiman & Al-Ahmadi (2021)",             99.72, True,  False),
    ("Almomani et al. (2016)",                    99.80, False, False),
    ("ADASYN + XGBoost (2026)",                   99.87, True,  False),
    ("Arabiat & Eljaafreh (2025)",               100.00, False, False),
    ("This study, random",                        99.61, True,  True),
    ("This study, node-disjoint",                 99.58, True,  True),
    ("This study, temporal",                      96.10, True,  True),
]
BASELINE = 90.77


def fig6(out):
    """Reported accuracy across studies against the majority-class baseline."""
    d = sorted(STUDIES, key=lambda r: r[1])
    labels = [r[0] for r in d]
    acc = np.array([r[1] for r in d])
    comp = [r[2] for r in d]
    mine = [r[3] for r in d]
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.axvline(BASELINE, color=RED, linewidth=1.2, linestyle="--", zorder=1)
    ax.text(BASELINE + 0.12, len(d) - 0.35,
            f"majority-class baseline {BASELINE:.2f}%",
            color=RED, fontsize=8, va="top")

    for i, (a, c, m) in enumerate(zip(acc, comp, mine)):
        ax.plot([BASELINE, a], [i, i], color=GREY, linewidth=0.8, zorder=2)
        ax.plot(a, i, marker="s" if m else "o", markersize=6,
                color=BLUE if m else GREY,
                markerfacecolor=(BLUE if m else GREY) if c else "white",
                markeredgecolor=BLUE if m else "black",
                markeredgewidth=0.9, zorder=3)
        ax.text(a + 0.15, i, f"{a:.2f}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Reported accuracy (%)")
    ax.set_xlim(89.5, 101.2)
    ax.grid(axis="y", visible=False)

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", color="none", markerfacecolor=GREY,
               markeredgecolor="black", markersize=6, label="published study"),
        Line2D([], [], marker="s", color="none", markerfacecolor=BLUE,
               markeredgecolor=BLUE, markersize=6, label="present study"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="black", markersize=6,
               label="not directly comparable"),
    ], loc="lower right", frameon=False)

    save(fig, out, "fig6_published_accuracy")



# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/drive/MyDrive/Swapna/paper1_out_v3")
    a, _ = ap.parse_known_args()
    if not os.path.isdir(a.out):
        raise RuntimeError(f"not found: {a.out}")
    style()
    print("writing figures to", os.path.join(a.out, "figs"))
    fig1(a.out); fig2(a.out); fig3(a.out); fig4(a.out)
    fig5(a.out); fig6(a.out)
    print("done")


if __name__ == "__main__":
    main()
