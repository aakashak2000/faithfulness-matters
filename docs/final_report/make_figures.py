"""Figures for the final report. Reads committed results files only; runs no experiment.

Usage (repo root, venv active):  python docs/final_report/make_figures.py
Output: docs/final_report/figures/fig_{agreement_reference,retraining}.{pdf,png}
Sources: results/decomposition_null_v2.csv, results/reference_sensitivity_v4.csv,
         results/slide_numbers.csv, results/controlled_series_posthoc.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # same validated pair as scripts/63_slide_material.py
MODELS = ("M1", "M5")
MODEL_NAMES = ["Balanced\nmodel", "Text-heavy\nmodel"]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def pairs(ax, labels, a, b, a_ci, b_ci, names, fmt, ylim, ref=None):
    x = np.arange(len(labels))
    w = 0.36
    for off, vals, ci, col, name in ((-w / 2 - 0.01, a, a_ci, BLUE, names[0]), (w / 2 + 0.01, b, b_ci, ORANGE, names[1])):
        ax.bar(x + off, vals, w, color=col, label=name, edgecolor="white", linewidth=1)
        ax.errorbar(x + off, vals, yerr=[vals - ci[0], ci[1] - vals], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2.5)
        for xi, v, hi in zip(x + off, vals, ci[1]):
            ax.text(xi, hi + (ylim[1] - ylim[0]) * 0.015, fmt(v), ha="center", va="bottom", fontsize=8, color=INK)
    if ref is not None:
        ax.axhline(ref, color=MUTED, linestyle="--", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylim(*ylim)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK2)


def col(df, m, k, field):
    return np.array([df.loc[(mm, k), field] for mm in m]) * 100


def fig_agreement_reference():
    n2 = pd.read_csv(RES / "decomposition_null_v2.csv").set_index(["model", "metric"])
    v4 = pd.read_csv(RES / "reference_sensitivity_v4.csv").set_index(["model", "metric"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.4))
    style(a1)
    ka, kn = "agreement_actual", "agreement_null_v2"
    pairs(a1, MODEL_NAMES, col(n2, MODELS, ka, "value"), col(n2, MODELS, kn, "value"),
          np.vstack([col(n2, MODELS, ka, "lo"), col(n2, MODELS, ka, "hi")]),
          np.vstack([col(n2, MODELS, kn, "lo"), col(n2, MODELS, kn, "hi")]),
          ("Learned gate", "Shuffled gate"), lambda v: f"{v:.1f}", (0, 118))
    a1.set_ylabel("Agrees with swap test (%)", color=INK2)
    a1.set_title("(a) Learned vs shuffled gate", loc="left", fontsize=9)
    style(a2)
    kf, kr = "flip_full_nn50_recomputed_gate", "noise_full_global50_recomputed_gate"
    pairs(a2, MODEL_NAMES, col(v4, MODELS, kf, "value"), col(v4, MODELS, kr, "value"),
          np.vstack([col(v4, MODELS, kf, "lo"), col(v4, MODELS, kf, "hi")]),
          np.vstack([col(v4, MODELS, kr, "lo"), col(v4, MODELS, kr, "hi")]),
          ("50 most similar clips", "50 random clips (baseline)"), lambda v: f"{v:.1f}", (0, 31))
    a2.set_ylabel("Winner differs from full pool (%)", color=INK2)
    a2.set_title("(b) Swap winner vs comparison set", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_agreement_reference.pdf")
    fig.savefig(OUT / "fig_agreement_reference.png", dpi=200)


def fig_retraining():
    sn = pd.read_csv(RES / "slide_numbers.csv")
    w = sn[sn.item == "phase2_mean_text_weight"].set_index("key")["value"]
    keys = ["Control", "Overconfident voice", "Sharper voice", "Flatter voice", "30% wrong audio"]
    labels = ["Control", "Less\ndata", "Sharper", "Flatter", "30%\nwrong\naudio"]
    ph = pd.read_csv(RES / "controlled_series_posthoc.csv").set_index("metric")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw={"width_ratios": [1.3, 1]})
    style(a1)
    vals = np.array([float(w[k]) for k in keys]) * 100
    a1.bar(range(len(keys)), vals, 0.6, color=[MUTED] + [BLUE] * 4, edgecolor="white", linewidth=1)
    for xi, v in enumerate(vals):
        a1.text(xi, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    a1.set_xticks(range(len(keys)), labels, fontsize=8)
    a1.set_ylim(0, 100)
    a1.set_ylabel("Mean text weight on test (%)", color=INK2)
    a1.set_title("(a) Gate's overall text weight", loc="left", fontsize=9)
    style(a2)
    kg = ["gate_auroc_which_head_correct_C0", "gate_auroc_planted_P"]
    kp = ["probe_auroc_which_head_correct_C0", "probe_auroc_planted_P"]
    g = lambda ks, f: np.array([ph.loc[k, f] for k in ks]) * 100
    pairs(a2, ["Which model\nis right", "Which clips have\nwrong audio"], g(kg, "value"), g(kp, "value"),
          np.vstack([g(kg, "lo"), g(kg, "hi")]), np.vstack([g(kp, "lo"), g(kp, "hi")]),
          ("Fusion gate", "Probe"), lambda v: f"{v:.1f}", (40, 80), ref=50)
    a2.set_ylabel("AUROC x 100 (50 = chance)", color=INK2)
    a2.set_title("(b) Per-clip signal", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_retraining.pdf")
    fig.savefig(OUT / "fig_retraining.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_agreement_reference()
    fig_retraining()
    print("wrote", *sorted(p.name for p in OUT.glob("fig_*")))
