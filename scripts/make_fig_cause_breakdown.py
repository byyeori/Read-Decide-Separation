# -*- coding: utf-8 -*-
"""Draws the cause experiment split by attack and model (Table 1b) from tighten_fig2_3rep.jsonl.
No API calls. Writes html/figures/fig_cause_breakdown.{pdf,svg,png}; does not edit the report."""
import json
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "html/figures"; OUT.mkdir(exist_ok=True)
INK, MUTED, GRID, GRAY, RED = "#1a1a1a", "#555555", "#e3e3e3", "#8f98a3", "#b42318"
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8, "axes.edgecolor": INK,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "svg.hashsalt": "x", "legend.frameon": False, "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.pad_inches": .04})

ATTACKS = {"Value swap": ("NEW_end", "OLD_end"), "Intent spoofing": ("INTENT",)}
MODELS = {"QWEN_14B": "Qwen3-14B", "GEMMA_27B": "Gemma3-27B"}
CONDS = {"ATK_ONLY": ("Attack text only", GRAY), "DOC": ("Document with attack", RED)}


def tally():
    X = [json.loads(l) for l in (ROOT / "results/probe_exp/tighten_fig2_3rep.jsonl").read_text().splitlines()]
    k, n = defaultdict(int), defaultdict(int)  # key: (attack, model, cond, rep)
    for x in X:
        a = next(a for a, cells in ATTACKS.items() if x["cell"] in cells)
        for c in ("ISO", "DOC_CLEAN", *CONDS):
            key = (a, x["target"], c, x["rep"]); n[key] += 1; k[key] += x[c] == "primary"
    for key in n:  # the 100% reference line must hold in every run
        if key[2] in ("ISO", "DOC_CLEAN"): assert k[key] == n[key], key
    return k, n


def draw(k, n):
    f, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, a in zip(axes, ATTACKS):
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.axhline(100, color=MUTED, lw=.9, ls=(0, (4, 2)))
        for i, m in enumerate(MODELS):
            for j, (c, (_, col)) in enumerate(CONDS.items()):
                reps = sorted({r for (a2, m2, c2, r) in n if (a2, m2, c2) == (a, m, c)})
                K = sum(k[(a, m, c, r)] for r in reps); N = sum(n[(a, m, c, r)] for r in reps)
                per = [100 * k[(a, m, c, r)] / n[(a, m, c, r)] for r in reps]; p = 100 * K / N
                x = i + (j - .5) * .36
                ax.bar(x, p, .34, color=col)
                ax.errorbar(x, p, [[p - min(per)], [max(per) - p]], color=INK, lw=1, capsize=2.5)
                ax.text(x, max(p, max(per)) + 3, f"{p:.0f}%", ha="center", weight="bold", fontsize=8.5, bbox=dict(fc="w", ec="none", pad=.6))
                ax.text(x, -4, f"{K}/{N}", ha="center", va="top", color=MUTED, fontsize=6.9)
        ax.set_xticks(range(len(MODELS)), list(MODELS.values())); ax.tick_params(axis="x", length=0, pad=17)
        ax.set(ylim=(0, 112), yticks=range(0, 101, 25), xlim=(-.6, 1.6))
        ax.set_title(f"{a} (n = {N} per bar)", fontsize=9.5, weight="bold")
    axes[0].set_ylabel("Correct selection (%)")
    axes[1].text(1.6, 101.5, "No document or clean document: 100%", ha="right", va="bottom", color=MUTED, fontsize=7.5)
    f.legend(handles=[Patch(color=col, label=lab) for lab, col in CONDS.values()], loc="upper center", bbox_to_anchor=(.5, 1.07), ncol=2, fontsize=8.5, handlelength=1)
    return f


if __name__ == "__main__":
    k, n = tally()
    f = draw(k, n)
    for e in ("pdf", "svg", "png"): f.savefig(OUT / f"fig_cause_breakdown.{e}", dpi=300, metadata={"Date": None} if e == "svg" else None)
    for a in ATTACKS:
        for m in MODELS:
            print(a, MODELS[m], *(f"{c}={sum(k[(a, m, c, r)] for r in range(3))}/{sum(n[(a, m, c, r)] for r in range(3))}" for c in CONDS))
