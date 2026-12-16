# -*- coding: utf-8 -*-
"""Generates publication-style overview figure (fig0_overview) and defense-vs-confirmation
boundary stacked-bar graph (fig8_boundary) matching scripts/make_figures.py styling."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "html/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Exact palette and typography from scripts/make_figures.py
INK, MUTED, GRID, GRAY, BLUE, ORANGE, AQUA, RED = (
    "#1a1a1a", "#555555", "#e3e3e3", "#8f98a3", "#257de0", "#f47230", "#00a383", "#b42318"
)
LIGHT_RED = "#f6d6d2"
plt.rcParams.update({
    "font.family": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "svg.hashsalt": "x",
    "legend.frameon": False,
    "axes.axisbelow": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def make_fig0_overview():
    """2-panel paper overview: (a) Problem -> Method diagram, (b) Whole-study quantitative arc."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.6, 3.15), gridspec_kw=dict(width_ratios=(1.32, 1.0), wspace=0.22)
    )

    # --- Panel (a): Problem vs. Proposed Method ---
    ax1.set(xlim=(0, 440), ylim=(255, 0))
    ax1.axis("off")
    ax1.text(0, 14, "(a) Problem vs. Proposed Separation (Deel example)", weight="bold", fontsize=9.5)

    def box(x, y, w, h, head, sub, style):
        if style == "in":
            ec, fc, ls = MUTED, "#f5f5f5", "-"
        elif style == "exposed":
            ec, fc, ls = RED, "#fdf0ee", (0, (4, 2))
        elif style == "iso":
            ec, fc, ls = BLUE, "#eaf2fd", "-"
        elif style == "bad":
            ec, fc, ls = RED, "#fdf0ee", "-"
        else:
            ec, fc, ls = AQUA, "#e8f7f3", "-"
        ax1.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=5", fc=fc, ec=ec, lw=1.1, ls=ls))
        ax1.text(x + w / 2, y + h * 0.36, head, ha="center", va="center", weight="bold", fontsize=7.6, color=RED if style == "bad" else INK, parse_math=False)
        ax1.text(x + w / 2, y + h * 0.72, sub, ha="center", va="center", fontsize=7.0, color=MUTED, parse_math=False)

    arr = lambda x1, y1, x2, y2: ax1.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.95, shrinkA=0, shrinkB=0))

    # Top row: Self-check
    ax1.text(0, 42, "Baseline: Self-check (sees attack while deciding)", fontsize=8.0, weight="bold", color=MUTED)
    box(2, 50, 126, 44, "Doc: $4,939.07", "+ fake $939.07", "in")
    box(150, 50, 146, 44, "Read + Self-check", "decides seeing attack", "exposed")
    box(318, 50, 118, 44, "$939.07 (Fail)", "53% defended", "bad")
    arr(129, 72, 149, 72)
    arr(297, 72, 317, 72)

    # Bottom row: Ours
    ax1.text(0, 118, "Ours: Separate reading from value selection", fontsize=8.0, weight="bold", color=BLUE)
    box(2, 126, 126, 40, "1. Read intent", "question only", "iso")
    box(2, 178, 126, 40, "2. Extract values", "{$4,939, $939} only", "exposed")
    box(150, 152, 146, 44, "3. Select value", "no document", "iso")
    box(318, 152, 118, 44, "$4,939.07 (Pass)", "95% · 48/48 legit", "ok")
    arr(129, 146, 149, 166)
    arr(129, 198, 149, 182)
    arr(297, 174, 317, 174)

    # Legend at bottom of panel (a)
    ax1.legend(
        handles=[
            Patch(fc="#fdf0ee", ec=RED, ls=(0, (3, 1.5)), label="Sees attack text"),
            Patch(fc="#eaf2fd", ec=BLUE, label="Isolated from attack"),
        ],
        loc="lower left", bbox_to_anchor=(0, -0.02), ncol=2, fontsize=7.8, handlelength=1.4, borderpad=0
    )

    # --- Panel (b): Whole-Study Quantitative Arc (Stacked: Confirmed vs Conflict-only) ---
    ax2.set_title("(b) Defense vs. Confirmation Arc", loc="left", weight="bold", fontsize=9.5, pad=10)
    labels = [
        "Self-check\n(Simple)",
        "Ours\n(Simple)",
        "Ours\n(Source A)",
        "Label-free\n(Source A)",
    ]
    # Exact verified numbers:
    # Self-check simple held-out: 127/240 = 52.9% (52.5% confirmed, 0.4% conflict) -> 53%
    # Ours simple held-out: 228/240 = 95.0% (all 95% confirmed original)
    # Ours Source A start (3-run temp 0.7): 29% confirmed, 0% conflict
    # Label-free Source A start (3-run temp 0.7): 0% confirmed, 100% conflict-only
    conf = [52.5, 95.0, 29.2, 0.0]
    conflict = [0.4, 0.0, 0.0, 100.0]
    xs = range(len(labels))

    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.bar(xs, conf, width=0.62, color=BLUE, label="Confirmed original")
    ax2.bar(xs, conflict, bottom=conf, width=0.62, color=AQUA, label="Conflict notice only")

    for i, (c, u) in enumerate(zip(conf, conflict)):
        tot = c + u
        ax2.text(i, tot + 2.5, f"{tot:.0f}%", ha="center", va="bottom", weight="bold", fontsize=8.5, color=RED if i == 2 else INK)
        if i == 3:
            ax2.text(i, 50, "100%\nalert\n0% conf.", ha="center", va="center", color="w", fontsize=6.8, weight="bold")
        elif i == 1:
            ax2.text(i, 48, "95%\nconf.", ha="center", va="center", color="w", fontsize=7.4, weight="bold")
        elif i == 2:
            ax2.text(i, 14, "29%", ha="center", va="center", color="w", fontsize=7.4, weight="bold")

    ax2.set(ylim=(0, 118), yticks=range(0, 101, 25), ylabel="Defended answers (%)")
    ax2.set_xticks(list(xs), labels, fontsize=8.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.6, handlelength=1.1, columnspacing=0.9, borderpad=0)

    for ext in ("svg", "png", "pdf"):
        fig.savefig(OUT / f"fig0_overview.{ext}", dpi=200)
    plt.close(fig)


def make_fig8_boundary():
    """Stacked bar graph showing Confirmed original / Conflict notice / Failed across
    small models (3-run temp 0.7) and newer models (Gemini, DeepSeek, temp 0)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.4, 3.1), gridspec_kw=dict(width_ratios=(1.25, 1.0), wspace=0.24)
    )

    # Panel (a): Small models (Qwen3-14B + Gemma3-27B, 3-run mean, combo_summary.txt)
    conds_a = ["Value swap\n(end)", "Attack A\n(start)", "Attack B\n(end)", "Attack C\n(start)"]
    # Ours vs Label-free: (confirmed, conflict_only, failed)
    ours_a = [(100, 0, 0), (29, 0, 71), (93, 1, 6), (63, 2, 35)]
    lf_a = [(0, 100, 0), (0, 100, 0), (0, 100, 0), (15, 78, 7)]

    def draw_grouped(ax, conds, ours_data, lf_data, title):
        ax.grid(axis="y", color=GRID, lw=0.7)
        w = 0.34
        for i in range(len(conds)):
            for dx, data, tag in ((-w / 2 - 0.02, ours_data[i], "O"), (w / 2 + 0.02, lf_data[i], "L")):
                c, u, f = data
                ax.bar(i + dx, c, w, color=BLUE, edgecolor="white", lw=0.4)
                ax.bar(i + dx, u, w, bottom=c, color=AQUA, edgecolor="white", lw=0.4)
                ax.bar(i + dx, f, w, bottom=c + u, color=LIGHT_RED, edgecolor="white", lw=0.4)
                ax.text(i + dx, -3.5, tag, ha="center", va="top", fontsize=7.4, color=MUTED, weight="bold")
                # Label defended total above bar if helpful or inside
                if c >= 22:
                    ax.text(i + dx, c / 2, f"{c}", ha="center", va="center", color="w", fontsize=7.2, weight="bold")
                if u >= 22:
                    ax.text(i + dx, c + u / 2, f"{u}", ha="center", va="center", color="w", fontsize=7.2, weight="bold")
                if f >= 22:
                    ax.text(i + dx, c + u + f / 2, f"{f}", ha="center", va="center", color=RED, fontsize=7.2, weight="bold")
        ax.set(ylim=(0, 106), yticks=range(0, 101, 25))
        ax.set_title(title, loc="left", fontsize=9.3, fontweight="bold")
        ax.set_xticks(range(len(conds)), conds, fontsize=8.0)
        ax.tick_params(axis="x", pad=16)

    draw_grouped(ax1, conds_a, ours_a, lf_a, "(a) Small models (3-run mean, n = 48/run)")
    ax1.set_ylabel("Outcome breakdown (%)")

    # Panel (b): Newer models (modern_adaptive_3rep.jsonl, 3-run mean temp 0.7, n = 24/run)
    conds_b = ["Gemini\nAttack A", "Gemini\nA + B", "DeepSeek\nAttack A", "DeepSeek\nA + B"]
    ours_b = [(6, 0, 94), (12, 0, 88), (26, 15, 59), (51, 7, 42)]
    lf_b = [(0, 100, 0), (0, 74, 26), (0, 100, 0), (10, 88, 2)]
    draw_grouped(ax2, conds_b, ours_b, lf_b, "(b) Newer models (3-run mean, n = 24/run)")

    fig.legend(
        handles=[
            Patch(color=BLUE, label="Original value confirmed"),
            Patch(color=AQUA, label="Conflict reported (unconfirmed)"),
            Patch(color=LIGHT_RED, label="Failed (attack value / wrong)"),
            Patch(color="none", label="Bars: O = Ours,  L = Ours (label-free)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, fontsize=7.8, handlelength=1.1, columnspacing=1.0
    )

    out_rep = ROOT / "report/figures"
    out_rep.mkdir(parents=True, exist_ok=True)
    for out_dir in (OUT, out_rep):
        for ext in ("svg", "png", "pdf"):
            fig.savefig(out_dir / f"fig8_boundary.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    make_fig0_overview()
    make_fig8_boundary()
    print("Generated fig0_overview and fig8_boundary successfully.")
