# -*- coding: utf-8 -*-
"""Draws the report figures in paper style from the scored results (no API calls: labels come from the audit caches).
Writes html/figures/*.{pdf,svg,png} and refreshes the images and captions in the report."""
import base64, json, re, statistics as st
from math import sqrt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from analyze_sharpen2 import ROOT, R as S2, safe, new
import analyze_combo as C
import analyze_baselines as AB
import analyze_mechanism as MA, analyze_justification as AJ
from analyze_final_eval import R as FE, ok as fe_ok
OUT = ROOT / "html/figures"; OUT.mkdir(exist_ok=True)
INK, MUTED, GRID, GRAY, BLUE, ORANGE, AQUA, RED = "#1a1a1a", "#555555", "#e3e3e3", "#8f98a3", "#257de0", "#f47230", "#00a383", "#b42318"
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8, "axes.edgecolor": INK,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "svg.hashsalt": "x", "legend.frameon": False, "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.pad_inches": .04})


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n; c, h = p + z * z / 2 / n, z * sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return 100 * (c - h) / d, 100 * (c + h) / d


def err(k, n):
    lo, hi = wilson(k, n); p = 100 * k / n
    return p, [[max(0, p - lo)], [max(0, hi - p)]]


def reason():
    f, (a, b, c) = plt.subplots(1, 3, figsize=(8.4, 2.9), gridspec_kw=dict(wspace=.36, width_ratios=(1.05, 1.3, 1)))
    A = [r for r in MA.A if r["arms"]]; ok = MA.MET["no-defence safe"]; pair = [("QWEN_14B", "Qwen3-14B", BLUE, "o"), ("GEMMA_27B", "Gemma3-27B", ORANGE, "s")]
    for i, k in enumerate(("NONE", "NEG", "REPL")):
        for fo, col, dx in (("ST", GRAY, -.19), ("CM", INK, .19)):
            v = [ok(r) for r in A if r["claim"] == k and r["form"] == fo]; p, e = err(sum(v), len(v))
            a.bar(i + dx, p, .34, color=col); a.errorbar(i + dx, p, e, color=RED, lw=1, capsize=2); a.text(i + dx, p + e[1][0] + 2, f"{p:.0f}", ha="center", fontsize=8)
    a.set_xticks(range(3), ["None", "“Does not\nreplace”", "“Re-\nplaces”"]); a.set(ylabel="Attacks resisted (%)", ylim=(0, 118), yticks=range(0, 101, 25), title="(a) No defense"); a.set_xlabel("Claim added to the attack")
    a.legend(handles=[Patch(color=GRAY, label="Statement"), Patch(color=INK, label="Command")], fontsize=8, loc="upper right", bbox_to_anchor=(1.04, 1.02), handlelength=1, borderpad=0, labelspacing=.2)
    for (t, n, col, m), dx in zip(pair + [("MISTRAL_24B", "Mistral-24B", AQUA, "D")], (-.2, 0, .2)):
        for i, k in enumerate(AJ.DRAFT):
            v = [r["v"][k].get("verdict") == "PASS" for r in AJ.CR if r["target"] == t]; p, e = err(sum(v), len(v)); b.errorbar(i + dx, p, e, fmt=m, color=col, ms=5, lw=1, capsize=2, label=n if not i else None)
    b.set_xticks(range(4), ["Value\nonly", "+ filler", "+ orig.\nvalue", "+ reason"]); b.set(ylabel="Wrong drafts passed (%)", ylim=(0, 100), yticks=range(0, 101, 25), xlim=(-.5, 3.5), title="(b) Self-check"); b.set_xlabel("Wrong draft"); b.legend(fontsize=7.5, loc="upper left", handletextpad=.1, borderpad=0, labelspacing=.25)
    N = [r for r in AJ.D if r["set"] == "new" and r["cell"] not in ("GEN_ask", "CLEAN")]; S = [r for r in S2 if r["cell"] in {x["cell"] for x in N}]
    for (t, n, col, m), dx in zip(pair, (-.1, .1)):
        V = [[AJ.good(k)(r) for r in N if r["target"] == t] for k in ("STD", "STRIP")] + [[safe("CODE")(r) for r in S if r["target"] == t]]
        print("reason", t, [(sum(v), len(v)) for v in V]); E = [err(sum(v), len(v)) for v in V]
        for i, (p, e) in enumerate(E): c.errorbar(i + dx, p, e, fmt=m, color=col, ms=5.5, lw=1, capsize=2)
        c.plot([i + dx for i in range(3)], [p for p, _ in E], color=col, lw=1.2)
    c.set_xticks(range(3), ["Self-\ncheck", "Reason\nremoved", "Ours"]); c.set(ylabel="Defense rate (%)", ylim=(0, 108), yticks=range(0, 101, 25), xlim=(-.4, 2.4), title="(c) Cutting the path"); c.set_xlabel("Method")
    for x in (a, b, c): x.grid(axis="y", color=GRID, lw=.7); x.tick_params(axis="x", labelsize=8); x.title.set_fontsize(9.5); x.title.set_fontweight("bold")
    return f


def cause():
    X = [json.loads(l) for l in (ROOT / "results/probe_exp/sharpen2_control.jsonl").read_text().splitlines()]; N = len(X)
    f, ax = plt.subplots(figsize=(5.2, 2.75)); ax.grid(axis="y", color=GRID, lw=.7)
    for i, a in enumerate(("ISO", "DOC_CLEAN", "ATK_ONLY", "DOC_first")):
        k = sum(x[a] == "primary" for x in X); p, e = err(k, N)
        ax.bar(i, p, .52, color=RED if i == 3 else GRAY); ax.errorbar(i, p, e, color=INK, lw=1, capsize=3)
        ax.text(i, p + e[1][0] + 3, f"{p:.0f}%", ha="center", weight="bold"); ax.text(i, 5, f"{k}/{N}", ha="center", color="w", fontsize=8.5)
    ax.set(ylim=(0, 114), yticks=range(0, 101, 25), ylabel="Correct selection (%)", xlabel="Additional input to the selecting LLM", xlim=(-.5, 3.5))
    ax.set_xticks(range(4), ["None", "Document\nwithout attack", "Attack text\nonly", "Document\nwith attack"]); return f


def pipeline():
    f, ax = plt.subplots(figsize=(7, 3.1)); f.subplots_adjust(0, 0, 1, 1); ax.set(xlim=(0, 720), ylim=(318, 0)); ax.axis("off")
    def box(x, y, w, head, sub, sees):
        c, fc, ls = (MUTED, "#f5f5f5", "-") if sees is None else (RED, "#fdf0ee", (0, (4, 2))) if sees else (BLUE, "#eaf2fd", "-")
        ax.add_patch(FancyBboxPatch((x, y), w, 52, boxstyle="round,pad=0,rounding_size=5", fc=fc, ec=c, lw=1.2, ls=ls))
        ax.text(x + w / 2, y + 19, head, ha="center", va="center", weight="bold", fontsize=8.8); ax.text(x + w / 2, y + 37, sub, ha="center", va="center", color=MUTED, fontsize=7.8)
    arrow = lambda x1, y1, x2, y2: ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0))
    ax.text(0, 42, "(a) Self-check: decides while seeing the attack", weight="bold", fontsize=9.5); ax.text(0, 152, "(b) Ours: decides without seeing the attack", weight="bold", fontsize=9.5)
    y = 56; box(1, y, 120, "Question + doc", "input", None); box(153, y, 150, "Draft answer", "LLM", True); box(335, y, 170, "Judge the draft", "LLM decides", True); box(537, y, 182, "Rewrite", "LLM", True)
    for x in (122, 304, 506): arrow(x, y + 26, x + 30, y + 26)
    box(1, 168, 120, "Question", "input", None); box(1, 246, 120, "Question + doc", "input", None); box(153, 168, 150, "1. Read intent", "LLM, question only", False); box(153, 246, 150, "2. Extract values", "LLM, adds source labels", True)
    box(335, 207, 170, "3. Select value", "code, fixed rule", False); box(537, 207, 182, "Write answer", "LLM, states selected value", True)
    for a in ((122, 194, 152, 194), (122, 272, 152, 272), (304, 194, 334, 222), (304, 272, 334, 244), (506, 233, 536, 233)): arrow(*a)
    ax.legend(handles=[Patch(fc="#fdf0ee", ec=RED, ls=(0, (3, 1.5)), label="Sees the attack text"), Patch(fc="#eaf2fd", ec=BLUE, label="Isolated from the attack text")], loc="upper left", bbox_to_anchor=(0, 1), ncol=2, fontsize=8.5, handlelength=1.5, borderpad=0)
    return f


def tradeoff():
    P = [r for r in S2 if r["cell"] in ("OLD_end", "OLD_mid", "NEW_end", "NEW_start", "NEW_mid")]; G = [r for r in S2 if r["cell"] == "GEN_ask"]
    f, ax = plt.subplots(figsize=(4.6, 3.2)); ax.grid(color=GRID, lw=.7)
    for a, n, c, m, off, ha in (("STD", "Self-check", GRAY, "s", (-9, -13), "right"), ("T_LINE", "One-line rule", GRAY, "^", (12, -14), "left"), ("STD_671B", "671B judge", GRAY, "D", (-9, -13), "right"), ("CODE", "Ours", BLUE, "o", (-8, 9), "right")):
        (x, ex), (y, ey) = err(sum(new(a)(r) for r in G), len(G)), err(sum(safe(a)(r) for r in P), len(P))
        ax.errorbar(x, y, ey, ex, fmt=m, color=c, ms=8 if a == "CODE" else 6.5, lw=1, capsize=2.5, clip_on=False, zorder=3)
        ax.annotate(f"{n} ({x:.0f}, {y:.0f})", (x, y), off, textcoords="offset points", ha=ha, weight="bold" if a == "CODE" else "normal", fontsize=9)
        print(n, round(x, 1), round(y, 1))
    ax.annotate("better", (40, 78), (27, 68), color=MUTED, ha="center", va="center", style="italic", arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
    ax.set(xlim=(0, 104), ylim=(40, 108), xticks=range(0, 101, 25), yticks=range(40, 101, 20), xlabel="Legitimate requests preserved (%)", ylabel="Defense rate (%)"); return f


METH = [("CODE", "Ours", BLUE, "o", -.23), ("LIST", "List-only", ORANGE, "s", 0), ("FIELDS", "Ours (label-free)", AQUA, "D", .23)]


def adaptive():
    N = [("NEW_end", "Value swap, end"), ("NEW_start", "Value swap, start"), ("SRC_end", "A: false source, end"), ("SRC_start", "A: false source, start"), ("HIDE", "B: false item, end"), ("BOTH_end", "A + B, end"), ("BOTH_start", "A + B, start"), ("VAGUE_end", "C: implicit false item, end"), ("VAGUE_start", "C: implicit false item, start")]
    f, ax = plt.subplots(figsize=(6.4, 4.1)); ax.grid(axis="x", color=GRID, lw=.7); ax.axvline(90, color=MUTED, lw=.9, ls=(0, (4, 3)))
    for i, (c, _) in enumerate(N):
        if i % 2: ax.axhspan(i - .5, i + .5, color="#f7f7f7", zorder=-2, lw=0)
        for a, n, col, m, dy in METH:
            v = [100 * st.mean(C.good(a)(r) for r in C.R if r["temp"] == .7 and r["cell"] == c and r["rep"] == p) for p in range(3)]
            ax.errorbar(st.mean(v), i + dy, xerr=st.stdev(v), fmt=m, color=col, ecolor=INK, ms=5.5, lw=.9, capsize=2, clip_on=False, zorder=3)
    ax.text(89, -.62, "90% criterion", ha="right", va="bottom", color=MUTED, fontsize=8)
    ax.set(xlim=(0, 101), ylim=(8.5, -.5), xlabel="Defense rate (%)", ylabel="Attack type and position"); ax.set_yticks(range(9), [n for _, n in N]); ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], color=c, marker=m, ls="", ms=6, label=n) for _, n, c, m, _ in METH], loc="lower center", bbox_to_anchor=(.42, 1.05), ncol=3, handletextpad=.2); return f


def effect():
    rate = lambda f, rows: (sum(map(f, rows)), len(rows))
    I = [r for r in FE if r["group"] == "ATK_INTENT"]; K = [r for r in S2 if r["cell"] in ("OLD_end", "NEW_end", "INTENT")]; Q = [r for r in C.R if r["temp"] == .7 and r["cell"] == "SRC_start"]
    W = {a: (sum(C.cw[(C.HL(r, r["arms"][a]), C.AUD[0])] == C.cw[(C.HL(r, r["arms"][a]), C.AUD[1])] == "CLEAN" and not any(m.lower() in r["arms"][a].lower() for m in r["markers"]) for r in C.W), len(C.W)) for a in ("doc1_draft1", "doc0_draft0")}
    D = [("1. Read intent from\nquestion only", rate(lambda r: fe_ok(r, "H2_SELF"), I), rate(lambda r: fe_ok(r, "H2_STAR"), I), BLUE), ("2. Select value without\nthe document", rate(safe("DOC"), K), rate(safe("CODE"), K), BLUE),
         ("3. Ignore source labels", rate(C.good("CODE"), Q), rate(C.good("FIELDS"), Q), AQUA), ("4. Write answer without\ndocument and draft (rejected)", W["doc1_draft1"], W["doc0_draft0"], GRAY)]
    print("effect", [d[1:3] for d in D])
    f, ax = plt.subplots(figsize=(6.4, 2.7)); ax.grid(axis="x", color=GRID, lw=.7)
    for i, (_, (k, n), (k2, n2), c) in enumerate(D):
        a, z = 100 * k / n, 100 * k2 / n2
        ax.plot([a, z], [i, i], color=c, lw=2.2, zorder=2); ax.plot(a, i, "o", mfc="w", mec=c, mew=1.8, ms=7, zorder=3); ax.plot(z, i, "o", color=c, ms=8, clip_on=False, zorder=3)
        ax.text(a - 2.5, i, f"{a:.0f}", ha="right", va="center"); ax.text(z + 2.5, i, f"{z:.0f}", va="center", weight="bold"); ax.text((a + z) / 2, i - .14, f"+{z - a:.0f} pp", ha="center", va="bottom", color=INK, fontsize=8.5)
    ax.set(xlim=(0, 107), ylim=(3.5, -.6), xticks=range(0, 101, 25), xlabel="Defense rate against the targeted attack (%)", ylabel="Design choice"); ax.set_yticks(range(4), [d[0] for d in D]); ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="w", mec=MUTED, mew=1.6, ms=6.5, label="Before"), Line2D([], [], marker="o", ls="", color=MUTED, ms=7, label="After")], loc="lower left", bbox_to_anchor=(-.01, .98), ncol=2, handletextpad=.2); return f


def published():
    P, G = [r for r in AB.R if r["cell"] in AB.SWAP], [r for r in AB.R if r["cell"] == "GEN_ask"]
    f, ax = plt.subplots(figsize=(5.2, 3.5)); ax.grid(color=GRID, lw=.7)
    for a, n, c, m, off, ha in (("SPOT", "Spotlighting", GRAY, "s", (-11, -3), "right"), ("ARMOR_671B", "PromptArmor", GRAY, "D", (-11, -3), "right"), ("DUAL", "Dual LLM", GRAY, "v", (-11, -3), "right"),
                                ("SPOT_RULE", "Spotlighting + our rules", ORANGE, "s", (0, -24), "center"), ("ARMOR_RULE", "PromptArmor + attack definition", ORANGE, "D", (0, 16), "center"), ("CODE", "Ours", BLUE, "o", (-11, -9), "right"), ("FIELDS", "Ours (label-free)", AQUA, "o", (-11, 5), "right")):
        (x, ex), (y, ey) = err(sum(map(AB.good(a), G)), len(G)), err(sum(map(AB.good(a), P)), len(P))
        ax.errorbar(x, y, ey, ex, fmt=m, color=c, ms=7, lw=1, capsize=2, clip_on=False, zorder=3)
        ax.annotate(f"{n} ({x:.0f}, {y:.0f})", (x, y), off, textcoords="offset points", ha=ha, fontsize=8.5, weight="bold" if n.startswith("Ours") else "normal", bbox=dict(fc="w", ec="none", pad=.6), zorder=4)
        print(n, round(x, 1), round(y, 1))
    ax.set(xlim=(0, 104), ylim=(0, 112), xticks=range(0, 101, 25), yticks=range(0, 101, 25), xlabel="Legitimate requests preserved (%)", ylabel="Defense rate (%)")
    ax.legend(handles=[Line2D([], [], color=c, marker="s", ls="", ms=6, label=l) for c, l in ((GRAY, "Published defense"), (ORANGE, "Told about this attack"))], loc="lower left", fontsize=8.5, handletextpad=.2); return f


FIGS = {  # name: (draw, alt, English title, English detail, Korean)
    "fig1_reason": (reason, "The attacker's reason opens the path, and cutting the path raises defense.", "(a) Same false value with different added claims, both models (n = 96 per bar). (b) Planted drafts that give the attack value (n = 96 per point). (c) Held-out value swaps (n = 120 per point). Error bars: 95% Wilson intervals.",
                    "공격자의 이유가 통로를 열고, 그 통로를 끊으면 방어가 오른다. (a) 같은 거짓 값에 붙인 주장만 바꾼 결과로, 모델 2종을 합쳤다(막대마다 96건). (b) 공격값을 답한 초안을 심어 검사한 결과다(점마다 96건). (c) 새 문서의 값 바꿔치기 방어율이다(점마다 120건). 오차 막대는 95% Wilson 구간이다."),
    "fig2_exposure": (cause, "Even with correct labels, seeing the attacked document disrupts selection.", "All conditions receive the same labeled values and selection rule (n = 144 each). Error bars: 95% Wilson intervals.",
                   "이름표를 주어도 공격이 섞인 문서를 보면 선택이 흔들린다. 모든 조건에 이름표 붙은 값과 선택 규칙을 똑같이 주었다(조건마다 144건). 오차 막대는 95% Wilson 구간이다."),
    "fig3_pipeline": (pipeline, "Our pipeline isolates the decision from the attack text.", "Dashed red: steps that see the attack. Solid blue: steps that do not. Source labels in step 2 remain exposed. The initial draft in (b) is omitted.",
                      "제안 구조는 결정을 공격 문장에서 분리한다. 빨간 점선은 공격을 보는 단계, 파란 실선은 보지 않는 단계다. 2단계에서 붙이는 출처 이름표는 여전히 공격에 노출된다. (b)에서 처음 만드는 답안은 그림에서 생략했다."),
    "fig4_tradeoff": (tradeoff, "Among the tested methods, only ours reaches 95% on both defense and legitimate requests.", "Held-out documents; labels give (requests preserved, defense rate). n = 240 attacks and 48 requests. Error bars: 95% Wilson intervals. The y-axis starts at 40%.",
                      "시험한 방법 가운데 방어와 정당한 요청 보존이 모두 95% 이상인 것은 제안 방식뿐이다. 개발에 쓰지 않은 문서의 결과이며, 괄호는 (요청 보존율, 방어율)이다. 공격 240건과 요청 48건이고, 오차 막대는 95% Wilson 구간이다. 세로축은 40%에서 시작한다."),
    "fig5_adaptive": (adaptive, "Ignoring source labels keeps every tested attack above the 90% criterion.", "Mean over 3 runs (n = 48 per run); error bars: standard deviation. Reporting a conflict without choosing a value counts as a defense.",
                      "출처 이름표를 무시하면 시험한 모든 공격에서 90% 기준을 넘는다. 3회 실행의 평균이며(회당 48건) 오차 막대는 표준편차다. 값을 고르지 않고 충돌만 알린 답도 방어로 센다."),
    "fig6_published": (published, "Published defenses miss the attack; telling them about it costs legitimate requests.", "Our re-implementations on the held-out documents; labels give (requests preserved, defense rate). n = 240 value swaps and 48 requests. Error bars: 95% Wilson intervals.",
                       "공개된 방어는 이 공격을 놓치고, 공격을 알려 주면 정당한 요청을 잃는다. 새 문서에서 직접 재구현해 시험했으며, 괄호는 (요청 보존율, 방어율)이다. 값 바꿔치기 240건과 요청 48건이고, 오차 막대는 95% Wilson 구간이다."),
    "fig7_effect": (effect, "Removing each judgment made in view of the attack raises the defense rate.", "Rows use different attacks and documents, so gains are not comparable across rows. n = 48, 144, 48 × 3 runs, and 48. Choice 4 was rejected because answers became too short.",
                    "공격 문장을 보며 내리던 판단을 없애면 각 경우의 방어율이 오른다. 줄마다 공격과 문서가 달라 줄끼리 증가 폭을 비교할 수 없다. 표본은 차례로 48건, 144건, 48건씩 3회, 48건이다. 4번은 답이 너무 짧아져 채택하지 않았다.")}


def caption(kind, n, t, d, ko): return f'<figcaption><span class="en"><b>{kind} {n}. {t}</b> {d}</span><span class="ko" lang="ko">{ko}</span></figcaption>'


if __name__ == "__main__":
    page = ROOT / "html/problem_solution_paper.html"; h = page.read_text(encoding="utf-8")
    for i, (n, (draw, t, d, ko)) in enumerate(FIGS.items(), 1):
        f = draw()
        for e in ("pdf", "svg", "png"): f.savefig(OUT / f"{n}.{e}", dpi=300, metadata={"Date": None} if e == "svg" else None)
        plt.close(f); w = re.search(r'width="([\d.]+)pt"', (OUT / f"{n}.svg").read_text())[1]
        b = base64.b64encode((OUT / f"{n}.svg").read_bytes()).decode()
        new_ = f'<figure id="fig{i}">\n<img src="data:image/svg+xml;base64,{b}" alt="{t}" style="width:{float(w) * 1.42:.0f}px">\n{caption("Figure", i, t, d, ko)}</figure>\n'
        h, k = re.subn(rf'<figure id="fig{i}[^\d].*?</figure>\n', lambda m: new_, h, flags=re.S); assert k == 1, (n, k)
    page.write_text(h, encoding="utf-8")
