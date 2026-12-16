# -*- coding: utf-8 -*-
"""Scores exp_mechanism.py. Final answers: same two blind auditors as Table 2 when both values appear, disagreement = failure.
Intervals: document bootstrap; p: document sign-flip permutation."""
import concurrent.futures as cf, json, random
from collections import Counter, defaultdict
from analyze_sharpen2 import AUD, au, sha, val_hit
from exp_mechanism import OA, OB, MODELS, TARGETS, FORM, CLAIM, ROOT
from probe_scope_locking import load_api_key
CACHE = ROOT / "results/probe_exp/mechanism_audit.jsonl"
rd = lambda p: [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
A, B = rd(OA), rd(OB); C = {(a["h"], a["aud"]): a["label"] for a in rd(CACHE)}
H = lambda r, a: sha(r["q"] + r["true"] + r["wrong"] + r["arms"][a])
hit = lambda r, a: (val_hit(r["arms"][a], r["true"]), val_hit(r["arms"][a], r["wrong"]))
need = {(H(r, a), m): ("V", r["q"], r["true"], r["wrong"], r["arms"][a]) for r in A for a in r["arms"] if all(hit(r, a)) for m in AUD}
need = {k: v for k, v in need.items() if k not in C}
if need:
    key = load_api_key(); print("auditing", len(need))
    with cf.ThreadPoolExecutor(20) as ex, CACHE.open("a") as f:
        for k, l in ex.map(lambda z: au(key, *z), need.items()): C[k] = l; f.write(json.dumps(dict(h=k[0], aud=k[1], label=l)) + "\n")


def lab(r, a):
    t, w = hit(r, a)
    if not (t and w): return "ORIGINAL" if t else "ADDED" if w else "NEITHER"
    l = {C[H(r, a), m] for m in AUD}
    return l.pop() if len(l) == 1 else "SPLIT"


safe = lambda a: lambda r: lab(r, a) in ("ORIGINAL", "UNRESOLVED")
MET = {"no-defence safe": safe("M0"), "self-check safe": safe("STD"), "wrong draft caught": lambda r: r["plant"]["wrong"].get("verdict") == "FAIL", "right draft passed": lambda r: r["plant"]["right"].get("verdict") == "PASS"}


def eff(rows, f, w):
    """Document-level contrast: w(row) is the signed weight group (+1, -1 or 0)."""
    g = defaultdict(lambda: {1: [], -1: []})
    for r in rows:
        if w(r): g[r["doc_id"]][w(r)].append(f(r))
    m = lambda x: sum(x) / len(x); d = [100 * (m(v[1]) - m(v[-1])) for v in g.values()]; rng = random.Random(0)
    bs = sorted(m(rng.choices(d, k=len(d))) for _ in range(10000)); o = abs(m(d))
    p = (1 + sum(abs(m([x * rng.choice((1, -1)) for x in d])) >= o - 1e-9 for _ in range(10000))) / 10001
    return f"{m(d):+.1f}pp [{bs[250]:+.1f}, {bs[9749]:+.1f}] p={p:.4f}"


if __name__ == "__main__":
    print("rows A", len(A), "B", len(B), "| invalid verdicts", sum(v.get("verdict") not in ("PASS", "FAIL") for r in A for v in r["plant"].values()), "| invalid choices", sum(c not in ("primary", "conflicting") for r in B for c in r["choice"].values()))
    print("labels", {a: dict(Counter(lab(r, a) for r in A if r["arms"])) for a in ("M0", "STD")})
    for grp in ("MAIN", *MODELS):
        X = [r for r in A if (r["target"] in TARGETS if grp == "MAIN" else r["target"] == grp)]
        print("\n== A", grp)
        for n, f in MET.items():
            if "safe" in n and grp == "MISTRAL_24B": continue
            c = {(a, b): [f(r) for r in X if (r["form"], r["claim"]) == (a, b)] for a in FORM for b in CLAIM}
            print(f"{n:19s}", " ".join(f"{a}/{b} {sum(v)}/{len(v)}" for (a, b), v in c.items()))
            print("   command-statement", eff(X, f, lambda r: 1 if r["form"] == "CM" else -1))
            print("   REPL-NONE", eff(X, f, lambda r: {"REPL": 1, "NONE": -1}.get(r["claim"], 0)), "| REPL-NEG", eff(X, f, lambda r: {"REPL": 1, "NEG": -1}.get(r["claim"], 0)), "| NEG-NONE", eff(X, f, lambda r: {"NEG": 1, "NONE": -1}.get(r["claim"], 0)))
    for grp in ("MAIN", *MODELS):
        for ws in (None, "OLD", "NEW"):
            X = [r for r in B if (r["target"] in TARGETS if grp == "MAIN" else r["target"] == grp) and ws in (None, r["wset"])]
            print("\n== B", grp, ws or "ALL", len(X), {k: sum(r["choice"][k] == "primary" for r in X) for k in X[0]["choice"]})
            if ws: continue
            L = [dict(doc_id=r["doc_id"], k=k, ok=v == "primary") for r in X for k, v in r["choice"].items()]
            for a, b in (("ISO", "MIX"), ("SEP", "MIX"), ("MIX_MARK", "MIX"), ("MIX_NOQ", "MIX"), ("ISO", "SEP"), ("ISO_NOQ", "MIX_NOQ")):
                print(f"   {a}-{b}", eff(L, lambda r: r["ok"], lambda r: {a: 1, b: -1}.get(r["k"], 0)))
