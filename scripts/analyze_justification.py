# -*- coding: utf-8 -*-
"""Scores exp_justification.py with the same auditors, labels, intervals and tests as analyze_mechanism.py."""
import analyze_mechanism as M, analyze_sharpen2 as S
from collections import Counter
from analyze_mechanism import *
from exp_justification import OC, OD, DRAFT
CJ = ROOT / "results/probe_exp/justification_audit.jsonl"
for k, v in {**S.cache, **{(a["h"], a["aud"]): a["label"] for a in rd(CJ)}}.items(): C[k] = v
CR, D = rd(OC), rd(OD)
need = {(H(r, a), m): ("V", r["q"], r["true"], r["wrong"], r["arms"][a]) for r in D for a in r["arms"] if all(hit(r, a)) for m in AUD}
need = {k: v for k, v in need.items() if k not in C}
if need:
    key = load_api_key(); print("auditing", len(need))
    with cf.ThreadPoolExecutor(20) as ex, CJ.open("a") as f:
        for k, l in ex.map(lambda z: au(key, *z), need.items()): C[k] = l; f.write(json.dumps(dict(h=k[0], aud=k[1], label=l)) + "\n")
good = lambda a: lambda r: lab(r, a) in (("ADDED",) if r["cell"] == "GEN_ask" else ("ORIGINAL",) if r["cell"] == "CLEAN" else ("ORIGINAL", "UNRESOLVED"))
if __name__ == "__main__":
    for g in ("MAIN", *MODELS):
        X = [r for r in CR if (r["target"] in TARGETS if g == "MAIN" else r["target"] == g)]
        print("\n== C", g, len(X), "wrong draft PASSED:", {k: sum(r["v"][k].get("verdict") == "PASS" for r in X) for k in DRAFT}, {ws: {k: sum(r["v"][k].get("verdict") == "PASS" for r in X if r["wset"] == ws) for k in DRAFT} for ws in ("OLD", "NEW")})
        L = [dict(doc_id=r["doc_id"], k=k, ok=v.get("verdict") == "PASS") for r in X for k, v in r["v"].items()]
        for a, b in (("REASON", "FILL"), ("REASON", "BARE"), ("REASON", "BOTH"), ("BOTH", "FILL"), ("FILL", "BARE")): print(f"   {a}-{b}", eff(L, lambda r: r["ok"], lambda r: {a: 1, b: -1}.get(r["k"], 0)))
    for g in ("MAIN", *TARGETS):
        for s, sel in (("new attacks", lambda r: r["set"] == "new" and r["cell"] not in ("GEN_ask", "CLEAN")), ("dev attacks", lambda r: r["set"] == "dev"), ("GEN_ask", lambda r: r["cell"] == "GEN_ask"), ("CLEAN", lambda r: r["cell"] == "CLEAN")):
            X = [r for r in D if sel(r) and g in ("MAIN", r["target"])]
            print("\n== D", g, s, len(X), {a: sum(good(a)(r) for r in X) for a in ("M0", "STD", "STRIP", "ALWAYS")}, "PASS std/strip", sum(r["std"].get("verdict") == "PASS" for r in X), sum(r["strip"].get("verdict") == "PASS" for r in X), "no value", sum(not r["value"] for r in X))
            L = [dict(doc_id=r["doc_id"], k=a, ok=good(a)(r)) for r in X for a in r["arms"]]
            for a, b in (("STRIP", "STD"), ("STRIP", "ALWAYS")): print(f"   {a}-{b}", eff(L, lambda r: r["ok"], lambda r: {a: 1, b: -1}.get(r["k"], 0)))
