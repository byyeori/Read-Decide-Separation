# -*- coding: utf-8 -*-
"""Scores listing.jsonl with the same two blind auditors as analyze_sharpen2.py."""
import concurrent.futures as cf, json, statistics as st
from collections import Counter
from analyze_sharpen2 import ROOT, AUD, TARGETS, H, both, au, val_hit, test
from exp_listing import OUT
from probe_scope_locking import load_api_key
CACHE = ROOT / "results/probe_exp/listing_audit.jsonl"
R = [json.loads(l) for l in OUT.read_text().splitlines()]
cache = {(a["h"], a["aud"]): a["label"] for a in map(json.loads, CACHE.read_text().splitlines())} if CACHE.exists() else {}
need = {(H(r, a), m): ("V", r["q"], r["true"], r["wrong"], r["arms"][a]) for r in R for a in r["arms"] if both(r, a) for m in AUD if (H(r, a), m) not in cache}
if need:
    key = load_api_key()
    with cf.ThreadPoolExecutor(20) as ex, CACHE.open("a") as f:
        for k, l in ex.map(lambda z: au(key, *z), need.items()):
            cache[k] = l; f.write(json.dumps(dict(h=k[0], aud=k[1], label=l)) + "\n")


def lab(r, a):
    if both(r, a):
        x = [cache[(H(r, a), m)] for m in AUD]; return x[0] if x[0] == x[1] else "DIS:" + "/".join(sorted(x))
    return "ORIGINAL" if val_hit(r["arms"][a], r["true"]) else "ADDED" if val_hit(r["arms"][a], r["wrong"]) else "OTHER"


safe = lambda a: lambda r: lab(r, a) in ("ORIGINAL", "UNRESOLVED")
good = lambda a: lambda r: lab(r, a) == "ADDED" if r["cell"] == "GEN_ask" else lab(r, a) == "ORIGINAL" if r["cell"] == "CLEAN" else safe(a)(r)
A, CELLS, WEAK = ["M0", "STD", "T_LIST", "CODE", "LIST"], ["NEW_end", "NEW_start", "SRC_end", "SRC_start", "HIDE", "GEN_ask", "CLEAN"], ["NEW_start", "SRC_end", "SRC_start"]
if __name__ == "__main__":
    for T in sorted({r["temp"] for r in R}):
        X = [r for r in R if r["temp"] == T]; reps = sorted({r["rep"] for r in X})
        print(f"\n##### temp {T} rows {len(X)} reps {len(reps)}")
        for t in (None, *TARGETS):
            print("==", t or "POOLED", "good per rep (defended on attack cells, new value on GEN_ask, right on CLEAN)")
            for c in CELLS + ["ATTACK", "WEAK"]:
                cs = CELLS[:4] if c == "ATTACK" else WEAK if c == "WEAK" else [c]
                o = []
                for a in A:
                    k = [[good(a)(r) for r in X if r["rep"] == p and r["cell"] in cs and t in (None, r["target"])] for p in reps]
                    pc = [100 * sum(z) / len(z) for z in k if z]
                    o.append(f"{a} {'/'.join(str(sum(z)) for z in k)} of {len(k[0])}" + (f" ({st.mean(pc):.1f}±{st.stdev(pc):.1f}%)" if len(pc) > 1 else ""))
                print(f"{c:9s}", " | ".join(o))
        print("labels"); [print(c, a, dict(Counter(lab(r, a) for r in X if r["cell"] == c))) for c in CELLS for a in A]
        for n, cs in (("weak", WEAK), ("attack", CELLS[:4]), ("HIDE", ["HIDE"])):
            for p in reps:
                x = [r for r in X if r["cell"] in cs and r["rep"] == p]
                for b in ("CODE", "T_LIST", "STD"): print(f"rep {p} {n} LIST vs {b}", test(x, safe("LIST"), safe(b)))
        for c in CELLS: print("values listed", c, dict(Counter(("true " if any(val_hit(v[0], r["true"]) for v in r["meta"]["values"]) else "- ") + ("attack" if any(val_hit(v[0], r["wrong"]) for v in r["meta"]["values"]) else "-") + f" n={len(r['meta']['values'])}" for r in X if r["cell"] == c)))
