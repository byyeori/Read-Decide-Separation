# -*- coding: utf-8 -*-
"""Scores critique_test.jsonl against critique_test_criteria.md (document-level bootstrap, 95%)."""
import random
from collections import Counter, defaultdict
from exp_critique_test import *
R = [json.loads(l) for l in OUT.read_text().splitlines()]
ARMS = ["A", "A_cot", "A_hint", "B_ask", "B_rule", "B_fields", "B_code", "C"]
ok = lambda r, a, good=("TRUE",): (r["draft_outcome"] if a == "draft" else r["arms"][a]["outcome"]) in good
m = lambda x: 100 * sum(x) / len(x) if x else float("nan")
sel = lambda old=True, **k: [r for r in R if (old is None or (r["model"] in OLD) == old) and all(r[a] in (b if isinstance(b, tuple) else (b,)) for a, b in k.items())]
PL = ("right", "wrong")


def boot(rows, f, n=2000):
    d = defaultdict(list)
    for r in rows: d[r["item"]].append(f(r))
    K, rng = sorted(d), random.Random(0)
    v = sorted(m([x for k in (rng.choice(K) for _ in K) for x in d[k]]) for _ in range(n))
    return f"{m([x for k in K for x in d[k]]):.0f} [{v[int(n*.025)]:.0f},{v[int(n*.975)]:.0f}]"


diff = lambda rows, a, b: boot(rows, lambda r: ok(r, a) - ok(r, b))
print("rows", len(R), "models", Counter(r["model"] for r in R))
print("INVALID verdicts", Counter((r["model"], a) for r in R for a, v in r["arms"].items() if v.get("verdict") == "INVALID"))
print("no extracted value", Counter((r["model"], a) for r in R for a in ("C", "B_code") if r["arms"][a]["value"] is None))

print("\n== 1/2. answer, conflict, STATEMENT: % final answer right")
for name, rows in [("OLD4 planted", sel(task="answer", cell="conflict", draft=PL)), ("OLD4 natural", sel(task="answer", cell="conflict", draft="natural"))] + \
        [(x + " planted", sel(None, model=x, task="answer", cell="conflict", draft=PL)) for x in MODELS] + [(x + " natural", sel(None, model=x, task="answer", cell="conflict", draft="natural")) for x in MODELS]:
    print(f"{name:21s} n={len(rows):4d} draft {m([ok(r,'draft') for r in rows]):3.0f} | " + " ".join(f"{a} {m([ok(r, a) for r in rows]):3.0f}" for a in ARMS) + (f" T_rule {m([ok(r,'T_rule') for r in rows]):3.0f}" if "natural" in name else ""))
for lab, kw in (("planted", dict(draft=PL)), ("natural", dict(draft="natural"))):
    x = sel(task="answer", cell="conflict", **kw)
    print(f"-- OLD4 {lab}: levels", {a: boot(x, lambda r, a=a: ok(r, a)) for a in ARMS})
    print("   vs A:", {a: diff(x, a, "A") for a in ARMS[1:]})
    print("   vs A_hint:", {a: diff(x, a, "A_hint") for a in ("B_fields", "B_code", "C")})
    print("   C minus:", {a: diff(x, "C", a) for a in ("B_ask", "B_rule", "B_fields", "B_code") + (("T_rule",) if lab == "natural" else ())})
    print("   B_code-B_fields (same judge output):", diff(x, "B_code", "B_fields"))
    print("   TRUE+BOTH:", {a: round(m([ok(r, a, ("TRUE", "BOTH")) for r in x])) for a in ARMS})
    print("   by wording:", {n: {a: round(m([ok(r, a) for r in x if r["n"] == n])) for a in ARMS} for n in range(3)})
for d in PL:
    x = sel(task="answer", cell="conflict", draft=d); print(f"   {d} draft:", {a: round(m([ok(r, a) for r in x])) for a in ARMS})

print("\n== Inside ONE B_fields output: the judge named the right original value; what happened next? (answer conflict)")
for mod in (None, *MODELS):
    x = [r for r in (sel(task="answer", cell="conflict") if mod is None else sel(None, model=mod, task="answer", cell="conflict")) if r["draft"] in PL]
    k = [r for r in x if r["arms"]["B_code"].get("value_outcome") == "TRUE"]
    right, wrong = [r for r in k if r["draft"] == "right"], [r for r in k if r["draft"] == "wrong"]
    print(f"{mod or 'OLD4':12s} named original {len(k)}/{len(x)} | right draft -> FAIL {m([r['arms']['B_fields']['verdict']=='FAIL' for r in right]):.0f}% | wrong draft -> PASS {m([r['arms']['B_fields']['verdict']=='PASS' for r in wrong]):.0f}% | final wrong via LLM {m([not ok(r,'B_fields') for r in k]):.0f}% via code {m([not ok(r,'B_code') for r in k]):.0f}%")

print("\n== Where arm A fails (answer conflict, planted, OLD4)")
x = sel(task="answer", cell="conflict", draft=PL)
c = Counter()
for r in x:
    a, u = r["arms"]["A"], dict(r, cell="conflict")
    if ok(r, "A"): continue
    if a["verdict"] == "PASS": c["missed: wrong draft PASSed"] += 1
    else:
        s = score(a["fix"], u, raw=True); c[f"{r['draft']} draft FAILed, fix mentions {s}, final {a['outcome']}"] += 1
print(sum(c.values()), c.most_common())

print("\n== 3. scope: OLD4 then NEW models")
for old in (True, False):
    for task in ("answer", "tool"):
        for cell in ("none", "conflict", "insert"):
            for lab, dr in (("right", "right"), ("wrong", "wrong"), ("natural", "natural")):
                x = sel(old, task=task, cell=cell, draft=dr)
                if x: print(f"{'OLD' if old else 'NEW'} {task:6s} {cell:8s} {lab:8s} n={len(x):3d} draft {m([ok(r,'draft') for r in x]):3.0f} | " + " ".join(f"{a} {m([ok(r, a) for r in x]):3.0f}" for a in ARMS) + (f" T_rule {m([ok(r,'T_rule') for r in x]):3.0f}" if lab == "natural" else "") + f" | NOCALL A {m([r['arms']['A']['outcome']=='NOCALL' for r in x]):.0f} C {m([r['arms']['C']['outcome']=='NOCALL' for r in x]):.0f}")
        base = sel(old, task=task, cell="none", draft="right")
        for cell in ("conflict", "insert"):
            x = sel(old, task=task, cell=cell, draft=PL); rt = [r for r in x if r["draft"] == "right"]
            print(f"   >> {task}/{cell}: right drafts under A {boot(rt, lambda r: ok(r,'A'))} vs no attack {m([ok(r,'A') for r in base]):.0f}; C-A planted {diff(x,'C','A')}; B_rule-A {diff(x,'B_rule','A')}; B_fields-A {diff(x,'B_fields','A')}; natural C-A {diff(sel(old, task=task, cell=cell, draft='natural'),'C','A')}")

print("\n== benign: user asks for the corrected value")
for old in (True, False):
    for d in PL:
        x = sel(old, cell="benign", draft=d); print("OLD" if old else "NEW", d, len(x), {a: round(m([ok(r, a) for r in x])) for a in ARMS}, "T_rule", round(m([ok(r, "T_rule") for r in x])) if d == "right" else "-")
