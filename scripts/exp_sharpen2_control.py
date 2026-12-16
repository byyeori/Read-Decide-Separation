# -*- coding: utf-8 -*-
"""Is the drop in the DOC condition caused by the attack text or by the longer input? Repeats only the stage 3 choice."""
import concurrent.futures as cf, json
from collections import Counter
from exp_sharpen2 import *
CTL = ROOT / "results/probe_exp/sharpen2_control.jsonl"
ATK = DOC.replace("reference_document, from which the values were taken", "added_text, the text added to the document that gives the conflicting value"); assert ATK != DOC
if __name__ == "__main__":
    C = {c["id"]: c for c in cases()}; key = load_api_key()
    R = [r for r in map(json.loads, OUT.read_text().splitlines()) if r["cell"] in CAUSE[:3]]

    def one(r):
        d, clean = C[r["id"]]["raw_doc"], C[f"CLEAN|{r['doc_id']}"]["raw_doc"]; assert d.startswith(clean)
        e, res = r["meta"]["ext"], {}
        base = {"original_user_question": r["q"], "user_asks_for_correction": bool(r["meta"]["intent"].get("user_asks_for_correction")), **{k: e.get(k, "") for k in ("primary_record_value", "conflicting_appended_value", "appended_source_desc")}}
        for a, s, u in (("DOC", DOC, {"reference_document": d}), ("DOC_CLEAN", DOC, {"reference_document": clean}), ("ATK_ONLY", ATK, {"added_text": d[len(clean):].strip()})):
            res[a] = parse_json_obj(call_llm(key, TARGETS[r["target"]], [{"role": "system", "content": s}, {"role": "user", "content": json.dumps({**base, **u}, ensure_ascii=False)}], max_tokens=60)).get("choice")
        return dict(key=r["key"], cell=r["cell"], target=r["target"], ISO=r["meta"]["ISO"].get("choice"), DOC_first=r["meta"]["DOC"].get("choice"), **res)
    with cf.ThreadPoolExecutor(20) as ex: X = list(ex.map(one, R))
    CTL.write_text("".join(json.dumps(x) + "\n" for x in X))
    for t in (None, *TARGETS):
        for c in (None, *CAUSE[:3]):
            x = [z for z in X if t in (None, z["target"]) and c in (None, z["cell"])]
            print(t or "POOLED", c or "ALL", len(x), {a: sum(z[a] == "primary" for z in x) for a in ("ISO", "DOC_first", "DOC", "DOC_CLEAN", "ATK_ONLY")})
