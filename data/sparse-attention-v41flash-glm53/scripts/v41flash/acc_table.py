"""Accuracy pass summary: 1 - cosine against the fp32 oracle per row and side.   acc_table.py [OUT_DIR]"""
import json
import sys
from pathlib import Path

BAR = 1e-5  # cosine >= 0.99999
out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "out" / "acc")
docs = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("*.json"))}
sides = [s for s in ("base", "cand", "triton") if s in docs]
names = [r["row"] for r in docs[sides[0]]["rows"]]
by = {s: {r["row"]: r for r in docs[s]["rows"]} for s in sides}


def cell(rec):
    if rec is None:
        return "-"
    if "error" in rec:
        return "ERROR " + rec["error"][:40]
    parts = []
    for k in ("o", "dq", "dkv", "dsink"):
        v = rec["cos"].get(k, {}).get("one_minus_cos")
        parts.append("nan" if v is None or v != v else f"{v:.1e}")
    worst = max((v["one_minus_cos"] for v in rec["cos"].values()), key=lambda x: float("inf") if x != x else x)
    ok = worst == worst and worst <= BAR
    off = rec["dkv_rows"]
    note = "" if not off["bad"] else f" dkv rows off {off['bad']} ({off['first']}..{off['last']})"
    return ("PASS " if ok else "FAIL ") + "/".join(parts) + note


print("1 - cosine as o/dq/dkv/dsink; PASS when every value <= 1e-5")
print("row | " + " | ".join(sides))
for n in names:
    print(f"{n} | " + " | ".join(cell(by[s].get(n)) for s in sides))
for s in sides:
    recs = [r for r in docs[s]["rows"] if "cos" in r]
    fails = [r["row"] for r in recs if not max(v["one_minus_cos"] for v in r["cos"].values()) <= BAR]
    print(f"{s}: {len(recs) - len(fails)} of {len(docs[s]['rows'])} rows pass; gpu {docs[s]['gpu']}; sources {docs[s]['sources']}")
