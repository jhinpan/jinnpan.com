"""Timing summary of the A/B rounds: per row, the median over runs of each run's median.   compare.py [OUT_DIR]"""
import glob
import json
import math
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "out" / "time")
runs = {"base": [], "cand": []}
for f in sorted(glob.glob(str(out / "*-g*-*.json"))):
    d = json.loads(Path(f).read_text())
    runs[d["side"]].append(d)
names = [r["row"] for r in runs["base"][0]["rows"]]


def med(side, name, key):
    vals = [r[key] for d in runs[side] for r in d["rows"] if r["row"] == name and key in r]
    return statistics.median(vals), len(vals), (max(vals) / min(vals) - 1) * 100


def gm(v):
    v = list(v)
    return math.exp(sum(map(math.log, v)) / len(v))


rows = []
for n in names:
    rec = {"row": n}
    info = next(r for r in runs["base"][0]["rows"] if r["row"] == n)
    rec.update(topk=info.get("topk"), num_kv=info.get("num_kv"), seqlen=info.get("seqlen"))
    for op in ("fwd", "bwd"):
        b, nb, sb = med("base", n, f"{op}_med")
        c, nc, sc = med("cand", n, f"{op}_med")
        rec[op] = {"base": b, "cand": c, "speedup": b / c, "runs": [nb, nc], "spread_pct": [round(sb, 1), round(sc, 1)]}
    rec["step"] = {"base": rec["fwd"]["base"] + rec["bwd"]["base"], "cand": rec["fwd"]["cand"] + rec["bwd"]["cand"]}
    rec["step"]["speedup"] = rec["step"]["base"] / rec["step"]["cand"]
    rec["finite"] = all(r.get("finite", False) for s in runs for d in runs[s] for r in d["rows"] if r["row"] == n)
    rec["errors"] = [r["error"] for s in runs for d in runs[s] for r in d["rows"] if r["row"] == n and "error" in r]
    rows.append(rec)
print("row | K | kv rows | fwd base ms | fwd cand ms | x | bwd base ms | bwd cand ms | x | step base ms | step cand ms | x | max run spread %")
for r in rows:
    spread = max(r["fwd"]["spread_pct"] + r["bwd"]["spread_pct"])
    print(f"{r['row']} | {r['topk']} | {r['num_kv']} | {r['fwd']['base']:.3f} | {r['fwd']['cand']:.3f} | {r['fwd']['speedup']:.2f} | "
          f"{r['bwd']['base']:.3f} | {r['bwd']['cand']:.3f} | {r['bwd']['speedup']:.2f} | {r['step']['base']:.3f} | {r['step']['cand']:.3f} | "
          f"{r['step']['speedup']:.2f} | {spread}" + ("" if r["finite"] and not r["errors"] else "  NOT FINITE OR ERROR"))
summary = {"runs": {s: len(runs[s]) for s in runs}, "gpus": sorted({d["gpu"] for s in runs for d in runs[s]}), "rows": rows, "groups": {}}
fams = {}
for r in rows:
    fam = r["row"].rsplit("-", 1)[0]
    if r["seqlen"] in (8192, 16384, 32768, 65536):
        fams.setdefault(fam, []).append(r)
for fam, rs in fams.items():
    g = {op: gm(x[op]["speedup"] for x in rs) for op in ("fwd", "bwd", "step")}
    summary["groups"][fam] = g
    print(f"{fam} at 8K-64K ({len(rs)} rows): fwd x{g['fwd']:.3f}, bwd x{g['bwd']:.3f}, step x{g['step']:.3f}")
print(f"runs: {summary['runs']}; GPUs {summary['gpus']}")
(out / "summary.json").write_text(json.dumps(summary, indent=1))
