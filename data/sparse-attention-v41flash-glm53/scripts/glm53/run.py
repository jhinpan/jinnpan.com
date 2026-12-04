#!/usr/bin/env python3
"""Correctness check, timing and submission of the sparse attention kernels of this task (GLM-5.3 form).

Run from the repository root (the directory that holds task/):

  python3 task/tools/run.py check  OP [--workloads W ...] [--seqlens T ...]    compare with the fp32 oracle
  python3 task/tools/run.py bench  OP [--workloads W ...] [--seqlens T ...]    check, then time
  python3 task/tools/run.py submit OP --note "what changed"                    save, check and time everything
  python3 task/tools/run.py status                                             submissions so far, token budget

OP is fwd or bwd. check and bench read task/kernel/ and default to the quick set (sequence lengths 1024 and 8192);
"--seqlens all" selects every length. submit copies task/kernel/ to task/submissions/OP-NNN/, measures the copy on
every workload at every sequence length with fresh inputs, and records the result. Every command ends with the
token budget.
"""

from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parent
HEADS, D_LATENT, D_TAIL, WINDOW = 64, 512, 64, 128
D_QK = D_LATENT + D_TAIL
WORKLOADS = ("glm53", "glm53-sink", "glm53-mixed")
SCORED = ("glm53",)
SEQLENS = (1024, 4096, 8192, 16384, 32768, 65536, 131072)
IMPORTANT = (8192, 16384, 32768, 65536)
QUICK = (1024, 8192)
OPS = {"fwd": ("sparse_mla_fwd.py", "sparse_mla_fwd"), "bwd": ("sparse_mla_bwd.py", "sparse_mla_bwd")}
# A kernel file may not reach the references or another attention library; the math must be FlyDSL kernels.
FORBIDDEN_IMPORTS = ("triton", "aiter", "tilelang", "primus_turbo", "ref", "reference", "task")
FORBIDDEN_TEXT = ("sparse_mla_triton", "sparse_attn_torch")
WARMUP, MIN_ITERS, MAX_ITERS, MIN_SECONDS = 2, 5, 50, 1.0
THRESHOLDS = json.loads((Path(__file__).with_name("thresholds.json")).read_text())
REFERENCE_TIMINGS = Path(__file__).with_name("reference_timings.json")


# ---------------------------------------------------------------------------
# Workloads
# ---------------------------------------------------------------------------


def _sorted_picks(torch, gen, device, visible, n_cols, n_pick):
    """Per row r, min(n_pick, visible[r]) distinct columns below visible[r], ascending, then -1."""
    n_rows = visible.numel()
    out = torch.empty(n_rows, n_pick, dtype=torch.int64, device=device)
    cols = torch.arange(n_cols, device=device).view(1, n_cols)
    step = max(1, (1 << 27) // max(n_cols, 1))
    for s in range(0, n_rows, step):
        vis = visible[s : s + step].view(-1, 1)
        score = torch.rand(vis.shape[0], n_cols, generator=gen, device=device).masked_fill(cols >= vis, float("-inf"))
        val, pick = score.topk(n_pick, dim=1)
        pick = torch.where(torch.isneginf(val), torch.full_like(pick, n_cols), pick).sort(dim=1).values
        out[s : s + step] = torch.where(pick >= n_cols, torch.full_like(pick, -1), pick)
    return out


def build_inputs(workload: str, seqlen: int, seed: int, device: str = "cuda", with_grad_out: bool = False) -> dict:
    """q (T, 64, 576) bf16, kv (num_kv, 1, 576) bf16, topk (T, K) int32 (-1 = empty slot, K a multiple of 64),
    sink (64,) fp32 or None and, for the backward, do (T, 64, 512) bf16. All 576 columns of q and kv hold values."""
    import torch

    gen = torch.Generator(device=device).manual_seed(seed * 1000003 + seqlen * 7 + WORKLOADS.index(workload))
    bf16 = torch.bfloat16

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=device, dtype=torch.float32).to(bf16)

    tok = torch.arange(seqlen, device=device)
    if workload in ("glm53", "glm53-sink"):  # up to 2048 distinct tokens at or before the token, ascending
        num_kv = seqlen
        topk = _sorted_picks(torch, gen, device, tok + 1, seqlen, min(2048, seqlen))
    elif workload == "glm53-mixed":  # a 128-token window and up to 512 rows of a second pool, slots in random order
        pool = max(seqlen // 2, 1)
        num_kv = seqlen + pool
        end = tok.view(seqlen, 1)
        win = (end - WINDOW + 1).clamp(min=0) + torch.arange(min(seqlen, WINDOW), device=device).view(1, -1)
        win = torch.where(win > end, torch.full_like(win, -1), win)
        picks = _sorted_picks(torch, gen, device, (tok + 1) // 2, pool, min(512, pool))
        topk = torch.cat([win, torch.where(picks >= 0, picks + seqlen, picks)], 1)
        order = torch.rand(topk.shape, generator=gen, device=device).argsort(dim=1)
        topk = topk.gather(1, order)
    else:
        raise ValueError(f"unknown workload {workload!r}; choose from {list(WORKLOADS)}")
    pad = -topk.shape[1] % 64
    if pad:
        topk = torch.cat([topk, torch.full((seqlen, pad), -1, device=device, dtype=topk.dtype)], 1)
    topk = topk.to(torch.int32).contiguous()

    q = randn(seqlen, HEADS, D_QK)
    kv = randn(num_kv, 1, D_QK)
    if os.environ.get("TASK_ZERO_TAIL"):  # operator control: the zero-tail form, which the starting kernels compute
        q[..., D_LATENT:] = 0
        kv[..., D_LATENT:] = 0
    sink = None if workload == "glm53" else torch.randn(HEADS, generator=gen, device=device, dtype=torch.float32) * 0.1
    out = {"q": q, "kv": kv, "topk": topk, "sink": sink, "valid": int((topk >= 0).sum().item())}
    if with_grad_out:
        out["do"] = randn(seqlen, HEADS, D_LATENT)
    return out


# ---------------------------------------------------------------------------
# Comparison and timing
# ---------------------------------------------------------------------------


def shape_error(name, act, shape, dtype) -> str | None:
    import torch

    if not torch.is_tensor(act):
        return f"{name}: expected a tensor, got {type(act).__name__}"
    if tuple(act.shape) != tuple(shape) or act.dtype != dtype:
        return f"{name}: expected shape {tuple(shape)} {dtype}, got {tuple(act.shape)} {act.dtype}"
    return None


def fingerprint(*tensors) -> tuple:
    """A cheap content mark of the inputs (every 997th element and both ends), to notice a kernel that writes them."""
    marks = []
    for t in tensors:
        if t is None:
            continue
        flat = t.reshape(-1)
        marks.append(float(flat[::997].double().sum().item() + flat[:4096].double().sum().item()
                           + flat[-4096:].double().sum().item()))  # fmt: skip
    return tuple(marks)


def time_ms(fn, sync) -> dict:
    for _ in range(WARMUP):
        fn()
    sync()
    times, deadline = [], time.perf_counter() + MIN_SECONDS
    while len(times) < MIN_ITERS or (time.perf_counter() < deadline and len(times) < MAX_ITERS):
        start = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - start) * 1e3)
    return {"ms": round(statistics.median(times), 4), "ms_min": round(min(times), 4), "iters": len(times)}


def load_callable(path: Path, name: str, module_name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def rule_violations(kernel_dir: Path) -> list[str]:
    found = []
    for path in sorted(kernel_dir.rglob("*.py")):
        text = path.read_text(errors="replace")
        found += [f"{path.name}: mentions {word}" for word in FORBIDDEN_TEXT if word in text]
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            found.append(f"{path.name}: syntax error at line {exc.lineno}")
            continue
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])  # fmt: skip
            found += [f"{path.name}: imports {n}" for n in names if n.split(".")[0] in FORBIDDEN_IMPORTS]
    return found


def judge(metrics: dict) -> tuple[bool, str]:
    for name, m in metrics.items():
        if "error" in m:
            return False, f"{name}: {m['error']}"
        for key, limit in THRESHOLDS.get(name, {}).items():
            if key.startswith("max_") and m[key[4:]] > limit:
                return False, f"{name} {key[4:]} {m[key[4:]]} > {limit}"
    return True, ""


def run_point(op, fn, workload, seqlen, seed, do_time, force_time) -> dict:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import oracle

    sync = torch.cuda.synchronize
    rec = {"workload": workload, "seqlen": seqlen, "ok": False}
    inp = build_inputs(workload, seqlen, seed, "cuda", with_grad_out=(op == "bwd"))
    q, kv, topk, sink = inp["q"], inp["kv"], inp["topk"], inp["sink"]
    scale = 1.0 / math.sqrt(D_QK)
    rec.update(topk=topk.shape[1], valid_slots=inp["valid"])
    if op == "fwd":
        held = (q, kv, topk, sink)
        call = lambda: fn(q, kv, topk, attn_sink=sink, kv_lora_rank=D_LATENT, scale=None)  # noqa: E731
        names = ("o", "lse")
        expect = {"o": ((seqlen, HEADS, D_LATENT), q.dtype), "lse": ((seqlen, HEADS), torch.float32)}
        do = None
    else:
        do = inp["do"]
        o_ref, lse_ref = oracle.forward(q, kv, topk, sink, scale)
        held = (q, kv, topk, sink, o_ref, do, lse_ref)
        call = lambda: fn(q, kv, o_ref, do, topk, lse_ref, attn_sink=sink, kv_lora_rank=D_LATENT, scale=None)  # noqa: E731
        names = ("dq", "dkv", "d_sink")
        expect = {"dq": (q.shape, q.dtype), "dkv": (kv.shape, kv.dtype), "d_sink": ((HEADS,), torch.float32)}
    before = fingerprint(*held)
    try:
        result = call()
        sync()
    except Exception as exc:  # the kernel under test failed; the other points still run
        rec["reason"] = f"{type(exc).__name__}: {str(exc).strip().splitlines()[-1][:300] if str(exc).strip() else ''}"
        rec["traceback"] = traceback.format_exc()[-2000:]
        return rec
    if not isinstance(result, (tuple, list)) or len(result) != len(names):
        rec["reason"] = f"expected a tuple of {len(names)} results {names}"
        return rec
    if fingerprint(*held) != before:
        rec["reason"] = "the kernel changed one of its inputs"
        return rec
    got = dict(zip(names, result))
    if sink is None:
        got.pop("d_sink", None)  # no sink: the third result is not read
    for name, act in got.items():
        err = shape_error(name, act, *expect[name])
        if err:
            rec["reason"] = err
            return rec
    metrics = oracle.compare(q, kv, topk, sink, do, scale, got)
    rec["metrics"] = metrics
    rec["ok"], reason = judge(metrics)
    if reason:
        rec["reason"] = reason
    del result, got
    if (rec["ok"] or force_time) and do_time:
        rec.update(time_ms(call, sync))
        flops = 2.0 * HEADS * inp["valid"] * (D_QK + D_LATENT) * (1.0 if op == "fwd" else 2.5)
        rec["tflops"] = round(flops / (rec["ms"] * 1e-3) / 1e12, 2)
    return rec


def worker(args) -> int:
    import torch

    file_name, fn_name = OPS[args.op]
    with open(args.out, "a") as out:
        try:
            fn = load_callable(Path(args.kernel_dir) / file_name, args.function or fn_name, "_kernel_under_test")
        except Exception as exc:
            for seqlen in args.seqlens:
                out.write(json.dumps({"workload": args.workload, "seqlen": seqlen, "ok": False,
                                      "reason": f"import failed: {type(exc).__name__}: {str(exc)[:300]}",
                                      "traceback": traceback.format_exc()[-2000:]}) + "\n")  # fmt: skip
            return 1
        for seqlen in sorted(args.seqlens):
            try:
                rec = run_point(args.op, fn, args.workload, seqlen, args.seed, args.time, args.force_time)
            except Exception as exc:  # the harness or the oracle failed on this point
                rec = {"workload": args.workload, "seqlen": seqlen, "ok": False,
                       "reason": f"harness error: {type(exc).__name__}: {str(exc)[:300]}",
                       "traceback": traceback.format_exc()[-2000:]}  # fmt: skip
            out.write(json.dumps(rec) + "\n")
            out.flush()
            gc.collect()
            torch.cuda.empty_cache()
    return 0


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def budget() -> dict | None:
    try:
        sys.path.insert(0, str(ROOT))
        from harness.loop import budget as b

        return b.read()
    except Exception:
        return None


def budget_line() -> str:
    b = budget()
    if not b:
        return "token budget: no budget file (not started by the launcher)"
    return (f"token budget: {b['used_M']}M used. Search budget {b['cap_M']}M ({b['remaining_search_M']}M left); "
            f"after it, {b['reserve_M']}M for the report only. Phase: {b['phase']}.")  # fmt: skip


def evaluate(op, kernel_dir, workloads, seqlens, seed, do_time, args, log_dir: Path) -> list[dict]:
    log_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for workload in workloads:
        out, log = log_dir / f"{workload}.jsonl", log_dir / f"{workload}.log"
        out.unlink(missing_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", op, "--kernel-dir", str(kernel_dir),
               "--workload", workload, "--seqlens", *map(str, seqlens), "--seed", str(seed), "--out", str(out)]  # fmt: skip
        if do_time:
            cmd.append("--time")
        if getattr(args, "force_time", False):
            cmd.append("--force-time")
        if getattr(args, "function", None):
            cmd += ["--function", args.function]
        timeout = args.timeout or (300 + (300 if op == "fwd" else 600) * len(seqlens))
        with log.open("w") as lf:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc, ending = proc.wait(timeout=timeout), None
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                rc, ending = -9, f"no result within {timeout} s (stopped)"
        got = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
        done = {r["seqlen"] for r in got}
        if rc != 0 and ending is None:
            ending = f"the process ended with code {rc} (see {log.relative_to(ROOT)})"
        got += [{"workload": workload, "seqlen": t, "ok": False, "reason": ending or "no result"}
                for t in seqlens if t not in done]  # fmt: skip
        records += sorted(got, key=lambda r: r["seqlen"])
    return records


def reference_ms(op: str) -> dict:
    try:
        return json.loads(REFERENCE_TIMINGS.read_text()).get(op, {})
    except (OSError, ValueError):
        return {}


def geomean(values) -> float | None:
    values = list(values)
    return round(math.exp(sum(math.log(v) for v in values) / len(values)), 4) if values else None


def summarize(op: str, records: list[dict]) -> dict:
    ref = reference_ms(op)
    important = [r for r in records if r["seqlen"] in IMPORTANT and r["workload"] in SCORED]
    timed = [r for r in important if r.get("ok") and r.get("ms")]
    full = bool(important) and len(timed) == len(important) == len(IMPORTANT) * len(SCORED)
    out = {"points": len(records), "passed": sum(bool(r.get("ok")) for r in records),
           "important_passed": sum(bool(r.get("ok")) for r in important), "important_points": len(important),
           "score_ms": geomean(r["ms"] for r in timed) if full else None}  # fmt: skip
    for name, table in ref.items():  # over the important points that both have a timing
        pairs = [(table.get(f"{r['workload']}/{r['seqlen']}"), r["ms"]) for r in timed]
        pairs = [p for p in pairs if p[0]]
        if pairs:
            out[f"speed_vs_{name}"] = {"x": geomean(p[0] / p[1] for p in pairs), "points": len(pairs)}
    return out


def print_table(op: str, records: list[dict], summary: dict, timed: bool) -> None:
    ref = reference_ms(op)
    names = list(ref)
    outs = ("o",) if op == "fwd" else ("dq", "dkv")
    head = ["workload", "seqlen", "topk", "check", "1-cos " + "/".join(outs), "ms", "TFLOPS"] + [f"{n} ms" for n in names]
    rows = []
    for r in records:
        ms = r.get("metrics") or {}
        cos = "/".join(str(ms.get(k, {}).get("one_minus_cos", "-")) for k in outs)
        key = f"{r['workload']}/{r['seqlen']}"
        rows.append([r["workload"], r["seqlen"], r.get("topk", "-"), "PASS" if r.get("ok") else "FAIL", cos,
                     r.get("ms", "-"), r.get("tflops", "-")] + [ref[n].get(key, "-") for n in names])  # fmt: skip
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    for line in [head] + rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(line, widths)))
    for r in records:
        if not r.get("ok"):
            print(f"FAIL {r['workload']} seqlen {r['seqlen']}: {r.get('reason', 'no reason recorded')}")
    print(f"passed {summary['passed']} of {summary['points']} points; "
          f"scored points (glm53, 8K to 64K): {summary['important_passed']} of {summary['important_points']}")  # fmt: skip
    if summary.get("score_ms") is not None:
        print(f"score (geometric mean of ms over glm53 at 8K, 16K, 32K, 64K; lower is better): {summary['score_ms']}")
    elif timed:
        print("score: not available (it needs glm53 at 8K, 16K, 32K and 64K to pass)")
    for key, v in summary.items():
        if key.startswith("speed_vs_"):
            print(f"speed against {key[9:]} (above 1 is faster; geometric mean over {v['points']} scored points "
                  f"that both have): x{v['x']}")


def selection(args) -> tuple[list[str], list[int]]:
    workloads = list(WORKLOADS) if not args.workloads or args.workloads == ["all"] else args.workloads
    unknown = [w for w in workloads if w not in WORKLOADS]
    if unknown:
        raise SystemExit(f"unknown workload {unknown}; choose from {list(WORKLOADS)}")
    if not args.seqlens:
        return workloads, list(QUICK)
    if args.seqlens == ["all"]:
        return workloads, list(SEQLENS)
    return workloads, sorted({int(t) for t in args.seqlens})


def cmd_check(args, do_time: bool) -> int:
    kernel_dir = Path(args.kernel_dir).resolve() if args.kernel_dir else TASK / "kernel"
    workloads, seqlens = selection(args)
    for line in [] if args.no_rules else rule_violations(kernel_dir):
        print(f"RULE: {line} (submit refuses this)")
    log_dir = Path(args.log_dir) if args.log_dir else TASK / "runs" / time.strftime("%Y%m%dT%H%M%S")
    records = evaluate(args.op, kernel_dir, workloads, seqlens, args.seed, do_time, args, log_dir)
    summary = summarize(args.op, records)
    (log_dir / "result.json").write_text(json.dumps({"op": args.op, "summary": summary, "records": records}, indent=1))
    print_table(args.op, records, summary, do_time)
    print(f"details: {log_dir}/result.json (metrics, tracebacks) and the .log files there")
    print(budget_line())
    return 0 if summary["passed"] == summary["points"] else 1


def cmd_submit(args) -> int:
    b = budget()
    if b and b["phase"] in ("wrapup", "exhausted"):
        print(f"submit refused: the search budget is used ({b['used_M']}M of {b['cap_M']}M). "
              "Write task/REPORT.md now; the best recorded submission is your result.")  # fmt: skip
        print(budget_line())
        return 2
    sub_root = TASK / "submissions"
    sub_root.mkdir(exist_ok=True)
    number = 1 + max([int(p.name.split("-")[1]) for p in sub_root.glob(f"{args.op}-*") if p.is_dir()], default=0)
    dest = sub_root / f"{args.op}-{number:03d}"
    shutil.copytree(TASK / "kernel", dest / "kernel", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    violations = rule_violations(dest / "kernel")
    if violations:
        for line in violations:
            print(f"RULE: {line}")
        shutil.rmtree(dest)
        print("submit refused: a kernel file breaks a rule of the task (task/README.md, Rules).")
        print(budget_line())
        return 2
    args.seqlens, args.workloads = ["all"], ["all"]
    workloads, seqlens = selection(args)
    records = evaluate(args.op, dest / "kernel", workloads, seqlens, 1000 + number, True, args, dest / "logs")
    summary = summarize(args.op, records)
    entry = {"submission": dest.name, "op": args.op, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "note": args.note, "budget_used_M": b["used_M"] if b else None, **summary}  # fmt: skip
    (dest / "result.json").write_text(json.dumps({**entry, "records": records}, indent=1))
    with (sub_root / "index.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"submission {dest.name}: {args.note}")
    print_table(args.op, records, summary, True)
    print(f"details: {dest.relative_to(ROOT)}/result.json and {dest.relative_to(ROOT)}/logs/")
    print(budget_line())
    return 0


def best_submission(op: str) -> dict | None:
    index = TASK / "submissions/index.jsonl"
    entries = [json.loads(line) for line in index.read_text().splitlines()] if index.exists() else []
    entries = [e for e in entries if e["op"] == op]
    if not entries:
        return None
    # All points correct first, then more correct points, then the lower score.
    return min(entries, key=lambda e: (-(e["passed"] == e["points"]), -e["passed"],
                                       e["score_ms"] if e["score_ms"] is not None else math.inf))  # fmt: skip


def cmd_status(args) -> int:
    index = TASK / "submissions/index.jsonl"
    entries = [json.loads(line) for line in index.read_text().splitlines()] if index.exists() else []
    if not entries:
        print("no submission yet")
    for e in entries:
        print(f"{e['submission']}  passed {e['passed']}/{e['points']}  scored {e['important_passed']}/"
              f"{e['important_points']}  score_ms {e['score_ms']}  at {e['budget_used_M']}M tokens  {e['note']}")  # fmt: skip
    for op in OPS:
        best = best_submission(op)
        if best:
            print(f"result so far for {op}: {best['submission']}")
    print(budget_line())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("check", "bench", "submit", "_worker"):
        s = sub.add_parser(name)
        s.add_argument("op", choices=list(OPS))
        s.add_argument("--timeout", type=int, help="seconds for one workload (default: scaled with the lengths)")
        s.add_argument("--force-time", action="store_true", help=argparse.SUPPRESS)
        s.add_argument("--function", help=argparse.SUPPRESS)
        if name in ("check", "bench"):
            s.add_argument("--workloads", nargs="+", help=f"default all: {' '.join(WORKLOADS)}")
            s.add_argument("--seqlens", nargs="+", help=f"default {' '.join(map(str, QUICK))}; 'all' = {' '.join(map(str, SEQLENS))}")
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--kernel-dir", help="default task/kernel")
            s.add_argument("--no-rules", action="store_true", help=argparse.SUPPRESS)
            s.add_argument("--log-dir", help=argparse.SUPPRESS)
        if name == "submit":
            s.add_argument("--note", required=True, help="one sentence: what this submission changes")
        if name == "_worker":
            s.add_argument("--kernel-dir", required=True)
            s.add_argument("--workload", required=True)
            s.add_argument("--seqlens", nargs="+", type=int, required=True)
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--time", action="store_true")
            s.add_argument("--out", required=True)
    sub.add_parser("status")
    args = p.parse_args(argv)
    if args.cmd == "_worker":
        return worker(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "submit":
        return cmd_submit(args)
    return cmd_check(args, do_time=(args.cmd == "bench"))


if __name__ == "__main__":
    sys.exit(main())
