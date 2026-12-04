"""Primus-Turbo sparse_mla_func on the model-aligned rows (rows.py); one side per process.

  bench.py acc  OUT.json SIDE SEED [ROW ...]    cosine against the fp32 oracle, and the kernel functions that ran
  bench.py time OUT.json SIDE SEED [ROW ...]    forward and backward time, as opt/final/ab_bench.py measures it

SIDE: base | cand (the tree at /work/root decides; FLYDSL backend pinned) or triton (TRITON backend pinned).
A row named `flash-*` is a control row of the earlier harness (/tool/run.py), built by that tool.
"""
import hashlib
import importlib.util
import os
import json
import statistics
import sys
import time
import types
from pathlib import Path

import torch
import torch.utils.benchmark as benchmark

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402
import rows as R  # noqa: E402

import primus_turbo.pytorch as turbo  # noqa: E402
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType  # noqa: E402

BLOCKS, WARMUP, BLOCK_SECONDS, PRIME = 9, 5, 0.4, 1000003
ITER_CAP = int(os.environ.get("ALIGN_ITER_CAP", "20"))  # calls per timed block; raise it for rows below 1 ms
for _m in ("sparse_mla_fwd", "sparse_mla_bwd"):  # loaded now so that `recorded` can wrap their functions
    try:
        importlib.import_module(f"primus_turbo.flydsl.attention.{_m}")
    except Exception as exc:
        print(f"note: {_m} not imported ({type(exc).__name__})", flush=True)
KERNEL_MODULES = "primus_turbo.flydsl.attention.sparse_mla"
_old_tool = None


def old_tool():
    global _old_tool
    if _old_tool is None:
        spec = importlib.util.spec_from_file_location("task_tool", "/tool/run.py")
        _old_tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_old_tool)
    return _old_tool


def inputs(name, seed):
    """q, kv, topk, sink, grad_out, scale, d_score."""
    if name in R.ROWS:
        row = R.ROWS[name]
        return (*R.build_inputs(row, seed), R.scale_of(row), row["d_score"])
    tool = old_tool()
    return (*tool.build_inputs(tool.ROWS[name], seed), 1.0 / tool.D_LATENT**0.5, tool.D_LATENT)


def pin(side):
    backend = BackendType.TRITON if side == "triton" else BackendType.FLYDSL
    GlobalBackendManager.set_sparse_attn_backend(backend, PrecisionType.BF16_FP16_FP32)


def checksum(t):
    flat = t.detach().reshape(-1)
    words = flat.view(torch.int16) if flat.dtype == torch.bfloat16 else flat.view(torch.int32)
    plain = weighted = 0
    for s in range(0, words.numel(), 1 << 26):
        w = words[s : s + (1 << 26)].to(torch.int64)
        idx = torch.arange(s, s + w.numel(), device=w.device, dtype=torch.int64) % PRIME + 1
        plain += int(w.sum())
        weighted = (weighted + int((w * idx).sum())) % (1 << 61)
    return [plain, weighted]


def recorded(call):
    """Run call() and return its result with the names of the FlyDSL sparse-MLA module functions it reached."""
    seen, saved = [], []
    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith(KERNEL_MODULES):
            continue
        for name, fn in list(vars(mod).items()):
            if not isinstance(fn, types.FunctionType) or not fn.__module__.startswith(KERNEL_MODULES) or name.startswith("build_"):
                continue

            def wrapper(*a, _fn=fn, _name=name, **k):
                if _name not in seen:
                    seen.append(_name)
                return _fn(*a, **k)

            saved.append((mod, name, fn))
            setattr(mod, name, wrapper)
    try:
        return call(), seen
    finally:
        for mod, name, fn in saved:
            setattr(mod, name, fn)


def timeit_ms(fn, iters):
    return benchmark.Timer(stmt="fn()", globals={"fn": fn}).timeit(iters).mean * 1e3


def run_row(mode, side, name, seed):
    q, kv, topk, sink, grad_out, scale, d_score = inputs(name, seed)
    kw = {"kv_lora_rank": R.D_LATENT, "scale": scale}
    pin(side)
    qg, kvg = (t.detach().clone().requires_grad_() for t in (q, kv))
    sg = None if sink is None else sink.detach().clone().requires_grad_()
    leaves = (qg, kvg) if sg is None else (qg, kvg, sg)

    def fwd():
        return turbo.ops.sparse_mla_func(qg, kvg, topk, attn_sink=sg, **kw)

    rec = {"row": name, "topk": topk.shape[1], "num_kv": kv.shape[0], "seqlen": q.shape[0], "d_score": d_score}
    if mode == "acc":
        (out, grads), route = recorded(lambda: (lambda o: (o, torch.autograd.grad(o, leaves, grad_out)))(fwd()))
        torch.cuda.synchronize()
        got = {"o": out, "dq": grads[0], "dkv": grads[1]}
        if sg is not None:
            got["dsink"] = grads[2]
        rec["route"] = route
        rec["checksums"] = {k: checksum(v) for k, v in got.items()}
        rec["cos"] = oracle.compare(q, kv, topk, sink, grad_out, scale, d_score, got)
        rec["dkv_rows"] = rec["cos"].pop("dkv_rows")
        worst = max(v["one_minus_cos"] for v in rec["cos"].values())
        print(f"{side} {name}: worst 1-cos {worst:.2e}; " + ", ".join(f"{k} {v['one_minus_cos']:.1e}" for k, v in rec["cos"].items()) + f"; dkv rows off {rec['dkv_rows']['bad']} of {rec['dkv_rows']['rows']} (kv rows {rec['dkv_rows']['first']}..{rec['dkv_rows']['last']}); route {' '.join(route)}", flush=True)  # fmt: skip
        return rec

    out = fwd()

    def bwd():
        return torch.autograd.grad(out, leaves, grad_out, retain_graph=True)

    got = (out,) + bwd()
    torch.cuda.synchronize()
    rec["checksums"] = {k: checksum(g) for k, g in zip(("o", "dq", "dkv", "dsink"), got)}
    rec["finite"] = all(bool(torch.isfinite(g).all()) for g in got)
    del got
    GlobalBackendManager.reset()
    pin(side)
    for _ in range(WARMUP):
        fwd()
        bwd()
    torch.cuda.synchronize()
    f1, b1 = timeit_ms(fwd, 3), timeit_ms(bwd, 3)
    fi = max(3, min(ITER_CAP, int(BLOCK_SECONDS * 1e3 / f1)))
    bi = max(3, min(ITER_CAP, int(BLOCK_SECONDS * 1e3 / b1)))
    f_ms, b_ms = [], []
    for _ in range(BLOCKS):
        f_ms.append(timeit_ms(fwd, fi))
        b_ms.append(timeit_ms(bwd, bi))
    rec.update(fwd_ms=f_ms, bwd_ms=b_ms, fwd_iters=fi, bwd_iters=bi, fwd_med=statistics.median(f_ms), bwd_med=statistics.median(b_ms))  # fmt: skip
    print(f"{side} {name}: fwd {rec['fwd_med']:.4f} ms, bwd {rec['bwd_med']:.4f} ms, finite {rec['finite']}", flush=True)
    return rec


def main():
    mode, out_path, side, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    names = sys.argv[5:]
    props = torch.cuda.get_device_properties(0)
    surface = sorted(Path("/work/root/primus_turbo/flydsl/attention").glob("sparse_mla_*.py"))
    doc = {"mode": mode, "side": side, "seed": seed, "gpu": "0000:%02x:00.0" % props.pci_bus_id,
           "devices": torch.cuda.device_count(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in surface}, "rows": []}  # fmt: skip
    for name in names:
        try:
            rec = run_row(mode, side, name, seed)
        except Exception as exc:  # one row's failure is a result, not the end of the run
            rec = {"row": name, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            print(f"{side} {name}: ERROR {rec['error']}", flush=True)
        doc["rows"].append(rec)
        doc["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        Path(out_path).write_text(json.dumps(doc))
        GlobalBackendManager.reset()
        torch.cuda.empty_cache()


main()
