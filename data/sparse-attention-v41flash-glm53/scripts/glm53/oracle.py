"""fp32 oracle of the sparse attention of this task, streamed by token chunks, and cosine statistics.

The math is that of task/ref/sparse_attn_torch.py. The oracle takes the bf16 inputs as they are, computes in fp32
with autograd and never rounds a result to bf16 before the comparison. It does not keep o and dq of the whole
sequence: `compare` folds each chunk into the statistics against the tensors under test.
"""
import math

import torch

D_V = 512
ROW_ERR = 0.2  # a row (last dimension) is off when its error is above this fraction of its norm ...
ROW_NORM_FLOOR = 0.1  # ... where a norm below this fraction of the RMS row norm counts as that level


class Cos:
    """Cosine of two tensors seen chunk by chunk, and the number of rows that are off."""

    def __init__(self):
        self.dot = self.aa = self.bb = 0.0
        self.rows = self.off = self.not_finite = 0

    def add(self, act, ref):
        a, r = act.detach().double().reshape(-1, act.shape[-1]), ref.detach().double().reshape(-1, ref.shape[-1])
        finite = torch.isfinite(a).all(-1)
        a = torch.where(finite[:, None], a, torch.zeros_like(a))
        dot, aa, bb = (a * r).sum(-1), (a * a).sum(-1), (r * r).sum(-1)
        err = ((a - r) ** 2).sum(-1)
        level = torch.maximum(bb, bb.mean() * ROW_NORM_FLOOR**2)  # rows with (almost) no signal: judged against the floor
        bad = ~finite | (err > ROW_ERR**2 * level)
        self.dot, self.aa, self.bb = self.dot + float(dot.sum()), self.aa + float(aa.sum()), self.bb + float(bb.sum())
        self.rows, self.off = self.rows + a.shape[0], self.off + int(bad.sum())
        self.not_finite += int((~finite).sum())

    def result(self) -> dict:
        if self.not_finite:
            return {"error": f"the result holds NaN or Inf in {self.not_finite} of {self.rows} rows"}
        if self.bb <= 0:
            return {"error": "the oracle result is zero (harness problem)"}
        if self.aa <= 0:
            return {"error": "the result is all zero"}
        cos = self.dot / math.sqrt(self.aa * self.bb)
        return {"one_minus_cos": float(f"{1 - cos:.3e}"), "rows_off": self.off, "rows": self.rows}


def chunk_tokens(topk: int, d_qk: int, budget_bytes: int = 1 << 30) -> int:
    return max(1, budget_bytes // (topk * d_qk * 8))


def _chunk(q, kv2, topk, sink, scale, s, e, grad):
    idx = topk[s:e].long()
    valid = idx >= 0
    idx = idx.clamp(min=0)
    sel = kv2[idx].requires_grad_(grad)  # (c, K, d_qk)
    qc = q[s:e].float().requires_grad_(grad)
    sk = None if sink is None else sink.detach().clone().requires_grad_(grad)
    sc = torch.einsum("chd,ckd->chk", qc, sel) * scale
    sc = sc.masked_fill(~valid[:, None, :], float("-inf"))
    terms = sc if sk is None else torch.cat([sc, sk.view(1, -1, 1).expand(e - s, -1, 1)], dim=-1)
    lse = torch.logsumexp(terms, dim=-1)
    o = torch.einsum("chk,ckd->chd", torch.exp(sc - lse[..., None]), sel[..., :D_V])
    return o, lse, qc, sel, sk, idx


def forward(q, kv, topk, sink, scale):
    """o (T, H, 512) in q.dtype and lse (T, H) fp32 of the oracle: the inputs of the backward under test."""
    total, heads, d_qk = q.shape
    kv2 = kv.reshape(kv.shape[0], d_qk).float()
    o = torch.empty(total, heads, D_V, dtype=q.dtype, device=q.device)
    lse = torch.empty(total, heads, dtype=torch.float32, device=q.device)
    step = chunk_tokens(topk.shape[1], d_qk)
    with torch.no_grad():
        for s in range(0, total, step):
            e = min(total, s + step)
            o_c, lse_c, *_ = _chunk(q, kv2, topk, sink, scale, s, e, False)
            o[s:e], lse[s:e] = o_c.to(q.dtype), lse_c
    return o, lse


def compare(q, kv, topk, sink, grad_out, scale, got) -> dict:
    """Statistics of got = {"o", "lse", "dq", "dkv", "d_sink"} (any subset) against the oracle.

    q (T, H, d_qk) bf16, kv (num_kv, 1, d_qk) bf16, topk (T, K) int32, sink (H,) fp32 or None, grad_out (T, H, 512)
    bf16 (the gradient of the loss with respect to o; needed for dq, dkv and d_sink)."""
    total, heads, d_qk = q.shape
    kv2 = kv.reshape(kv.shape[0], d_qk).float()
    step = chunk_tokens(topk.shape[1], d_qk)
    stats = {k: Cos() for k in got if k != "lse"}
    grad = any(k in got for k in ("dq", "dkv", "d_sink"))
    dkv = torch.zeros(kv2.shape, dtype=torch.float64, device=q.device) if "dkv" in got else None
    dsink = torch.zeros(heads, dtype=torch.float64, device=q.device) if sink is not None else None
    lse_err = 0.0
    for s in range(0, total, step):
        e = min(total, s + step)
        with torch.set_grad_enabled(grad):
            o, lse, qc, sel, sk, idx = _chunk(q, kv2, topk, sink, scale, s, e, grad)
        if "o" in got:
            stats["o"].add(got["o"][s:e], o)
        if "lse" in got:
            lse_err = max(lse_err, float((got["lse"][s:e].double() - lse.double()).abs().nan_to_num(nan=math.inf).max()))
        if grad:
            leaves = (qc, sel) if sk is None else (qc, sel, sk)
            grads = torch.autograd.grad((o * grad_out[s:e].float()).sum(), leaves)
            if "dq" in got:
                stats["dq"].add(got["dq"][s:e], grads[0])
            if dkv is not None:
                dkv.index_add_(0, idx.reshape(-1), grads[1].reshape(-1, d_qk).double())
            if sk is not None:
                dsink += grads[2].double()
        del o, lse, qc, sel
    if dkv is not None:
        act = got["dkv"].reshape(kv2.shape)
        rows = max(1, (1 << 27) // d_qk)
        for s in range(0, kv2.shape[0], rows):
            stats["dkv"].add(act[s : s + rows], dkv[s : s + rows])
    out = {}
    if "d_sink" in got and dsink is not None:
        stats["d_sink"].add(got["d_sink"].reshape(1, -1), dsink.reshape(1, -1))
    else:
        stats.pop("d_sink", None)
    out.update({k: v.result() for k, v in stats.items()})
    if "lse" in got:
        out["lse"] = {"abs_err": round(lse_err, 6)} if math.isfinite(lse_err) else {"error": "lse holds NaN or Inf"}
    return out
