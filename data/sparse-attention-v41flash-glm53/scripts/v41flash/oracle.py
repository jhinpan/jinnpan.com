"""fp32 oracle of the sparse attention (forward and gradients), streamed by token chunks, and cosine statistics.

For token t, head h and the valid slots j of topk_indices[t] (index >= 0):

    k_j    = kv[topk_indices[t, j]]
    s_j    = scale * dot(q[t, h, :d_score], k_j[:d_score])     d_score = 512 (zero-pad tail) or 576 (scored tail)
    lse    = log(sum_j exp(s_j) + exp(attn_sink[h]))            the sink term only when attn_sink is given
    o[t,h] = sum_j exp(s_j - lse) * k_j[:512]

The oracle takes the bf16 inputs as they are, computes in fp32 with autograd, and never rounds its results to bf16.
It does not keep o and dq: `compare` folds each chunk into the statistics against the tensors under test.
"""
import math

import torch

D_V = 512


class Cos:
    """Cosine of two tensors seen chunk by chunk, plus the lowest cosine of one row (last dimension)."""

    def __init__(self):
        self.dot = self.aa = self.bb = 0.0
        self.min_row = 1.0
        self.finite = True

    def add(self, act, ref):
        a, r = act.detach().double().reshape(-1, act.shape[-1]), ref.detach().double().reshape(-1, ref.shape[-1])
        if not bool(torch.isfinite(a).all()):
            self.finite = False
            return
        dot, aa, bb = (a * r).sum(-1), (a * a).sum(-1), (r * r).sum(-1)
        self.dot, self.aa, self.bb = self.dot + float(dot.sum()), self.aa + float(aa.sum()), self.bb + float(bb.sum())
        rows = bb > 0
        if bool(rows.any()):
            cos = dot[rows] / (aa[rows].sqrt() * bb[rows].sqrt()).clamp_min(1e-300)
            self.min_row = min(self.min_row, float(cos.min()))

    def result(self) -> dict:
        if not self.finite or self.aa <= 0 or self.bb <= 0:
            return {"cos": float("nan"), "one_minus_cos": float("nan"), "snr_db": float("nan"), "min_row_cos": float("nan")}
        cos = self.dot / math.sqrt(self.aa * self.bb)
        noise = self.aa + self.bb - 2 * self.dot
        snr = 10 * math.log10(self.bb / noise) if noise > 0 else 999.0
        return {"cos": cos, "one_minus_cos": 1 - cos, "snr_db": round(min(snr, 999.0), 2), "min_row_cos": self.min_row}


def row_report(act, ref, floor=0.999) -> dict:
    """Rows of act that are off: not finite, cosine with the ref row below `floor`, or non-zero where ref is zero."""
    a, r = act.detach().double(), ref.detach().double()
    finite = torch.isfinite(a).all(-1)
    a = torch.where(finite[:, None], a, torch.zeros_like(a))
    dot, aa, bb = (a * r).sum(-1), (a * a).sum(-1), (r * r).sum(-1)
    cos = dot / (aa.sqrt() * bb.sqrt()).clamp_min(1e-300)
    bad = ~finite | torch.where(bb > 0, cos < floor, aa > 0)
    where = torch.nonzero(bad).flatten()
    return {"rows": act.shape[0], "bad": int(where.numel()), "not_finite": int((~finite).sum()),
            "first": int(where[0]) if where.numel() else -1, "last": int(where[-1]) if where.numel() else -1}  # fmt: skip


def chunk_tokens(topk: int, d_qk: int, budget_bytes: int = 1 << 29) -> int:
    return max(1, budget_bytes // (topk * d_qk * 8))


def compare(q, kv, topk, sink, grad_out, scale, d_score, got, chunk=None) -> dict:
    """Cosine statistics of got = {"o", "dq", "dkv", "dsink"} (any subset) against the fp32 oracle.

    q (T, H, d_qk) bf16, kv (num_kv, 1, d_qk) or (num_kv, d_qk) bf16, topk (T, K) int32, sink (H,) fp32 or None,
    grad_out (T, H, 512) bf16: the gradient of the loss with respect to o."""
    total, heads, d_qk = q.shape
    kv2 = kv.reshape(kv.shape[0], d_qk).float()
    chunk = chunk or chunk_tokens(topk.shape[1], d_qk)
    stats = {k: Cos() for k in got}
    need_grad = any(k in got for k in ("dq", "dkv", "dsink"))
    dkv = torch.zeros(kv2.shape, dtype=torch.float64, device=q.device) if "dkv" in got else None
    dsink = torch.zeros(heads, dtype=torch.float64, device=q.device) if sink is not None else None
    for s in range(0, total, chunk):
        e = min(total, s + chunk)
        idx = topk[s:e].long()
        valid = idx >= 0
        idx = idx.clamp(min=0)
        sel = kv2[idx].requires_grad_(need_grad)  # (c, K, d_qk)
        qc = q[s:e].float().requires_grad_(need_grad)
        sk = None if sink is None else sink.detach().clone().requires_grad_(need_grad)
        sc = torch.einsum("chd,ckd->chk", qc[..., :d_score], sel[..., :d_score]) * scale
        sc = sc.masked_fill(~valid[:, None, :], float("-inf"))
        terms = sc if sk is None else torch.cat([sc, sk.view(1, -1, 1).expand(e - s, -1, 1)], dim=-1)
        prob = torch.exp(sc - torch.logsumexp(terms, dim=-1, keepdim=True))
        o = torch.einsum("chk,ckd->chd", prob, sel[..., :D_V])
        if "o" in got:
            stats["o"].add(got["o"][s:e], o)
        if need_grad:
            leaves = (qc, sel) if sk is None else (qc, sel, sk)
            grads = torch.autograd.grad((o * grad_out[s:e].float()).sum(), leaves)
            if "dq" in got:
                stats["dq"].add(got["dq"][s:e], grads[0])
            if dkv is not None:
                dkv.index_add_(0, idx.reshape(-1), grads[1].reshape(-1, d_qk).double())
            if sk is not None:
                dsink += grads[2].double()
        del sel, qc, sc, terms, prob, o
    if dkv is not None:
        act = got["dkv"].reshape(kv2.shape)
        step = max(1, (1 << 27) // d_qk)
        for s in range(0, kv2.shape[0], step):
            stats["dkv"].add(act[s : s + step], dkv[s : s + step])
    if "dsink" in got:
        if dsink is None or got["dsink"] is None:
            del stats["dsink"]
        else:
            stats["dsink"].add(got["dsink"].reshape(1, -1), dsink.reshape(1, -1))
    out = {k: v.result() for k, v in stats.items()}
    if dkv is not None:
        out["dkv_rows"] = row_report(got["dkv"].reshape(kv2.shape), dkv)
    return out
