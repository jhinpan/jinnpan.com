"""Plain PyTorch definition of the sparse attention of this task (slow; for reading and for small tests).

Forward, for token t and head h, over the valid slots j of topk_indices[t] (index >= 0):

    k_j    = kv[topk_indices[t, j]]                              d_qk = 576 columns: 512 latent + 64 RoPE tail
    s_j    = scale * dot(q[t, h], k_j)                           all d_qk columns; scale defaults to 1 / sqrt(d_qk)
    lse    = log(sum_j exp(s_j) + exp(attn_sink[h]))             the sink term only when attn_sink is given
    o[t,h] = sum_j exp(s_j - lse) * k_j[:kv_lora_rank]           the value is the latent part of the row

Backward returns the gradients of a loss whose gradient with respect to o is `do`.
"""

import torch


def _unpack(q, kv, scale):
    d_qk = q.shape[-1]
    return kv.reshape(kv.shape[0], d_qk), (1.0 / d_qk**0.5 if scale is None else scale)


def _forward_chunk(q_c, kv2, idx, sink, d_v, scale):
    """q_c (c, H, d_qk) fp32, kv2 (num_kv, d_qk) fp32, idx (c, K) int64 with -1 for an empty slot."""
    valid = idx >= 0
    sel = kv2[idx.clamp(min=0)]  # (c, K, d_qk)
    s = torch.einsum("chd,ckd->chk", q_c, sel) * scale
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    terms = s if sink is None else torch.cat([s, sink.view(1, -1, 1).expand(s.shape[0], -1, 1)], dim=-1)
    lse = torch.logsumexp(terms, dim=-1)  # (c, H)
    p = torch.exp(s - lse[..., None])
    return torch.einsum("chk,ckd->chd", p, sel[..., :d_v]), lse


def sparse_attn_fwd_torch(q, kv, topk_indices, attn_sink=None, kv_lora_rank=512, scale=None, chunk=64):
    """q (T, H, d_qk) bf16, kv (num_kv, 1, d_qk) or (num_kv, d_qk) bf16, topk_indices (T, K) int32.
    Returns o (T, H, kv_lora_rank) in q.dtype and lse (T, H) fp32."""
    kv2, scale = _unpack(q, kv, scale)
    kv2 = kv2.float()
    total, heads = q.shape[0], q.shape[1]
    o = torch.empty(total, heads, kv_lora_rank, dtype=q.dtype, device=q.device)
    lse = torch.empty(total, heads, dtype=torch.float32, device=q.device)
    for s in range(0, total, chunk):
        e = min(total, s + chunk)
        o_c, lse_c = _forward_chunk(q[s:e].float(), kv2, topk_indices[s:e].long(), attn_sink, kv_lora_rank, scale)
        o[s:e], lse[s:e] = o_c.to(q.dtype), lse_c
    return o, lse


def sparse_attn_bwd_torch(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None, chunk=64):
    """Gradients of the forward above. `o` and `lse` are the forward results (unused here: autograd recomputes
    them). Returns dq (like q), dkv (like kv) and d_sink (H,) fp32 or None."""
    kv2, scale = _unpack(q, kv, scale)
    kv_leaf = kv2.float().detach().requires_grad_()
    sink = None if attn_sink is None else attn_sink.detach().clone().requires_grad_()
    dq = torch.zeros_like(q)
    dkv = torch.zeros_like(kv_leaf)
    d_sink = None if sink is None else torch.zeros_like(sink)
    leaves = (kv_leaf,) if sink is None else (kv_leaf, sink)
    for s in range(0, q.shape[0], chunk):
        e = min(q.shape[0], s + chunk)
        q_c = q[s:e].float().detach().requires_grad_()
        o_c, _ = _forward_chunk(q_c, kv_leaf, topk_indices[s:e].long(), sink, kv_lora_rank, scale)
        grads = torch.autograd.grad((o_c * do[s:e].float()).sum(), (q_c, *leaves))
        dq[s:e] = grads[0].to(q.dtype)
        dkv += grads[1]
        if sink is not None:
            d_sink += grads[2]
    return dq, dkv.to(kv.dtype).reshape(kv.shape), d_sink
