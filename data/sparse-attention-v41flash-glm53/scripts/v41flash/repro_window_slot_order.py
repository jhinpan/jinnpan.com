"""sparse_mla_func on gfx950: dkv of a window-only layer depends on the slot order of topk_indices.

Two index layouts that name the same tokens for every query (the 128 latest tokens):
  pad_first: slot s of token t is token t - 127 + s, -1 where that is negative      (benchmark/ layout)
  pad_last : slots 0..t are tokens 0..t for t < 127, then -1                         (DeepSeek-V4.1 get_window_topk_idxs)
The forward result and dq agree between the layouts. dkv does not: with pad_last, the FLYDSL backend returns wrong
values in kv rows 0..126. The TRITON backend returns the same dkv for both layouts.
"""
import torch

import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType

T, H, W = 4096, 64, 128
torch.manual_seed(0)
q = torch.randn(T, H, 576, device="cuda", dtype=torch.bfloat16)
kv = torch.randn(T, 1, 576, device="cuda", dtype=torch.bfloat16)
q[..., 512:] = 0
kv[..., 512:] = 0
sink = torch.randn(H, device="cuda") * 0.1
grad_out = torch.randn(T, H, 512, device="cuda", dtype=torch.bfloat16)
tok = torch.arange(T, device="cuda").view(T, 1)
pad_first = tok - W + 1 + torch.arange(W, device="cuda").view(1, W)
pad_first = torch.where(pad_first >= 0, pad_first, torch.full_like(pad_first, -1)).int()
pad_last = (tok - W + 1).clamp(min=0) + torch.arange(W, device="cuda").view(1, W)
pad_last = torch.where(pad_last > tok, torch.full_like(pad_last, -1), pad_last).int()
assert torch.equal(pad_first.sort(1).values, pad_last.sort(1).values)  # the same tokens in every row


def run(backend, topk):
    GlobalBackendManager.set_sparse_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    qg, kvg, sg = (t.clone().requires_grad_() for t in (q, kv, sink))
    o = turbo.ops.sparse_mla_func(qg, kvg, topk, attn_sink=sg, kv_lora_rank=512, scale=512**-0.5)
    dq, dkv, _ = torch.autograd.grad(o, (qg, kvg, sg), grad_out)
    GlobalBackendManager.reset()
    return o.float(), dq.float(), dkv.float().reshape(T, 576)


def rel(a, b):
    return float((a - b).norm() / b.norm())


ref = run(BackendType.TRITON, pad_first)
for backend in (BackendType.TRITON, BackendType.FLYDSL):
    for name, topk in (("pad_first", pad_first), ("pad_last", pad_last)):
        o, dq, dkv = run(backend, topk)
        row_err = (dkv - ref[2]).norm(dim=1) / ref[2].norm(dim=1).clamp_min(1e-30)
        bad = torch.nonzero(row_err > 0.05).flatten()
        span = f"rows {int(bad[0])}..{int(bad[-1])}" if bad.numel() else "none"
        print(f"{backend.name:7s} {name:9s}: o err {rel(o, ref[0]):.1e}, dq err {rel(dq, ref[1]):.1e}, dkv err {rel(dkv, ref[2]):.1e}, "
              f"dkv rows off by more than 5%: {bad.numel()} ({span})")
