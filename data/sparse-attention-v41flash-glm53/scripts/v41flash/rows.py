"""Workload rows that follow the two target models, and their inputs.

DeepSeek-V4.1-Flash (deepseek-ai/DeepSeek-V4.1-Flash, inference/model.py and config.json): 64 heads, head_dim 512 with
RoPE in place, window 128, index_topk 512, compress ratio 0 (5 layers), 2 (18 layers) or 1 (20 layers). One row per
ratio: `v41-r0-T` (window only), `v41-r2-T` and `v41-r1-T` (window + 512 picks of a pool of T // ratio rows).
`v41-r0p-T` is `v41-r0-T` with the window slots in the order of Primus-Turbo's benchmark (see window_indices).
Index rows follow Attention.forward: get_window_topk_idxs, then the Indexer's picks in ascending order, shifted by T,
with -1 for a slot that has no visible pool row. In the Primus-Turbo layout, q and kv are 576 wide and the last 64
columns are a zero pad.

GLM-5.3 (zai-org/GLM-5.3 config.json): 64 heads, kv_lora_rank 512 + qk_rope_head_dim 64 (the tail takes part in the
score), index_topk 2048, no pooling. `glm53-T`: every token attends to up to 2048 distinct tokens at or before it,
ascending, -1 padded. q and kv carry values in all 576 columns.

The picks are uniform random among the visible rows: the Indexer's scores are not modelled.
"""

D_LATENT, D_TAIL, WINDOW = 512, 64, 128
D_QK = D_LATENT + D_TAIL
SEQLENS = (1024, 4096, 8192, 16384, 32768, 65536, 131072)
TARGET_SEQLENS = (8192, 16384, 32768, 65536)
HEADS = 64
V41_INDEX_TOPK, GLM_INDEX_TOPK = 512, 2048


def _rows() -> dict:
    rows = {}
    for seqlen in SEQLENS:
        group = "target" if seqlen in TARGET_SEQLENS else "edge"
        for ratio in (0, 2, 1):
            rows[f"v41-r{ratio}-{seqlen}"] = {"model": "v41", "ratio": ratio, "seqlen": seqlen, "group": group,
                                               "d_score": D_LATENT}  # fmt: skip
        rows[f"v41-r0p-{seqlen}"] = {"model": "v41", "ratio": 0, "seqlen": seqlen, "group": group, "d_score": D_LATENT,
                                     "pad_first": True}  # fmt: skip
        rows[f"glm53-{seqlen}"] = {"model": "glm53", "ratio": 0, "seqlen": seqlen, "group": group, "d_score": D_QK}
    return rows


ROWS = _rows()


def family(name: str) -> str:
    return name.rsplit("-", 1)[0]


def scale_of(row: dict) -> float:
    """Softmax scale: head_dim ** -0.5 in DeepSeek-V4.1-Flash; the kernel APIs' default 1 / sqrt(d_qk) for GLM-5.3."""
    return 1.0 / (row["d_score"] ** 0.5)


def window_indices(seqlen: int, dev, pad_first: bool = False):
    """get_window_topk_idxs of the reference for a full sequence: columns clamp(t - 127, 0) + [0, 128), -1 after t.

    pad_first: the slot order of Primus-Turbo's benchmark instead, slot s = token t - 127 + s, -1 where that is
    negative. Both orders name the same tokens; they differ in the rows of the first 127 tokens only."""
    import torch

    end = torch.arange(seqlen, device=dev).view(seqlen, 1)
    if pad_first:
        idxs = end - WINDOW + 1 + torch.arange(WINDOW, device=dev).view(1, -1)
        return torch.where(idxs >= 0, idxs, torch.full_like(idxs, -1))
    idxs = (end - WINDOW + 1).clamp(min=0) + torch.arange(min(seqlen, WINDOW), device=dev).view(1, -1)
    return torch.where(idxs > end, torch.full_like(idxs, -1), idxs)


def sorted_picks(visible, n_cols: int, n_pick: int, gen, dev):
    """Per row r, min(n_pick, visible[r]) distinct columns below visible[r], ascending, then -1."""
    import torch

    seqlen = visible.numel()
    out = torch.empty(seqlen, n_pick, dtype=torch.int64, device=dev)
    cols = torch.arange(n_cols, device=dev).view(1, n_cols)
    step = max(1, (1 << 27) // max(n_cols, 1))
    for s in range(0, seqlen, step):
        vis = visible[s : s + step].view(-1, 1)
        score = torch.rand(vis.shape[0], n_cols, generator=gen, device=dev).masked_fill(cols >= vis, float("-inf"))
        val, pick = score.topk(n_pick, dim=1)
        pick = torch.where(torch.isneginf(val), torch.full_like(pick, n_cols), pick).sort(dim=1).values
        out[s : s + step] = torch.where(pick >= n_cols, torch.full_like(pick, -1), pick)
    return out


def build_inputs(row: dict, seed: int = 0, with_sink: bool = True):
    """q (T, H, 576), kv (num_kv, 1, 576), topk_indices (T, K) int32, attn_sink (H,) fp32 or None, grad_out (T, H, 512)."""
    import torch

    seqlen, dev, dt = row["seqlen"], "cuda", torch.bfloat16
    gen = torch.Generator(device=dev).manual_seed(seed)
    tok = torch.arange(seqlen, device=dev)
    d_rand = row["d_score"]  # 512: the tail is the zero pad; 576: the tail holds values

    def rand_rows(*shape):
        x = torch.randn(*shape, d_rand, generator=gen, device=dev, dtype=dt)
        return x if d_rand == D_QK else torch.cat([x, x.new_zeros(*shape, D_QK - d_rand)], -1)

    q = rand_rows(seqlen, HEADS)
    kv = rand_rows(seqlen)
    sink = torch.randn(HEADS, generator=gen, device=dev, dtype=torch.float32) * 0.1 if with_sink else None
    grad_out = torch.randn(seqlen, HEADS, D_LATENT, generator=gen, device=dev, dtype=dt)

    if row["model"] == "glm53":
        topk = sorted_picks(tok + 1, seqlen, min(GLM_INDEX_TOPK, seqlen), gen, dev)
    else:
        topk = window_indices(seqlen, dev, row.get("pad_first", False))
        ratio = row["ratio"]
        if ratio:
            pool = seqlen // ratio
            kv = torch.cat([kv, rand_rows(pool)], 0)
            picks = sorted_picks((tok + 1) // ratio, pool, min(V41_INDEX_TOPK, pool), gen, dev)
            topk = torch.cat([topk, torch.where(picks >= 0, picks + seqlen, picks)], 1)
    pad = -topk.shape[1] % 64
    if pad:
        topk = torch.cat([topk, torch.full((seqlen, pad), -1, device=dev, dtype=topk.dtype)], 1)
    return q.contiguous(), kv.unsqueeze(1).contiguous(), topk.to(torch.int32).contiguous(), sink, grad_out
