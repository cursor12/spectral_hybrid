"""Fixed Copy-Paste (CP) head — aligned with Godey & Artzi (2026), Appendix C.6 & H.1.

Fixes over original cp_head.py:
1. Separate sigmoid copy gate c_t = sigmoid(w_gate^T h_cp + b_gate) outside lm_head
   (Appendix C.6, Table 8): lm_head keeps clean V=32000 columns, so increasing copy
   probability never suppresses vocabulary logits or inflates a 32001st <copy> column.
2. Dedicated pre-projection RMSNorm (cp_norm) on raw hidden states x (before final_norm),
   WITHOUT stop-gradient: gradients through WQ and WK still flow into the backbone
   (preserving the 75% bottleneck-mitigation gain from Appendix H.1), while decoupling
   cp_head from final_norm scale shifts.
3. Matched sink scaling per Paper Eq. (6): k_<sink> = WK(cp_norm(sink_state)) and
   sink_score = (q . k_<sink>) / sqrt(head_dim), matching context scores (q . k_tau) / sqrt(head_dim)
   both in 1/sqrt(D) scaling and in norm order (eliminates O(||gamma||^2) vs O(||gamma||) conflict).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9


def _log1mexp(log_x: torch.Tensor) -> torch.Tensor:
    """Stable log(1 - exp(log_x)) for log_x <= 0."""
    x = log_x.clamp(max=-1e-7)
    return torch.where(
        x < -0.6931471805599453,
        torch.log1p(-torch.exp(x)),
        torch.log(-torch.expm1(x)),
    )


def _lse_vocab(z: torch.Tensor, vocab_chunk: int | None) -> torch.Tensor:
    """Streaming fp32 logsumexp over vocabulary dimension."""
    if vocab_chunk is None or z.shape[-1] <= vocab_chunk:
        return torch.logsumexp(z.float(), dim=-1)
    m = z.max(dim=-1).values.float()
    acc = torch.zeros_like(m)
    for v0 in range(0, z.shape[-1], vocab_chunk):
        acc = acc + (z[..., v0:v0 + vocab_chunk].float() - m.unsqueeze(-1)).exp().sum(-1)
    return m + acc.log()


class _CPRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.weight).to(orig_dtype)


class CopyPasteCache:
    """Append-only KV cache of CP keys + past token IDs for fast generation."""

    def __init__(self):
        self.keys: torch.Tensor | None = None
        self.ids: torch.Tensor | None = None
        self.pad: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return 0 if self.keys is None else self.keys.shape[1]

    def reset(self) -> None:
        self.keys = self.ids = self.pad = None

    @torch.no_grad()
    def append(self, head: "CopyPasteHeadFixed", x_new: torch.Tensor,
               ids_new: torch.Tensor, pad_new: torch.Tensor | None = None) -> None:
        k_new = head.keys(x_new)
        ids_new = ids_new.long()
        if ids_new.dim() == 1:
            ids_new = ids_new.unsqueeze(0)
        b, t = k_new.shape[0], k_new.shape[1]
        if self.keys is None:
            self.keys, self.ids = k_new, ids_new
        else:
            self.keys = torch.cat([self.keys, k_new], dim=1)
            self.ids = torch.cat([self.ids, ids_new], dim=1)
        if pad_new is not None or self.pad is not None:
            if self.pad is None:
                self.pad = torch.zeros(b, self.seq_len - t, dtype=torch.bool, device=k_new.device)
            p = (torch.zeros(b, t, dtype=torch.bool, device=k_new.device)
                 if pad_new is None else pad_new.to(device=k_new.device, dtype=torch.bool))
            self.pad = torch.cat([self.pad, p], dim=1)


class CopyPasteHeadFixed(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        head_dim: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        compute_dtype: torch.dtype = torch.float32,
        eps: float = 1e-5,
    ):
        super().__init__()
        d = head_dim or hidden_size
        self.hidden_size = hidden_size
        self.head_dim = d
        self.compute_dtype = compute_dtype

        # Dedicated norm decouples CP head from lm_head's final_norm while keeping full gradients
        self.cp_norm = _CPRMSNorm(hidden_size, eps=eps)
        self.WQ = nn.Linear(hidden_size, d, bias=False, dtype=dtype)
        self.WK = nn.Linear(hidden_size, d, bias=False, dtype=dtype)

        # Separate sigmoid copy gate c_t = sigmoid(copy_gate(cp_norm(x))) (Paper Appendix C.6)
        self.copy_gate = nn.Linear(hidden_size, 1, bias=True, dtype=dtype)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, -2.0)  # ~0.12 initial copy gate

        # Learnable sink hidden vector passed through cp_norm + WK -> identical norm scaling to context keys!
        self.sink_state = nn.Parameter(torch.randn(hidden_size, dtype=dtype) * 0.02)
        self.sink_scale = nn.Parameter(torch.ones((), dtype=torch.float32))

    def _normed(self, x: torch.Tensor) -> torch.Tensor:
        return self.cp_norm(x)

    def queries(self, x: torch.Tensor) -> torch.Tensor:
        return self.WQ(self._normed(x)).to(self.compute_dtype)

    def keys(self, x: torch.Tensor) -> torch.Tensor:
        return self.WK(self._normed(x)).to(self.compute_dtype)

    def sink_key(self) -> torch.Tensor:
        return self.WK(self._normed(self.sink_state)).to(self.compute_dtype) * self.sink_scale

    def gate_logprobs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (log c_t, log(1 - c_t)) in fp32 from separate sigmoid gate."""
        g_logit = self.copy_gate(self._normed(x)).squeeze(-1).float()
        return F.logsigmoid(g_logit), F.logsigmoid(-g_logit)

    def _chunk_log_alpha(self, q_c, k_p, k_sink, t0: int, t1: int, pad_p):
        inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q_c, k_p.transpose(-1, -2)).float() * inv_sqrt_d
        dev = scores.device
        t_idx = torch.arange(t0, t1, device=dev).unsqueeze(-1)
        tau = torch.arange(t1, device=dev).unsqueeze(0)
        ok = tau <= t_idx
        if pad_p is not None:
            ok = ok.unsqueeze(0) & ~pad_p.unsqueeze(1)
        scores = scores.masked_fill(~ok, NEG)
        lse_ctx = torch.logsumexp(scores, dim=-1)
        log_alpha_ctx = scores - lse_ctx.unsqueeze(-1)

        # Paper Eq. (6): sink_score uses the EXACT same 1 / sqrt(D) scaling as context scores
        sink_score = torch.einsum("bcd,d->bc", q_c.float(), k_sink.float()) * inv_sqrt_d
        log_st = -F.softplus(lse_ctx - sink_score)
        log_1m_st = -F.softplus(sink_score - lse_ctx)
        return log_alpha_ctx, log_st, log_1m_st

    @torch.no_grad()
    def mixture_distribution(
        self,
        x_t: torch.Tensor,
        lm_logits_t: torch.Tensor,
        vocab_size: int,
        *,
        past_token_ids: torch.Tensor | None = None,
        h_hist: torch.Tensor | None = None,
        cache: CopyPasteCache | None = None,
        key_padding_mask: torch.Tensor | None = None,
        temp_lm: float = 1.0,
        temp_cp: float = 1.0,
        return_components: bool = False,
    ):
        """Single decoding step over clean V-column lm_logits_t."""
        squeeze = x_t.dim() == 1
        x_t = x_t.unsqueeze(0) if squeeze else x_t
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)  # [B, 1, D]
        if h_hist is not None and h_hist.dim() == 2:
            h_hist = h_hist.unsqueeze(0)
        z = lm_logits_t.unsqueeze(0) if lm_logits_t.dim() == 1 else lm_logits_t
        z = z[..., :vocab_size].float()
        B = x_t.shape[0]

        if cache is not None:
            K = cache.keys
            ids = cache.ids if past_token_ids is None else past_token_ids
            pad = cache.pad if key_padding_mask is None else key_padding_mask
        else:
            assert h_hist is not None and past_token_ids is not None
            K, ids, pad = self.keys(h_hist), past_token_ids, key_padding_mask

        ids = ids.long()
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        if ids.shape[0] == 1 and B > 1:
            ids = ids.expand(B, -1)

        inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
        q = self.queries(x_t).squeeze(1)  # [B, d]
        scores = torch.einsum("btd,bd->bt", K, q) * inv_sqrt_d
        bad = (ids < 0) | (ids >= vocab_size)
        if pad is not None:
            p_mask = pad.to(device=K.device, dtype=torch.bool)
            if p_mask.dim() == 1:
                p_mask = p_mask.unsqueeze(0)
            bad = bad | p_mask
        scores = scores.masked_fill(bad, NEG)

        sink_score = (q * self.sink_key()).sum(-1) * inv_sqrt_d
        lse_ctx = torch.logsumexp(scores, dim=-1)
        log_1m_st = -F.softplus(sink_score - lse_ctx)

        log_ct, _ = self.gate_logprobs(x_t.squeeze(1))
        lam = (log_ct + log_1m_st).exp().unsqueeze(-1)

        t_lm = float(temp_lm) if temp_lm and float(temp_lm) > 0 else 1.0
        t_cp = float(temp_cp) if temp_cp and float(temp_cp) > 0 else 1.0
        lse_v_t = torch.logsumexp(z / t_lm, dim=-1)
        p_lm = (z / t_lm - lse_v_t.unsqueeze(-1)).exp()
        alpha_ctx = torch.softmax(scores / t_cp, dim=-1) if t_cp != 1.0 else (scores - lse_ctx.unsqueeze(-1)).exp()

        ids_safe = ids.clamp(0, vocab_size - 1)
        off = (torch.arange(B, device=K.device) * vocab_size).unsqueeze(-1)
        p_cp = torch.zeros(B * vocab_size, dtype=torch.float32, device=K.device)
        p_cp.index_add_(0, (ids_safe + off).reshape(-1), alpha_ctx.reshape(-1))
        p_cp = p_cp.view(B, vocab_size)

        p = (1.0 - lam) * p_lm + lam * p_cp
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
        if return_components:
            if squeeze:
                return p[0], p_lm[0], p_cp[0], lam[0]
            return p, p_lm, p_cp, lam
        return p[0] if squeeze else p


def _chunk_logp_fixed(head: CopyPasteHeadFixed, q_c, k_p, k_sink, log_ct_c, ids_p, tgt_c, z_c, t0, t1, pad_p, vocab_chunk):
    V = z_c.shape[-1]
    log_alpha, _, log_1m_st = head._chunk_log_alpha(q_c, k_p, k_sink, t0, t1, pad_p)

    log_lam = log_ct_c + log_1m_st
    log_1m_lam = _log1mexp(log_lam)

    lse_v = _lse_vocab(z_c, vocab_chunk)
    idx = tgt_c.clamp(0, V - 1).unsqueeze(-1)
    log_p_lm = z_c.gather(-1, idx).squeeze(-1).float() - lse_v

    eq = ids_p.unsqueeze(1) == tgt_c.unsqueeze(-1)
    p_cp = (log_alpha.exp() * eq).sum(-1)
    log_p_cp = p_cp.clamp_min(1e-30).log()

    log_p = torch.logaddexp(log_1m_lam + log_p_lm, log_lam + log_p_cp)
    return log_p, log_lam, log_p_lm


def copy_target_logprob_fixed(
    x_raw: torch.Tensor,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    lm_logits: torch.Tensor,
    cp_head: CopyPasteHeadFixed,
    *,
    ignore_index: int = -100,
    key_padding_mask: torch.Tensor | None = None,
    chunk_size: int = 256,
    vocab_chunk: int | None = 8192,
):
    """-> (log_p_target [B,T], lam [B,T], log_p_lm_target [B,T]) in fp32."""
    T = input_ids.shape[1]
    V = lm_logits.shape[-1]
    q, k = cp_head.queries(x_raw), cp_head.keys(x_raw)
    k_sink = cp_head.sink_key()
    log_ct, _ = cp_head.gate_logprobs(x_raw)
    pad = key_padding_mask.to(device=x_raw.device, dtype=torch.bool) if key_padding_mask is not None else None

    lp, ll, lplm = [], [], []
    for t0 in range(0, T, chunk_size):
        t1 = min(t0 + chunk_size, T)
        out = _chunk_logp_fixed(
            cp_head,
            q[:, t0:t1],
            k[:, :t1],
            k_sink,
            log_ct[:, t0:t1],
            input_ids[:, :t1],
            targets[:, t0:t1],
            lm_logits[:, t0:t1, :V],
            t0,
            t1,
            pad[:, :t1] if pad is not None else None,
            vocab_chunk,
        )
        lp.append(out[0])
        ll.append(out[1])
        lplm.append(out[2])
    return torch.cat(lp, 1), torch.cat(ll, 1).exp(), torch.cat(lplm, 1)


def cplm_loss_fixed(
    x_raw: torch.Tensor,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    lm_logits: torch.Tensor,
    cp_head: CopyPasteHeadFixed,
    ignore_index: int = -100,
    key_padding_mask: torch.Tensor | None = None,
    *,
    chunk_size: int = 256,
    vocab_chunk: int | None = 8192,
    reduction: str = "mean",
) -> torch.Tensor:
    log_p, _, _ = copy_target_logprob_fixed(
        x_raw, input_ids, targets, lm_logits, cp_head,
        ignore_index=ignore_index, key_padding_mask=key_padding_mask,
        chunk_size=chunk_size, vocab_chunk=vocab_chunk,
    )
    valid = (targets != ignore_index).to(log_p.dtype)
    nll = -(log_p * valid).sum()
    if reduction == "sum":
        return nll
    if reduction == "none":
        return -log_p * valid
    return nll / valid.sum().clamp_min(1.0)
