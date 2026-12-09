"""Copy-Paste (CP) head — Godey & Artzi, Copy-Paste Language Models.

Samostatna implementacia, nezasahuje do model_distill_clean.py.

  p(v) = (1 - lam) * p_lm(v) + lam * p_cp(v),   lam = ct * (1 - st)
    ct = p(<copy> | h_t) z LM hlavy s vocab V+1
    st = softmax sink klucu v CP softmaxe
    p_cp(v) = sum_{tau <= t, x_tau = v} alpha_ctx(tau)

Trening: log-space zmes, chunking cez t aj V, fp32 skore, bez [B,T,V] materializacie.
Generovanie: KV cache pre CP kluce, batched, bez CPU syncov.
Pozor: targets musia byt shiftnute (targets[t] = input_ids[t+1]), inak self-copy leak.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9  # namiesto -inf: exp(NEG - x) == 0, ale bez NaN v logsumexp/backward


def _log1mexp(log_x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(log_x)) pre log_x <= 0, stabilne aj pri lam -> 1."""
    x = log_x.clamp(max=-1e-7)
    return torch.where(
        x < -0.6931471805599453,
        torch.log1p(-torch.exp(x)),
        torch.log(-torch.expm1(x)),
    )


def _lse_vocab(z: torch.Tensor, vocab_chunk: int | None) -> torch.Tensor:
    """logsumexp cez poslednu dim v fp32; pri velkom V streamovane (bez plnej fp32 kopie)."""
    if vocab_chunk is None or z.shape[-1] <= vocab_chunk:
        return torch.logsumexp(z.float(), dim=-1)
    m = z.max(dim=-1).values.float()  # max v bf16 je exaktny (len vyber prvku)
    acc = torch.zeros_like(m)
    for v0 in range(0, z.shape[-1], vocab_chunk):
        acc = acc + (z[..., v0:v0 + vocab_chunk].float() - m.unsqueeze(-1)).exp().sum(-1)
    return m + acc.log()


class CopyPasteCache:
    """KV cache CP klucov + historia tokenov. Batched, append-only."""

    def __init__(self):
        self.keys: torch.Tensor | None = None  # [B,T,d]
        self.ids: torch.Tensor | None = None   # [B,T] long
        self.pad: torch.Tensor | None = None   # [B,T] bool

    @property
    def seq_len(self) -> int:
        return 0 if self.keys is None else self.keys.shape[1]

    def reset(self) -> None:
        self.keys = self.ids = self.pad = None

    def crop(self, n: int) -> None:
        if self.keys is None:
            return
        n = max(0, min(n, self.seq_len))
        self.keys, self.ids = self.keys[:, :n], self.ids[:, :n]
        if self.pad is not None:
            self.pad = self.pad[:, :n]

    @torch.no_grad()
    def append(self, head: "CopyPasteHead", h_new: torch.Tensor,
               ids_new: torch.Tensor, pad_new: torch.Tensor | None = None) -> None:
        """h_new [B,t,D], ids_new [B,t] = tokeny, z ktorych h_new vzniklo."""
        k_new = head.keys(h_new)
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


class CopyPasteHead(nn.Module):
    def __init__(self, hidden_size: int, head_dim: int | None = None,
                 dtype: torch.dtype = torch.bfloat16,
                 compute_dtype: torch.dtype = torch.float32):
        super().__init__()
        d = head_dim or hidden_size
        self.head_dim = d
        self.compute_dtype = compute_dtype  # fp32 (+TF32) = presne skore; bf16 = rychlejsie
        self.WQ = nn.Linear(hidden_size, d, bias=False, dtype=dtype)
        self.WK = nn.Linear(hidden_size, d, bias=False, dtype=dtype)
        self.sink_key = nn.Parameter(torch.zeros(d, dtype=dtype))

    def queries(self, h: torch.Tensor) -> torch.Tensor:
        return self.WQ(h).to(self.compute_dtype)

    def keys(self, h: torch.Tensor) -> torch.Tensor:
        return self.WK(h).to(self.compute_dtype)

    def _sink(self) -> torch.Tensor:
        return self.sink_key.to(self.compute_dtype)

    def _chunk_log_alpha(self, q_c, k_p, sink, t0: int, t1: int, pad_p):
        """q_c [B,C,d], k_p [B,t1,d] -> (log_alpha_ctx [B,C,t1], log_st, log_1m_st) fp32.

        log_alpha_ctx = log_softmax cez kontext (== renormalizovana alpha z paper eq. 2/7).
        st = sigmoid(sink - lse_ctx), 1-st = sigmoid(lse_ctx - sink) — bez katastrofickeho odpocitania.
        """
        scores = torch.matmul(q_c, k_p.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores.float()
        dev = scores.device
        t_idx = torch.arange(t0, t1, device=dev).unsqueeze(-1)   # [C,1]
        tau = torch.arange(t1, device=dev).unsqueeze(0)          # [1,t1]
        ok = tau <= t_idx                                        # kauzalita tau <= t
        if pad_p is not None:
            ok = ok.unsqueeze(0) & ~pad_p.unsqueeze(1)
        scores = scores.masked_fill(~ok, NEG)
        lse_ctx = torch.logsumexp(scores, dim=-1)                # [B,C]
        log_alpha_ctx = scores - lse_ctx.unsqueeze(-1)
        sink_score = torch.einsum("bcd,d->bc", q_c, sink)
        log_st = -F.softplus(lse_ctx - sink_score)
        log_1m_st = -F.softplus(sink_score - lse_ctx)
        return log_alpha_ctx, log_st, log_1m_st

    def forward(self, h: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        """Kompatibilne API: (alpha_ctx [B,T,T] fp32, st [B,T] fp32). Materializuje [B,T,T]."""
        T = h.shape[1]
        pad = (key_padding_mask.to(device=h.device, dtype=torch.bool)
               if key_padding_mask is not None else None)
        la, log_st, _ = self._chunk_log_alpha(self.queries(h), self.keys(h), self._sink(), 0, T, pad)
        return la.exp(), log_st.exp()

    @torch.no_grad()
    def mixture_distribution(self, h_t: torch.Tensor, lm_logits_t: torch.Tensor, vocab_size: int, *,
                             past_token_ids: torch.Tensor | None = None,
                             h_hist: torch.Tensor | None = None,
                             cache: CopyPasteCache | None = None,
                             key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Jeden krok generovania. Vracia [B,V] (alebo [V], ak vstup bol 1D).

        S cache: cache.keys uz musi obsahovat aj aktualny krok (cache.append(...)).
        Bez cache: h_hist [B,T',D] + past_token_ids [B,T'] (kauzalitu riesi volajuci).
        """
        squeeze = h_t.dim() == 1
        h_t = h_t.unsqueeze(0) if squeeze else h_t
        # podpora h_hist [T',D] (bez batch dim)
        if h_hist is not None and h_hist.dim() == 2:
            h_hist = h_hist.unsqueeze(0)
        z = lm_logits_t.unsqueeze(0) if lm_logits_t.dim() == 1 else lm_logits_t
        z = z.float()
        B = h_t.shape[0]
        assert z.shape[-1] == vocab_size + 1, "lm_logits_t musi mat V+1 (posledny = <copy>)"

        if cache is not None:
            K = cache.keys
            ids = cache.ids if past_token_ids is None else past_token_ids
            pad = cache.pad if key_padding_mask is None else key_padding_mask
        else:
            assert h_hist is not None and past_token_ids is not None
            K, ids, pad = self.keys(h_hist), past_token_ids, key_padding_mask
        assert K is not None and ids is not None

        ids = ids.long()
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        if ids.shape[0] == 1 and B > 1:
            ids = ids.expand(B, -1)
        assert ids.shape == (B, K.shape[1]), "ids a keys musia mat rovnaku dlzku"
        if pad is not None:
            pad = pad.to(device=K.device, dtype=torch.bool)
            if pad.dim() == 1:
                pad = pad.unsqueeze(0)
            if pad.shape[0] == 1 and B > 1:
                pad = pad.expand(B, -1)

        q = self.queries(h_t).squeeze(1)                          # [B,d]
        scores = torch.einsum("btd,bd->bt", K, q) / math.sqrt(self.head_dim)
        bad = (ids < 0) | (ids >= vocab_size)                     # <copy>, specialne id -> prec
        if pad is not None:
            bad = bad | pad
        scores = scores.masked_fill(bad, NEG)
        sink_score = (q * self._sink()).sum(-1)                   # [B]
        lse_ctx = torch.logsumexp(scores, dim=-1)
        alpha_ctx = (scores - lse_ctx.unsqueeze(-1)).exp()        # [B,T'] sum=1
        log_1m_st = -F.softplus(sink_score - lse_ctx)

        lse_v = torch.logsumexp(z[..., :vocab_size], dim=-1)
        z_copy = z[..., -1]
        log_ct = z_copy - torch.logaddexp(lse_v, z_copy)
        lam = (log_ct + log_1m_st).exp().unsqueeze(-1)            # [B,1]
        p_lm = (z[..., :vocab_size] - lse_v.unsqueeze(-1)).exp()  # [B,V]

        ids_safe = ids.clamp(0, vocab_size - 1)                   # maskovane maju alpha=0
        off = (torch.arange(B, device=K.device) * vocab_size).unsqueeze(-1)
        p_cp = torch.zeros(B * vocab_size, dtype=torch.float32, device=K.device)
        p_cp.index_add_(0, (ids_safe + off).reshape(-1), alpha_ctx.reshape(-1))
        p_cp = p_cp.view(B, vocab_size)

        p = (1.0 - lam) * p_lm + lam * p_cp
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
        return p[0] if squeeze else p


def _chunk_logp(head, q_c, k_p, ids_p, tgt_c, z_c, t0, t1, pad_p, vocab_chunk):
    """Jeden chunk query pozic -> (log_p_target, log_lam, log_p_lm_target), vsetko [B,C]."""
    V = z_c.shape[-1] - 1
    log_alpha, _, log_1m_st = head._chunk_log_alpha(q_c, k_p, head._sink(), t0, t1, pad_p)

    z_copy = z_c[..., -1].float()
    lse_v = _lse_vocab(z_c[..., :V], vocab_chunk)                 # bez [B,C,V] fp32 kopie
    log_ct = z_copy - torch.logaddexp(lse_v, z_copy)
    log_lam = log_ct + log_1m_st
    log_1m_lam = _log1mexp(log_lam)

    idx = tgt_c.clamp(0, V - 1).unsqueeze(-1)                     # ignore_index -> 0, zahodi sa
    log_p_lm = z_c.gather(-1, idx).squeeze(-1).float() - lse_v

    eq = ids_p.unsqueeze(1) == tgt_c.unsqueeze(-1)                # [B,C,t1] bool
    p_cp = (log_alpha.exp() * eq).sum(-1)                         # fp32, bool promotion (bez kopie)
    log_p_cp = p_cp.clamp_min(1e-30).log()                        # p_cp=0 => grad 0 (spravna limita)

    log_p = torch.logaddexp(log_1m_lam + log_p_lm, log_lam + log_p_cp)
    return log_p, log_lam, log_p_lm


def copy_target_logprob(h, input_ids, targets, lm_logits, cp_head, *,
                        ignore_index: int = -100,
                        key_padding_mask: torch.Tensor | None = None,
                        chunk_size: int = 256,
                        vocab_chunk: int | None = 8192,
                        checkpoint: bool = False,
                        validate: bool = False):
    """-> (log_p_target [B,T], lam [B,T], log_p_lm_target [B,T]) v fp32.

    Peak pamat ~ B * chunk_size * (T + vocab_chunk) * 4 B.
    checkpoint=True -> gradient checkpointing po chunkoch (dlhe sekvencie).
    """
    B, T = input_ids.shape
    V = lm_logits.shape[-1] - 1
    if validate and bool(((targets >= V) | ((targets < 0) & (targets != ignore_index))).any()):
        raise ValueError(f"targets mimo [0, {V - 1}] alebo {ignore_index} (<copy> id {V} je zakazane)")

    q, k = cp_head.queries(h), cp_head.keys(h)
    pad = (key_padding_mask.to(device=h.device, dtype=torch.bool)
           if key_padding_mask is not None else None)

    lp, ll, lplm = [], [], []
    for t0 in range(0, T, chunk_size):
        t1 = min(t0 + chunk_size, T)
        args = (cp_head, q[:, t0:t1], k[:, :t1], input_ids[:, :t1], targets[:, t0:t1],
                lm_logits[:, t0:t1], t0, t1, pad[:, :t1] if pad is not None else None, vocab_chunk)
        if checkpoint and torch.is_grad_enabled():
            out = torch.utils.checkpoint.checkpoint(_chunk_logp, *args, use_reentrant=False)
        else:
            out = _chunk_logp(*args)
        lp.append(out[0]); ll.append(out[1]); lplm.append(out[2])
    return torch.cat(lp, 1), torch.cat(ll, 1).exp(), torch.cat(lplm, 1)


def copy_target_prob(h, input_ids, targets, lm_logits, cp_head,
                     key_padding_mask=None, **kw):
    """Kompatibilne API: (p_target, lam, p_lm_target). Pre loss pouzi copy_target_logprob."""
    log_p, lam, log_p_lm = copy_target_logprob(h, input_ids, targets, lm_logits, cp_head,
                                               key_padding_mask=key_padding_mask, **kw)
    return log_p.exp(), lam, log_p_lm.exp()


def cplm_loss(h, input_ids, targets, lm_logits, cp_head,
              ignore_index: int = -100, key_padding_mask=None, *,
              chunk_size: int = 256, vocab_chunk: int | None = 8192,
              checkpoint: bool = False, reduction: str = "mean") -> torch.Tensor:
    """Mean -log p(target) pres validne pozicie. Bez syncov, bez NaN pri 0 validnych."""
    log_p, _, _ = copy_target_logprob(
        h, input_ids, targets, lm_logits, cp_head,
        ignore_index=ignore_index, key_padding_mask=key_padding_mask,
        chunk_size=chunk_size, vocab_chunk=vocab_chunk, checkpoint=checkpoint)
    valid = (targets != ignore_index).to(log_p.dtype)
    nll = -(log_p * valid).sum()
    if reduction == "sum":
        return nll
    if reduction == "none":
        return -log_p * valid
    # pri n=0 je nll=0 ale stale pripojene na graf -> grady 0, DDP bez unused-param chyby
    return nll / valid.sum().clamp_min(1.0)


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, D, V = 2, 37, 32, 50
    head = CopyPasteHead(D, dtype=torch.float32).to(dev)
    h = torch.randn(B, T, D, device=dev)
    ids = torch.randint(0, V, (B, T), device=dev)
    tgt = ids.roll(-1, dims=1); tgt[:, -1] = -100
    logits = torch.randn(B, T, V + 1, device=dev)
    pad = torch.zeros(B, T, dtype=torch.bool, device=dev); pad[1, :3] = True

    # referencna implementacia s plnou maticou
    q, k = head.queries(h), head.keys(h)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(head.head_dim)
    ar = torch.arange(T, device=dev)
    s = s.masked_fill(~(ar.unsqueeze(0) <= ar.unsqueeze(1)), NEG).masked_fill(pad.unsqueeze(1), NEG)
    lse = s.logsumexp(-1)
    a = (s - lse.unsqueeze(-1)).exp()
    st = torch.sigmoid((q * head._sink()).sum(-1) - lse)
    z = logits.float()
    lam_ref = torch.softmax(z, -1)[..., -1] * (1 - st)
    p_lm = torch.softmax(z[..., :V], -1).gather(-1, tgt.clamp(0, V - 1).unsqueeze(-1)).squeeze(-1)
    p_cp = (a * (ids.unsqueeze(1) == tgt.unsqueeze(-1))).sum(-1)
    ref = ((1 - lam_ref) * p_lm + lam_ref * p_cp).log()

    lp, lam_c, _ = copy_target_logprob(h, ids, tgt, logits, head, key_padding_mask=pad, chunk_size=8)
    m = tgt != -100
    print("logp err:", (lp - ref)[m].abs().max().item(), "lam err:", (lam_c - lam_ref)[m].abs().max().item())
    loss = cplm_loss(h, ids, tgt, logits, head, key_padding_mask=pad, chunk_size=8)
    loss.backward()
    print("loss:", loss.item(),
          "grads ok:", all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))

    cache = CopyPasteCache()
    cache.append(head, h[:, :T - 1], ids[:, :T - 1])
    cache.append(head, h[:, T - 1:], ids[:, T - 1:])
    p_cache = head.mixture_distribution(h[:, T - 1], logits[:, T - 1], V, cache=cache)
    p_full = head.mixture_distribution(h[:, T - 1], logits[:, T - 1], V, h_hist=h, past_token_ids=ids)
    print("gen err:", (p_cache - p_full).abs().max().item(), "sum:", p_cache.sum(-1).tolist())
