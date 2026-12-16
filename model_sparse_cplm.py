"""Copy of StudentCausalLM with all diagnosed architectural fixes applied.

Original files (`model_distill_clean.py`, `cp_head.py`) remain untouched.

Summary of architectural fixes over `model_distill_clean.py`:
1. Top-layer entity addressing:
   - Default hybrid `layer_types` ends with `"attention"` at L7 instead of `"spectral"`,
     so the upper half is no longer blind to distant subjects.
   - `SparseFactMemory` includes a sentence- and window-bounded causal Q-K reader
     (`window=32`, blocked across `.`, `\\n`, `</s>`), preventing cross-sentence
     answer-copying shortcuts while still reading the subject of the current clause.
2. Elimination of 85% dense SwiGLU superposition:
   - Dense `MLP` (`SwiGLU`) stays as the always-on Shared Expert for general language (DCLM).
   - Parallel `SparseFactMemory` uses unit-normalized cosine keys + threshold `bias`
     + Hard Top-K (`top_k=8` of `2048` slots -> <=0.39% active, exact 0 below threshold).
   - Supports minimal `"kv"` mode (`ReLU + Top-K` table) and `"situ_moe"` mode
     (`SiTU(x) = x * sigmoid(alpha*x) * tanh(beta*x)` inside rarely-routed mini-experts).
3. Decoupled Copy-Paste head (`cp_head_fixed.py`, aligned with Godey & Artzi 2026):
   - `lm_head` has clean `vocab_size = 32000` outputs (no 32001st `<copy>` column).
   - Copy gate is a separate sigmoid head over `cp_norm(x)` (Paper Appendix C.6),
     while `WQ, WK` keep full gradients into the backbone `x` (Paper Appendix H.1)
     and `<sink>` uses matched `1/sqrt(D)` & norm scaling (Paper Eq. 6).
4. Safe parameter grouping & norm protection:
   - `build_optimizer_groups()` excludes `RMSNorm`, threshold `bias`, and unit-normalized
     `W_key` from `weight_decay`, preventing threshold collapse and key-norm drift.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cp_head_fixed import CopyPasteHeadFixed, copy_target_logprob_fixed

DEFAULT_HYBRID_LAYERS = (
    "attention", "conv", "conv", "spectral",
    "attention", "conv", "spectral", "attention",
)


# -----------------------------------------------------------------------------
# Activations & Config
# -----------------------------------------------------------------------------


def situ(x: torch.Tensor, alpha: float = 1.0, beta: float = 1.0) -> torch.Tensor:
    """SiTU(x; alpha, beta) = x * sigmoid(alpha * x) * tanh(beta * x) for sparse experts."""
    return x * torch.sigmoid(alpha * x) * torch.tanh(beta * x)


@dataclass
class SparseStudentConfig:
    vocab_size: int = 32000
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_hidden_layers: int = 8
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rope_spectrum: str = "geometric"
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    initializer_range: float = 0.02
    dtype: torch.dtype = torch.bfloat16

    # Hybrid mixer schedule: defaults to ending with attention at top layer
    layer_types: Optional[Sequence[str]] = DEFAULT_HYBRID_LAYERS
    spectral_tau: Union[float, Sequence[float]] = (8.0, 12.0)

    # Content-based RoPE (causal heuristic left-entity addressing, zero future leak)
    use_content_rope: bool = False
    content_rope_decay: float = 0.70

    # Fixed Copy-Paste head (clean V=32000 lm_head + separate sigmoid gate + scaled sink)
    use_copy_paste: bool = True
    copy_head_dim: Optional[int] = None

    # Phase-1 Sparse Bank 1 (in upper blocks, e.g. L6 spectral + L7 attention, with PI controller)
    use_top_sparse_mem: bool = False
    sparse_layers: Sequence[int] = (6, 7)      # block indices with parallel sparse branch
    shared_intermediate_size: Optional[int] = None  # None keeps full 2048 Shared Dense MLP everywhere
    sparse_use_reader: str = "non_attention"   # "non_attention" (skip on L7 attn), "never", or "always"
    sparse_mode: str = "kv"                    # "kv" (minimal ReLU+TopK table) or "situ_moe"
    sparse_slots: int = 4096                   # slots in "kv" mode (or num experts in "situ_moe")
    sparse_top_k: int = 8                      # active slots/experts per token
    sparse_expert_dim: int = 64                # inner dim per expert when sparse_mode == "situ_moe"
    sparse_attn_heads: int = 4                 # heads in sentence-bounded causal reader
    sparse_window: int = 32                    # max token lookback in sentence-bounded reader
    sparse_init_bias: float = 0.15             # initial cosine threshold
    sparse_gain: float = 16.0

    # PI controller on Bank-1 threshold bias (Phase 1 pretraining: bidirectional + dead-slot wake)
    sparse_pi_control: bool = True
    sparse_target_fire: float = 0.15
    sparse_pi_kp: float = 0.005
    sparse_pi_ki: float = 0.0005

    # Phase-2 Sparse Bank 2 (Top Fact Adapter: Factored Entity x Context AND-gate + Key Imprinting)
    use_fact_bank2: bool = False
    bank2_slots: int = 2048
    bank2_top_k: int = 8
    bank2_window: int = 48
    bank2_init_b_ent: float = 0.68
    bank2_init_b_ctx: float = 0.65
    bank2_gain: float = 64.0
    bank2_uncertainty_gamma: float = 1.0

    def _num_spectral(self) -> int:
        if self.layer_types is None:
            return 0
        return sum(1 for lt in self.layer_types if lt == "spectral")

    def __post_init__(self):
        st = self.spectral_tau
        if isinstance(st, (int, float)):
            if float(st) <= 0:
                raise ValueError(f"spectral_tau must be > 0, got {st!r}")
            return
        seq = list(st)
        n_spec = self._num_spectral()
        allowed = {1, self.num_hidden_layers}
        if n_spec > 0:
            allowed.add(n_spec)
        if len(seq) not in allowed:
            raise ValueError(
                f"spectral_tau length must be 1, {self.num_hidden_layers}, or {n_spec}, got {len(seq)}"
            )

    def spectral_tau_for_layer(self, layer_idx: int) -> float:
        st = self.spectral_tau
        if isinstance(st, (int, float)):
            return float(st)
        seq = list(st)
        if len(seq) == 1:
            return float(seq[0])
        if len(seq) == self.num_hidden_layers:
            return float(seq[layer_idx])
        lt = list(self.layer_types) if self.layer_types is not None else ["attention"] * self.num_hidden_layers
        spec_idx = sum(1 for j in range(layer_idx + 1) if lt[j] == "spectral") - 1
        return float(seq[spec_idx])

    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_attention_heads == 0
        hd = self.hidden_size // self.num_attention_heads
        assert hd % 2 == 0
        return hd


@dataclass
class CausalLMOutput:
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    hidden_states: Optional[Sequence[torch.Tensor]] = None
    final_hidden: Optional[torch.Tensor] = None
    cp_hidden: Optional[torch.Tensor] = None
    sparse_fired: Optional[torch.Tensor] = None

    def __getitem__(self, name: str) -> Any:
        if name in ("logits", "loss", "hidden_states", "final_hidden", "cp_hidden", "sparse_fired"):
            return getattr(self, name)
        if name == "past_key_values":
            return None
        raise KeyError(name)

    def get(self, name: str, default: Any = None) -> Any:
        return self[name] if name in self else default

    def __contains__(self, name: str) -> bool:
        return name in ("logits", "loss", "hidden_states", "final_hidden", "cp_hidden", "sparse_fired", "past_key_values")


# -----------------------------------------------------------------------------
# Core Layers (RoPE, RMSNorm, Mixers, Shared Dense MLP)
# -----------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 2048, theta: float = 10000.0, spectrum: str = "geometric"):
        super().__init__()
        assert spectrum == "geometric"
        i = torch.arange(0, dim, 2, dtype=torch.float32)[: dim // 2]
        inv_freq = 1.0 / (theta ** (i / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype, position_ids: Optional[torch.Tensor] = None):
        assert seq_len <= self.max_position_embeddings
        if position_ids is None:
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos()[None, None, :, :].to(dtype), emb.sin()[None, None, :, :].to(dtype)
        pos = position_ids.to(device=device, dtype=torch.float32)
        if pos.dim() == 1:
            freqs = torch.einsum("i,j->ij", pos, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos()[None, None, :, :].to(dtype), emb.sin()[None, None, :, :].to(dtype)
        freqs = torch.einsum("bt,j->btj", pos, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[:, None, :, :].to(dtype), emb.sin()[:, None, :, :].to(dtype)


ENTITY_STOP_CAP = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "to", "in", "on", "at", "by", "for",
    "with", "about", "as", "from", "into", "through", "during", "before", "after", "above", "below",
    "up", "down", "out", "off", "over", "under", "again", "further", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "can",
    "will", "just", "should", "now", "it", "its", "this", "that", "these", "those", "he", "she",
    "they", "him", "her", "them", "his", "hers", "their", "we", "you", "i", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "would", "could",
    "may", "might", "must", "also", "however", "which", "who", "whom", "whose", "what", "many",
    "much", "several", "later", "earlier", "although", "though", "because", "since", "until",
    "unless", "between", "among", "one", "two", "three", "first", "second", "third", "new", "old",
})


def build_entity_token_masks(tokenizer, vocab_size: int = 32000) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (is_cap_or_digit, is_cont_alpha) boolean lookup tables from a Llama-2 tokenizer."""
    cap_or_dig = torch.zeros(vocab_size, dtype=torch.bool)
    cont_alpha = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        s = tokenizer.convert_ids_to_tokens(tid)
        if not s or s.startswith("<"):
            continue
        if s.startswith("\u2581"):
            body = s[1:]
            if body and body[0].isupper() and body.isalpha() and body.lower() not in ENTITY_STOP_CAP:
                cap_or_dig[tid] = True
            elif body.isdigit():
                cap_or_dig[tid] = True
        else:
            if s.isdigit():
                cap_or_dig[tid] = True
            elif s.isalpha():
                cont_alpha[tid] = True
    return cap_or_dig, cont_alpha


class CausalEntityRotary(nn.Module):
    """Causal heuristic content-based RoPE using only entity tokens on the left (<= t).

    - No external fact dictionary and no period-splitting noise ("Dr.", "U.S.", "3.14").
    - Strictly causal: position t sees only entity tokens <= t in the same document.
    - Order-sensitive EMA over entity embeddings: z_t = lam * z_{t-1} + (1 - lam) * e(x_t)
      on entity tokens, held constant across non-entity tokens, reset at EOS.
    - Zero-initialized projection (`proj`) so step 0 is identical to standard RoPE.
    """

    def __init__(self, base: RotaryEmbedding, embedding: nn.Parameter, cfg: SparseStudentConfig):
        super().__init__()
        self.base = base
        self._embedding = [embedding]  # plain list avoids registering duplicate Parameter
        self.decay = float(cfg.content_rope_decay)
        self.vocab_size = int(cfg.vocab_size)
        self.chunk_size = 32
        self.register_buffer("cap_or_dig", torch.zeros(cfg.vocab_size, dtype=torch.bool))
        self.register_buffer("cont_alpha", torch.zeros(cfg.vocab_size, dtype=torch.bool))
        self.register_buffer("pow_table", self.decay ** torch.arange(self.chunk_size + 1, dtype=torch.float32), persistent=False)
        tril = torch.tril(torch.ones(self.chunk_size, self.chunk_size, dtype=torch.bool))
        self.register_buffer("tril_c", tril, persistent=False)
        self.norm = nn.LayerNorm(cfg.hidden_size)
        self.proj = nn.Linear(cfg.hidden_size, cfg.head_dim // 2, bias=False)
        nn.init.zeros_(self.proj.weight)
        self._input_ids: Optional[torch.Tensor] = None
        self.last_z_ent: Optional[torch.Tensor] = None

    @property
    def inv_freq(self):
        return self.base.inv_freq

    def set_token_masks(self, cap_or_dig: torch.Tensor, cont_alpha: torch.Tensor) -> None:
        self.cap_or_dig.copy_(cap_or_dig.to(self.cap_or_dig.device))
        self.cont_alpha.copy_(cont_alpha.to(self.cont_alpha.device))

    def set_input(self, input_ids: Optional[torch.Tensor]) -> None:
        self._input_ids = input_ids
        self.last_z_ent = None

    def get_last_z_ent(self) -> Optional[torch.Tensor]:
        return self.last_z_ent

    def _detect_entities(self, ids: torch.Tensor) -> torch.Tensor:
        safe = ids.clamp(0, self.vocab_size - 1)
        base_ent = self.cap_or_dig[safe]
        cont = self.cont_alpha[safe]
        ent = base_ent
        for _ in range(4):  # propagate across up to 5-subword entity names (e.g. Ein+stein)
            prev = F.pad(ent[:, :-1], (1, 0), value=False)
            ent = base_ent | (cont & prev)
        return ent & (ids != 2)

    def _causal_entity_angles(self, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self._input_ids is None or not bool(self.cap_or_dig.any()):
            self.last_z_ent = None
            return None
        ids = self._input_ids
        bsz, seq_len = ids.shape
        dev = ids.device

        with torch.no_grad():
            ent = self._detect_entities(ids)
            if not bool(ent.any()):
                self.last_z_ent = None
                return None

            emb = F.embedding(ids.clamp(0, self.vocab_size - 1), self._embedding[0].detach().float())
            is_eos = ids == 2
            eos_prev = F.pad(is_eos[:, :-1], (1, 0), value=False)

            C = self.chunk_size
            pad_len = (C - (seq_len % C)) % C
            if pad_len > 0:
                ent_p = F.pad(ent, (0, pad_len), value=False)
                eos_p = F.pad(eos_prev, (0, pad_len), value=False)
                emb_p = F.pad(emb, (0, 0, 0, pad_len), value=0.0)
            else:
                ent_p, eos_p, emb_p = ent, eos_prev, emb

            n_chunks = ent_p.shape[1] // C
            ent_c = ent_p.view(bsz, n_chunks, C)
            eos_c = eos_p.view(bsz, n_chunks, C)
            emb_c = emb_p.view(bsz, n_chunks, C, -1)

            doc_c = torch.cumsum(eos_c.long(), dim=-1)
            same_doc_c = doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)
            no_reset = (doc_c == 0).float()  # [B, N_c, C]

            ent_cnt = torch.cumsum(ent_c.long(), dim=-1)
            k_local = (ent_cnt.unsqueeze(-1) - ent_cnt.unsqueeze(-2)).clamp_(0, C)
            valid_c = self.tril_c & same_doc_c & ent_c.unsqueeze(-2)
            w_local = torch.where(valid_c, self.pow_table[k_local], torch.zeros((), device=dev))

            num_c = torch.matmul(w_local, emb_c)               # [B, N_c, C, H]
            den_c = w_local.sum(dim=-1, keepdim=True)          # [B, N_c, C, 1]
            decay_start = self.pow_table[ent_cnt] * no_reset   # [B, N_c, C]

            if n_chunks > 1:
                carry_num = emb_c.new_zeros(bsz, emb_c.shape[-1])
                carry_den = den_c.new_zeros(bsz, 1)
                for c in range(n_chunks):
                    ds = decay_start[:, c, :, None]
                    num_c[:, c].add_(ds * carry_num[:, None, :])
                    den_c[:, c].add_(ds * carry_den[:, None, :])
                    carry_num = num_c[:, c, -1]
                    carry_den = den_c[:, c, -1]

            num = num_c.view(bsz, n_chunks * C, -1)[:, :seq_len]
            den = den_c.view(bsz, n_chunks * C, 1)[:, :seq_len]
            has_ent = den.squeeze(-1) > 0
            z = num / den.clamp_min(1e-8)
            self.last_z_ent = (z * has_ent.unsqueeze(-1).to(z.dtype)).to(dtype)

        angles = self.proj(self.norm(z))  # [B, T, head_dim // 2]
        return (angles * has_ent.unsqueeze(-1).to(angles.dtype)).to(dtype)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype, position_ids: Optional[torch.Tensor] = None):
        angles = self._causal_entity_angles(dtype)
        if angles is None:
            return self.base(seq_len, device, dtype, position_ids=position_ids)

        if position_ids is None:
            pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        else:
            pos = position_ids.to(device=device, dtype=torch.float32)
        freqs = pos[..., None] * self.base.inv_freq.to(device) + angles.float()
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[:, None, :, :].to(dtype), emb.sin()[:, None, :, :].to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.weight).to(orig_dtype)


class MLP(nn.Module):
    """Always-on Shared Dense Expert for general language structure."""

    def __init__(self, cfg: SparseStudentConfig, intermediate_size: Optional[int] = None):
        super().__init__()
        inter = intermediate_size or cfg.intermediate_size
        self.fc1 = nn.Linear(cfg.hidden_size, inter, bias=False, dtype=cfg.dtype)
        self.fc2 = nn.Linear(cfg.hidden_size, inter, bias=False, dtype=cfg.dtype)
        self.fc3 = nn.Linear(inter, cfg.hidden_size, bias=False, dtype=cfg.dtype)
        self.act = F.silu if cfg.hidden_act == "silu" else F.gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.act(self.fc1(x)) * self.fc2(x))


class SpectralGLUv3(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 128, dtype: torch.dtype = torch.bfloat16, window_rate: float = 5.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.window_rate = window_rate
        n_freq = kernel_size // 2 + 1
        self.mag_log = nn.Parameter(torch.zeros(hidden_size, n_freq))
        self.phase = nn.Parameter(torch.zeros(hidden_size, n_freq))
        self.decay = nn.Parameter(torch.full((hidden_size, 1), 0.5))
        self.in_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        lag = torch.arange(kernel_size - 1, -1, -1).float().unsqueeze(0) / kernel_size
        self.register_buffer("lag_pos", lag, persistent=False)
        m = torch.ones(n_freq)
        m[0] = 0.0
        m[-1] = 0.0
        self.register_buffer("herm_mask", m, persistent=False)

    def _kernel(self):
        mag = torch.exp(self.mag_log.clamp(-20.0, 4.0))
        filt = torch.polar(mag, self.phase * self.herm_mask)
        h = torch.fft.irfft(filt, n=self.kernel_size, dim=-1).real
        h = torch.flip(h, dims=[-1])
        window = torch.exp(-F.sigmoid(self.decay) * self.window_rate * self.lag_pos)
        k = (h * window).to(self.out_proj.weight.dtype).unsqueeze(1)
        return k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len, hidden = x.shape[1], x.shape[2]
        u, v = self.in_proj(x).chunk(2, dim=-1)
        kernel = self._kernel().to(dtype=u.dtype)
        y = F.conv1d(u.transpose(1, 2), kernel, padding=self.kernel_size - 1, groups=hidden)[..., :seq_len]
        return self.out_proj(y.transpose(1, 2) * F.silu(v))


def spectral_lowpass_init_v3(sp: SpectralGLUv3, tau: float = 8.0):
    K = sp.kernel_size
    lag = torch.arange(K, dtype=torch.float32, device=sp.mag_log.device)
    h = torch.exp(-lag / float(tau))
    h = h / h.norm().clamp_min(1e-12)
    Fc = torch.fft.rfft(h, n=K)
    with torch.no_grad():
        sp.mag_log.copy_(torch.log(Fc.abs().clamp_min(1e-8)).expand_as(sp.mag_log).to(sp.mag_log.dtype))
        sp.phase.copy_((torch.angle(Fc) * sp.herm_mask.to(Fc.device)).expand_as(sp.phase).to(sp.phase.dtype))
    return sp


class CausalConvGLU(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 4, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.pad = nn.ConstantPad1d((kernel_size - 1, 0), 0.0)
        self.conv = nn.Conv1d(hidden_size, hidden_size * 2, kernel_size, groups=hidden_size, bias=False, dtype=dtype)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(self.pad(x.transpose(1, 2))).transpose(1, 2)
        a, b = y.chunk(2, dim=-1)
        return self.proj(a * F.silu(b))


class GQAAttention(nn.Module):
    def __init__(self, cfg: SparseStudentConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=cfg.dtype)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=cfg.dtype)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = apply_rope(self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if attention_mask is None:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            am = attention_mask.to(device=x.device)
            if am.dim() == 1:
                am = am.unsqueeze(0).expand(bsz, seq_len)
            elif am.dim() == 3 and am.shape[1] == 1:
                am = am[:, 0, :]
            causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1)
            disallow = causal[None, None, :, :] | (am == 0)[:, None, None, :]
            mask = torch.where(disallow, torch.full((), -1e4, dtype=x.dtype, device=x.device), torch.zeros((), dtype=x.dtype, device=x.device))
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True)
        return self.o_proj(attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size))


# -----------------------------------------------------------------------------
# Fix #1 & #2: Sentence-Bounded Reader + Sparse Fact Memory / SiTU Routed MoE
# -----------------------------------------------------------------------------


def build_factored_entity_masks(tokenizer, vocab_size: int = 32000) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (cap_only, rare_word, cont_alpha) masks for Phase-2 FactBank2 (digits excluded from subject)."""
    cap_only = torch.zeros(vocab_size, dtype=torch.bool)
    rare_word = torch.zeros(vocab_size, dtype=torch.bool)
    cont_alpha = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        s = tokenizer.convert_ids_to_tokens(tid)
        if not s or s.startswith("<"):
            continue
        if s.startswith("\u2581"):
            body = s[1:]
            if body.isalpha() and body.lower() not in ENTITY_STOP_CAP:
                if body[0].isupper():
                    cap_only[tid] = True
                elif tid >= 2500 and len(body) >= 3:
                    rare_word[tid] = True
        elif s.isalpha():
            cont_alpha[tid] = True
    return cap_only, rare_word, cont_alpha


class FactBank2(nn.Module):
    """Phase-2 Isolated Fact Bank at top of L7:
    1. Factored Product-Key AND-gate: ReLU(cos(e_t, K_ent) - b_ent) * ReLU(cos(h_t, K_ctx) - b_ctx).
    2. Key Imprinting (`imprint_keys`) from unknown fact positions -> high selectivity (b ~ 0.65) at step 0.
    3. Base-uncertainty shield `(1 - p_max_base)^gamma` -> never overwrites confident base facts ("Paris").
    4. Placed after L7 attention & outside `x_cp` -> zero attention/copy leakage to subsequent rest tokens.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        vocab_size: int = 32000,
        n_slots: int = 2048,
        top_k: int = 8,
        window: int = 48,
        init_b_ent: float = 0.68,
        init_b_ctx: float = 0.65,
        gain: float = 64.0,
        uncertainty_gamma: float = 1.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.n_slots = n_slots
        self.top_k = top_k
        self.window = window
        self.init_b_ent = init_b_ent
        self.init_b_ctx = init_b_ctx
        self.gain = gain
        self.uncertainty_gamma = uncertainty_gamma

        self.register_buffer("cap_only", torch.zeros(vocab_size, dtype=torch.bool))
        self.register_buffer("rare_word", torch.zeros(vocab_size, dtype=torch.bool))
        self.register_buffer("cont_alpha", torch.zeros(vocab_size, dtype=torch.bool))
        self.register_buffer("emb_mean", torch.zeros(1, 1, hidden_size))

        self.K_ent = nn.Parameter(F.normalize(torch.randn(n_slots, hidden_size), dim=-1))
        self.K_ctx = nn.Parameter(F.normalize(torch.randn(n_slots, hidden_size), dim=-1))
        # Unused slots stay off (bias=2.0 > max cosine 1.0) until imprinted
        self.b_ent = nn.Parameter(torch.full((n_slots,), 2.0))
        self.b_ctx = nn.Parameter(torch.full((n_slots,), init_b_ctx))
        self.W_val = nn.Parameter(torch.zeros(hidden_size, n_slots))

        self.last_fired: Optional[torch.Tensor] = None
        self.last_excess: Optional[torch.Tensor] = None

    def setup_masks_and_mean(self, cap_only: torch.Tensor, rare_word: torch.Tensor,
                             cont_alpha: torch.Tensor, embed_weight: torch.Tensor) -> None:
        dev = self.cap_only.device
        self.cap_only.copy_(cap_only.to(dev))
        self.rare_word.copy_(rare_word.to(dev))
        self.cont_alpha.copy_(cont_alpha.to(dev))
        with torch.no_grad():
            self.emb_mean.copy_(embed_weight.detach().float().mean(dim=0, keepdim=True).unsqueeze(0).to(dev))

    @torch.no_grad()
    def extract_queries(self, x_lm: torch.Tensor, input_ids: torch.Tensor,
                        embed_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly causal (e_norm, h_norm) queries without modifying backbone."""
        bsz, seq_len, _ = x_lm.shape
        dev = x_lm.device
        hf = x_lm.float()
        h_norm = F.normalize(hf - hf.mean(dim=-1, keepdim=True), dim=-1)

        safe = input_ids.clamp(0, self.vocab_size - 1)
        e_tok = F.embedding(safe, embed_weight.detach().float()) - self.emb_mean

        ent = self.cap_only[safe]
        rw = self.rare_word[safe]
        for _ in range(4):
            ent = ent | (self.cont_alpha[safe] & F.pad(ent[:, :-1], (1, 0), value=False))
            rw = rw | (self.cont_alpha[safe] & F.pad(rw[:, :-1], (1, 0), value=False))
        ent = ent & (input_ids != 2)
        rw = rw & (input_ids != 2)

        is_end = (input_ids == 2) | (input_ids == 13)
        seg = torch.cumsum(is_end.long(), dim=-1) - is_end.long()
        same_seg = seg.unsqueeze(2) == seg.unsqueeze(1)

        idx = torch.arange(seq_len, device=dev)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).float()
        in_win = (dist >= 0) & (dist < self.window)
        decay_w = (0.92 ** dist).unsqueeze(0)

        m_ent = same_seg & in_win.unsqueeze(0) & ent.unsqueeze(1)
        w_ent = torch.where(m_ent, decay_w, torch.zeros((), device=dev))
        has_ent = w_ent.sum(-1, keepdim=True) > 0

        m_rw = same_seg & in_win.unsqueeze(0) & rw.unsqueeze(1)
        w_rw = torch.where(m_rw, decay_w, torch.zeros((), device=dev))
        has_rw = w_rw.sum(-1, keepdim=True) > 0

        w = torch.where(has_ent, w_ent, w_rw)
        has_any = has_ent | has_rw
        e_rec = torch.bmm(w, e_tok) / w.sum(-1, keepdim=True).clamp_min(1e-8)

        # Also anchor 50% to all entities in the segment from the start (keeps main subject)
        m_seg_ent = same_seg & (dist >= 0).unsqueeze(0) & ent.unsqueeze(1)
        w_seg = m_seg_ent.float()
        has_seg_ent = w_seg.sum(-1, keepdim=True) > 0
        e_seg = torch.bmm(w_seg, e_tok) / w_seg.sum(-1, keepdim=True).clamp_min(1e-8)
        e_mix = torch.where(
            has_seg_ent,
            0.5 * F.normalize(e_seg, dim=-1) + 0.5 * F.normalize(e_rec, dim=-1),
            e_rec,
        )
        e_norm = torch.where(has_any, F.normalize(e_mix, dim=-1), torch.zeros_like(e_rec))
        return e_norm, h_norm

    @torch.no_grad()
    def imprint_keys(self, e_cand: torch.Tensor, h_cand: torch.Tensor,
                     b_ent: Optional[float] = None, b_ctx: Optional[float] = None) -> int:
        """Initialize K_ent, K_ctx via greedy farthest-point sampling over unknown fact queries."""
        n_cand = e_cand.shape[0]
        if n_cand == 0:
            return 0
        dev = self.K_ent.device
        e_cand = F.normalize(e_cand.to(dev).float(), dim=-1)
        h_cand = F.normalize(h_cand.to(dev).float(), dim=-1)

        m = min(self.n_slots, n_cand)
        if n_cand <= self.n_slots:
            sel_e, sel_h = e_cand, h_cand
        else:
            joint = torch.cat([e_cand, h_cand], dim=-1) * 0.70710678
            chosen = torch.empty(m, dtype=torch.long, device=dev)
            chosen[0] = 0
            max_sim = joint @ joint[0]
            for i in range(1, m):
                nxt = int(max_sim.argmin())
                chosen[i] = nxt
                max_sim = torch.maximum(max_sim, joint @ joint[nxt])
            sel_e, sel_h = e_cand[chosen], h_cand[chosen]

        self.K_ent.zero_()
        self.K_ctx.zero_()
        self.K_ent[:m].copy_(sel_e)
        self.K_ctx[:m].copy_(sel_h)
        self.b_ent.fill_(2.0)  # unused slots >= m stay permanently off
        self.b_ctx.fill_(b_ctx if b_ctx is not None else self.init_b_ctx)
        self.b_ent[:m].fill_(b_ent if b_ent is not None else self.init_b_ent)
        self.W_val.zero_()
        return m

    def forward(self, x_lm: torch.Tensor, input_ids: torch.Tensor,
                embed_weight: torch.Tensor, base_logits_vocab: torch.Tensor,
                quiet_margin: float = 0.03) -> torch.Tensor:
        e_norm, h_norm = self.extract_queries(x_lm, input_ids, embed_weight)
        ke = F.normalize(self.K_ent, dim=-1)
        kh = F.normalize(self.K_ctx, dim=-1)

        sim_e = F.linear(e_norm, ke)  # [B, T, M]
        sim_h = F.linear(h_norm, kh)  # [B, T, M]

        ge = F.relu(sim_e - self.b_ent)
        gh = F.relu(sim_h - self.b_ctx)
        gate = ge * gh

        top_vals, top_idx = gate.topk(self.top_k, dim=-1)
        fired = top_vals.max(dim=-1).values > 0
        self.last_fired = fired

        if self.training and quiet_margin > 0:
            # Soft margin near threshold so non-fact tokens get pushed safely below b_ent/b_ctx
            me = F.relu(sim_e - (self.b_ent - quiet_margin))
            mh = F.relu(sim_h - (self.b_ctx - quiet_margin))
            self.last_excess = (me * mh).topk(self.top_k, dim=-1).values  # [B, T, K]
        else:
            self.last_excess = None

        g = torch.zeros_like(gate).scatter_(-1, top_idx, top_vals) * self.gain
        delta_h = F.linear(g, self.W_val)  # [B, T, D]

        if self.uncertainty_gamma > 0:
            with torch.no_grad():
                p_max = F.softmax(base_logits_vocab.detach().float(), dim=-1).max(dim=-1, keepdim=True).values
                shield = (1.0 - p_max).clamp_min(0.0).pow(self.uncertainty_gamma)
            delta_h = delta_h * shield

        return delta_h.to(x_lm.dtype)

    @torch.no_grad()
    def renormalize_keys(self, min_b_ent: float = 0.62, min_b_ctx: float = 0.60) -> None:
        self.K_ent.copy_(F.normalize(self.K_ent, dim=-1))
        self.K_ctx.copy_(F.normalize(self.K_ctx, dim=-1))
        self.b_ent.clamp_(min_b_ent, 2.0)
        self.b_ctx.clamp_(min_b_ctx, 2.0)


class SparseFactMemory(nn.Module):
    """Isolated sparse factual capacity with sentence-bounded entity reader.

    - Local causal Q-K reader (window <= 32, never crosses '.', '\\n', or '</s>')
      captures the clause's subject without cheating from earlier sentences.
    - Unit-normalized cosine keys + threshold `bias` + Hard Top-K ensures >=99.6%
      slots have exact 0 activation and 0 gradient on every step, and 100% silence
      below threshold on generic DCLM tokens.
    - Supports `mode="kv"` (flat ReLU + Top-K table) and `mode="situ_moe"`
      (sparse mini-experts with SiTU activation).
    """

    def __init__(self, cfg: SparseStudentConfig, use_reader: bool = True):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.use_reader = use_reader
        self.n_heads = cfg.sparse_attn_heads
        self.head_dim = cfg.head_dim
        self.attn_dim = (self.n_heads * self.head_dim) if use_reader else 0
        self.n_slots = cfg.sparse_slots
        self.top_k = cfg.sparse_top_k
        self.window = cfg.sparse_window
        self.gain = cfg.sparse_gain
        self.mode = cfg.sparse_mode
        self.pi_control = cfg.sparse_pi_control
        self.target_fire = cfg.sparse_target_fire
        self.pi_kp = cfg.sparse_pi_kp
        self.pi_ki = cfg.sparse_pi_ki

        self.mem_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if use_reader:
            self.q_proj = nn.Linear(cfg.hidden_size, self.attn_dim, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.attn_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.attn_dim, bias=False)

        key_dim = cfg.hidden_size + self.attn_dim
        self.W_key = nn.Parameter(F.normalize(torch.randn(self.n_slots, key_dim), dim=-1))
        self.bias = nn.Parameter(
            torch.full((self.n_slots,), cfg.sparse_init_bias),
            requires_grad=not cfg.sparse_pi_control,
        )
        self.register_buffer("fire_err_int", torch.zeros(()))
        init_slot_rate = cfg.sparse_target_fire * cfg.sparse_top_k / self.n_slots
        self.register_buffer("slot_ema", torch.full((self.n_slots,), init_slot_rate))
        self.last_fire_rate: float = 0.0
        self.last_slot_rate: Optional[torch.Tensor] = None

        if self.mode == "kv":
            self.W_val = nn.Parameter(torch.zeros(cfg.hidden_size, self.n_slots))
        elif self.mode == "situ_moe":
            edim = cfg.sparse_expert_dim
            self.expert_in = nn.Parameter(torch.randn(self.n_slots, edim, cfg.hidden_size) * (cfg.hidden_size ** -0.5))
            self.expert_out = nn.Parameter(torch.zeros(self.n_slots, cfg.hidden_size, edim))
        else:
            raise ValueError(f"unknown sparse_mode: {self.mode}")

    @staticmethod
    def _sentence_window_mask(input_ids: torch.Tensor, window: int) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        is_end = (input_ids == 2) | (input_ids == 29889) | (input_ids == 13)
        seg = torch.cumsum(is_end.long(), dim=-1) - is_end.long()
        same_seg = seg.unsqueeze(2) == seg.unsqueeze(1)
        idx = torch.arange(seq_len, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        allow = same_seg & ((diff >= 0) & (diff < window)).unsqueeze(0)
        mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32, device=device)
        return mask.masked_fill(~allow.unsqueeze(1), -1e4)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        bsz, seq_len, _ = x.shape
        hf = self.mem_norm(x).float()

        if self.use_reader:
            q = apply_rope(self.q_proj(hf).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2), cos.float(), sin.float())
            k = apply_rope(self.k_proj(hf).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2), cos.float(), sin.float())
            v = self.v_proj(hf).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            attn_mask = self._sentence_window_mask(input_ids, self.window)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.attn_dim)
            u = F.normalize(torch.cat([hf, ctx], dim=-1), dim=-1)
        else:
            u = F.normalize(hf, dim=-1)

        k_norm = F.normalize(self.W_key, dim=-1)
        pre_g = F.relu(F.linear(u, k_norm) - self.bias)
        top_vals, top_idx = pre_g.topk(self.top_k, dim=-1)  # [B, T, K]
        fired = top_vals.max(dim=-1).values > 0

        if self.training:
            with torch.no_grad():
                n_tok = max(1, bsz * seq_len)
                self.last_fire_rate = float(fired.float().mean())
                hits = torch.zeros(self.n_slots, device=x.device, dtype=torch.float32)
                active_mask = (top_vals > 0).reshape(-1)
                active_ids = top_idx.reshape(-1)[active_mask]
                if active_ids.numel() > 0:
                    hits.scatter_add_(0, active_ids, torch.ones_like(active_ids, dtype=torch.float32))
                self.last_slot_rate = hits / float(n_tok)

        if self.mode == "kv":
            g = torch.zeros_like(pre_g).scatter_(-1, top_idx, top_vals) * self.gain
            delta = F.linear(g, self.W_val)
        else:
            # Sparse SiTU mini-experts: evaluate ONLY the Top-K selected experts per token
            flat_h = hf.reshape(-1, self.hidden_size)           # [N, D]
            flat_idx = top_idx.reshape(-1, self.top_k)          # [N, K]
            flat_w = (top_vals.reshape(-1, self.top_k) * self.gain).unsqueeze(-1)  # [N, K, 1]
            w_in = self.expert_in[flat_idx]                     # [N, K, E, D]
            w_out = self.expert_out[flat_idx]                   # [N, K, D, E]
            act = situ(torch.einsum("nked,nd->nke", w_in, flat_h))
            out_k = torch.einsum("nkde,nke->nkd", w_out, act)
            delta = (out_k * flat_w).sum(dim=1).view(bsz, seq_len, self.hidden_size)

        return delta.to(x.dtype), fired, top_vals


class MixedDecoderBlock(nn.Module):
    def __init__(self, cfg: SparseStudentConfig, layer_type: str = "attention", has_sparse: bool = False):
        super().__init__()
        self.layer_type = layer_type
        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if layer_type == "attention":
            self.mix = GQAAttention(cfg)
        elif layer_type == "spectral":
            self.mix = SpectralGLUv3(cfg.hidden_size, kernel_size=128, dtype=cfg.dtype)
        elif layer_type == "conv":
            self.mix = CausalConvGLU(cfg.hidden_size, kernel_size=4, dtype=cfg.dtype)
        else:
            raise ValueError(f"unknown layer_type: {layer_type}")
        inter = cfg.shared_intermediate_size if (has_sparse and cfg.shared_intermediate_size is not None) else None
        self.mlp = MLP(cfg, intermediate_size=inter)
        if has_sparse:
            if cfg.sparse_use_reader == "always":
                use_reader = True
            elif cfg.sparse_use_reader == "never":
                use_reader = False
            else:  # "non_attention": skip redundant reader when block already has GQA attention
                use_reader = (layer_type != "attention")
            self.sparse_mem = SparseFactMemory(cfg, use_reader=use_reader)
        else:
            self.sparse_mem = None
        self.last_fired: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.attn_norm(x)
        mix_out = self.mix(h, cos, sin, attention_mask=attention_mask) if self.layer_type == "attention" else self.mix(h)
        x = x + mix_out
        ffn_out = self.mlp(self.ffn_norm(x))
        if self.sparse_mem is not None:
            sp_delta, fired, _ = self.sparse_mem(x, input_ids, cos, sin)
            self.last_fired = fired
            ffn_out = ffn_out + sp_delta
        else:
            self.last_fired = None
        return x + ffn_out


# -----------------------------------------------------------------------------
# Main Model + Safe Optimizer & Legacy Checkpoint Loader
# -----------------------------------------------------------------------------


class SparseStudentCausalLM(nn.Module):
    _HF_IGNORED_KWARGS = frozenset(
        {"num_items_in_batch", "use_cache", "past_key_values", "cache_position", "cache_kwargs", "is_causal", "output_attentions", "slice_indices"}
    )

    def __init__(self, cfg: SparseStudentConfig):
        super().__init__()
        self.cfg = cfg
        layer_types = list(cfg.layer_types) if cfg.layer_types is not None else ["attention"] * cfg.num_hidden_layers
        if len(layer_types) != cfg.num_hidden_layers:
            raise ValueError("layer_types length must match num_hidden_layers")

        sparse_set = set(cfg.sparse_layers or ())
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=cfg.dtype)
        self.blocks = nn.ModuleList(
            [MixedDecoderBlock(cfg, lt, has_sparse=(i in sparse_set)) for i, lt in enumerate(layer_types)]
        )
        self.final_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        # Fix #3: Clean V=32000 lm_head (no 32001st <copy> logit inside vocabulary softmax)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=cfg.dtype)

        self.cp_head = (
            CopyPasteHeadFixed(cfg.hidden_size, head_dim=cfg.copy_head_dim, dtype=cfg.dtype, eps=cfg.rms_norm_eps)
            if cfg.use_copy_paste else None
        )
        self.top_sparse_mem = SparseFactMemory(cfg, use_reader=(cfg.sparse_use_reader != "never")) if cfg.use_top_sparse_mem else None
        self.fact_bank2 = (
            FactBank2(
                hidden_size=cfg.hidden_size,
                vocab_size=cfg.vocab_size,
                n_slots=cfg.bank2_slots,
                top_k=cfg.bank2_top_k,
                window=cfg.bank2_window,
                init_b_ent=cfg.bank2_init_b_ent,
                init_b_ctx=cfg.bank2_init_b_ctx,
                gain=cfg.bank2_gain,
                uncertainty_gamma=cfg.bank2_uncertainty_gamma,
            )
            if cfg.use_fact_bank2 else None
        )
        base_rotary = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_spectrum)
        self.rotary = CausalEntityRotary(base_rotary, self.embed_tokens.weight, cfg) if cfg.use_content_rope else base_rotary

        self.apply(self._init_weights)
        self._restore_zero_inits()

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        for i, blk in enumerate(self.blocks):
            if blk.layer_type == "spectral":
                spectral_lowpass_init_v3(blk.mix, tau=cfg.spectral_tau_for_layer(i))

        self.last_top_vals: Optional[torch.Tensor] = None

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)

    def _restore_zero_inits(self):
        """Ensure sparse memory outputs & copy gate start cleanly after apply(_init_weights)."""
        if isinstance(self.rotary, CausalEntityRotary):
            nn.init.zeros_(self.rotary.proj.weight)
        if self.cp_head is not None:
            nn.init.zeros_(self.cp_head.copy_gate.weight)
            nn.init.constant_(self.cp_head.copy_gate.bias, -2.0)
        for mod in self.modules():
            if isinstance(mod, SparseFactMemory):
                with torch.no_grad():
                    mod.W_key.copy_(F.normalize(torch.randn_like(mod.W_key), dim=-1))
                    if mod.mode == "kv":
                        mod.W_val.zero_()
                    else:
                        mod.expert_out.zero_()
            elif isinstance(mod, FactBank2):
                with torch.no_grad():
                    mod.K_ent.copy_(F.normalize(torch.randn_like(mod.K_ent), dim=-1))
                    mod.K_ctx.copy_(F.normalize(torch.randn_like(mod.K_ctx), dim=-1))
                    mod.W_val.zero_()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
        return_final_hidden: bool = False,
        num_logits_to_keep: Optional[int] = None,
        **kwargs,
    ) -> CausalLMOutput:
        if "logits_to_keep" in kwargs and num_logits_to_keep is None:
            num_logits_to_keep = kwargs.pop("logits_to_keep")
        if "output_hidden_states" in kwargs:
            return_hidden_states = return_hidden_states or bool(kwargs.pop("output_hidden_states"))
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        for k in list(kwargs):
            if k in self._HF_IGNORED_KWARGS:
                kwargs.pop(k)
        if kwargs:
            warnings.warn(f"SparseStudentCausalLM.forward: ignoring kwargs {sorted(kwargs)}", stacklevel=2)
        if input_ids is None:
            raise ValueError("input_ids is required")

        if isinstance(self.rotary, CausalEntityRotary):
            self.rotary.set_input(input_ids)

        backbone_grad = any(p.requires_grad for p in self.blocks.parameters()) or self.embed_tokens.weight.requires_grad
        with torch.set_grad_enabled(backbone_grad and torch.is_grad_enabled()):
            x = self.embed_tokens(input_ids)
            pad_mask_2d: Optional[torch.Tensor] = None
            if attention_mask is not None:
                am = attention_mask.to(device=x.device)
                if am.dim() == 1:
                    am = am.unsqueeze(0).expand(x.shape[0], x.shape[1])
                elif am.dim() == 3 and am.shape[1] == 1:
                    am = am[:, 0, :]
                pad_mask_2d = am
                x = x * am.unsqueeze(-1).to(dtype=x.dtype)

            cos, sin = self.rotary(x.shape[1], x.device, x.dtype, position_ids=position_ids)
            hidden_states: list[torch.Tensor] | None = [] if return_hidden_states else None

            for blk in self.blocks:
                x = blk(x, input_ids, cos, sin, attention_mask=attention_mask)
                if pad_mask_2d is not None:
                    x = x * pad_mask_2d.unsqueeze(-1).to(dtype=x.dtype)
                if return_hidden_states:
                    hidden_states.append(x)

        # Raw backbone state `x` feeds cp_head (own cp_norm, full backward grad into backbone)
        x_cp = x
        x_lm = self.final_norm(x)
        block_fired = [blk.last_fired for blk in self.blocks if blk.last_fired is not None]
        fired = block_fired[-1] if block_fired else None
        if self.top_sparse_mem is not None:
            sp_delta, fired, top_vals = self.top_sparse_mem(x_lm, input_ids, cos, sin)
            x_lm = x_lm + sp_delta
            self.last_top_vals = top_vals

        if labels is not None:
            logits_full = self.lm_head(x_lm)
            if self.fact_bank2 is not None:
                b2_dh = self.fact_bank2(x_lm, input_ids, self.embed_tokens.weight, logits_full)
                logits_full = logits_full + F.linear(b2_dh.to(self.lm_head.weight.dtype), self.lm_head.weight)
                fired = self.fact_bank2.last_fired
            if self.cp_head is not None:
                kpm = (pad_mask_2d[:, :-1] == 0).to(device=x.device) if pad_mask_2d is not None else None
                log_p, _, _ = copy_target_logprob_fixed(
                    x_cp[:, :-1], input_ids[:, :-1], labels[:, 1:], logits_full[:, :-1], self.cp_head, key_padding_mask=kpm
                )
                valid = labels[:, 1:] != -100
                if valid.sum() == 0:
                    loss = (log_p * 0.0).sum()
                else:
                    nll = -log_p[valid]
                    loss = nll.sum() / float(num_items_in_batch) if num_items_in_batch else nll.mean()
            else:
                log_cs = logits_full[:, :-1].contiguous().view(-1, logits_full.size(-1))
                tgt = labels[:, 1:].contiguous().view(-1)
                loss = (
                    F.cross_entropy(log_cs, tgt, reduction="sum") / float(num_items_in_batch)
                    if num_items_in_batch else F.cross_entropy(log_cs, tgt)
                )
            logits = logits_full[:, -int(num_logits_to_keep):] if num_logits_to_keep else logits_full
        else:
            loss = None
            if self.fact_bank2 is not None:
                base_logits = self.lm_head(x_lm)
                b2_dh = self.fact_bank2(x_lm, input_ids, self.embed_tokens.weight, base_logits)
                logits_all = base_logits + F.linear(b2_dh.to(self.lm_head.weight.dtype), self.lm_head.weight)
                fired = self.fact_bank2.last_fired
                logits = logits_all[:, -int(num_logits_to_keep):] if num_logits_to_keep else logits_all
            else:
                logits = self.lm_head(x_lm[:, -int(num_logits_to_keep):]) if num_logits_to_keep else self.lm_head(x_lm)

        return CausalLMOutput(
            logits=logits,
            loss=loss,
            hidden_states=hidden_states,
            final_hidden=x_cp if return_final_hidden else None,
            cp_hidden=x_cp if return_final_hidden else None,
            sparse_fired=fired,
        )


def build_optimizer_groups(model: nn.Module, weight_decay: float = 0.01) -> list[dict]:
    """Exclude RMSNorms, threshold biases, sink_state, and unit-normalized keys from weight decay."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or name.endswith(("W_key", "K_ent", "K_ctx", "bias", "b_ent", "b_ctx", "sink_state")):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@torch.no_grad()
def renormalize_sparse_keys(model: nn.Module) -> None:
    """Keep SparseFactMemory & FactBank2 key rows on the unit sphere after each optimizer step."""
    for mod in model.modules():
        if isinstance(mod, SparseFactMemory):
            mod.W_key.copy_(F.normalize(mod.W_key, dim=-1))
        elif isinstance(mod, FactBank2):
            mod.renormalize_keys()


class LegacyWithFactBank2(nn.Module):
    """Attach Phase-2 FactBank2 on top of a frozen legacy `StudentCausalLM` checkpoint
    (bit-exact 0.000000 difference from legacy base whenever FactBank2 gate is 0).
    """

    def __init__(self, base: nn.Module, bank2: FactBank2):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.fact_bank2 = bank2
        self.cfg = base.cfg
        self.cp_head = base.cp_head
        self.final_norm = base.final_norm
        self.lm_head = base.lm_head
        self.embed_tokens = base.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        return_final_hidden: bool = False,
        return_hidden_states: bool = False,
        **kwargs,
    ) -> CausalLMOutput:
        with torch.no_grad():
            out = self.base(
                input_ids,
                return_final_hidden=True,
                return_hidden_states=return_hidden_states,
                **kwargs,
            )
        h = out["final_hidden"]
        base_logits = out["logits"]
        vocab = self.cfg.vocab_size
        base_v = base_logits[..., :vocab]

        b2_dh = self.fact_bank2(h, input_ids, self.base.embed_tokens.weight, base_v)
        w_vocab = self.base.lm_head.weight[:vocab]
        delta_v = F.linear(b2_dh.to(w_vocab.dtype), w_vocab)
        logits = torch.cat([base_v + delta_v, base_logits[..., vocab:]], dim=-1)

        return CausalLMOutput(
            logits=logits,
            loss=None,
            hidden_states=out["hidden_states"] if return_hidden_states else None,
            final_hidden=h if return_final_hidden else None,
            cp_hidden=h if return_final_hidden else None,
            sparse_fired=self.fact_bank2.last_fired,
        )


@torch.no_grad()
def update_sparse_bias(model: nn.Module) -> None:
    """PI + dead-slot load-balancing controller for SparseFactMemory threshold biases.

    - Global PI term locks overall firing rate onto `target_fire` (e.g. 15%)
      without manual tuning across pretraining distribution shifts.
    - Per-slot EMA nudge wakes cold/dead slots and cools over-hot slots so all
      slots remain utilized (Aux-Loss-Free balancing).
    """
    for mod in model.modules():
        if not isinstance(mod, SparseFactMemory) or not mod.pi_control:
            continue
        if mod.last_slot_rate is None:
            continue
        err = mod.last_fire_rate - mod.target_fire
        mod.fire_err_int.mul_(0.95).add_(err).clamp_(-5.0, 5.0)
        step = mod.pi_kp * err + mod.pi_ki * float(mod.fire_err_int)
        mod.bias.add_(step)

        target_slot = mod.target_fire * mod.top_k / mod.n_slots
        mod.slot_ema.mul_(0.98).add_(mod.last_slot_rate * 0.02)
        cold = mod.slot_ema < (0.25 * target_slot)
        hot = mod.slot_ema > (3.0 * target_slot)
        if cold.any():
            mod.bias[cold] -= 0.25 * mod.pi_kp
        if hot.any():
            mod.bias[hot] += 0.25 * mod.pi_kp
        mod.bias.clamp_(-0.2, 0.85)


@torch.no_grad()
def sparse_stats(model: nn.Module) -> list[dict[str, float]]:
    """Return per-sparse-module fire_rate, bias_mean, and dead_frac for logging."""
    stats = []
    for name, mod in model.named_modules():
        if isinstance(mod, SparseFactMemory):
            target_slot = mod.target_fire * mod.top_k / mod.n_slots
            dead_frac = float((mod.slot_ema < (0.05 * target_slot)).float().mean())
            stats.append({
                "name": name,
                "fire_rate": mod.last_fire_rate,
                "bias_mean": float(mod.bias.mean()),
                "dead_frac": dead_frac,
            })
    return stats


def freeze_for_fact_adaptation(model: SparseStudentCausalLM) -> None:
    """Freeze shared dense backbone, RMSNorms, lm_head, and cp_head; train only SparseFactMemory."""
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in model.modules():
        if isinstance(mod, SparseFactMemory):
            for p in mod.parameters():
                p.requires_grad_(True)


def load_legacy_checkpoint(ckpt_path: Union[str, Path], device: str = "cpu", **sparse_overrides) -> SparseStudentCausalLM:
    """Load an existing `model_distill_clean.py` checkpoint into `SparseStudentCausalLM`."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["student_config"])
    cfg_dict["dtype"] = torch.bfloat16 if device != "cpu" else torch.float32
    cfg_dict.update(sparse_overrides)
    cfg = SparseStudentConfig(**cfg_dict)
    model = SparseStudentCausalLM(cfg)

    old_sd = ck["student_state"]
    new_sd = model.state_dict()
    with torch.no_grad():
        if model.cp_head is not None and "final_norm.weight" in old_sd:
            new_sd["cp_head.cp_norm.weight"].copy_(old_sd["final_norm.weight"])
        for k, v in old_sd.items():
            if k == "lm_head.weight":
                new_sd["lm_head.weight"].copy_(v[: cfg.vocab_size])
                if model.cp_head is not None and v.shape[0] > cfg.vocab_size:
                    # Legacy log_ct ~ logsigmoid(w_copy^T h - lse_vocab), where mean lse_vocab ~ 8.33
                    new_sd["cp_head.copy_gate.weight"].copy_(v[cfg.vocab_size : cfg.vocab_size + 1])
                    new_sd["cp_head.copy_gate.bias"].fill_(-8.33)
            elif k == "cp_head.sink_key":
                if model.cp_head is not None:
                    # Solve WK(cp_norm(sink_state)) * sink_scale == old_sink_key * sqrt(head_dim)
                    hd = model.cp_head.head_dim
                    target_k = v.float() * math.sqrt(hd)
                    wk = old_sd["cp_head.WK.weight"].float()
                    norm_w = new_sd["cp_head.cp_norm.weight"].float()
                    u_raw = torch.linalg.lstsq(wk, target_k).solution / norm_w.clamp_min(1e-6)
                    rms = u_raw.pow(2).mean().sqrt().clamp_min(1e-6)
                    new_sd["cp_head.sink_state"].copy_((u_raw / rms).to(new_sd["cp_head.sink_state"].dtype))
                    new_sd["cp_head.sink_scale"].fill_(float(rms))
            elif k in new_sd and new_sd[k].shape == v.shape:
                new_sd[k].copy_(v)
    model.load_state_dict(new_sd, strict=True)
    return model.to(device)
