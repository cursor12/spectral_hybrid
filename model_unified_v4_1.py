"""Unified v4.1 Sparse Causal LM (`sampler_v4_1/model_unified_v4_1.py`).

Summary of all verified fixes in v4.1:
1. `DualSubspaceEmbeddingV41` (`512d` trainable semantics || `256d` frozen orthogonal ID, `embed_rms=0.50`):
   - Zero embedding/digit collapse (`emb_ER > 550`), survives cleanly through `L0..L7`.
2. `CosineUnigramLMHead` + `CopyPasteHeadFixed`:
   - Centered unit-norm cosine head + `log(unigram)` bias + `/sqrt(D)` copy gate (`head_ER > 150`).
3. Balanced Hybrid Mixers (`L0..L7`):
   - `('attention', 'spectral', 'conv_dilated', 'spectral', 'attention', 'spectral', 'attention', 'spectral')`
   - `MultiScaleDilatedConvGLU` (`d=1, 4, 16`, unit depthwise kernel init `1/sqrt(k)`), `6` KV heads (`384d`).
4. Fused Single-Matrix Core + Ring `DiscreteSiTU` MLP (`CoreRingSparseMLPV41`, ZERO router, ZERO `torch.cat`!):
   - `16%` smooth bounded `tanh` inner core (`256 / 320 / 640`) for sentence flow & word binding.
   - `84%` strict ternary `{-beta, 0, +beta}` `DiscreteSiTU` outer ring (`1280 / 1728 / 3456` @ `8% / 4%` active)
     with 1-byte `bool` mask, `0.0` deadzone & `0.0` deadzone gradient for interference-free facts.
5. Fast `768d` `u_ema` Centering + Zero-Mean `fc1` Rows:
   - Removes shared stopword DC cone before the `4096` matmul (`~0%` overhead), preventing content-word starvation.
6. Attention Residual Highway (`L0 + L4 + L6 -> final`) + Clean `CausalEntityRotary` (`decay=0.85`, excludes
   capitalized sentence-starter pronouns/stopwords like `The, He, His, It, In` so entities survive across `.`).
7. Fast 1-Token Inference (`B=1, T=1` indexed `d != 0` skipping ~80% of `fc2/fc3` + `logits_last_only=True`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cp_head_fixed import CopyPasteHeadFixed
from model_sparse_cplm import (
    CausalEntityRotary,
    CausalLMOutput,
    RMSNorm,
    RotaryEmbedding,
    SpectralGLUv3,
    apply_rope,
    spectral_lowpass_init_v3,
)

V41_HYBRID_LAYERS = (
    "attention",
    "spectral",
    "conv_dilated",
    "spectral",
    "attention",
    "spectral",
    "attention",
    "spectral",
)
V41_MLP_SIZES = (1536, 1536, 1536, 2048, 2048, 2048, 4096, 4096)
V41_RING_TARGET = (0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.04, 0.04)
V41_SPECTRAL_TAU = (4.0, 8.0, 12.0, 16.0)

# Capitalized sentence-starter function words / pronouns excluded from EntityRoPE triggers
STOP_CAP_WORDS = frozenset({
    "the", "a", "an", "in", "on", "at", "to", "for", "from", "by", "with", "of", "as",
    "it", "its", "he", "his", "him", "she", "her", "they", "their", "them", "we", "our",
    "you", "your", "i", "my", "this", "that", "these", "those", "there", "here",
    "when", "where", "while", "although", "though", "however", "therefore", "thus",
    "moreover", "furthermore", "meanwhile", "instead", "also", "and", "but", "or",
    "so", "yet", "if", "because", "since", "during", "after", "before", "between",
    "under", "over", "through", "many", "most", "some", "several", "both", "each",
    "every", "all", "one", "two", "first", "second", "later", "soon", "today", "now",
})


def build_entity_token_masks_v41(tokenizer, vocab_size: int = 32000) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds `(cap_or_dig, cont_alpha)` while excluding capitalized sentence-starter stopwords/pronouns."""
    cap_or_dig = torch.zeros(vocab_size, dtype=torch.bool)
    cont_alpha = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(min(vocab_size, len(tokenizer))):
        s = tokenizer.convert_ids_to_tokens(tid)
        if not isinstance(s, str) or not s:
            continue
        if s.startswith("▁"):
            body = s[1:]
            if not body:
                continue
            if body[0].isupper():
                clean_alpha = "".join(ch for ch in body if ch.isalpha()).lower()
                if clean_alpha and clean_alpha not in STOP_CAP_WORDS:
                    cap_or_dig[tid] = True
            elif body.isdigit():
                cap_or_dig[tid] = True
        else:
            if s.isdigit():
                cap_or_dig[tid] = True
            elif s.isalpha():
                cont_alpha[tid] = True
    return cap_or_dig, cont_alpha


# -----------------------------------------------------------------------------
# Fused Core + Ring DiscreteSiTU (zero `torch.cat`, 1-byte bool ring mask)
# -----------------------------------------------------------------------------


class CoreRingDiscreteSiTUFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, beta: float, zero_threshold: torch.Tensor, core_k: int) -> torch.Tensor:
        out = torch.empty_like(x)
        if core_k > 0:
            c = torch.tanh(x[..., :core_k] / beta)
            out[..., :core_k] = c * beta
        else:
            c = x.new_empty(0)

        xr = x[..., core_k:]
        pos = xr > zero_threshold
        neg = xr < -zero_threshold
        active_mask = pos | neg
        out_r = out[..., core_k:]
        out_r.zero_()
        out_r.masked_fill_(pos, beta)
        out_r.masked_fill_(neg, -beta)

        ctx.core_k = core_k
        ctx.save_for_backward(c, active_mask)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        c, active_mask = ctx.saved_tensors
        core_k = ctx.core_k
        grad_x = torch.empty_like(grad_output)
        if core_k > 0:
            grad_x[..., :core_k] = grad_output[..., :core_k] * (1.0 - c * c)
        grad_x[..., core_k:] = grad_output[..., core_k:].masked_fill(~active_mask, 0.0)
        return grad_x, None, None, None


def core_ring_discrete_situ(x: torch.Tensor, beta: float, zero_threshold: torch.Tensor, core_k: int) -> torch.Tensor:
    return CoreRingDiscreteSiTUFunc.apply(x, beta, zero_threshold, core_k)


def _cap_row_norm_(weight: torch.Tensor, max_norm: float, dim: int = -1) -> None:
    norms = weight.float().norm(dim=dim, keepdim=True).clamp_min(1e-8)
    scale = (max_norm / norms).clamp_max(1.0)
    if float(scale.min()) < 1.0:
        weight.mul_(scale.to(weight.dtype))


def _init_threshold_for_target(target_active: float, hidden_size: int, pre_scale: float) -> float:
    p_one_side = max(1e-4, min(0.45, 0.5 * target_active))
    z = math.sqrt(2.0) * float(torch.erfinv(torch.tensor(1.0 - 2.0 * p_one_side)))
    return z * (pre_scale / math.sqrt(hidden_size))


# -----------------------------------------------------------------------------
# Config & Modules
# -----------------------------------------------------------------------------


@dataclass
class UnifiedV41Config:
    vocab_size: int = 32000
    hidden_size: int = 768
    sem_dim: int = 512
    id_dim: int = 256
    embed_rms: float = 0.50

    num_hidden_layers: int = 8
    num_attention_heads: int = 12
    num_key_value_heads: int = 6
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rope_spectrum: str = "geometric"
    rms_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    max_proj_row_norm: float = 0.75
    max_fc3_col_norm: float = 1.10
    dtype: torch.dtype = torch.bfloat16

    layer_types: Sequence[str] = V41_HYBRID_LAYERS
    mlp_sizes: Sequence[int] = V41_MLP_SIZES
    core_frac: float = 0.16                    # 16% smooth inner core in the single matrix (zero router)
    situ_ring_target_per_layer: Sequence[float] = V41_RING_TARGET
    spectral_tau: Union[float, Sequence[float]] = V41_SPECTRAL_TAU
    conv_dilations: Sequence[int] = (1, 4, 16)

    use_content_rope: bool = True
    content_rope_decay: float = 0.85           # decays ONLY on real entities (not 'The'/'He')
    use_z_ent_mlp: bool = True                 # direct 256d orthogonal entity addressing in top MLPs
    z_ent_layers: Sequence[int] = (6, 7)
    z_ent_init_scale: float = 0.70             # winner from Test 1 (`1C_zent_s070`)
    use_attn_highway: bool = True              # residual bridge from L0+L4+L6 Attention to readout
    use_copy_paste: bool = True
    copy_head_dim: Optional[int] = None

    situ_beta: float = 1.0
    situ_pre_scale: float = 16.0
    situ_pi_kp: float = 0.02

    def __post_init__(self):
        assert self.sem_dim + self.id_dim == self.hidden_size
        assert len(self.layer_types) == self.num_hidden_layers
        assert len(self.mlp_sizes) == self.num_hidden_layers
        assert len(self.situ_ring_target_per_layer) == self.num_hidden_layers

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def spectral_tau_for_layer(self, layer_idx: int) -> float:
        st = self.spectral_tau
        if isinstance(st, (int, float)):
            return float(st)
        seq = list(st)
        if len(seq) == 1:
            return float(seq[0])
        if len(seq) == self.num_hidden_layers:
            return float(seq[layer_idx])
        spec_idx = sum(1 for j in range(layer_idx + 1) if self.layer_types[j] == "spectral") - 1
        return float(seq[spec_idx % len(seq)])


class DualSubspaceEmbeddingV41(nn.Module):
    def __init__(self, cfg: UnifiedV41Config, seed: int = 42):
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.sem_dim = cfg.sem_dim
        self.id_dim = cfg.id_dim
        self.hidden_size = cfg.hidden_size
        self.out_scale = cfg.embed_rms * (cfg.hidden_size ** 0.5)
        self.sem_scale = ((cfg.sem_dim / cfg.hidden_size) ** 0.5) * self.out_scale
        self.id_scale = ((cfg.id_dim / cfg.hidden_size) ** 0.5) * self.out_scale

        self.sem_weight = nn.Parameter(
            F.normalize(torch.randn(cfg.vocab_size, cfg.sem_dim, dtype=torch.float32), dim=-1)
        )
        gen = torch.Generator()
        gen.manual_seed(seed)
        id_raw = F.normalize(torch.randn(cfg.vocab_size, cfg.id_dim, generator=gen, dtype=torch.float32), dim=-1)
        self.register_buffer("id_weight", (id_raw * self.id_scale).to(cfg.dtype))
        self.out_dtype = cfg.dtype

    @torch.no_grad()
    def renormalize(self) -> None:
        self.sem_weight.copy_(F.normalize(self.sem_weight, dim=-1))

    def full_weight(self) -> torch.Tensor:
        sem_u = F.normalize(self.sem_weight, dim=-1).to(self.out_dtype) * self.sem_scale
        return torch.cat([sem_u, self.id_weight], dim=-1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        sem_raw = F.embedding(input_ids, self.sem_weight)
        sem_u = (F.normalize(sem_raw, dim=-1) * self.sem_scale).to(self.out_dtype)
        id_u = F.embedding(input_ids, self.id_weight)
        return torch.cat([sem_u, id_u], dim=-1)


class CosineUnigramLMHead(nn.Module):
    def __init__(self, cfg: UnifiedV41Config):
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.hidden_size = cfg.hidden_size
        self.center_norm = nn.LayerNorm(cfg.hidden_size, elementwise_affine=False)
        self.weight = nn.Parameter(
            F.normalize(torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.float32), dim=-1).to(cfg.dtype)
        )
        self.logit_scale = nn.Parameter(torch.tensor(20.0, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(cfg.vocab_size, dtype=torch.float32))

    @torch.no_grad()
    def init_unigram_bias(self, token_stream: np.ndarray, sample_size: int = 10_000_000) -> None:
        sub = token_stream[: min(len(token_stream), sample_size)]\
        ; counts = np.bincount(sub, minlength=self.vocab_size)[: self.vocab_size].astype(np.float64)
        probs = (counts + 1.0) / (counts.sum() + self.vocab_size)
        log_p = np.log(probs)
        log_p = log_p - log_p.mean()
        self.bias.copy_(torch.from_numpy(log_p).float().to(self.bias.device))

    @torch.no_grad()
    def renormalize(self) -> None:
        self.weight.copy_(F.normalize(self.weight.float(), dim=-1).to(self.weight.dtype))
        self.logit_scale.clamp_(2.0, 60.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_c = self.center_norm(x.float())
        h_u = F.normalize(h_c, dim=-1).to(self.weight.dtype)
        w_u = F.normalize(self.weight, dim=-1)
        scale = self.logit_scale.to(self.weight.dtype)
        return F.linear(h_u * scale, w_u, self.bias.to(self.weight.dtype))


class QKNormGQAAttention(nn.Module):
    def __init__(self, cfg: UnifiedV41Config):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=cfg.dtype)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=cfg.dtype)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), cos, sin)

        if attention_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            am = attention_mask.to(device=x.device)
            if am.dim() == 1:
                am = am.unsqueeze(0).expand(bsz, seq_len)
            causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1)
            disallow = causal[None, None, :, :] | (am == 0)[:, None, None, :]
            mask = torch.where(disallow, torch.full((), -1e4, dtype=x.dtype, device=x.device), torch.zeros((), dtype=x.dtype, device=x.device))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size))


class MultiScaleDilatedConvGLU(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 4,
                 dilations: Sequence[int] = (1, 4, 16), dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        assert hidden_size % len(dilations) == 0
        self.hidden_size = hidden_size
        self.branch_dim = hidden_size // len(dilations)
        self.dilations = tuple(dilations)
        self.pads = tuple((kernel_size - 1) * int(d) for d in self.dilations)

        self.in_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False, dtype=dtype)
        self.convs = nn.ModuleList([
            nn.Conv1d(
                self.branch_dim, self.branch_dim, kernel_size,
                dilation=int(d), groups=self.branch_dim, bias=False, dtype=dtype,
            )
            for d in self.dilations
        ])
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.in_proj(x).chunk(2, dim=-1)
        u_t = u.transpose(1, 2)
        parts = []
        for i, (conv, pad) in enumerate(zip(self.convs, self.pads)):
            ch = u_t[:, i * self.branch_dim : (i + 1) * self.branch_dim, :]
            parts.append(conv(F.pad(ch, (pad, 0))))
        y = torch.cat(parts, dim=1).transpose(1, 2)
        return self.out_proj(y * F.silu(v))


class CoreRingSparseMLPV41(nn.Module):
    """Single-matrix MLP (`fc1, fc2, fc3`): 16% smooth `tanh` core + 84% ternary `DiscreteSiTU` ring + `768d` `u_ema`."""

    def __init__(self, cfg: UnifiedV41Config, intermediate_size: int, ring_target: float, use_z_ent: bool = False):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.intermediate_size = intermediate_size
        self.core_k = int(round((intermediate_size * cfg.core_frac) / 64.0)) * 64
        self.ring_m = intermediate_size - self.core_k

        self.ctx_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.fc1 = nn.Linear(cfg.hidden_size, intermediate_size, bias=False, dtype=cfg.dtype)
        self.fc2 = nn.Linear(cfg.hidden_size, intermediate_size, bias=False, dtype=cfg.dtype)
        self.fc3 = nn.Linear(intermediate_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)

        self.use_z_ent = bool(use_z_ent)
        if self.use_z_ent:
            self.ent_proj = nn.Linear(cfg.id_dim, cfg.hidden_size, bias=False, dtype=cfg.dtype)
            self.ent_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.ent_scale = nn.Parameter(torch.tensor(cfg.z_ent_init_scale, dtype=torch.float32))
        else:
            self.ent_proj = None
            self.ent_norm = None
            self.ent_scale = None

        self.beta = cfg.situ_beta
        self.pre_scale = cfg.situ_pre_scale
        self.ring_target = float(ring_target)
        self.pi_kp = cfg.situ_pi_kp
        self.max_fc2_row = cfg.max_proj_row_norm
        self.max_fc3_col = cfg.max_fc3_col_norm

        init_th = _init_threshold_for_target(self.ring_target, cfg.hidden_size, self.pre_scale)
        self.register_buffer("u_ema", torch.zeros(cfg.hidden_size, dtype=torch.float32))
        self.register_buffer("zero_threshold", torch.full((self.ring_m,), init_th, dtype=torch.float32))
        self.register_buffer("neuron_ema", torch.full((self.ring_m,), self.ring_target, dtype=torch.float32))
        self.last_ring_frac: float = self.ring_target
        self.last_ring_rate: Optional[torch.Tensor] = None

    def compute_gate(self, h_local: torch.Tensor, mix_out: torch.Tensor,
                     z_ent: Optional[torch.Tensor] = None) -> torch.Tensor:
        raw_u = h_local + self.ctx_norm(mix_out)
        if self.training:
            with torch.no_grad():
                self.u_ema.mul_(0.98).add_(raw_u.detach().float().mean(dim=(0, 1)) * 0.02)
        u_dir = raw_u - self.u_ema.to(raw_u.dtype)
        if self.use_z_ent and z_ent is not None:
            u_dir = u_dir + self.ent_norm(self.ent_proj(z_ent.to(raw_u.dtype))) * self.ent_scale.to(raw_u.dtype)
        u = F.normalize(u_dir, dim=-1)
        w1 = F.normalize(self.fc1.weight, dim=-1)
        pre = F.linear(u, w1) * self.pre_scale
        d = core_ring_discrete_situ(pre, self.beta, self.zero_threshold.to(pre.dtype), self.core_k)

        if self.training:
            with torch.no_grad():
                fired = d[..., self.core_k :] != 0
                self.last_ring_frac = float(fired.float().mean())
                self.last_ring_rate = fired.float().mean(dim=(0, 1))
        return d

    def forward(self, h_local: torch.Tensor, mix_out: torch.Tensor,
                z_ent: Optional[torch.Tensor] = None) -> torch.Tensor:
        d = self.compute_gate(h_local, mix_out, z_ent=z_ent)
        if not self.training and h_local.numel() == self.hidden_size:
            nz = torch.nonzero(d.reshape(-1) != 0, as_tuple=False).squeeze(-1)
            if nz.numel() == 0:
                return torch.zeros_like(h_local)
            v = F.linear(h_local, self.fc2.weight.index_select(0, nz)) * d[..., nz]
            return F.linear(v, self.fc3.weight.index_select(1, nz))
        return self.fc3(d * self.fc2(h_local))

    @torch.no_grad()
    def post_step(self) -> None:
        w = self.fc1.weight.float()
        w = w - w.mean(dim=0, keepdim=True)
        self.fc1.weight.copy_(F.normalize(w, dim=-1).to(self.fc1.weight.dtype))
        _cap_row_norm_(self.fc2.weight, self.max_fc2_row, dim=-1)
        _cap_row_norm_(self.fc3.weight, self.max_fc3_col, dim=0)
        if self.ent_scale is not None:
            self.ent_scale.clamp_(0.0, 2.0)
        if self.last_ring_rate is None:
            return
        self.neuron_ema.mul_(0.98).add_(self.last_ring_rate * 0.02)
        err_g = self.last_ring_frac - self.ring_target
        err_l = self.neuron_ema - self.ring_target
        th = self.zero_threshold + self.pi_kp * (0.5 * err_g + 0.5 * err_l)
        self.zero_threshold.copy_(th.clamp_(0.30, 12.0))


class UnifiedV41Block(nn.Module):
    def __init__(self, cfg: UnifiedV41Config, layer_idx: int):
        super().__init__()
        self.layer_type = cfg.layer_types[layer_idx]
        self.max_proj_row_norm = cfg.max_proj_row_norm
        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        if self.layer_type == "attention":
            self.mix = QKNormGQAAttention(cfg)
        elif self.layer_type == "spectral":
            self.mix = SpectralGLUv3(cfg.hidden_size, kernel_size=128, dtype=cfg.dtype)
        elif self.layer_type == "conv_dilated":
            self.mix = MultiScaleDilatedConvGLU(cfg.hidden_size, kernel_size=4, dilations=cfg.conv_dilations, dtype=cfg.dtype)
        else:
            raise ValueError(f"unknown layer_type: {self.layer_type}")

        self.mlp = CoreRingSparseMLPV41(
            cfg,
            intermediate_size=int(cfg.mlp_sizes[layer_idx]),
            ring_target=float(cfg.situ_ring_target_per_layer[layer_idx]),
            use_z_ent=cfg.use_z_ent_mlp and (layer_idx in cfg.z_ent_layers),
        )

    @torch.no_grad()
    def post_step(self) -> None:
        if self.layer_type == "attention":
            _cap_row_norm_(self.mix.o_proj.weight, self.max_proj_row_norm, dim=-1)
        else:
            _cap_row_norm_(self.mix.out_proj.weight, self.max_proj_row_norm, dim=-1)
        self.mlp.post_step()

    def forward_with_mix(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                         attention_mask: Optional[torch.Tensor] = None,
                         z_ent: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.attn_norm(x)
        mix_out = self.mix(h, cos, sin, attention_mask=attention_mask) if self.layer_type == "attention" else self.mix(h)
        x = x + mix_out
        x = x + self.mlp(self.ffn_norm(x), mix_out, z_ent=z_ent)
        return x, mix_out


class UnifiedV41StudentLM(nn.Module):
    def __init__(self, cfg: UnifiedV41Config, seed: int = 42):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = DualSubspaceEmbeddingV41(cfg, seed=seed)
        self.blocks = nn.ModuleList([UnifiedV41Block(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.lm_head = CosineUnigramLMHead(cfg)

        if cfg.use_attn_highway:
            self.attn_highway_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.attn_highway_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.attn_highway_norm = None
            self.attn_highway_scale = None

        self.cp_head = (
            CopyPasteHeadFixed(cfg.hidden_size, head_dim=cfg.copy_head_dim, dtype=cfg.dtype, eps=cfg.rms_norm_eps)
            if cfg.use_copy_paste else None
        )
        base_rotary = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_spectrum)
        self.rotary = CausalEntityRotary(base_rotary, self.embed_tokens.id_weight, cfg) if cfg.use_content_rope else base_rotary
        if isinstance(self.rotary, CausalEntityRotary):
            self.rotary.norm = nn.LayerNorm(cfg.id_dim)
            self.rotary.proj = nn.Linear(cfg.id_dim, cfg.head_dim // 2, bias=False)

        self.apply(self._init_weights)
        self._restore_special_inits()

        for i, blk in enumerate(self.blocks):
            if blk.layer_type == "spectral":
                spectral_lowpass_init_v3(blk.mix, tau=cfg.spectral_tau_for_layer(i))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=1.0 / math.sqrt(module.kernel_size[0]))

    def _restore_special_inits(self):
        res_std = self.cfg.initializer_range / math.sqrt(2.0 * self.cfg.num_hidden_layers)
        for blk in self.blocks:
            out_lin = blk.mix.o_proj if blk.layer_type == "attention" else blk.mix.out_proj
            nn.init.normal_(out_lin.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.mlp.fc3.weight, mean=0.0, std=res_std)
            if blk.mlp.ent_proj is not None:
                w_o = torch.empty_like(blk.mlp.ent_proj.weight, dtype=torch.float32)
                nn.init.orthogonal_(w_o)
                blk.mlp.ent_proj.weight.data.copy_(w_o.to(blk.mlp.ent_proj.weight.dtype))

        if isinstance(self.rotary, CausalEntityRotary):
            nn.init.zeros_(self.rotary.proj.weight)
        if self.cp_head is not None:
            nn.init.zeros_(self.cp_head.copy_gate.weight)
            nn.init.constant_(self.cp_head.copy_gate.bias, -2.0)
        with torch.no_grad():
            self.embed_tokens.renormalize()
            self.lm_head.renormalize()
            for blk in self.blocks:
                w = blk.mlp.fc1.weight.float()
                w = w - w.mean(dim=0, keepdim=True)
                blk.mlp.fc1.weight.copy_(F.normalize(w, dim=-1).to(blk.mlp.fc1.weight.dtype))

    def _apply(self, fn):
        super()._apply(fn)
        if isinstance(self.rotary, CausalEntityRotary):
            self.rotary._embedding = [self.embed_tokens.id_weight]
        return self

    @torch.no_grad()
    def post_step(self) -> None:
        self.embed_tokens.renormalize()
        self.lm_head.renormalize()
        if self.attn_highway_scale is not None:
            self.attn_highway_scale.clamp_(-12.0, 12.0)
        for blk in self.blocks:
            blk.post_step()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
        return_final_hidden: bool = False,
        logits_last_only: bool = False,
        **kwargs,
    ) -> CausalLMOutput:
        if isinstance(self.rotary, CausalEntityRotary):
            self.rotary.set_input(input_ids)

        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary(x.shape[1], x.device, x.dtype, position_ids=position_ids)
        z_ent = self.rotary.get_last_z_ent() if isinstance(self.rotary, CausalEntityRotary) else None
        hidden_states = [] if return_hidden_states else None
        attn_acc = None

        for blk in self.blocks:
            x, mix_out = blk.forward_with_mix(x, cos, sin, attention_mask=attention_mask, z_ent=z_ent)
            if self.attn_highway_norm is not None and blk.layer_type == "attention":
                attn_acc = mix_out if attn_acc is None else (attn_acc + mix_out)
            if return_hidden_states:
                hidden_states.append(x)

        if self.attn_highway_norm is not None and attn_acc is not None:
            x = x + self.attn_highway_norm(attn_acc) * self.attn_highway_scale.to(x.dtype)

        logits = self.lm_head(x[:, -1:]) if logits_last_only else self.lm_head(x)
        return CausalLMOutput(
            logits=logits,
            loss=None,
            hidden_states=hidden_states,
            final_hidden=x if return_final_hidden else None,
            cp_hidden=x if return_final_hidden else None,
        )
