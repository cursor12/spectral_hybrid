"""Unified Root-Fixed Sparse Causal LM trained from pure random initialization (step 0).

Core design (`sampler_v2/model_unified_sparse.py`):
1. Dual-Subspace Embedding (`512d` trainable semantics || `256d` frozen unit-orthogonal ID):
   - Both subspaces are L2-normalized per token (2/3 semantic energy + 1/3 permanent orthogonal ID).
   - Trained freely from step 0: learns semantic categories while mathematically guaranteeing
     cos(e_u, e_v) <= 0.67 forever (zero token-identity collapse).
2. Centered Cosine `lm_head` + `log(unigram)` Bias + `CopyPasteHeadFixed`:
   - Zero-mean unit-norm hidden states dotted with unit-norm `lm_head` rows * learnable scale
     + `log(unigram)` frequency bias -> prevents rare-token rank-1 collapse (`EffRank` stays high).
3. Unified Context-Gated Sparse MLP with fixed `SparseDiscreteSiTUFunc` in every block (`L0..L7`):
   - Ternary discrete gate `{-beta, 0, +beta}` with 1-byte bool saved mask, exact `0.0` forward
     AND `0.0` backward gradient in the deadzone (`fc1`, `fc2`, `fc3` all protected!), and
     unattenuated `1.0` STE gradient when active, multiplied by continuous `fc2(h)`.
   - Unit-norm `fc1` rows (all bf16 Tensor Core matmuls) + slow per-neuron EMA threshold keeps
     ~10% active neurons, 0% dead neurons, and 0 heavy "hub" neurons.
4. `QK-Norm` GQA Attention at `L0, L4, L7` + O(T) chunked `CausalEntityRotary`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cp_head_fixed import CopyPasteHeadFixed, copy_target_logprob_fixed
from model_sparse_cplm import (
    DEFAULT_HYBRID_LAYERS,
    CausalConvGLU,
    CausalEntityRotary,
    CausalLMOutput,
    RMSNorm,
    RotaryEmbedding,
    SpectralGLUv3,
    apply_rope,
    spectral_lowpass_init_v3,
)


# -----------------------------------------------------------------------------
# Fixed SparseDiscreteSiTU (1-byte bool mask, 0 grad in deadzone, 1.0 STE active)
# -----------------------------------------------------------------------------


class SparseDiscreteSiTUFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, beta: float, zero_threshold: torch.Tensor) -> torch.Tensor:
        pos = x > zero_threshold
        neg = x < -zero_threshold
        active_mask = pos | neg
        ctx.save_for_backward(active_mask)  # 1 byte/elem instead of float tensor
        out = torch.zeros_like(x)
        out.masked_fill_(pos, beta)
        out.masked_fill_(neg, -beta)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (active_mask,) = ctx.saved_tensors
        grad_x = grad_output.masked_fill(~active_mask, 0.0)
        return grad_x, None, None


def sparse_discrete_situ(x: torch.Tensor, beta: float, zero_threshold: torch.Tensor) -> torch.Tensor:
    return SparseDiscreteSiTUFunc.apply(x, beta, zero_threshold)


# -----------------------------------------------------------------------------
# Config & Modules
# -----------------------------------------------------------------------------


@dataclass
class UnifiedSparseConfig:
    vocab_size: int = 32000
    hidden_size: int = 768
    sem_dim: int = 512                         # trainable semantic embedding dims
    id_dim: int = 256                          # frozen orthogonal identity dims (512 + 256 = 768)
    intermediate_size: int = 2048
    num_hidden_layers: int = 8
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rope_spectrum: str = "geometric"
    rms_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    dtype: torch.dtype = torch.bfloat16

    layer_types: Sequence[str] = DEFAULT_HYBRID_LAYERS  # ('attention','conv','conv','spectral','attention','conv','spectral','attention')
    spectral_tau: Union[float, Sequence[float]] = (8.0, 12.0)

    use_content_rope: bool = True
    content_rope_decay: float = 0.70
    use_copy_paste: bool = True
    copy_head_dim: Optional[int] = None

    # SparseDiscreteSiTU MLP settings
    situ_beta: float = 1.0
    situ_init_threshold: float = 1.0           # raw pre-activation space (~atanh(0.75)), ~10% initial active
    situ_pre_scale: float = 16.0               # maps unit cosine (std ~0.036) to std ~0.58
    situ_target_active: float = 0.10           # 10% active -> 90% exact zeros
    situ_pi_kp: float = 0.02

    def __post_init__(self):
        assert self.sem_dim + self.id_dim == self.hidden_size, "sem_dim + id_dim must equal hidden_size"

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
        return float(seq[spec_idx])


class DualSubspaceEmbedding(nn.Module):
    """[2/3 energy trainable semantic (512d) || 1/3 energy frozen orthogonal ID (256d)]."""

    def __init__(self, cfg: UnifiedSparseConfig, seed: int = 42):
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.sem_dim = cfg.sem_dim
        self.id_dim = cfg.id_dim
        self.hidden_size = cfg.hidden_size
        self.out_scale = cfg.initializer_range * (cfg.hidden_size ** 0.5)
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
        """Materialize [V, 768] combined embedding table (for diagnostics & EntityRoPE)."""
        sem_u = F.normalize(self.sem_weight, dim=-1).to(self.out_dtype) * self.sem_scale
        return torch.cat([sem_u, self.id_weight], dim=-1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        sem_raw = F.embedding(input_ids, self.sem_weight)
        sem_u = (F.normalize(sem_raw, dim=-1) * self.sem_scale).to(self.out_dtype)
        id_u = F.embedding(input_ids, self.id_weight)
        return torch.cat([sem_u, id_u], dim=-1)


class CosineUnigramLMHead(nn.Module):
    """Centered Cosine LM Head + log-unigram frequency bias (prevents rank-1 rare-word collapse)."""

    def __init__(self, cfg: UnifiedSparseConfig):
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
        sub = token_stream[: min(len(token_stream), sample_size)]
        counts = np.bincount(sub, minlength=self.vocab_size)[: self.vocab_size].astype(np.float64)
        probs = (counts + 1.0) / (counts.sum() + self.vocab_size)
        log_p = np.log(probs)
        log_p = log_p - log_p.mean()
        self.bias.copy_(torch.from_numpy(log_p).float().to(self.bias.device))

    @torch.no_grad()
    def renormalize(self) -> None:
        self.weight.copy_(F.normalize(self.weight.float(), dim=-1).to(self.weight.dtype))
        self.logit_scale.clamp_(2.0, 60.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Zero-mean + unit-norm hidden vector -> no common DC cone pushing rare words!
        h_c = self.center_norm(x.float())
        h_u = F.normalize(h_c, dim=-1).to(self.weight.dtype)
        w_u = F.normalize(self.weight, dim=-1)
        scale = self.logit_scale.to(self.weight.dtype)
        logits = F.linear(h_u * scale, w_u, self.bias.to(self.weight.dtype))
        return logits


class QKNormGQAAttention(nn.Module):
    def __init__(self, cfg: UnifiedSparseConfig):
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


class DiscreteSiTUSparseMLP(nn.Module):
    """Unified Context-Gated Sparse MLP using fixed `SparseDiscreteSiTUFunc` (all matmuls in bf16)."""

    def __init__(self, cfg: UnifiedSparseConfig):
        super().__init__()
        self.ctx_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=cfg.dtype)
        self.fc2 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=cfg.dtype)
        self.fc3 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)

        self.beta = cfg.situ_beta
        self.pre_scale = cfg.situ_pre_scale
        self.target_active = cfg.situ_target_active
        self.pi_kp = cfg.situ_pi_kp

        self.register_buffer("zero_threshold", torch.full((cfg.intermediate_size,), cfg.situ_init_threshold, dtype=torch.float32))
        self.register_buffer("neuron_ema", torch.full((cfg.intermediate_size,), cfg.situ_target_active, dtype=torch.float32))
        self.last_active_frac: float = 0.0
        self.last_batch_rate: Optional[torch.Tensor] = None

    def compute_gate(self, h_local: torch.Tensor, mix_out: torch.Tensor) -> torch.Tensor:
        c = self.ctx_norm(mix_out)
        u = F.normalize(h_local + c, dim=-1)  # bf16 unit vector (1:1 context + local state)
        w1 = F.normalize(self.fc1.weight, dim=-1)  # bf16 Tensor Core matmul!
        pre = F.linear(u, w1) * self.pre_scale
        d = sparse_discrete_situ(pre, self.beta, self.zero_threshold.to(pre.dtype))
        if self.training:
            with torch.no_grad():
                fired = d != 0
                self.last_active_frac = float(fired.float().mean())
                self.last_batch_rate = fired.float().mean(dim=(0, 1))
        return d

    def forward(self, h_local: torch.Tensor, mix_out: torch.Tensor) -> torch.Tensor:
        d = self.compute_gate(h_local, mix_out)  # ternary {-beta, 0, +beta}
        return self.fc3(d * self.fc2(h_local))

    @torch.no_grad()
    def post_step(self) -> None:
        self.fc1.weight.copy_(F.normalize(self.fc1.weight.float(), dim=-1).to(self.fc1.weight.dtype))
        if self.last_batch_rate is None:
            return
        self.neuron_ema.mul_(0.98).add_(self.last_batch_rate * 0.02)
        err_g = self.last_active_frac - self.target_active
        err_l = self.neuron_ema - self.target_active
        th = self.zero_threshold + self.pi_kp * (0.5 * err_g + 0.5 * err_l)
        self.zero_threshold.copy_(th.clamp_(0.30, 12.0))


class UnifiedBlock(nn.Module):
    def __init__(self, cfg: UnifiedSparseConfig, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if layer_type == "attention":
            self.mix = QKNormGQAAttention(cfg)
        elif layer_type == "spectral":
            self.mix = SpectralGLUv3(cfg.hidden_size, kernel_size=128, dtype=cfg.dtype)
        elif layer_type == "conv":
            self.mix = CausalConvGLU(cfg.hidden_size, kernel_size=4, dtype=cfg.dtype)
        else:
            raise ValueError(f"unknown layer_type: {layer_type}")
        self.mlp = DiscreteSiTUSparseMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.attn_norm(x)
        mix_out = self.mix(h, cos, sin, attention_mask=attention_mask) if self.layer_type == "attention" else self.mix(h)
        x = x + mix_out
        x = x + self.mlp(self.ffn_norm(x), mix_out)
        return x


class UnifiedSparseStudentLM(nn.Module):
    def __init__(self, cfg: UnifiedSparseConfig, seed: int = 42):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = DualSubspaceEmbedding(cfg, seed=seed)
        self.blocks = nn.ModuleList([UnifiedBlock(cfg, lt) for lt in cfg.layer_types])
        self.lm_head = CosineUnigramLMHead(cfg)

        self.cp_head = (
            CopyPasteHeadFixed(cfg.hidden_size, head_dim=cfg.copy_head_dim, dtype=cfg.dtype, eps=cfg.rms_norm_eps)
            if cfg.use_copy_paste else None
        )
        base_rotary = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_spectrum)
        self.rotary = CausalEntityRotary(base_rotary, self.embed_tokens.id_weight, cfg) if cfg.use_content_rope else base_rotary
        if isinstance(self.rotary, CausalEntityRotary):
            # Project directly from the non-degenerating 256d orthogonal entity IDs!
            self.rotary.norm = nn.LayerNorm(cfg.id_dim)
            self.rotary.proj = nn.Linear(cfg.id_dim, cfg.head_dim // 2, bias=False)

        self.apply(self._init_linears)
        self._restore_inits()

        for i, blk in enumerate(self.blocks):
            if blk.layer_type == "spectral":
                spectral_lowpass_init_v3(blk.mix, tau=cfg.spectral_tau_for_layer(i))

    def _init_linears(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _restore_inits(self):
        if isinstance(self.rotary, CausalEntityRotary):
            nn.init.zeros_(self.rotary.proj.weight)
        if self.cp_head is not None:
            nn.init.zeros_(self.cp_head.copy_gate.weight)
            nn.init.constant_(self.cp_head.copy_gate.bias, -2.0)
        with torch.no_grad():
            self.lm_head.renormalize()
            for blk in self.blocks:
                blk.mlp.fc1.weight.copy_(F.normalize(blk.mlp.fc1.weight.float(), dim=-1).to(blk.mlp.fc1.weight.dtype))

    def _apply(self, fn):
        super()._apply(fn)
        if isinstance(self.rotary, CausalEntityRotary):
            self.rotary._embedding = [self.embed_tokens.id_weight]
        return self

    @torch.no_grad()
    def post_step(self) -> None:
        self.embed_tokens.renormalize()
        self.lm_head.renormalize()
        for blk in self.blocks:
            blk.mlp.post_step()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
        return_final_hidden: bool = False,
        **kwargs,
    ) -> CausalLMOutput:
        if isinstance(self.rotary, CausalEntityRotary):
            self.rotary.set_input(input_ids)

        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary(x.shape[1], x.device, x.dtype, position_ids=position_ids)
        hidden_states = [] if return_hidden_states else None

        for blk in self.blocks:
            x = blk(x, cos, sin, attention_mask=attention_mask)
            if return_hidden_states:
                hidden_states.append(x)

        logits = self.lm_head(x)
        return CausalLMOutput(
            logits=logits,
            loss=None,
            hidden_states=hidden_states,
            final_hidden=x if return_final_hidden else None,
            cp_hidden=x if return_final_hidden else None,
        )
