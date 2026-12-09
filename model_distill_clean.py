"""
Clean student model for distillation.

Goal:
- small Llama-like causal LM
- compatible with Llama-2 tokenizer / vocab
- simple, stable architecture
- no experimental PQ / spectral / noise / extra losses

Default target setup:
- 8 layers
- hidden_size=768
- vocab_size=32000

This file is intentionally minimal so you can focus on distillation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass
class StudentConfig:
    vocab_size: int = 32000
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_hidden_layers: int = 8
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rope_spectrum: str = "zeta"
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    initializer_range: float = 0.02
    dtype: torch.dtype = torch.bfloat16
    # Optional: mix layer types to preserve the useful conv/spectral inductive bias.
    # Supported: "attention", "spectral", "conv"
    layer_types: Optional[Sequence[str]] = None

    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_attention_heads == 0, "hidden_size must be divisible by num_attention_heads"
        return self.hidden_size // self.num_attention_heads


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


RIEMANN_ZEROS = (
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062, 37.586178, 40.918719, 43.327073,
    48.005151, 49.773832, 52.970321, 56.446248, 59.347044, 60.831779, 65.112544, 67.079811,
    69.546402, 72.067158, 75.704690, 77.144840, 79.337437, 82.910380, 84.735493, 87.425275,
    88.809111, 92.491899, 94.651344, 95.870634, 98.831194, 101.317851, 103.725538, 105.446623,
    107.168611, 111.029536, 111.874659, 114.320221, 116.226680, 118.790313, 121.370125, 122.946829,
    124.256819, 127.516684, 129.578704, 131.087688, 133.496737, 134.756509, 138.116042, 139.736208,
    141.123707, 143.111846, 146.000982, 147.422765, 150.053533, 150.925257, 153.024693, 156.112909,
    157.597565, 158.849988, 161.188264, 163.030708, 165.537069, 167.184439, 169.094515, 169.911979,
)


def compute_inv_freq(head_dim: int, theta_base: float = 10000.0, spectrum: str = "zeta") -> torch.Tensor:
    n_freq = head_dim // 2
    i = torch.arange(0, head_dim, 2, dtype=torch.float32)[:n_freq]
    geometric = 1.0 / (theta_base ** (i / head_dim))
    if spectrum == "geometric":
        return geometric
    src = torch.tensor(RIEMANN_ZEROS[:n_freq], dtype=torch.float32)
    src = (src - src.min()) / (src.max() - src.min())
    return src * (geometric.max() - geometric.min()) + geometric.min()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    return (x * cos) + (_rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 2048, theta: float = 10000.0, spectrum: str = "zeta"):
        super().__init__()
        inv_freq = compute_inv_freq(dim, theta, spectrum)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :].to(dtype)
        sin = emb.sin()[None, None, :, :].to(dtype)
        return cos, sin


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (x * self.weight).to(orig_dtype)


class MLP(nn.Module):
    def __init__(self, cfg: StudentConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=cfg.dtype)
        self.fc2 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=cfg.dtype)
        self.fc3 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)
        self.act = F.silu if cfg.hidden_act == "silu" else F.gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.act(self.fc1(x)) * self.fc2(x))


class SpectralGLUv3(nn.Module):
    """Lightweight spectral mixing block.

    This is intentionally kept compact: it preserves the useful frequency-domain
    bias, but removes all experiment-specific machinery from the old file.
    """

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
        bsz, seq_len, hidden = x.shape
        u, v = self.in_proj(x).chunk(2, dim=-1)
        kernel = self._kernel().to(dtype=u.dtype)
        y = F.conv1d(u.transpose(1, 2), kernel, padding=self.kernel_size - 1, groups=hidden)[..., :seq_len]
        return self.out_proj(y.transpose(1, 2) * F.silu(v))


def spectral_lowpass_init_v3(sp: SpectralGLUv3, tau: float = 8.0):
    """N1-style low-pass init for the spectral block.

    We initialize the spectrum from an exponential decay kernel
    h[t] = exp(-t / tau), normalized to unit norm.
    The FFT magnitude/phase are then copied into the spectral parameterization.
    """
    K = sp.kernel_size
    device = sp.mag_log.device
    lag = torch.arange(K, dtype=torch.float32, device=device)
    h = torch.exp(-lag / float(tau))
    h = h / h.norm().clamp_min(1e-12)
    Fc = torch.fft.rfft(h, n=K)

    with torch.no_grad():
        mag = torch.log(Fc.abs().clamp_min(1e-8))
        sp.mag_log.copy_(mag.expand_as(sp.mag_log).to(dtype=sp.mag_log.dtype))
        ph = torch.angle(Fc) * sp.herm_mask.to(device=Fc.device)
        sp.phase.copy_(ph.expand_as(sp.phase).to(dtype=sp.phase.dtype))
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
    def __init__(self, cfg: StudentConfig):
        super().__init__()
        assert cfg.hidden_size % cfg.num_attention_heads == 0
        assert cfg.num_attention_heads % cfg.num_key_value_heads == 0

        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=cfg.dtype)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=cfg.dtype)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=cfg.dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(attn_out)


class MixedDecoderBlock(nn.Module):
    def __init__(self, cfg: StudentConfig, layer_type: str = "attention"):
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
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        if self.layer_type == "attention":
            mix_out = self.mix(h, cos, sin)
        else:
            mix_out = self.mix(h)
        x = x + mix_out
        x = x + self.mlp(self.ffn_norm(x))
        return x


class StudentCausalLM(nn.Module):
    def __init__(self, cfg: StudentConfig):
        super().__init__()
        self.cfg = cfg
        layer_types = list(cfg.layer_types) if cfg.layer_types is not None else ["attention"] * cfg.num_hidden_layers
        if len(layer_types) != cfg.num_hidden_layers:
            raise ValueError("layer_types length must match num_hidden_layers")
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=cfg.dtype)
        self.blocks = nn.ModuleList([MixedDecoderBlock(cfg, lt) for lt in layer_types])
        self.final_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=cfg.dtype)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_spectrum)

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
        return_final_hidden: bool = False,
    ):
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary(x.shape[1], x.device, x.dtype)

        hidden_states = [] if return_hidden_states else None
        for blk in self.blocks:
            x = blk(x, cos, sin)
            if return_hidden_states:
                hidden_states.append(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].contiguous().view(-1, logits.size(-1)), labels[:, 1:].contiguous().view(-1))

        out = {"logits": logits, "loss": loss}
        if return_hidden_states:
            out["hidden_states"] = hidden_states
        if return_final_hidden:
            out["final_hidden"] = x
        return out


# -----------------------------------------------------------------------------
# Distillation losses
# -----------------------------------------------------------------------------


def distill_logits_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    reduction: str = "batchmean",
) -> torch.Tensor:
    """KL(teacher || student) on softened logits."""
    s = F.log_softmax(student_logits / temperature, dim=-1)
    t = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(s, t, reduction=reduction) * (temperature ** 2)


def distill_hidden_mse(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
) -> torch.Tensor:
    """Simple hidden-state regression. Shapes must match."""
    return F.mse_loss(student_hidden, teacher_hidden)


def layer_map(num_teacher_layers: int, num_student_layers: int) -> List[int]:
    """Map student layers to teacher layers by uniform spacing."""
    if num_student_layers <= 1:
        return [num_teacher_layers - 1]
    return [round(i * (num_teacher_layers - 1) / (num_student_layers - 1)) for i in range(num_student_layers)]


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_hidden: Optional[Sequence[torch.Tensor]] = None,
    teacher_hidden: Optional[Sequence[torch.Tensor]] = None,
    alpha_ce: float = 1.0,
    alpha_kl: float = 1.0,
    alpha_hidden: float = 0.5,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Convenience multi-term distillation loss.

    - student_logits, teacher_logits: [B, T, V]
    - student_hidden, teacher_hidden: sequences of [B, T, D] states
    """
    loss = student_logits.new_zeros(())

    # KL distillation over next-token distribution
    loss = loss + alpha_kl * distill_logits_kl(student_logits, teacher_logits, temperature=temperature)

    # Optional hidden-state matching. When dimensions differ, caller should project first.
    if student_hidden is not None and teacher_hidden is not None:
        assert len(student_hidden) == len(teacher_hidden), "hidden state sequences must have the same length after mapping"
        h_loss = 0.0
        for s_h, t_h in zip(student_hidden, teacher_hidden):
            h_loss = h_loss + distill_hidden_mse(s_h, t_h)
        loss = loss + alpha_hidden * (h_loss / max(1, len(student_hidden)))

    return loss


# -----------------------------------------------------------------------------
# Optional utilities
# -----------------------------------------------------------------------------


def freeze_module(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_module(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = True


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    cfg = StudentConfig()
    model = StudentCausalLM(cfg)
    print(model)
    print("parameters:", count_parameters(model))
