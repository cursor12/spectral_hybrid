"""
Clean student model.

Goal:
- small Llama-like causal LM
- compatible with Llama-2 tokenizer / vocab
- simple, stable architecture

Default (layer_types=None): every layer is GQA attention + RMSNorm + SwiGLU MLP
with RoPE (theta=10000; geometric spectrum).

Experimental opt-in layer types via StudentConfig.layer_types:
- "spectral": SpectralGLUv3 (frequency-domain mixing; low-pass init via
  spectral_lowpass_init_v3, tau=StudentConfig.spectral_tau)
- "conv": CausalConvGLU (depthwise causal conv, kernel_size=4)

Default target setup:
- 8 layers
- hidden_size=768
- vocab_size=32000
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cp_head import CopyPasteHead, copy_target_prob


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
    rope_spectrum: str = "geometric"
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    initializer_range: float = 0.02
    dtype: torch.dtype = torch.bfloat16
    # Optional: mix layer types to preserve the useful conv/spectral inductive bias.
    # Supported: "attention", "spectral", "conv"
    layer_types: Optional[Sequence[str]] = None
    # Tau pro defaultni low-pass init spektralnich bloku (spectral_lowpass_init_v3).
    # Skalar = stejny tau pro vsechny spectral vrstvy; sekvence o delce
    # num_hidden_layers = per-layer hodnoty (pro nespectral vrstvy se ignoruje);
    # sekvence o delce poctu spectral vrstev = per-spectral poradi (napr. "8,12"
    # pri dvou spectral vrstvach).
    spectral_tau: Union[float, Sequence[float]] = 8.0
    # CPLM: <copy> token = rozsireny vocab V+1 (posledni sloupec), copy hlava pointeruje na pozice.
    use_copy_paste: bool = False
    copy_head_dim: Optional[int] = None

    def _num_spectral(self) -> int:
        if self.layer_types is None:
            return 0
        return sum(1 for lt in self.layer_types if lt == "spectral")

    def __post_init__(self):
        st = self.spectral_tau
        if isinstance(st, str):
            raise ValueError(f"spectral_tau must be a number or sequence of numbers, got string {st!r}")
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
                f"spectral_tau sequence length must be 1, num_hidden_layers ({self.num_hidden_layers})"
                + (f" or num spectral ({n_spec})" if n_spec > 0 else "")
                + f", got {len(seq)}"
            )
        for v in seq:
            if float(v) <= 0:
                raise ValueError(f"spectral_tau values must be > 0, got {st!r}")

    def spectral_tau_for_layer(self, layer_idx: int) -> float:
        """Vrat tau_init pro vrstvu layer_idx (skalar = broadcast; kratka forma v poradi spectral vrstev)."""
        st = self.spectral_tau
        if isinstance(st, (int, float)):
            return float(st)
        seq = list(st)
        if len(seq) == 1:
            return float(seq[0])
        if len(seq) == self.num_hidden_layers:
            return float(seq[layer_idx])
        # kratka forma: len == num_spectral (a != num_hidden_layers)
        lt = list(self.layer_types) if self.layer_types is not None else ["attention"] * self.num_hidden_layers
        spec_idx = sum(1 for j in range(layer_idx + 1) if lt[j] == "spectral") - 1
        return float(seq[spec_idx])

    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_attention_heads == 0, "hidden_size must be divisible by num_attention_heads"
        head_dim = self.hidden_size // self.num_attention_heads
        assert head_dim % 2 == 0, f"head_dim must be even for RoPE, got head_dim={head_dim} (hidden_size={self.hidden_size}, num_attention_heads={self.num_attention_heads})"
        return head_dim


@dataclass
class CausalLMOutput:
    """Output kompatibilni s HF (CausalLMOutput) i se starym dict API.

    Podporuje oba zpusoby:
      out = model(ids)["logits"]  # stare dict API (inference.py, train_ce_phase2.py)
      out = model(ids).logits     # HF Trainer / generate
      out.loss / out["loss"]      # v obou pripadech
    """

    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    hidden_states: Optional[Sequence[torch.Tensor]] = None
    final_hidden: Optional[torch.Tensor] = None

    def __getitem__(self, name: str) -> Any:
        if name == "logits":
            return self.logits
        if name == "loss":
            return self.loss
        if name == "hidden_states":
            return self.hidden_states
        if name == "final_hidden":
            return self.final_hidden
        if name == "past_key_values":  # HF-ly kompatibilita, KV-cache neni implementovan
            return None
        raise KeyError(name)

    def get(self, name: str, default: Any = None) -> Any:
        try:
            return self[name]
        except KeyError:
            return default

    def __contains__(self, name: str) -> bool:
        return name in ("logits", "loss", "hidden_states", "final_hidden", "past_key_values")

    def keys(self):
        out = ["logits", "loss"]
        if self.hidden_states is not None:
            out.append("hidden_states")
        if self.final_hidden is not None:
            out.append("final_hidden")
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {k: self[k] for k in self.keys()}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def compute_inv_freq(head_dim: int, theta_base: float = 10000.0, spectrum: str = "geometric") -> torch.Tensor:
    assert head_dim % 2 == 0, f"head_dim must be even for RoPE, got head_dim={head_dim}"
    if spectrum != "geometric":
        raise ValueError(f"only 'geometric' RoPE spectrum is supported, got spectrum={spectrum!r}")
    n_freq = head_dim // 2
    i = torch.arange(0, head_dim, 2, dtype=torch.float32)[:n_freq]
    return 1.0 / (theta_base ** (i / head_dim))


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    return (x * cos) + (_rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 2048, theta: float = 10000.0, spectrum: str = "geometric"):
        super().__init__()
        inv_freq = compute_inv_freq(dim, theta, spectrum)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        position_ids: Optional[torch.Tensor] = None,
    ):
        assert seq_len <= self.max_position_embeddings, (
            f"seq_len={seq_len} exceeds max_position_embeddings={self.max_position_embeddings}; "
            "RoPE by extrapoloval mimo trenovanou delku a potichu degradoval. "
            "Zkrat sekvenci, resp. zvys max_position_embeddings."
        )
        if position_ids is not None and position_ids.numel() > 0:
            max_pos = int(position_ids.max().item())
            assert max_pos < self.max_position_embeddings, (
                f"max(position_ids)={max_pos} >= max_position_embeddings={self.max_position_embeddings}; "
                "RoPE by extrapoloval mimo trenovanou delku a potichu degradoval."
            )
        if position_ids is None:
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            cos = emb.cos()[None, None, :, :].to(dtype)
            sin = emb.sin()[None, None, :, :].to(dtype)
            return cos, sin
        # position_ids: [T] nebo [B, T] (napr. pri left-paddingu kazdy riadek jinak)
        pos = position_ids.to(device=device, dtype=torch.float32)
        if pos.dim() == 1:
            freqs = torch.einsum("i,j->ij", pos, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos()[None, None, :, :].to(dtype), emb.sin()[None, None, :, :].to(dtype)
        if pos.dim() == 2:
            # [B, T] -> [B, T, D] -> [B, 1, T, D], pripadne per-batch RoPE
            freqs = torch.einsum("bt,j->btj", pos, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)  # [B, T, D]
            return emb.cos()[:, None, :, :].to(dtype), emb.sin()[:, None, :, :].to(dtype)
        raise ValueError(f"position_ids must be 1D or 2D, got shape={tuple(position_ids.shape)}")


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

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if attention_mask is None:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            # attention_mask: [B, T] (HF) s 1=valid, 0=pad. Sloucime causal + pad masku.
            # SDPA neumoznuje soucasne is_causal=True a attn_mask, proto plny float mask.
            am = attention_mask.to(device=x.device)
            if am.dim() == 1:  # [T] -> sdilena pro cely batch
                am = am.unsqueeze(0).expand(bsz, seq_len)
            elif am.dim() == 3 and am.shape[1] == 1:  # [B, 1, T]
                am = am[:, 0, :]
            if am.shape != (bsz, seq_len):
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} incompatible s input {bsz}x{seq_len}"
                )
            causal = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1
            )  # True = budoucnost -> zakazat
            key_pad = (am == 0)[:, None, None, :]  # [B, 1, 1, T]
            disallow = causal[None, None, :, :] | key_pad  # [B, 1, T, T]
            # -1e4 misto -inf, aby radky pad-query nedavly NaN (fce izolovane na pad-pozicich)
            attn_mask = torch.where(
                disallow,
                torch.full((), -1e4, dtype=x.dtype, device=x.device),
                torch.zeros((), dtype=x.dtype, device=x.device),
            )
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=True
            )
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

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.attn_norm(x)
        if self.layer_type == "attention":
            mix_out = self.mix(h, cos, sin, attention_mask=attention_mask)
        else:
            # conv/spectral jsou kauzalni konvoluce bez masky - pad-drzba je resena
            # nulovanim pad-hidden-states v StudentCausalLM, proto se maska neprepocitava.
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
        out_vocab = cfg.vocab_size + int(bool(cfg.use_copy_paste))
        self.lm_head = nn.Linear(cfg.hidden_size, out_vocab, bias=False, dtype=cfg.dtype)
        self.cp_head = (
            CopyPasteHead(cfg.hidden_size, head_dim=cfg.copy_head_dim, dtype=cfg.dtype)
            if cfg.use_copy_paste else None
        )
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_spectrum)

        if cfg.tie_word_embeddings:
            if cfg.use_copy_paste:
                raise ValueError("tie_word_embeddings with use_copy_paste is unsupported (<copy> is output-only, no input embedding)")
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)

        # Defaultni low-pass init spektralnich bloku, aby model byl pouzitelny
        # samostatne bez volajici-strany (drive bylo nutne rucne volat
        # spectral_lowpass_init_v3, jinak kernel degradoval na deltu).
        # spectral_tau je bud skalar, nebo per-layer sekvence (viz StudentConfig).
        for i, blk in enumerate(self.blocks):
            if getattr(blk, "layer_type", None) == "spectral":
                spectral_lowpass_init_v3(blk.mix, tau=cfg.spectral_tau_for_layer(i))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)

    # Znamenateli pro HF Trainer / generate, ktere predavaji **kwargs do forwardu
    # a nejsou pro tento model relevantni (chybi KV-cache). Ticho OK, zbytek waarschne.
    _HF_IGNORED_KWARGS = frozenset(
        {
            "num_items_in_batch",
            "use_cache",
            "past_key_values",
            "cache_position",
            "cache_kwargs",
            "is_causal",
            "output_attentions",
            "slice_indices",
        }
    )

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
        """HF-kompatibilni forward.

        Dulezita konvence pro ``labels`` (vs. ``train_ce_phase2.py``):

        - ``labels`` zde = HF-styl: STEJNEHO tvaru jako ``input_ids``, pad se znacuje
          ``-100``. Model si interne posune: ``loss = CE(logits[:,:-1], labels[:,1:])``.
        - V ``train_ce_phase2.py`` se naopak ``sample_batch`` vraci predposunute
          ``y = src[s+1:...]`` a loss se pocita MIMO modelu:
          ``CE(logits.reshape(-1,V), y.reshape(-1))`` bez shiftu.
        - Do ``student(..., labels=...)`` tedy NEpatrij predposunute cile - vznikne
          dvojity shift. Preposunute cile pouzivej jen pro externi CE jako dnes.

        Args:
            input_ids: ``[B, T]`` long.
            attention_mask: ``[B, T]`` 1=valid, 0=pad (HF). ``None`` = bez paddingu,
                tj. irelevantni pro packovane toky. Resi se v attention + nulovani
                pad-hidden-states, aby pad neprotekl pres conv/spectral.
            position_ids: ``[T]`` nebo ``[B, T]``, pre-RoPE pozice (left-padding).
            labels: HF-styl, pre-shift, ``-100`` = ignore.
            num_logits_to_keep: pokud zadano, vraci jen poslednich N logitu
                (s ``labels`` se loss pocita z plnych logitu, oriznuti je az pro return).

        Vraci ``CausalLMOutput`` (podporuje ``.logits``/``.loss`` i ``["logits"]``).
        """
        # --- HF aliasy / ignorovane kwargs (Trainer / generate) -------------------
        if "logits_to_keep" in kwargs and num_logits_to_keep is None:
            num_logits_to_keep = kwargs.pop("logits_to_keep")
        if "output_hidden_states" in kwargs:
            return_hidden_states = return_hidden_states or bool(kwargs.pop("output_hidden_states"))
        # num_items_in_batch z novych Traineru: loss = sum_CE / num_items ( viz nize )
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        for k in list(kwargs):
            if k in self._HF_IGNORED_KWARGS:
                kwargs.pop(k)
        if kwargs:
            warnings.warn(
                f"StudentCausalLM.forward: ignoruji nezname kwargs: {sorted(kwargs)}",
                stacklevel=2,
            )

        if input_ids is None:
            raise ValueError(
                "StudentCausalLM.forward pozaduje input_ids; KV-cache/generace "
                "bez input_ids neni implementovana."
            )
        if labels is not None and input_ids.shape[1] < 2:
            raise ValueError(
                f"cross-entropy loss vyzaduje seq_len >= 2, got seq_len={input_ids.shape[1]}; "
                "logits[:, :-1] vs labels[:, 1:] by byla prazdna -> NaN loss"
            )

        x = self.embed_tokens(input_ids)
        # Normalizuj masku pro nulovani pad-hidden-states (rozmer [B, T])
        pad_mask_2d: Optional[torch.Tensor] = None
        if attention_mask is not None:
            am = attention_mask.to(device=x.device)
            if am.dim() == 1:
                am = am.unsqueeze(0).expand(x.shape[0], x.shape[1])
            elif am.dim() == 3 and am.shape[1] == 1:
                am = am[:, 0, :]
            if am.shape != (x.shape[0], x.shape[1]):
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} incompatible s input {tuple(input_ids.shape)}"
                )
            pad_mask_2d = am
            x = x * am.unsqueeze(-1).to(dtype=x.dtype)

        cos, sin = self.rotary(x.shape[1], x.device, x.dtype, position_ids=position_ids)

        hidden_states: list[torch.Tensor] | None = [] if return_hidden_states else None
        for blk in self.blocks:
            x = blk(x, cos, sin, attention_mask=attention_mask)
            if pad_mask_2d is not None:
                x = x * pad_mask_2d.unsqueeze(-1).to(dtype=x.dtype)
            if return_hidden_states:
                hidden_states.append(x)

        x_final = self.final_norm(x)

        # Logits: pro loss potrebujeme plne, pro return muzeme oriznout.
        # S CP hlavou ma logits_full sirku V+1 (posledni sloupec = <copy>).
        if labels is not None:
            logits_full = self.lm_head(x_final)
            if self.cp_head is not None:
                h_shift = x_final[:, :-1]
                in_shift = input_ids[:, :-1]
                logits_shift = logits_full[:, :-1]
                tgt = labels[:, 1:]
                kpm = None
                if pad_mask_2d is not None:
                    kpm = (pad_mask_2d[:, :-1] == 0).to(device=x.device)
                p_target, _, _ = copy_target_prob(
                    h_shift, in_shift, tgt, logits_shift, self.cp_head, key_padding_mask=kpm
                )
                valid = tgt != -100
                if valid.sum() == 0:
                    loss = (p_target * 0.0).sum() * 0.0
                else:
                    nll = -torch.log(p_target)[valid]
                    if num_items_in_batch is not None and float(num_items_in_batch) > 0:
                        loss = nll.sum() / float(num_items_in_batch)
                    else:
                        loss = nll.mean()
            else:
                log_cs = logits_full[:, :-1].contiguous().view(-1, logits_full.size(-1))
                tgt = labels[:, 1:].contiguous().view(-1)
                if num_items_in_batch is not None and float(num_items_in_batch) > 0:
                    loss = F.cross_entropy(log_cs, tgt, reduction="sum") / float(num_items_in_batch)
                else:
                    loss = F.cross_entropy(log_cs, tgt)
            if num_logits_to_keep is not None and num_logits_to_keep != 0 and num_logits_to_keep != x_final.shape[1]:
                logits = logits_full[:, -int(num_logits_to_keep) :]
            else:
                logits = logits_full
        else:
            loss = None
            if num_logits_to_keep is not None and num_logits_to_keep != 0:
                logits = self.lm_head(x_final[:, -int(num_logits_to_keep) :])
            else:
                logits = self.lm_head(x_final)

        return CausalLMOutput(
            logits=logits,
            loss=loss,
            hidden_states=hidden_states,
            final_hidden=x_final if return_final_hidden else None,
        )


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
