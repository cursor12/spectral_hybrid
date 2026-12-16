"""Sequential 4-Test A/B Suite on `UnifiedV41StudentLM` (`step 30 000` checkpoint).

Runs 4 controlled experiments sequentially from `checkpoints_unified_v4_1/best_step_00030000_cont_4.6042_val_3.4321.pt`:
  - TEST 1: Direct `256d` orthogonal `z_ent` entity addressing into `L6/L7` `DiscreteSiTU` gates
  - TEST 2: Digit-weighted loss (`3.0x`) + AdamW magnitude-aware variants (`Partial-RMS v^0.35`, `1.5x digit step boost`)
  - TEST 3: Input stopword corruption in `x` (`0%` vs `1%` vs `3%` vs `5%` batches, `y` untouched)
  - TEST 4: GPM gradient projection ONLY on the `16%` smooth core (vs unconstrained vs frozen core)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V41 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V41))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from cp_head_fixed import copy_target_logprob_fixed, cplm_loss_fixed
from fact_values import load_ngrams
from learning_metrics import fact_mask
from model_sparse_cplm import CausalEntityRotary, CausalLMOutput, RMSNorm
from model_unified_v4_1 import (
    UnifiedV41Config,
    UnifiedV41StudentLM,
    core_ring_discrete_situ,
)
from train_ce_phase2 import load_token_streams, sample_batch, set_seed
from train_unified_v4_1 import (
    build_diag_ids,
    build_groups,
    build_stopword_mask,
    evaluate_dclm,
)

DCLM = "/home/opencode/workspace/clean_dataset/dclm1b_vital_pretrain.npz"
FACTS_NPZ = "/home/opencode/workspace/sampler/clean_articles_fact_blocks_dclm.npz"
FACT_VALUES = str(V41 / "fact_values.txt")
DEFAULT_CKPT = "checkpoints_unified_v4_1/best_step_00030000_cont_4.6042_val_3.4321.pt"


def load_base_v41(ckpt_path: str, device: str) -> UnifiedV41StudentLM:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = UnifiedV41Config(**ck["unified_v4_1_config"])
    cfg.dtype = torch.bfloat16 if device != "cpu" else torch.float32
    model = UnifiedV41StudentLM(cfg).to(device)
    model.load_state_dict(ck["student_state"])
    return model


def build_digit_mask(tok, vocab_size: int = 32000, device: str = "cuda") -> torch.Tensor:
    mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    for d in "0123456789":
        tid = tok.encode(f"1{d}", add_special_tokens=False)[-1]
        mask[tid] = True
    return mask


@torch.no_grad()
def compute_causal_z_ent(rotary: CausalEntityRotary, ids: torch.Tensor) -> torch.Tensor:
    """Computes exact causal `[B, T, 256]` orthogonal entity EMA without mutating `model_sparse_cplm.py`."""
    bsz, seq_len = ids.shape
    dev = ids.device
    ent = rotary._detect_entities(ids)
    emb = F.embedding(ids.clamp(0, rotary.vocab_size - 1), rotary._embedding[0].detach().float())
    if not bool(ent.any()):
        return emb.new_zeros(bsz, seq_len, emb.shape[-1])

    is_eos = ids == 2
    eos_prev = F.pad(is_eos[:, :-1], (1, 0), value=False)
    C = rotary.chunk_size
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
    no_reset = (doc_c == 0).float()

    ent_cnt = torch.cumsum(ent_c.long(), dim=-1)
    k_local = (ent_cnt.unsqueeze(-1) - ent_cnt.unsqueeze(-2)).clamp_(0, C)
    valid_c = rotary.tril_c & same_doc_c & ent_c.unsqueeze(-2)
    w_local = torch.where(valid_c, rotary.pow_table[k_local], torch.zeros((), device=dev))

    num_c = torch.matmul(w_local, emb_c)
    den_c = w_local.sum(dim=-1, keepdim=True)
    decay_start = rotary.pow_table[ent_cnt] * no_reset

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
    has_ent = (den.squeeze(-1) > 0).float().unsqueeze(-1)
    return (num / den.clamp_min(1e-8)) * has_ent


@torch.no_grad()
def eval_suite(model, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, device: str) -> dict[str, float]:
    model.eval()
    vd = evaluate_dclm(model, dclm_val, ngrams, stop_mask, 16, 16, 256, device)
    vf = evaluate_dclm(model, facts_val, ngrams, None, 16, 16, 256, device)

    # Digit-only CE on facts_val
    rng = np.random.RandomState(42)
    max_s = max(1, (len(facts_val) - 1) // (16 * 256))
    d_nll = 0.0
    d_cnt = 0
    for pos in rng.permutation(max_s)[:12].tolist():
        x, y = sample_batch(facts_val, 16, 256, pos, device, seed_base=42)
        out = model(x, return_final_hidden=True)
        lp, _, _ = copy_target_logprob_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
        dm = digit_mask[y]
        d_nll += float((-lp)[dm].sum())
        d_cnt += int(dm.sum())

    def eval_margins(pairs_list) -> float:
        ms = []
        for p1, p2, t1, t2 in pairs_list:
            lg1 = model(torch.tensor([p1], device=device), logits_last_only=True)["logits"][0, -1].float()
            lg2 = model(torch.tensor([p2], device=device), logits_last_only=True)["logits"][0, -1].float()
            ms.extend([float(lg1[t1] - lg1[t2]), float(lg2[t2] - lg2[t1])])
        return sum(ms) / max(1, len(ms))

    # Year probes mean logit (WW2->45, Ein->79, Moon->69)
    yr_lgs = []
    for name, p_ids, t_id in diag_ids["fact_probes"]:
        if name.startswith(("WW2", "Ein", "Moon")):
            lg = model(torch.tensor([p_ids], device=device), logits_last_only=True)["logits"][0, -1].float()
            yr_lgs.append(float(lg[t_id]))

    # L6/L7 DiscreteSiTU ring Jaccard overlap between Einstein & Curie at "...born in 18"
    i1 = torch.tensor([tok.encode("Albert Einstein was born in 18", add_special_tokens=False)], device=device)
    i2 = torch.tensor([tok.encode("Marie Curie was born in 18", add_special_tokens=False)], device=device)
    base = model.inner if hasattr(model, "inner") else model
    z1 = compute_causal_z_ent(base.rotary, i1) if hasattr(model, "use_z_ent") else None
    z2 = compute_causal_z_ent(base.rotary, i2) if hasattr(model, "use_z_ent") else None
    base.rotary.set_input(i1); c1, s1 = base.rotary(i1.shape[1], device, base.cfg.dtype)
    base.rotary.set_input(i2); c2, s2 = base.rotary(i2.shape[1], device, base.cfg.dtype)
    x1, x2 = base.embed_tokens(i1), base.embed_tokens(i2)
    jaccs = []
    for li, blk in enumerate(base.blocks):
        m1 = blk.mix(blk.attn_norm(x1), c1, s1) if blk.layer_type == "attention" else blk.mix(blk.attn_norm(x1))
        m2 = blk.mix(blk.attn_norm(x2), c2, s2) if blk.layer_type == "attention" else blk.mix(blk.attn_norm(x2))
        x1, x2 = x1 + m1, x2 + m2
        n1, n2 = blk.ffn_norm(x1), blk.ffn_norm(x2)
        if hasattr(blk.mlp, "compute_gate_with_ent") and z1 is not None:
            d1 = blk.mlp.compute_gate_with_ent(n1, m1, z1)
            d2 = blk.mlp.compute_gate_with_ent(n2, m2, z2)
        else:
            d1 = blk.mlp.compute_gate(n1, m1)
            d2 = blk.mlp.compute_gate(n2, m2)
        if li in (6, 7):
            ck_k = blk.mlp.core_k
            a1 = d1[0, -1, ck_k:] != 0
            a2 = d2[0, -1, ck_k:] != 0
            jaccs.append(float((a1 & a2).sum()) / max(1, int((a1 | a2).sum())))
        x1 = x1 + blk.mlp.fc3(d1 * blk.mlp.fc2(n1))
        x2 = x2 + blk.mlp.fc3(d2 * blk.mlp.fc2(n2))

    # Broken/stopword-dropped prompt robustness NLL (Test 3)
    broken_prompts = [
        ("Capital city France is", " Paris"),
        ("Capital city Germany is", " Berlin"),
        ("Albert Einstein born in", " Germany"),
        ("World War II ended in 194", "5"),
        ("Paris capital city of", " France"),
        ("Neil Armstrong walked Moon in 196", "9"),
    ]
    b_nlls = []
    for pr, ans in broken_prompts:
        p_ids = tok.encode(pr, add_special_tokens=False)
        t_id = tok.encode(pr + ans, add_special_tokens=False)[len(p_ids)]
        lg = model(torch.tensor([p_ids], device=device), logits_last_only=True)["logits"][0, -1, :32000].float()
        b_nlls.append(float(-F.log_softmax(lg, dim=-1)[t_id]))

    model.train()
    return {
        "content_ce": vd["content_ce"],
        "cplm_ce": vd["cplm_ce"],
        "facts_val": vf["cplm_fact"],
        "digit_ce": d_nll / max(1, d_cnt),
        "bind_1s": eval_margins(diag_ids["bind_pairs"]),
        "coh_2s": eval_margins(diag_ids["coh_pairs"]),
        "yr_lg": sum(yr_lgs) / max(1, len(yr_lgs)),
        "ein_cur_jacc": sum(jaccs) / max(1, len(jaccs)),
        "broken_nll": sum(b_nlls) / max(1, len(b_nlls)),
    }


# =============================================================================
# TEST 1: Direct 256d Orthogonal `z_ent` Addressing into L6/L7 DiscreteSiTU
# =============================================================================


class EntityAddressedMLPV41(nn.Module):
    """Wraps `CoreRingSparseMLPV41` adding `ent_scale * ent_norm(ent_proj(z_ent))` into gate `u`."""

    def __init__(self, inner_mlp, ent_dim: int = 256, init_scale: float = 0.35):
        super().__init__()
        self.inner = inner_mlp
        self.core_k = inner_mlp.core_k
        self.fc1 = inner_mlp.fc1
        self.fc2 = inner_mlp.fc2
        self.fc3 = inner_mlp.fc3
        self.ent_proj = nn.Linear(ent_dim, inner_mlp.hidden_size, bias=False, dtype=inner_mlp.fc1.weight.dtype)
        self.ent_norm = RMSNorm(inner_mlp.hidden_size, eps=1e-5)
        self.ent_scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        with torch.no_grad():
            w = torch.empty(inner_mlp.hidden_size, ent_dim, dtype=torch.float32)
            nn.init.orthogonal_(w)
            self.ent_proj.weight.copy_(w.to(self.ent_proj.weight.dtype))

    def compute_gate_with_ent(self, h_local: torch.Tensor, mix_out: torch.Tensor, z_ent: torch.Tensor) -> torch.Tensor:
        m = self.inner
        raw_u = h_local + m.ctx_norm(mix_out)
        if self.training:
            with torch.no_grad():
                m.u_ema.mul_(0.98).add_(raw_u.detach().float().mean(dim=(0, 1)) * 0.02)
        u_base = raw_u - m.u_ema.to(raw_u.dtype)
        e_vec = self.ent_norm(self.ent_proj(z_ent.to(raw_u.dtype))) * self.ent_scale.to(raw_u.dtype)
        u = F.normalize(u_base + e_vec, dim=-1)
        w1 = F.normalize(m.fc1.weight, dim=-1)
        pre = F.linear(u, w1) * m.pre_scale
        d = core_ring_discrete_situ(pre, m.beta, m.zero_threshold.to(pre.dtype), m.core_k)
        if self.training:
            with torch.no_grad():
                fired = d[..., m.core_k :] != 0
                m.last_ring_frac = float(fired.float().mean())
                m.last_ring_rate = fired.float().mean(dim=(0, 1))
        return d

    def forward_with_ent(self, h_local: torch.Tensor, mix_out: torch.Tensor, z_ent: torch.Tensor) -> torch.Tensor:
        d = self.compute_gate_with_ent(h_local, mix_out, z_ent)
        return self.inner.fc3(d * self.inner.fc2(h_local))

    @torch.no_grad()
    def post_step(self) -> None:
        self.inner.post_step()
        self.ent_scale.clamp_(0.0, 2.0)


class EntityAddressedModel(nn.Module):
    use_z_ent = True

    def __init__(self, inner: UnifiedV41StudentLM, init_scale: float = 0.35):
        super().__init__()
        self.inner = inner
        self.cfg = inner.cfg
        self.cp_head = inner.cp_head
        self.lm_head = inner.lm_head
        self.rotary = inner.rotary
        for li in (6, 7):
            inner.blocks[li].mlp = EntityAddressedMLPV41(inner.blocks[li].mlp, ent_dim=inner.cfg.id_dim, init_scale=init_scale).to(inner.lm_head.weight.device)

    @torch.no_grad()
    def post_step(self) -> None:
        self.inner.post_step()

    def forward(self, input_ids: torch.Tensor, return_final_hidden: bool = False, logits_last_only: bool = False, **kwargs):
        m = self.inner
        m.rotary.set_input(input_ids)
        z_ent = compute_causal_z_ent(m.rotary, input_ids)
        x = m.embed_tokens(input_ids)
        cos, sin = m.rotary(x.shape[1], x.device, x.dtype)
        attn_acc = None
        for blk in m.blocks:
            h = blk.attn_norm(x)
            mix_out = blk.mix(h, cos, sin) if blk.layer_type == "attention" else blk.mix(h)
            x = x + mix_out
            if hasattr(blk.mlp, "forward_with_ent"):
                x = x + blk.mlp.forward_with_ent(blk.ffn_norm(x), mix_out, z_ent)
            else:
                x = x + blk.mlp(blk.ffn_norm(x), mix_out)
            if m.attn_highway_norm is not None and blk.layer_type == "attention":
                attn_acc = mix_out if attn_acc is None else (attn_acc + mix_out)
        if m.attn_highway_norm is not None and attn_acc is not None:
            x = x + m.attn_highway_norm(attn_acc) * m.attn_highway_scale.to(x.dtype)
        logits = m.lm_head(x[:, -1:]) if logits_last_only else m.lm_head(x)
        return CausalLMOutput(logits=logits, loss=None, final_hidden=x if return_final_hidden else None, cp_hidden=x if return_final_hidden else None)


def run_test1(ckpt: str, adapt_steps: int, intf_steps: int, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev: str):
    print("\n================ TEST 1: Direct 256d z_ent Addressing in L6/L7 DiscreteSiTU ================", flush=True)
    for tag, use_ent, init_s in [("1A_ctrl_v41", False, 0.0), ("1B_zent_s035", True, 0.35), ("1C_zent_s070", True, 0.70)]:
        set_seed(42)
        t0 = time.time()
        model = load_base_v41(ckpt, dev)
        if use_ent:
            model = EntityAddressedModel(model, init_scale=init_s).to(dev)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(build_groups(model, 1e-4, 0.01), betas=(0.9, 0.95))

        # Adapt on 95% DCLM + 5% Facts
        for step in range(1, adapt_steps + 1):
            if step % 20 == 0:
                x, y = sample_batch(facts_tr, 16, 256, 500 + (step // 20), dev, seed_base=11)
            else:
                x, y = sample_batch(dclm_tr, 16, 256, 60000 + step, dev, seed_base=42)
            out = model(x, return_final_hidden=True)
            loss = cplm_loss_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); model.post_step()

        m0 = eval_suite(model, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, dev)
        es = f" ent_s={float(model.inner.blocks[6].mlp.ent_scale):.2f}/{float(model.inner.blocks[7].mlp.ent_scale):.2f}" if use_ent else ""
        print(
            f"[T1 {tag:<13} ADAPT] content={m0['content_ce']:.4f} facts={m0['facts_val']:.4f} dig={m0['digit_ce']:.4f} | "
            f"bind={m0['bind_1s']:+.2f} coh={m0['coh_2s']:+.2f} EinCur_jacc={m0['ein_cur_jacc']:.3f}{es}",
            flush=True,
        )

        # Bidirectional +FACTS -> +DCLM
        opt_f = torch.optim.AdamW(build_groups(model, 8e-5, 0.01), betas=(0.9, 0.95))
        for step in range(1, intf_steps + 1):
            x, y = sample_batch(facts_tr, 16, 256, 900 + step, dev, seed_base=77)
            out = model(x, return_final_hidden=True)
            loss = cplm_loss_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
            opt_f.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt_f.step(); model.post_step()
        m1 = eval_suite(model, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, dev)

        for step in range(1, intf_steps + 1):
            x, y = sample_batch(dclm_tr, 16, 256, 70000 + step, dev, seed_base=99)
            out = model(x, return_final_hidden=True)
            loss = cplm_loss_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
            opt_f.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt_f.step(); model.post_step()
        m2 = eval_suite(model, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, dev)
        gain = m0["facts_val"] - m1["facts_val"]
        ret = 100.0 * (m0["facts_val"] - m2["facts_val"]) / max(1e-6, gain) if gain > 0 else 0.0
        print(
            f"[T1 {tag:<13} INTF ] +FACTS(d_cont={m1['content_ce']-m0['content_ce']:+.4f}, d_fact={-gain:+.4f}) | "
            f"+DCLM(d_cont={m2['content_ce']-m0['content_ce']:+.4f}, retained={ret:4.1f}%, net_d_fact={m2['facts_val']-m0['facts_val']:+.4f}) dt={time.time()-t0:.0f}s",
            flush=True,
        )
        del model, opt, opt_f
        torch.cuda.empty_cache()


# =============================================================================
# TEST 2: Digit-Weighted Loss + Safe Magnitude-Aware AdamW Variants
# =============================================================================


class PartialRMSAdamW(torch.optim.Optimizer):
    """Scale-matched Partial-RMS AdamW (`p = 0.35`): keeps AdamW stability while respecting |g|^(1 - 2p)."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, rms_power=0.35):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, rms_power=rms_power)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            p_pow = group["rms_power"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)
                state["step"] += 1
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - beta1 ** state["step"]
                bc2 = 1.0 - beta2 ** state["step"]
                m_hat = m / bc1
                v_hat = v / bc2
                # Match global RMS scale to standard AdamW (p=0.5) while keeping relative |g|^(1-2p) sensitivity!
                v_ref = v_hat.mean().clamp_min(1e-12)
                denom = v_hat.pow(p_pow) * v_ref.pow(0.5 - p_pow) + eps
                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_((-lr * (m_hat / denom)).to(p.dtype))


def weighted_cplm_loss(final_hidden, x, y, logits, cp_head, digit_mask, digit_weight: float) -> torch.Tensor:
    lp, _, _ = copy_target_logprob_fixed(final_hidden, x, y, logits, cp_head)
    nll = -lp
    if digit_weight == 1.0:
        return nll.mean()
    w = torch.where(digit_mask[y], torch.full_like(nll, digit_weight), torch.ones_like(nll))
    return (nll * w).sum() / w.sum().clamp_min(1.0)


def run_test2(ckpt: str, steps: int, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev: str):
    print("\n================ TEST 2: Digit-Weighted Loss (3x) + Safe AdamW Variants ================", flush=True)
    digit_ids = torch.nonzero(digit_mask, as_tuple=False).squeeze(-1)

    for tag, d_w, opt_kind in [
        ("2A_adamw_w1", 1.0, "adamw"),
        ("2B_adamw_w3", 3.0, "adamw"),
        ("2C_prms035_w3", 3.0, "prms"),
        ("2D_boost15_w3", 3.0, "boost"),
    ]:
        set_seed(42)
        t0 = time.time()
        model = load_base_v41(ckpt, dev)
        trainable = [p for p in model.parameters() if p.requires_grad]
        groups = build_groups(model, 1e-4, 0.01)
        if opt_kind == "prms":
            opt = PartialRMSAdamW(groups, betas=(0.9, 0.95), rms_power=0.35)
        else:
            opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

        for step in range(1, steps + 1):
            # 10% facts + 90% DCLM so digit signal is clear
            if step % 10 == 0:
                x, y = sample_batch(facts_tr, 16, 256, 200 + (step // 10), dev, seed_base=22)
            else:
                x, y = sample_batch(dclm_tr, 16, 256, 80000 + step, dev, seed_base=42)

            if opt_kind == "boost":
                prev_head_dig = model.lm_head.weight.data[digit_ids].clone()
                prev_l7_fc3 = model.blocks[7].mlp.fc3.weight.data.clone()

            out = model(x, return_final_hidden=True)
            loss = weighted_cplm_loss(out["final_hidden"], x, y, out["logits"], model.cp_head, digit_mask, d_w)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step()

            if opt_kind == "boost":
                # Safely boost the final AdamW step by +50% ONLY on digit rows of lm_head & digit-active L7 fc3 cols
                with torch.no_grad():
                    delta_h = model.lm_head.weight.data[digit_ids] - prev_head_dig
                    model.lm_head.weight.data[digit_ids] = prev_head_dig + 1.5 * delta_h
                    # Boost L7 ring neurons whose gradient was non-zero on digit batches
                    if bool(digit_mask[y].any()):
                        delta_fc3 = model.blocks[7].mlp.fc3.weight.data[:, model.blocks[7].mlp.core_k :] - prev_l7_fc3[:, model.blocks[7].mlp.core_k :]
                        model.blocks[7].mlp.fc3.weight.data[:, model.blocks[7].mlp.core_k :] = prev_l7_fc3[:, model.blocks[7].mlp.core_k :] + 1.35 * delta_fc3

            model.post_step()

        ms = eval_suite(model, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, dev)
        print(
            f"[T2 {tag:<14}] digit_ce={ms['digit_ce']:.4f} facts={ms['facts_val']:.4f} content={ms['content_ce']:.4f} | "
            f"yr_lg={ms['yr_lg']:+.2f} bind={ms['bind_1s']:+.2f} coh={ms['coh_2s']:+.2f} dt={time.time()-t0:.0f}s",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()


# =============================================================================
# TEST 3: Stopword Input Corruption in `x` (0% vs 1% vs 3% vs 5% batches)
# =============================================================================


def run_test3(ckpt: str, steps: int, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev: str):
    print("\n================ TEST 3: Input Stopword Corruption in `x` (0% / 1% / 3% / 5%) ================", flush=True)
    stop_ids = torch.nonzero(stop_mask, as_tuple=False).squeeze(-1)

    for pct in (0.0, 0.01, 0.03, 0.05):
        tag = f"3_corrupt_{int(round(100*pct))}pct"
        set_seed(42)
        t0 = time.time()
        model = load_base_v41(ckpt, dev)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(build_groups(model, 1e-4, 0.01), betas=(0.9, 0.95))
        corrupt_every = int(round(1.0 / pct)) if pct > 0 else 0

        for step in range(1, steps + 1):
            if step % 20 == 0:
                x, y = sample_batch(facts_tr, 16, 256, 300 + (step // 20), dev, seed_base=33)
            else:
                x, y = sample_batch(dclm_tr, 16, 256, 90000 + step, dev, seed_base=42)

            if corrupt_every > 0 and (step % corrupt_every == 0):
                # Corrupt 15% of stopword tokens in `x` ONLY (`y` and all entities/digits untouched!)
                is_sw = stop_mask[x] & (torch.rand_like(x.float()) < 0.15)
                if bool(is_sw.any()):
                    rand_sw = stop_ids[torch.randint(0, len(stop_ids), (int(is_sw.sum()),), device=dev)]
                    x = x.clone()
                    x[is_sw] = rand_sw

            out = model(x, return_final_hidden=True)
            loss = cplm_loss_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); model.post_step()

        ms = eval_suite(model, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, dev)
        print(
            f"[T3 {tag:<14}] content={ms['content_ce']:.4f} facts={ms['facts_val']:.4f} | "
            f"broken_nll={ms['broken_nll']:.4f} bind={ms['bind_1s']:+.2f} coh={ms['coh_2s']:+.2f} dt={time.time()-t0:.0f}s",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()


# =============================================================================
# TEST 4: GPM Projection ONLY on the `16%` Smooth Core (84% Ring Free)
# =============================================================================


@torch.no_grad()
def collect_core16_subspaces(model: UnifiedV41StudentLM, dclm_val, device: str, var_thresh: float = 0.90):
    """Collects DCLM principal input subspaces `U_in` (for fc1/fc2 core rows) and `U_mid` (for fc3 core cols)."""
    model.eval()
    h_in_buf = [[] for _ in range(len(model.blocks))]
    mid_buf = [[] for _ in range(len(model.blocks))]

    for b in range(10):
        x, _ = sample_batch(dclm_val, 8, 256, 20 + b, device, seed_base=42)
        model.rotary.set_input(x)
        h = model.embed_tokens(x)
        cos, sin = model.rotary(256, device, model.cfg.dtype)
        for li, blk in enumerate(model.blocks):
            mo = blk.mix(blk.attn_norm(h), cos, sin) if blk.layer_type == "attention" else blk.mix(blk.attn_norm(h))
            h = h + mo
            nh = blk.ffn_norm(h)
            d = blk.mlp.compute_gate(nh, mo)
            mid = d * blk.mlp.fc2(nh)
            # Subsample 256 vectors per batch -> 2560 vectors per layer
            h_in_buf[li].append(nh.reshape(-1, 768)[::8].float())
            mid_buf[li].append(mid[..., : blk.mlp.core_k].reshape(-1, blk.mlp.core_k)[::8].float())
            h = h + blk.mlp.fc3(mid)

    def basis(mats, thresh):
        X = torch.cat(mats, dim=0)  # [N, D]
        _, S, Vh = torch.linalg.svd(X, full_matrices=False)
        cum = S.pow(2).cumsum(0) / S.pow(2).sum().clamp_min(1e-12)
        k = int((cum < thresh).sum()) + 1
        k = min(k, int(0.65 * X.shape[1]))  # cap at 65% of dim so core keeps room
        return Vh[:k].T.contiguous()  # [D, k]

    u_in = [basis(h_in_buf[li], var_thresh) for li in range(len(model.blocks))]
    u_mid = [basis(mid_buf[li], var_thresh) for li in range(len(model.blocks))]
    model.train()
    return u_in, u_mid


def run_test4(ckpt: str, intf_steps: int, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev: str):
    print("\n================ TEST 4: GPM Protection ONLY on 16% Core (84% Ring Free) ================", flush=True)
    ref_m = load_base_v41(ckpt, dev)
    m_base = eval_suite(ref_m, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, dev)
    u_in, u_mid = collect_core16_subspaces(ref_m, dclm_val, dev, var_thresh=0.90)
    print(
        f"[T4 BASELINE     ] content={m_base['content_ce']:.4f} facts={m_base['facts_val']:.4f} | "
        f"GPM core ranks(in/mid) L0=({u_in[0].shape[1]}/{u_mid[0].shape[1]}) L7=({u_in[7].shape[1]}/{u_mid[7].shape[1]})",
        flush=True,
    )
    del ref_m
    torch.cuda.empty_cache()

    for tag, mode in [("4A_no_gpm", "none"), ("4B_gpm_core16", "gpm"), ("4C_freeze_core", "freeze")]:
        set_seed(42)
        t0 = time.time()
        model = load_base_v41(ckpt, dev)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(build_groups(model, 8e-5, 0.01), betas=(0.9, 0.95))

        for step in range(1, intf_steps + 1):
            x, y = sample_batch(facts_tr, 16, 256, 900 + step, dev, seed_base=77)
            out = model(x, return_final_hidden=True)
            loss = cplm_loss_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
            opt.zero_grad(set_to_none=True); loss.backward()

            if mode == "gpm":
                with torch.no_grad():
                    for li, blk in enumerate(model.blocks):
                        ck_k = blk.mlp.core_k
                        Ui, Um = u_in[li], u_mid[li]
                        for lin in (blk.mlp.fc1, blk.mlp.fc2):
                            g = lin.weight.grad[:ck_k].float()
                            lin.weight.grad[:ck_k].copy_((g - (g @ Ui) @ Ui.T).to(lin.weight.dtype))
                        g3 = blk.mlp.fc3.weight.grad[:, :ck_k].float()
                        blk.mlp.fc3.weight.grad[:, :ck_k].copy_((g3 - (g3 @ Um) @ Um.T).to(blk.mlp.fc3.weight.dtype))
            elif mode == "freeze":
                with torch.no_grad():
                    for blk in model.blocks:
                        ck_k = blk.mlp.core_k
                        blk.mlp.fc1.weight.grad[:ck_k].zero_()
                        blk.mlp.fc2.weight.grad[:ck_k].zero_()
                        blk.mlp.fc3.weight.grad[:, :ck_k].zero_()

            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); model.post_step()

        m1 = eval_suite(model, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, dev)

        for step in range(1, intf_steps + 1):
            x, y = sample_batch(dclm_tr, 16, 256, 70000 + step, dev, seed_base=99)
            out = model(x, return_final_hidden=True)
            loss = cplm_loss_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); model.post_step()

        m2 = eval_suite(model, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_val, facts_val, dev)
        gain = m_base["facts_val"] - m1["facts_val"]
        ret = 100.0 * (m_base["facts_val"] - m2["facts_val"]) / max(1e-6, gain) if gain > 0 else 0.0
        print(
            f"[T4 {tag:<14}] +FACTS(d_cont={m1['content_ce']-m_base['content_ce']:+.4f}, d_fact={-gain:+.4f}) | "
            f"+DCLM(d_cont={m2['content_ce']-m_base['content_ce']:+.4f}, retained={ret:4.1f}%, net_d_fact={m2['facts_val']-m_base['facts_val']:+.4f}) dt={time.time()-t0:.0f}s",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf", use_fast=False)
    ngrams = load_ngrams(FACT_VALUES, tok)
    diag_ids = build_diag_ids(tok)
    dclm_tr, dclm_val, *_ = load_token_streams(DCLM, "train", "val")
    facts_tr, facts_val, *_ = load_token_streams(FACTS_NPZ, "train", "val")
    stop_mask = build_stopword_mask(dclm_tr, 32000, top_n=200, device=dev)
    digit_mask = build_digit_mask(tok, 32000, device=dev)

    if args.smoke:
        run_test1(args.checkpoint, 2, 2, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev)
        run_test2(args.checkpoint, 2, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev)
        run_test3(args.checkpoint, 2, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev)
        run_test4(args.checkpoint, 2, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev)
    else:
        run_test1(args.checkpoint, 350, 250, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev)
        run_test2(args.checkpoint, 400, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev)
        run_test3(args.checkpoint, 400, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev)
        run_test4(args.checkpoint, 300, tok, ngrams, diag_ids, stop_mask, digit_mask, dclm_tr, dclm_val, facts_tr, facts_val, dev)


if __name__ == "__main__":
    main()
