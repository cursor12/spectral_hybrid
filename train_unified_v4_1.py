"""Pretraining Launcher for `UnifiedV41StudentLM` (`sampler_v4_1/`).

Integrates all verified v4.1 improvements from step 0:
  1. `UnifiedV41StudentLM`: 16% smooth core + 84% ternary `DiscreteSiTU` ring + `768d` `u_ema`
     + Attention Residual Highway + sentence-starter-filtered `CausalEntityRoPE` (`decay=0.85`)
     + direct `256d` orthogonal `z_ent` entity addressing into `L6/L7` `DiscreteSiTU` gates.
  2. `PartialRMSAdamW` (`rms_power=0.35`): scale-matched AdamW variant preserving magnitude
     sensitivity (`|g|^0.3`) so weighted numbers/rare facts actually receive stronger steps.
  3. Whole-Word / Whole-Number Frequency Balancing on `--fact_mix_npz` (`[0.70, 2.50]` relative to
     median word frequency for `count >= 5`, protecting against noise while equalizing rare words/years)
     + `--digit_weight 2.0` on digit tokens.
  4. Input Stopword Corruption (`--corrupt_stop_prob 0.015`, replacing 15% of stopwords in `x` only
     after warmup; `y` and all entities/digits untouched).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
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
import torch.nn.functional as F
from transformers import AutoTokenizer

from cp_head_fixed import copy_target_logprob_fixed
from fact_values import load_ngrams
from learning_metrics import fact_mask
from model_distill_clean import count_parameters
from model_sparse_cplm import CausalEntityRotary
from model_unified_v4_1 import (
    UnifiedV41Config,
    UnifiedV41StudentLM,
    build_entity_token_masks_v41,
)
from train_ce_phase2 import load_token_streams, sample_batch, set_seed

DCLM = "/home/opencode/workspace/clean_dataset/dclm1b_vital_pretrain.npz"
FACT_VALUES = str(V41 / "fact_values.txt")


class PartialRMSAdamW(torch.optim.Optimizer):
    """Scale-matched Partial-RMS AdamW (`p=0.35`): keeps AdamW stability while respecting gradient magnitude."""

    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, rms_power=0.35):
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
                if abs(p_pow - 0.5) < 1e-6:
                    denom = v_hat.sqrt() + eps
                else:
                    v_ref = v_hat.mean().clamp_min(1e-12)
                    denom = v_hat.pow(p_pow) * v_ref.pow(0.5 - p_pow) + eps
                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_((-lr * (m_hat / denom)).to(p.dtype))


def _eff_rank(mat: torch.Tensor) -> float:
    s = torch.linalg.svdvals(mat.float())
    p = s.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    return float(1.0 / p.pow(2).sum())


def build_stopword_mask(train_tokens: np.ndarray, vocab_size: int = 32000, top_n: int = 200, device: str = "cuda") -> torch.Tensor:
    counts = np.bincount(train_tokens[:5_000_000], minlength=vocab_size)[:vocab_size]
    top_ids = np.argsort(counts)[-top_n:]
    mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    mask[torch.from_numpy(top_ids).to(device)] = True
    return mask


def build_digit_mask(tok, vocab_size: int = 32000, device: str = "cuda") -> torch.Tensor:
    mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    for d in "0123456789":
        mask[tok.encode(f"1{d}", add_special_tokens=False)[-1]] = True
    return mask


def build_word_freq_weights(stream: np.ndarray, tok, vocab_size: int = 32000,
                            min_count: int = 5, alpha: float = 0.25,
                            w_min: float = 0.70, w_max: float = 2.50) -> tuple[np.ndarray, dict]:
    """Computes whole-word & whole-number balanced loss weights aligned with `stream`."""
    is_space = [False] * vocab_size
    is_alnum = [False] * vocab_size
    is_dig = [False] * vocab_size
    for tid in range(min(vocab_size, len(tok))):
        s = tok.convert_ids_to_tokens(tid)
        if not isinstance(s, str) or not s:
            continue
        is_space[tid] = s.startswith("▁")
        body = s[1:] if is_space[tid] else s
        if body:
            is_dig[tid] = body.isdigit()
            is_alnum[tid] = any(ch.isalnum() for ch in body)

    arr = np.asarray(stream, dtype=np.int32).tolist()
    n = len(arr)
    spans: list[tuple[int, int, tuple[int, ...]]] = []
    counts: collections.Counter = collections.Counter()

    i = 0
    while i < n:
        t0 = arr[i]
        if t0 < 0 or t0 >= vocab_size or not is_alnum[t0]:
            i += 1
            continue
        j = i + 1
        if is_dig[t0]:
            while j < n and 0 <= arr[j] < vocab_size and is_dig[arr[j]] and not is_space[arr[j]]:
                j += 1
        else:
            while j < n and 0 <= arr[j] < vocab_size and is_alnum[arr[j]] and not is_space[arr[j]] and not is_dig[arr[j]]:
                j += 1
        key = tuple(arr[i:j])
        spans.append((i, j, key))
        counts[key] += 1
        i = j

    # Occurrence-weighted reference across non-stopword content words (excluding top-200)
    non_stop = sorted(c for _, c in counts.most_common()[200:] if c >= min_count)
    tot_occ = sum(non_stop)
    ref_count = 500.0
    acc = 0
    for c in non_stop:
        acc += c
        if acc >= 0.75 * tot_occ:
            ref_count = float(c)
            break

    key_weight: dict[tuple[int, ...], float] = {}
    for key, cnt in counts.items():
        if cnt < min_count:
            key_weight[key] = 1.0  # noise/typo guard: never upweight ultra-rare junk
        else:
            w = (ref_count / float(cnt)) ** alpha
            key_weight[key] = max(w_min, min(w_max, w))

    weights = np.ones(n, dtype=np.float32)
    for start, end, key in spans:
        weights[start:end] = key_weight[key]

    def probe_w(word: str) -> tuple[int, float]:
        ids = tuple(tok.encode(word, add_special_tokens=False))
        if len(ids) > 1 and ids[0] == 29871:
            ids = ids[1:]
        return counts.get(ids, 0), round(key_weight.get(ids, 1.0), 2)

    info = {
        "n_words": len(counts),
        "ref_count": ref_count,
        "mean_w": float(weights.mean()),
        "samples": {w: probe_w(w) for w in ("the", "French", "German", "Einstein", "1879")},
    }
    return weights.astype(np.float16), info


_WEIGHTED_STATE: dict[int, dict] = {}


def sample_weighted_batch(src: np.ndarray, w_src: np.ndarray, batch_size: int, seq_len: int,
                          global_pos: int, device: str, seed_base: int):
    state = _WEIGHTED_STATE.setdefault(id(src), {"indices": None, "epoch": -1})
    seqs_per_ep = (len(src) - 1) // seq_len
    steps_per_ep = max(1, (seqs_per_ep + batch_size - 1) // batch_size)
    epoch = global_pos // steps_per_ep
    if epoch != state["epoch"]:
        rng = np.random.RandomState((seed_base * 1000003) + epoch)
        state["indices"] = rng.permutation(seqs_per_ep)
        state["epoch"] = epoch
    local = (global_pos % steps_per_ep) * batch_size
    idx = state["indices"][local : local + batch_size] * seq_len
    x = np.stack([src[s : s + seq_len] for s in idx])
    y = np.stack([src[s + 1 : s + 1 + seq_len] for s in idx])
    w = np.stack([w_src[s + 1 : s + 1 + seq_len] for s in idx])
    return (
        torch.from_numpy(x.astype(np.int64)).to(device),
        torch.from_numpy(y.astype(np.int64)).to(device),
        torch.from_numpy(w.astype(np.float32)).to(device),
    )


def build_diag_ids(tok) -> dict:
    def first_id(text: str) -> int:
        return tok.encode(text, add_special_tokens=False)[0]

    return {
        "FR_DE": (first_id("France"), first_id("Germany")),
        "Par_Ber": (first_id("Paris"), first_id("Berlin")),
        "dig_5_9": (tok.encode("1955", add_special_tokens=False)[-1], tok.encode("1599", add_special_tokens=False)[-1]),
        "ein_18": tok.encode("Albert Einstein was born in 18", add_special_tokens=False),
        "cur_18": tok.encode("Marie Curie was born in 18", add_special_tokens=False),
        "bind_pairs": [
            (
                tok.encode(p1, add_special_tokens=False),
                tok.encode(p2, add_special_tokens=False),
                tok.encode(" " + a1, add_special_tokens=False)[-1],
                tok.encode(" " + a2, add_special_tokens=False)[-1],
            )
            for p1, p2, a1, a2 in (
                ("The capital of France is", "The capital of Germany is", "Paris", "Berlin"),
                ("Paris is the capital of", "Berlin is the capital of", "France", "Germany"),
                ("Tokyo is the capital of", "Rome is the capital of", "Japan", "Italy"),
            )
        ],
        "coh_pairs": [
            (
                tok.encode(p1, add_special_tokens=False),
                tok.encode(p2, add_special_tokens=False),
                tok.encode(" " + a1, add_special_tokens=False)[0],
                tok.encode(" " + a2, add_special_tokens=False)[0],
            )
            for p1, p2, a1, a2 in (
                (
                    "The capital of France is Paris. The official language spoken in the country is",
                    "The capital of Germany is Berlin. The official language spoken in the country is",
                    "French",
                    "German",
                ),
                (
                    "Albert Einstein developed the theory of relativity. His work transformed modern",
                    "William Shakespeare wrote Hamlet and Macbeth. His work transformed modern",
                    "physics",
                    "literature",
                ),
                (
                    "Tokyo is the largest city in Japan. The country is an island nation in",
                    "Rome is the largest city in Italy. The country is a peninsula in",
                    "Asia",
                    "Europe",
                ),
            )
        ],
        "broken_prompts": [
            (tok.encode(pr, add_special_tokens=False), tok.encode(pr + ans, add_special_tokens=False)[len(tok.encode(pr, add_special_tokens=False))])
            for pr, ans in (
                ("Capital city France is", " Paris"),
                ("Capital city Germany is", " Berlin"),
                ("Albert Einstein born in", " Germany"),
                ("World War II ended in 194", "5"),
                ("Paris capital city of", " France"),
                ("Neil Armstrong walked Moon in 196", "9"),
            )
        ],
        "fact_probes": [
            (
                name,
                tok.encode(prompt, add_special_tokens=False),
                tok.encode(prompt + (target if target.isdigit() else " " + target), add_special_tokens=False)[
                    len(tok.encode(prompt, add_special_tokens=False))
                ],
            )
            for name, prompt, target in (
                ("FR->Paris", "The capital of France is", "Paris"),
                ("DE->Berlin", "The capital of Germany is", "Berlin"),
                ("UK->London", "The capital of the United Kingdom is", "London"),
                ("JP->Tokyo", "The capital of Japan is", "Tokyo"),
                ("WW2->45", "World War II ended in 194", "5"),
                ("Ein->79", "Albert Einstein was born in 187", "9"),
                ("Moon->69", "Neil Armstrong walked on the Moon in 196", "9"),
            )
        ],
    }


@torch.no_grad()
def run_v41_diagnostics(model: UnifiedV41StudentLM, diag_ids: dict, val_tokens: np.ndarray,
                        step: int, device: str, sample_size: int = 3000) -> dict:
    was_training = model.training
    model.eval()
    dtype = model.cfg.dtype

    gen = torch.Generator(device=device)
    gen.manual_seed(42)
    ridx = torch.randperm(model.cfg.vocab_size, generator=gen, device=device)[:sample_size]

    w_head = F.normalize(model.lm_head.weight.detach().float()[ridx], dim=-1)
    w_emb_all = model.embed_tokens.full_weight().detach().float()
    w_sem_all = F.normalize(model.embed_tokens.sem_weight.detach().float(), dim=-1)

    head_er = _eff_rank(w_head)
    emb_er = _eff_rank(w_emb_all[ridx])
    sem_er = _eff_rank(w_sem_all[ridx])
    head_scale = float(model.lm_head.logit_scale)

    def pair_cos(mat: torch.Tensor, pair: tuple[int, int]) -> float:
        return float(F.cosine_similarity(mat[pair[0]], mat[pair[1]], dim=0))

    c_fr_de = pair_cos(w_emb_all, diag_ids["FR_DE"])
    s_fr_de = pair_cos(w_sem_all, diag_ids["FR_DE"])
    c_par_ber = pair_cos(w_emb_all, diag_ids["Par_Ber"])
    c_5_9 = pair_cos(w_emb_all, diag_ids["dig_5_9"])

    xv = torch.from_numpy(val_tokens[: 8 * 256].astype(np.int64).reshape(8, 256)).to(device)
    if isinstance(model.rotary, CausalEntityRotary):
        model.rotary.set_input(xv)
    h = model.embed_tokens(xv)
    cos, sin = model.rotary(256, device, dtype)
    z_ent = model.rotary.get_last_z_ent() if isinstance(model.rotary, CausalEntityRotary) else None

    ring_acts, deads, ers = [], [], []
    for blk in model.blocks:
        hn = blk.attn_norm(h)
        mix_out = blk.mix(hn, cos, sin) if blk.layer_type == "attention" else blk.mix(hn)
        h_mid = h + mix_out
        nf_h = blk.ffn_norm(h_mid)
        d = blk.mlp.compute_gate(nf_h, mix_out, z_ent=z_ent)
        h = h_mid + blk.mlp.fc3(d * blk.mlp.fc2(nf_h))

        ring_d = d[..., blk.mlp.core_k :]
        ring_acts.append(100.0 * float((ring_d != 0).float().mean()))
        deads.append(100.0 * float((blk.mlp.neuron_ema < 0.004 * (blk.mlp.ring_target / 0.08)).float().mean()))
        hf = h.reshape(-1, model.cfg.hidden_size).float()
        ers.append(_eff_rank(F.normalize(hf - hf.mean(dim=-1, keepdim=True), dim=-1)))

    # L6/L7 DiscreteSiTU ring overlap between Einstein & Curie ("...born in 18")
    i1 = torch.tensor([diag_ids["ein_18"]], device=device)
    i2 = torch.tensor([diag_ids["cur_18"]], device=device)
    model.rotary.set_input(i1); c1, s1 = model.rotary(i1.shape[1], device, dtype); ze1 = model.rotary.get_last_z_ent()
    model.rotary.set_input(i2); c2, s2 = model.rotary(i2.shape[1], device, dtype); ze2 = model.rotary.get_last_z_ent()
    x1, x2 = model.embed_tokens(i1), model.embed_tokens(i2)
    jaccs = []
    for li, blk in enumerate(model.blocks):
        m1 = blk.mix(blk.attn_norm(x1), c1, s1) if blk.layer_type == "attention" else blk.mix(blk.attn_norm(x1))
        m2 = blk.mix(blk.attn_norm(x2), c2, s2) if blk.layer_type == "attention" else blk.mix(blk.attn_norm(x2))
        x1, x2 = x1 + m1, x2 + m2
        n1, n2 = blk.ffn_norm(x1), blk.ffn_norm(x2)
        d1 = blk.mlp.compute_gate(n1, m1, z_ent=ze1)
        d2 = blk.mlp.compute_gate(n2, m2, z_ent=ze2)
        if li in (6, 7):
            a1 = d1[0, -1, blk.mlp.core_k :] != 0
            a2 = d2[0, -1, blk.mlp.core_k :] != 0
            jaccs.append(float((a1 & a2).sum()) / max(1, int((a1 | a2).sum())))
        x1 = x1 + blk.mlp.fc3(d1 * blk.mlp.fc2(n1))
        x2 = x2 + blk.mlp.fc3(d2 * blk.mlp.fc2(n2))

    def eval_margins(pairs_list) -> float:
        ms = []
        for p1, p2, t1, t2 in pairs_list:
            lg1 = model(torch.tensor([p1], device=device), logits_last_only=True)["logits"][0, -1].float()
            lg2 = model(torch.tensor([p2], device=device), logits_last_only=True)["logits"][0, -1].float()
            ms.extend([float(lg1[t1] - lg1[t2]), float(lg2[t2] - lg2[t1])])
        return sum(ms) / max(1, len(ms))

    b_nlls = []
    for p_ids, t_id in diag_ids["broken_prompts"]:
        lg = model(torch.tensor([p_ids], device=device), logits_last_only=True)["logits"][0, -1, : model.cfg.vocab_size].float()
        b_nlls.append(float(-F.log_softmax(lg, dim=-1)[t_id]))

    bind_1s = eval_margins(diag_ids["bind_pairs"])
    coh_2s = eval_margins(diag_ids["coh_pairs"])
    hw_scale = float(model.attn_highway_scale) if model.attn_highway_scale is not None else 0.0
    ent_scales = [float(model.blocks[li].mlp.ent_scale) for li in model.cfg.z_ent_layers if model.blocks[li].mlp.ent_scale is not None]

    warns = []
    if head_er < 15.0:
        warns.append("HEAD_COLLAPSE")
    if emb_er < 300.0 or sem_er < 50.0:
        warns.append("EMB_COLLAPSE")
    if c_5_9 > 0.50:
        warns.append("DIGIT_COLLAPSE")
    if step >= 1000 and max(deads) > 2.0:
        warns.append(f"DEAD({max(deads):.1f}%)")

    if was_training:
        model.train()

    return {
        "head_er": head_er,
        "head_scale": head_scale,
        "emb_er": emb_er,
        "sem_er": sem_er,
        "c_fr_de": c_fr_de,
        "s_fr_de": s_fr_de,
        "c_par_ber": c_par_ber,
        "c_5_9": c_5_9,
        "ring_acts": ring_acts,
        "max_dead": max(deads),
        "ers": ers,
        "ein_cur_jacc": sum(jaccs) / max(1, len(jaccs)),
        "broken_nll": sum(b_nlls) / max(1, len(b_nlls)),
        "bind_1s": bind_1s,
        "coh_2s": coh_2s,
        "hw_scale": hw_scale,
        "ent_scale": sum(ent_scales) / max(1, len(ent_scales)) if ent_scales else 0.0,
        "status": "OK" if not warns else "WARN:" + ",".join(warns),
    }


def log_v41_diag(step: int, d: dict) -> None:
    acts_s = ",".join(f"{a:.1f}" for a in d["ring_acts"])
    ers_s = f"L0:{d['ers'][0]:.0f},L2:{d['ers'][2]:.0f},L4:{d['ers'][4]:.0f},L6:{d['ers'][6]:.0f},L7:{d['ers'][7]:.0f}"
    print(
        f"[DIAG1] step={step:6d} head_ER={d['head_er']:5.1f} scale={d['head_scale']:4.1f} | "
        f"emb_ER={d['emb_er']:5.1f} sem_ER={d['sem_er']:5.1f} FR/DE={d['c_fr_de']:+.3f}(sem:{d['s_fr_de']:+.3f}) "
        f"Par/Ber={d['c_par_ber']:+.3f} 5/9={d['c_5_9']:+.3f} {d['status']}",
        flush=True,
    )
    print(
        f"[DIAG2] step={step:6d} ring_act%=[{acts_s}] dead={d['max_dead']:.1f}% | "
        f"hid_ER=[{ers_s}] hw={d['hw_scale']:+.2f} ent_s={d['ent_scale']:.2f} jacc={d['ein_cur_jacc']:.3f} | "
        f"bind_1s={d['bind_1s']:+.2f} coh_2s={d['coh_2s']:+.2f} brk={d['broken_nll']:.2f}",
        flush=True,
    )


@torch.no_grad()
def run_fact_probes(model: UnifiedV41StudentLM, probes: list[tuple[str, list[int], int]],
                    peak_logits: dict[str, float], device: str) -> dict:
    was_training = model.training
    model.eval()
    items, logits_now, drops = [], [], []
    hits = 0
    for name, p_ids, t_id in probes:
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = model(x, logits_last_only=True)
        lg = out["logits"][0, -1, : model.cfg.vocab_size].float()
        t_logit = float(lg[t_id])
        t_prob = float(F.softmax(lg, dim=-1)[t_id])
        top1 = int(lg.argmax()) == t_id
        hits += int(top1)
        prev_peak = peak_logits.get(name, t_logit)
        if t_logit > prev_peak:
            peak_logits[name] = t_logit
            prev_peak = t_logit
        else:
            peak_logits.setdefault(name, t_logit)
        drop = prev_peak - t_logit
        logits_now.append(t_logit)
        drops.append(drop)
        items.append((name, t_logit, t_prob, drop, top1))
    if was_training:
        model.train()

    mean_logit = sum(logits_now) / max(1, len(logits_now))
    mean_drop = sum(drops) / max(1, len(drops))
    max_drop = max(drops) if drops else 0.0
    status = "WARN:FACT_LOGIT_DROP" if (mean_drop > 1.5 or max_drop > 3.0) else "OK"
    return {
        "hits": hits,
        "total": len(probes),
        "mean_logit": mean_logit,
        "mean_drop": mean_drop,
        "max_drop": max_drop,
        "items": items,
        "status": status,
    }


def log_fact_probes(step: int, fp: dict, fact_val_ce: float | None = None, fact_dig_ce: float | None = None) -> None:
    detail = " ".join(
        f"{name}:{lg:+.1f}({100*pr:.0f}%{'*' if hit else ''},d={-dr:+.1f})"
        for name, lg, pr, dr, hit in fp["items"]
    )
    fv_s = f" facts_val={fact_val_ce:.4f}" if fact_val_ce is not None else ""
    fd_s = f" dig_ce={fact_dig_ce:.4f}" if fact_dig_ce is not None else ""
    sep = " |" if (fv_s or fd_s) else ""
    print(
        f"[FACT ] step={step:6d} hits={fp['hits']}/{fp['total']} mean_lg={fp['mean_logit']:+.2f} "
        f"drop(avg/max)={fp['mean_drop']:.2f}/{fp['max_drop']:.2f} {fp['status']} |{fv_s}{fd_s}{sep} {detail}",
        flush=True,
    )


@torch.no_grad()
def evaluate_dclm(model: UnifiedV41StudentLM, val_tokens, ngrams, stop_mask: torch.Tensor | None,
                  digit_mask: torch.Tensor | None, batches: int, batch_size: int, seq_len: int, device: str) -> dict[str, float]:
    model.eval()
    rng = np.random.RandomState(42)
    max_steps = max(1, (len(val_tokens) - 1) // (batch_size * seq_len))
    positions = rng.permutation(max_steps)[:batches].tolist()
    vocab = model.cfg.vocab_size

    s = {"cf": 0.0, "cr": 0.0, "pf": 0.0, "pr": 0.0, "cs": 0.0, "cc": 0.0, "cd": 0.0, "nf": 0, "nr": 0, "ns": 0, "nc": 0, "nd": 0}
    for pos in positions:
        x, y = sample_batch(val_tokens, batch_size, seq_len, pos, device, seed_base=42)
        out = model(x, return_final_hidden=True)
        logits_v = out["logits"][..., :vocab].float()
        plain = F.cross_entropy(logits_v.reshape(-1, vocab), y.reshape(-1), reduction="none").view_as(y)
        lp, _, _ = copy_target_logprob_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
        nll = -lp
        m = fact_mask(y, ngrams)
        s["cf"] += float(nll[m].sum()); s["cr"] += float(nll[~m].sum())
        s["pf"] += float(plain[m].sum()); s["pr"] += float(plain[~m].sum())
        s["nf"] += int(m.sum()); s["nr"] += int((~m).sum())
        if stop_mask is not None:
            ms = stop_mask[y]
            s["cs"] += float(nll[ms].sum()); s["ns"] += int(ms.sum())
            s["cc"] += float(nll[~ms].sum()); s["nc"] += int((~ms).sum())
        if digit_mask is not None:
            md = digit_mask[y]
            s["cd"] += float(nll[md].sum()); s["nd"] += int(md.sum())

    model.train()
    tot = max(1, s["nf"] + s["nr"])
    return {
        "content_ce": s["cc"] / max(1, s["nc"]) if stop_mask is not None else 0.0,
        "stop_ce": s["cs"] / max(1, s["ns"]) if stop_mask is not None else 0.0,
        "digit_ce": s["cd"] / max(1, s["nd"]) if digit_mask is not None else 0.0,
        "cplm_ce": (s["cf"] + s["cr"]) / tot,
        "cplm_fact": s["cf"] / max(1, s["nf"]),
        "cplm_rest": s["cr"] / max(1, s["nr"]),
        "plain_ce": (s["pf"] + s["pr"]) / tot,
    }


def build_groups(model: UnifiedV41StudentLM, lr: float, wd: float) -> list[dict]:
    groups = []
    no_decay_suffixes = (
        "sem_weight", "lm_head.weight", "fc1.weight", "bias", "attn_highway_scale",
        "ent_scale", "logit_scale", "sink_state", "sink_key", "mag_log", "phase", "decay",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            p.ndim < 2
            or "norm" in name
            or ".convs." in name
            or name.endswith(no_decay_suffixes)
        )
        groups.append({"params": [p], "lr": lr, "base_lr": lr, "weight_decay": 0.0 if is_no_decay else wd})
    return groups


def save_ckpt(path: Path, model: UnifiedV41StudentLM, opt, step: int, val_metrics: dict,
              diag: dict, peak_fact_logits: dict | None = None, include_opt: bool = True) -> None:
    payload = {
        "step": step,
        "unified_v4_1_config": dataclasses.asdict(model.cfg),
        "student_state": model.state_dict(),
        "val": val_metrics,
        "diag": diag,
    }
    if peak_fact_logits is not None:
        payload["peak_fact_logits"] = dict(peak_fact_logits)
    if include_opt and opt is not None:
        payload["optimizer_state"] = opt.state_dict()
    torch.save(payload, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz_path", default=DCLM)
    p.add_argument("--fact_mix_npz", default="", help="Optional fact concentrate .npz to mix during pretraining")
    p.add_argument("--fact_mix_prob", type=float, default=0.03)
    p.add_argument("--word_balance_facts", action="store_true", help="Balance fact-mix loss by whole-word/number frequency")
    p.add_argument("--digit_weight", type=float, default=2.5, help="Loss weight multiplier on digit tokens")
    p.add_argument("--corrupt_stop_prob", type=float, default=0.015, help="Fraction of DCLM batches with 15% stopword corruption in x")
    p.add_argument("--rms_power", type=float, default=0.35, help="Partial-RMS power in AdamW (0.35=magnitude-aware, 0.50=standard)")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--resume", default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--eval_every", type=int, default=2500)
    p.add_argument("--diag_every", type=int, default=5000)
    p.add_argument("--eval_batches", type=int, default=20)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--keep_best_n", type=int, default=3)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    set_seed(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf", use_fast=False)
    ngrams = load_ngrams(FACT_VALUES, tok)
    diag_ids = build_diag_ids(tok)
    train_tokens, val_tokens, *_ = load_token_streams(args.npz_path, "train", "val")
    stop_mask = build_stopword_mask(train_tokens, 32000, top_n=200, device=args.device)
    stop_ids = torch.nonzero(stop_mask, as_tuple=False).squeeze(-1)
    digit_mask = build_digit_mask(tok, 32000, device=args.device)

    fact_train, fact_val, fact_word_weights = None, None, None
    fact_mix_every = 0
    if args.fact_mix_npz and args.fact_mix_prob > 0.0:
        fact_train, fact_val, *_ = load_token_streams(args.fact_mix_npz, "train", "val")
        fact_mix_every = max(1, int(round(1.0 / args.fact_mix_prob)))
        if args.word_balance_facts:
            t_wb = time.time()
            fact_word_weights, wb_info = build_word_freq_weights(fact_train, tok)
            print(
                f"[word_bal] built in {time.time()-t_wb:.2f}s | words={wb_info['n_words']:,} "
                f"ref_med={wb_info['ref_count']:.0f} mean_w={wb_info['mean_w']:.3f} samples={wb_info['samples']}",
                flush=True,
            )

    seqs_per_ep = max(1, (len(train_tokens) - 1) // args.seq_len)
    steps_per_ep = max(1, (seqs_per_ep + args.batch_size - 1) // args.batch_size)
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_ep

    cfg = UnifiedV41Config(dtype=torch.bfloat16 if args.device != "cpu" else torch.float32)
    model = UnifiedV41StudentLM(cfg, seed=args.seed).to(args.device)
    if isinstance(model.rotary, CausalEntityRotary):
        cap_dig, cont_a = build_entity_token_masks_v41(tok, vocab_size=cfg.vocab_size)
        model.rotary.set_token_masks(cap_dig, cont_a)
    model.lm_head.init_unigram_bias(train_tokens)

    groups = build_groups(model, args.lr, args.weight_decay)
    opt = PartialRMSAdamW(groups, lr=args.lr, betas=(0.9, 0.95), rms_power=args.rms_power)
    start_step = 0
    best_ckpts: list[tuple[float, Path]] = []
    peak_fact_logits: dict[str, float] = {}

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["student_state"])
        if "optimizer_state" in ck:
            opt.load_state_dict(ck["optimizer_state"])
        if "peak_fact_logits" in ck:
            peak_fact_logits.update(ck["peak_fact_logits"])
        start_step = int(ck.get("step", 0))
        print(f"[unified_v4_1] resumed from {args.resume} at step={start_step}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    cores = [blk.mlp.core_k for blk in model.blocks]
    mix_info = f" fact_mix={args.fact_mix_prob:.1%}(1/{fact_mix_every})" if fact_mix_every > 0 else ""
    corrupt_every = int(round(1.0 / args.corrupt_stop_prob)) if args.corrupt_stop_prob > 0.0 else 0
    print(
        f"[unified_v4_1] params={count_parameters(model)/1e6:.2f}M total_steps={total_steps} "
        f"seq={args.seq_len} bs={args.batch_size} cores={cores} z_ent={cfg.z_ent_layers}(s={cfg.z_ent_init_scale}) "
        f"rms_p={args.rms_power} dig_w={args.digit_weight} corrupt={args.corrupt_stop_prob:.1%}{mix_info}",
        flush=True,
    )

    last_diag = run_v41_diagnostics(model, diag_ids, val_tokens, start_step, args.device)
    log_v41_diag(start_step, last_diag)
    fp0 = run_fact_probes(model, diag_ids["fact_probes"], peak_fact_logits, args.device)
    fv0_d = evaluate_dclm(model, fact_val, ngrams, None, digit_mask, 10, args.batch_size, args.seq_len, args.device) if fact_val is not None else None
    log_fact_probes(start_step, fp0, fv0_d["cplm_fact"] if fv0_d else None, fv0_d["digit_ce"] if fv0_d else None)

    t0 = time.time()
    loss_acc = 0.0
    warmup = min(args.warmup_steps, max(10, total_steps // 10))
    for step in range(start_step + 1, total_steps + 1):
        if step <= warmup:
            mult = step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            mult = max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult

        is_fact_batch = fact_mix_every > 0 and (step % fact_mix_every == 0)
        if is_fact_batch:
            f_idx = (step // fact_mix_every) - 1
            if fact_word_weights is not None:
                x, y, w_tok = sample_weighted_batch(fact_train, fact_word_weights, args.batch_size, args.seq_len, f_idx, args.device, seed_base=args.seed + 1000)
            else:
                x, y = sample_batch(fact_train, args.batch_size, args.seq_len, f_idx, args.device, seed_base=args.seed + 1000)
                w_tok = None
        else:
            d_idx = step - 1 - ((step // fact_mix_every) if fact_mix_every > 0 else 0)
            x, y = sample_batch(train_tokens, args.batch_size, args.seq_len, d_idx, args.device, seed_base=args.seed)
            w_tok = None
            if corrupt_every > 0 and step > warmup and (step % corrupt_every == 0):
                is_sw = stop_mask[x] & (torch.rand_like(x.float()) < 0.15)
                if bool(is_sw.any()):
                    rand_sw = stop_ids[torch.randint(0, len(stop_ids), (int(is_sw.sum()),), device=args.device)]
                    x = x.clone()
                    x[is_sw] = rand_sw

        out = model(x, return_final_hidden=True)
        lp, _, _ = copy_target_logprob_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
        nll = -lp
        if w_tok is not None or args.digit_weight != 1.0:
            loss_w = w_tok if w_tok is not None else torch.ones_like(nll)
            if args.digit_weight != 1.0:
                loss_w = torch.maximum(loss_w, torch.where(digit_mask[y], torch.full_like(nll, args.digit_weight), torch.ones_like(nll)))
            loss = (nll * loss_w).sum() / loss_w.sum().clamp_min(1.0)
        else:
            loss = nll.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        model.post_step()

        loss_acc += float(loss)
        if step % args.log_every == 0:
            avg_l = loss_acc / args.log_every
            loss_acc = 0.0
            dt = time.time() - t0
            done = max(1, step - start_step)
            eta_h = dt / done * (total_steps - step) / 3600.0
            print(f"[TRAIN] step={step:6d}/{total_steps} loss={avg_l:.4f} lr={args.lr*mult:.2e} eta={eta_h:.2f}h", flush=True)

        if step % args.diag_every == 0 or step == total_steps:
            last_diag = run_v41_diagnostics(model, diag_ids, val_tokens, step, args.device)
            log_v41_diag(step, last_diag)
            fp = run_fact_probes(model, diag_ids["fact_probes"], peak_fact_logits, args.device)
            fv_d = evaluate_dclm(model, fact_val, ngrams, None, digit_mask, 10, args.batch_size, args.seq_len, args.device) if fact_val is not None else None
            log_fact_probes(step, fp, fv_d["cplm_fact"] if fv_d else None, fv_d["digit_ce"] if fv_d else None)
            last_diag["fact_probes"] = fp

        if step % args.eval_every == 0 or step == total_steps:
            val = evaluate_dclm(model, val_tokens, ngrams, stop_mask, digit_mask, args.eval_batches, args.batch_size, args.seq_len, args.device)
            print(
                f"[VAL  ] step={step:6d} content_ce={val['content_ce']:.4f} stop_ce={val['stop_ce']:.4f} dig_ce={val['digit_ce']:.4f} | "
                f"cplm_ce={val['cplm_ce']:.4f} fact={val['cplm_fact']:.4f} rest={val['cplm_rest']:.4f}",
                flush=True,
            )
            best_path = save_dir / f"best_step_{step:08d}_cont_{val['content_ce']:.4f}_val_{val['cplm_ce']:.4f}.pt"
            save_ckpt(best_path, model, opt, step, val, last_diag, peak_fact_logits, include_opt=False)
            best_ckpts.append((val["content_ce"], best_path))
            best_ckpts.sort(key=lambda t: t[0])
            while len(best_ckpts) > args.keep_best_n:
                _, drop_path = best_ckpts.pop()
                if drop_path.exists():
                    drop_path.unlink()

        if step % args.save_every == 0:
            val_snap = evaluate_dclm(model, val_tokens, ngrams, stop_mask, digit_mask, 10, args.batch_size, args.seq_len, args.device)
            tmp_latest = save_dir / "latest.pt.tmp"
            latest_path = save_dir / "latest.pt"
            prev_path = save_dir / "latest_prev.pt"
            save_ckpt(tmp_latest, model, opt, step, val_snap, last_diag, peak_fact_logits, include_opt=True)
            if latest_path.exists():
                latest_path.replace(prev_path)
            tmp_latest.replace(latest_path)

    val_end = evaluate_dclm(model, val_tokens, ngrams, stop_mask, digit_mask, args.eval_batches, args.batch_size, args.seq_len, args.device)
    save_ckpt(save_dir / "final.pt", model, opt, total_steps, val_end, last_diag, peak_fact_logits, include_opt=False)
    print(f"[DONE ] saved {save_dir}/final.pt content_ce={val_end['content_ce']:.4f} cplm_ce={val_end['cplm_ce']:.4f} status={last_diag['status']}", flush=True)


if __name__ == "__main__":
    main()
