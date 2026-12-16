"""Pretraining launcher for UnifiedSparseStudentLM (`sampler_v3/`).

Architecture (`sampler_v3/model_unified_sparse.py` + `sampler_v3/cp_head_fixed.py`):
- Pure random initialization (step 0): NO pre-baked embedding checkpoint needed.
- `DualSubspaceEmbedding`: `512d` trainable normalized semantics + `256d` frozen orthogonal ID.
- `CosineUnigramLMHead`: centered unit-norm cosine head + `log(unigram)` bias + `CopyPasteHeadFixed`.
- `DiscreteSiTUSparseMLP` in every block (`L0..L7`): fixed `SparseDiscreteSiTUFunc`
  (1-byte bool mask, 0.0 backward grad in deadzone, 1.0 STE on active) + `float32` PI controller
  holding ~10% active neurons and 0% dead neurons.
- `QKNormGQAAttention` at `L0, L4, L7` + O(T) `CausalEntityRotary`.

Includes fast `head_diagnostics()` (~15 ms) at step 0 and every eval step to verify
`lm_head` never collapses (`head_ER`, `logit_scale`, `emb_ER`, `act%`, `dead%`).

Usage:
  python -u sampler_v3/train_unified.py \
      --save_dir checkpoints_unified_v3 --epochs 1 --seq_len 512 --batch_size 16
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V3 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V3))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from cp_head_fixed import copy_target_logprob_fixed, cplm_loss_fixed
from fact_values import load_ngrams
from learning_metrics import fact_mask
from model_distill_clean import count_parameters
from model_sparse_cplm import CausalEntityRotary, build_entity_token_masks
from model_unified_sparse import UnifiedSparseConfig, UnifiedSparseStudentLM
from train_ce_phase2 import load_token_streams, sample_batch, set_seed

DCLM = "/home/opencode/workspace/clean_dataset/dclm1b_vital_pretrain.npz"
FACT_VALUES = str(V3 / "fact_values.txt")


def _eff_rank(mat: torch.Tensor) -> float:
    s = torch.linalg.svdvals(mat.float())
    p = s.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    return float(1.0 / p.pow(2).sum())


def build_diag_token_ids(tok) -> dict[str, tuple[int, int]]:
    def first_id(text: str) -> int:
        return tok.encode(text, add_special_tokens=False)[0]

    return {
        "FR_DE": (first_id("France"), first_id("Germany")),
        "Par_Ber": (first_id("Paris"), first_id("Berlin")),
        "May_Jun": (first_id("May"), first_id("June")),
        "dig_5_9": (tok.encode("1955", add_special_tokens=False)[-1], tok.encode("1599", add_special_tokens=False)[-1]),
    }


@torch.no_grad()
def run_diagnostics(model: UnifiedSparseStudentLM, diag_ids: dict[str, tuple[int, int]],
                    sample_size: int = 3000) -> dict[str, float | str]:
    """Fast (~15 ms) check that `lm_head`, `embed_tokens`, and sparse MLPs have not degraded."""
    dev = model.lm_head.weight.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(42)
    ridx = torch.randperm(model.cfg.vocab_size, generator=gen, device=dev)[:sample_size]

    w_head = F.normalize(model.lm_head.weight.detach().float()[ridx], dim=-1)
    w_emb_all = model.embed_tokens.full_weight().detach().float()
    w_sem_all = F.normalize(model.embed_tokens.sem_weight.detach().float(), dim=-1)

    head_er = _eff_rank(w_head)
    emb_er = _eff_rank(w_emb_all[ridx])
    sem_er = _eff_rank(w_sem_all[ridx])
    head_scale = float(model.lm_head.logit_scale)

    sub = w_head[:256]
    gram = sub @ sub.T
    off_diag = gram - torch.diag(gram.diag())
    head_abs_cos = float(off_diag.abs().sum() / (256 * 255))

    def pair_cos(mat: torch.Tensor, pair: tuple[int, int]) -> float:
        return float(F.cosine_similarity(mat[pair[0]], mat[pair[1]], dim=0))

    c_fr_de = pair_cos(w_emb_all, diag_ids["FR_DE"])
    c_par_ber = pair_cos(w_emb_all, diag_ids["Par_Ber"])
    c_may_jun = pair_cos(w_emb_all, diag_ids["May_Jun"])
    c_5_9 = pair_cos(w_emb_all, diag_ids["dig_5_9"])
    s_fr_de = pair_cos(w_sem_all, diag_ids["FR_DE"])

    act_vals = [blk.mlp.last_active_frac for blk in model.blocks]
    act_pct = 100.0 * (sum(act_vals) / max(1, len(act_vals)))
    dead_pct = 100.0 * sum(float((blk.mlp.neuron_ema < 0.005).float().mean()) for blk in model.blocks) / len(model.blocks)

    warns = []
    if head_er < 15.0:
        warns.append("HEAD_COLLAPSE")
    if emb_er < 300.0 or sem_er < 50.0:
        warns.append("EMB_COLLAPSE")
    if c_5_9 > 0.50:
        warns.append("DIGIT_COLLAPSE")
    status = "OK" if not warns else "WARN:" + ",".join(warns)

    return {
        "head_er": head_er,
        "head_scale": head_scale,
        "head_abs_cos": head_abs_cos,
        "emb_er": emb_er,
        "sem_er": sem_er,
        "c_fr_de": c_fr_de,
        "s_fr_de": s_fr_de,
        "c_par_ber": c_par_ber,
        "c_may_jun": c_may_jun,
        "c_5_9": c_5_9,
        "act_pct": act_pct,
        "dead_pct": dead_pct,
        "status": status,
    }


@torch.no_grad()
def evaluate_dclm(model: UnifiedSparseStudentLM, val_tokens, ngrams, batches: int,
                  batch_size: int, seq_len: int, device: str) -> dict[str, float]:
    model.eval()
    rng = np.random.RandomState(42)
    max_steps = max(1, (len(val_tokens) - 1) // (batch_size * seq_len))
    positions = rng.permutation(max_steps)[:batches].tolist()
    vocab = model.cfg.vocab_size

    s = {"cf": 0.0, "cr": 0.0, "pf": 0.0, "pr": 0.0, "nf": 0, "nr": 0}
    for pos in positions:
        x, y = sample_batch(val_tokens, batch_size, seq_len, pos, device, seed_base=42)
        out = model(x, return_final_hidden=True)
        logits_v = out["logits"][..., :vocab].float()
        plain = F.cross_entropy(logits_v.reshape(-1, vocab), y.reshape(-1), reduction="none").view_as(y)
        lp, _, _ = copy_target_logprob_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)
        nll = -lp
        m = fact_mask(y, ngrams)
        s["cf"] += float(nll[m].sum())
        s["cr"] += float(nll[~m].sum())
        s["pf"] += float(plain[m].sum())
        s["pr"] += float(plain[~m].sum())
        s["nf"] += int(m.sum())
        s["nr"] += int((~m).sum())

    model.train()
    nf, nr = max(1, s["nf"]), max(1, s["nr"])
    tot = max(1, s["nf"] + s["nr"])
    return {
        "cplm_ce": (s["cf"] + s["cr"]) / tot,
        "cplm_fact": s["cf"] / nf,
        "cplm_rest": s["cr"] / nr,
        "plain_ce": (s["pf"] + s["pr"]) / tot,
    }


def build_groups(model: UnifiedSparseStudentLM, lr: float, wd: float) -> list[dict]:
    groups = []
    no_decay_suffixes = (
        "sem_weight", "lm_head.weight", "fc1.weight", "bias",
        "logit_scale", "sink_state", "sink_key", "mag_log", "phase", "decay",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        p_wd = 0.0 if (p.ndim < 2 or "norm" in name or name.endswith(no_decay_suffixes)) else wd
        groups.append({"params": [p], "lr": lr, "base_lr": lr, "weight_decay": p_wd})
    return groups


def save_ckpt(path: Path, model: UnifiedSparseStudentLM, opt, step: int,
              val_metrics: dict, diag: dict) -> None:
    torch.save(
        {
            "step": step,
            "unified_sparse_config": dataclasses.asdict(model.cfg),
            "student_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "val": val_metrics,
            "diag": diag,
        },
        path,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz_path", default=DCLM)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--resume", default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=0, help="0 = full epochs")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--target_active", type=float, default=0.10)
    p.add_argument("--no_content_rope", action="store_true")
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
    diag_ids = build_diag_token_ids(tok)
    train_tokens, val_tokens, *_ = load_token_streams(args.npz_path, "train", "val")

    seqs_per_ep = max(1, (len(train_tokens) - 1) // args.seq_len)
    steps_per_ep = max(1, (seqs_per_ep + args.batch_size - 1) // args.batch_size)
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_ep

    cfg = UnifiedSparseConfig(
        situ_target_active=args.target_active,
        use_content_rope=not args.no_content_rope,
        dtype=torch.bfloat16 if args.device != "cpu" else torch.float32,
    )
    model = UnifiedSparseStudentLM(cfg, seed=args.seed).to(args.device)
    if isinstance(model.rotary, CausalEntityRotary):
        cap_dig, cont_a = build_entity_token_masks(tok, vocab_size=cfg.vocab_size)
        model.rotary.set_token_masks(cap_dig, cont_a)
    model.lm_head.init_unigram_bias(train_tokens)

    opt = torch.optim.AdamW(build_groups(model, args.lr, args.weight_decay), betas=(0.9, 0.95))
    start_step = 0
    best_ckpts: list[tuple[float, Path]] = []

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["student_state"])
        with torch.no_grad():
            for blk in model.blocks:
                th = blk.mlp.zero_threshold
                if float(th.max()) <= 0.97:
                    th.copy_(blk.mlp.beta * torch.atanh((th / blk.mlp.beta).clamp(-0.999, 0.999)))
        if "optimizer_state" in ck:
            opt.load_state_dict(ck["optimizer_state"])
        start_step = int(ck.get("step", 0))
        print(f"[unified_v3] resumed from {args.resume} at step={start_step}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[unified_v3] params={count_parameters(model)/1e6:.2f}M total_steps={total_steps} "
        f"seq={args.seq_len} bs={args.batch_size} target_active={cfg.situ_target_active:.0%} "
        f"content_rope={cfg.use_content_rope}",
        flush=True,
    )

    def log_diag(step_num: int, d: dict[str, float | str]) -> None:
        print(
            f"[DIAG ] step={step_num:6d} head_ER={d['head_er']:5.1f} scale={d['head_scale']:4.1f} "
            f"h|cos|={d['head_abs_cos']:.4f} | emb_ER={d['emb_er']:5.1f} sem_ER={d['sem_er']:5.1f} "
            f"cos(FR/DE)={d['c_fr_de']:+.3f}(sem:{d['s_fr_de']:+.3f}) cos(Par/Ber)={d['c_par_ber']:+.3f} "
            f"cos(May/Jun)={d['c_may_jun']:+.3f} cos(5/9)={d['c_5_9']:+.3f} | "
            f"act={d['act_pct']:4.1f}% dead={d['dead_pct']:4.1f}% {d['status']}",
            flush=True,
        )

    last_diag = run_diagnostics(model, diag_ids)
    log_diag(start_step, last_diag)

    t0 = time.time()
    loss_acc = 0.0
    for step in range(start_step + 1, total_steps + 1):
        if step <= args.warmup_steps:
            mult = step / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
            mult = max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult

        x, y = sample_batch(train_tokens, args.batch_size, args.seq_len, step - 1, args.device, seed_base=args.seed)
        out = model(x, return_final_hidden=True)
        loss = cplm_loss_fixed(out["final_hidden"], x, y, out["logits"], model.cp_head)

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
            last_diag = run_diagnostics(model, diag_ids)
            log_diag(step, last_diag)

        if step % args.eval_every == 0 or step == total_steps:
            val = evaluate_dclm(model, val_tokens, ngrams, args.eval_batches, args.batch_size, args.seq_len, args.device)
            print(
                f"[VAL  ] step={step:6d} cplm_ce={val['cplm_ce']:.4f} fact={val['cplm_fact']:.4f} "
                f"rest={val['cplm_rest']:.4f} plain={val['plain_ce']:.4f}",
                flush=True,
            )

            best_path = save_dir / f"best_step_{step:08d}_val_{val['cplm_ce']:.4f}.pt"
            save_ckpt(best_path, model, opt, step, val, last_diag)
            best_ckpts.append((val["cplm_ce"], best_path))
            best_ckpts.sort(key=lambda t: t[0])
            while len(best_ckpts) > args.keep_best_n:
                _, drop_path = best_ckpts.pop()
                if drop_path.exists():
                    drop_path.unlink()

        if step % args.save_every == 0:
            val_snap = evaluate_dclm(model, val_tokens, ngrams, 10, args.batch_size, args.seq_len, args.device)
            tmp_latest = save_dir / "latest.pt.tmp"
            latest_path = save_dir / "latest.pt"
            prev_path = save_dir / "latest_prev.pt"
            save_ckpt(tmp_latest, model, opt, step, val_snap, last_diag)
            if latest_path.exists():
                latest_path.replace(prev_path)
            tmp_latest.replace(latest_path)

    val_end = evaluate_dclm(model, val_tokens, ngrams, args.eval_batches, args.batch_size, args.seq_len, args.device)
    save_ckpt(save_dir / "final.pt", model, opt, total_steps, val_end, last_diag)
    print(f"[DONE ] saved {save_dir}/final.pt val_cplm_ce={val_end['cplm_ce']:.4f} head_ER={last_diag['head_er']:.1f} emb_ER={last_diag['emb_er']:.1f}", flush=True)


if __name__ == "__main__":
    main()
