"""CE-only training with phase2 embedding initialization.

Design goals:
- load token embedding from phase2 baseline
- keep lm_head separate (untied)
- no distillation / no teacher
- cosine LR schedule with warmup
- low embedding LR, normal LR for the rest
- monitor embedding drift, head drift, val CE, and nearest neighbors
- save slim rolling checkpoints to avoid disk pressure
- keep the top-3 best checkpoints by val CE, including optimizer state

This script is intended for a single clean pass over the DCLM train split
(`--epochs 1` by default).
"""

from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer

from model_distill_clean import StudentCausalLM, StudentConfig, count_parameters, spectral_lowpass_init_v3


_SAMPLER_STATE: dict[int, dict[str, object]] = {}


def load_token_streams(npz_path: str, train_split: str, val_split: str):
    data = np.load(npz_path, allow_pickle=True)
    train_tokens = data[train_split].astype(np.int64)
    val_tokens = data[val_split].astype(np.int64)
    eos_id = int(data["eos_id"])
    pad_id = int(data["pad_id"])
    max_tokens = int(data["max_tokens"])
    vocab_size = int(data["vocab_size"])
    return train_tokens, val_tokens, eos_id, pad_id, max_tokens, vocab_size


def sample_batch(src, batch_size, seq_len, global_pos, device, seed_base=0):
    state = _SAMPLER_STATE.setdefault(id(src), {"indices": None, "epoch": -1})
    seqs_per_epoch = (len(src) - 1) // seq_len
    steps_per_epoch = max(1, (seqs_per_epoch + batch_size - 1) // batch_size)
    epoch = global_pos // steps_per_epoch
    if epoch != state["epoch"]:
        rng = np.random.RandomState((seed_base * 1000003) + epoch)
        state["indices"] = rng.permutation(seqs_per_epoch)
        state["epoch"] = epoch
    local = (global_pos % steps_per_epoch) * batch_size
    idx = state["indices"][local : local + batch_size] * seq_len
    x = np.stack([src[s : s + seq_len] for s in idx])
    y = np.stack([src[s + 1 : s + 1 + seq_len] for s in idx])
    return (
        torch.from_numpy(x.astype(np.int64)).to(device),
        torch.from_numpy(y.astype(np.int64)).to(device),
    )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_layer_types(s: str, num_layers: int) -> List[str]:
    items = [x.strip() for x in s.split(",") if x.strip()]
    if len(items) == 1:
        items = items * num_layers
    if len(items) != num_layers:
        raise ValueError(f"layer_types must have length 1 or {num_layers}, got {len(items)}")
    allowed = {"attention", "spectral", "conv"}
    for lt in items:
        if lt not in allowed:
            raise ValueError(f"unknown layer type: {lt}; allowed={sorted(allowed)}")
    return items


def checkpoint_path(save_dir: Path, step: int) -> Path:
    return save_dir / f"step_{step:08d}.pt"


def save_checkpoint(
    path: Path,
    step: int,
    student: StudentCausalLM,
    optimizer,
    args,
    keep_optimizer: bool = False,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "student_config": asdict(student.cfg),
        "student_state": student.state_dict(),
        "args": vars(args),
    }
    if keep_optimizer:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def safe_remove(path: Path):
    try:
        path.unlink()
    except OSError:
        pass


def latest_checkpoint(save_dir: Path) -> Optional[Path]:
    if not save_dir.exists():
        return None
    ckpts = sorted(save_dir.glob("step_*.pt"))
    return ckpts[-1] if ckpts else None


def checkpoint_is_compatible(ckpt: dict, student: StudentCausalLM) -> bool:
    state = ckpt.get("student_state", {})
    for name, param in student.state_dict().items():
        if name not in state:
            return False
        if tuple(state[name].shape) != tuple(param.shape):
            return False
    return True


def format_val_tag(val_ce: float) -> str:
    if math.isnan(val_ce):
        return "nan"
    return f"{val_ce:.4f}".replace("/", "_")


def update_best_checkpoints(
    best_records: list[tuple[float, int, Path]],
    save_dir: Path,
    step: int,
    val_ce: float,
    student: StudentCausalLM,
    optimizer,
    args,
    keep_best_n: int,
):
    if math.isnan(val_ce):
        return best_records

    keep_best_n = max(1, int(keep_best_n))
    existing_steps = {s for _, s, _ in best_records}
    if step in existing_steps:
        return best_records

    candidate_path = save_dir / f"best_step_{step:08d}_val_{format_val_tag(val_ce)}.pt"
    candidate = (float(val_ce), int(step), candidate_path)

    if len(best_records) < keep_best_n or val_ce < max(best_records, key=lambda x: x[0])[0]:
        save_checkpoint(candidate_path, step, student, optimizer, args, keep_optimizer=True)
        best_records.append(candidate)
        best_records.sort(key=lambda x: x[0])

        while len(best_records) > keep_best_n:
            worst = best_records.pop(-1)
            if worst[2] != candidate_path:
                safe_remove(worst[2])

        print(f"[best] saved {candidate_path} (val_ce={val_ce:.4f})")

    return best_records


def load_embedding_init(student: StudentCausalLM, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "embed_tokens.weight" in obj:
            weight = obj["embed_tokens.weight"]
        elif "weight" in obj:
            weight = obj["weight"]
        else:
            raise KeyError(f"No embedding weight found in {path}; keys={list(obj.keys())}")
    elif torch.is_tensor(obj):
        weight = obj
    else:
        raise TypeError(f"Unsupported embedding init type: {type(obj)}")

    if tuple(weight.shape) != tuple(student.embed_tokens.weight.shape):
        raise ValueError(
            f"Embedding shape mismatch: file={tuple(weight.shape)} model={tuple(student.embed_tokens.weight.shape)}"
        )
    with torch.no_grad():
        student.embed_tokens.weight.copy_(weight.to(dtype=student.embed_tokens.weight.dtype))


def evaluate_ce(student: StudentCausalLM, val_tokens, batch_size: int, seq_len: int, device: str, vocab_size: int, max_batches: int = 20) -> float:
    student.eval()
    losses = []
    rng = np.random.RandomState(42)
    max_steps = max(1, (len(val_tokens) - 1) // (batch_size * seq_len))
    positions = rng.permutation(max_steps)[:max_batches].tolist()
    with torch.no_grad():
        for pos in positions:
            x, y = sample_batch(val_tokens, batch_size, seq_len, int(pos), device, seed_base=42)
            logits = student(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
            losses.append(loss.item())
    student.train()
    return float(np.mean(losses)) if losses else math.nan


def make_drift_probe(vocab_size: int, probe_size: int, seed: int = 1234) -> torch.Tensor:
    probe_size = min(int(probe_size), int(vocab_size))
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(vocab_size, generator=g)[:probe_size]


def drift_metrics(current: torch.Tensor, initial: torch.Tensor, probe_ids: torch.Tensor) -> dict:
    cur = current.detach().float().cpu()[probe_ids.cpu()]
    init = initial[probe_ids.cpu()]
    cos = F.cosine_similarity(cur, init, dim=-1).mean().item()
    rel_l2 = (cur - init).norm(dim=-1).mean().div(init.norm(dim=-1).mean().clamp_min(1e-12)).item()
    abs_l2 = (cur - init).norm(dim=-1).mean().item()
    return {"cos": cos, "rel_l2": rel_l2, "abs_l2": abs_l2}


def param_norm(params) -> float:
    total = 0.0
    for p in params:
        if p is None:
            continue
        total += float(p.detach().float().pow(2).sum().item())
    return math.sqrt(total)


def grad_norm(params) -> float:
    total = 0.0
    for p in params:
        if p is None or p.grad is None:
            continue
        total += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(total)


def tensor_stats(x: torch.Tensor) -> dict:
    xf = x.detach().float()
    return {
        "mean": xf.mean().item(),
        "std": xf.std(unbiased=False).item(),
        "min": xf.min().item(),
        "max": xf.max().item(),
        "norm": xf.norm().item(),
    }


def token_vector_from_query(tok: AutoTokenizer, emb: torch.Tensor, query: str) -> torch.Tensor:
    if query.startswith("id:"):
        tid = int(query.split(":", 1)[1])
        vec = emb[tid]
    else:
        ids = tok.encode(query, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Query produced no tokens: {query!r}")
        vec = emb[torch.tensor(ids, dtype=torch.long)].mean(dim=0)
    return F.normalize(vec, dim=-1)


def nearest_neighbors_report(
    tok: AutoTokenizer,
    emb: torch.Tensor,
    queries: Sequence[str],
    topk: int = 10,
):
    emb = F.normalize(emb.detach().float().cpu(), dim=-1)
    for q in queries:
        qvec = token_vector_from_query(tok, emb, q)
        sims = emb @ qvec
        vals, idx = torch.topk(sims, k=topk)
        print(f"[nn] query={q!r}")
        if not q.startswith("id:"):
            ids = tok.encode(q, add_special_tokens=False)
            print(f"     ids={ids} decode={tok.decode(ids)!r}")
        else:
            print(f"     token_id={int(q.split(':',1)[1])}")
        for rank, (i, v) in enumerate(zip(idx.tolist(), vals.tolist()), start=1):
            print(f"      {rank:>2}. id={i:5d} sim={v: .4f} token={tok.decode([i])!r}")


def build_scheduler(optimizer, warmup_steps: int, total_steps: int):
    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(1, int(total_steps))

    def lr_lambda(step: int):
        if total_steps <= 1:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz_path", type=str, default="/home/opencode/workspace/clean_dataset/dclm1b_vital_pretrain.npz")
    p.add_argument("--train_split", type=str, default="train")
    p.add_argument("--val_split", type=str, default="val")
    p.add_argument("--save_dir", type=str, default="checkpoints_ce_phase2")
    p.add_argument("--resume", type=str, default="auto", help='"auto" or path to checkpoint')
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])

    p.add_argument("--hidden_size", type=int, default=768)
    p.add_argument("--intermediate_size", type=int, default=2048)
    p.add_argument("--num_layers", type=int, default=8)
    p.add_argument("--num_heads", type=int, default=12)
    p.add_argument("--num_kv_heads", type=int, default=4)
    p.add_argument("--max_position_embeddings", type=int, default=2048)
    p.add_argument("--rope_theta", type=float, default=10000.0)
    p.add_argument("--rope_spectrum", type=str, default="zeta", choices=["zeta", "geometric"])
    p.add_argument("--layer_types", type=str, default="attention,conv,conv,spectral,attention,conv,conv,spectral")
    p.add_argument("--spectral_tau", type=float, default=8.0, help="low-pass init tau for spectral blocks")

    p.add_argument("--embedding_init_path", type=str, default="/home/opencode/workspace/distill_embeding/phase2_embedding_init.pt")
    p.add_argument("--copy_head_from_embedding", action="store_true", help="copy phase2 embedding into lm_head at init, but keep untied")

    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_train_tokens", type=int, default=None, help="stop after this many training tokens (approx.)")

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--emb_lr_mult", type=float, default=0.1, help="smaller LR multiplier for embedding only")
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--head_weight_decay", type=float, default=0.005)
    p.add_argument("--spectral_weight_decay", type=float, default=0.01, help="weight decay only for spectral block params (default 0.01)")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--warmup_steps", type=int, default=15000)

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--log_every", type=int, default=250, help="print train loss every N optimizer steps")
    p.add_argument("--head_probe_every", type=int, default=2500, help="print head/embedding gradient and norm diagnostics every N optimizer steps")
    p.add_argument("--save_every", type=int, default=10000)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_batches", type=int, default=20)
    p.add_argument("--drift_every", type=int, default=4000)
    p.add_argument("--drift_probe_size", type=int, default=2048)
    p.add_argument("--nn_every", type=int, default=4000, help="print nearest neighbors every N optimizer steps")
    p.add_argument("--nn_topk", type=int, default=10)
    p.add_argument("--nn_queries", type=str, default="computer,data,language,model,token,information")

    p.add_argument("--keep_optimizer", action="store_true", help="store optimizer state in checkpoints (uses more disk)")
    p.add_argument("--keep_last_n", type=int, default=1, help="delete older checkpoints and keep only the newest N")
    p.add_argument("--keep_best_n", type=int, default=3, help="keep top-N best checkpoints by val CE with optimizer state")

    args = p.parse_args()

    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype == "bf16":
        model_dtype = torch.bfloat16
    elif args.dtype == "fp16":
        model_dtype = torch.float16
    else:
        model_dtype = torch.float32

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf", use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_stream, val_stream, eos_id, pad_id, max_tokens, data_vocab_size = load_token_streams(
        args.npz_path, args.train_split, args.val_split
    )
    model_vocab_size = 32000
    if train_stream.max() >= model_vocab_size or val_stream.max() >= model_vocab_size:
        raise ValueError(
            f"Dataset contains token ids >= {model_vocab_size}; max train={int(train_stream.max())} max val={int(val_stream.max())}"
        )
    print(
        f"Data: train={len(train_stream):,} val={len(val_stream):,} eos={eos_id} pad={pad_id} "
        f"dataset_vocab={data_vocab_size} model_vocab={model_vocab_size} max_tokens={max_tokens}"
    )

    layer_types = parse_layer_types(args.layer_types, args.num_layers)
    cfg = StudentConfig(
        vocab_size=model_vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_kv_heads,
        max_position_embeddings=args.max_position_embeddings,
        rope_theta=args.rope_theta,
        rope_spectrum=args.rope_spectrum,
        tie_word_embeddings=False,
        dtype=model_dtype,
        layer_types=layer_types,
    )
    student = StudentCausalLM(cfg).to(device)
    for blk in student.blocks:
        if getattr(blk, "layer_type", None) == "spectral":
            spectral_lowpass_init_v3(blk.mix, tau=args.spectral_tau)
    load_embedding_init(student, Path(args.embedding_init_path))
    if args.copy_head_from_embedding:
        with torch.no_grad():
            student.lm_head.weight.copy_(student.embed_tokens.weight)

    embed_init = student.embed_tokens.weight.detach().float().cpu().clone()
    head_init = student.lm_head.weight.detach().float().cpu().clone()
    probe_ids = make_drift_probe(cfg.vocab_size, args.drift_probe_size, seed=args.seed)

    print("Student params:", count_parameters(student))
    print("Student config:", cfg)
    print("Layer types:", layer_types)
    print(f"Embedding init: {args.embedding_init_path}")
    print("Training mode: CE-only, no distillation")

    emb_params = list(student.embed_tokens.parameters())
    head_params = list(student.lm_head.parameters())
    emb_param_ids = {id(p) for p in emb_params}
    head_param_ids = {id(p) for p in head_params}
    # spectral block params: only the .mix of blocks whose layer_type == "spectral"
    spectral_params = []
    for blk in student.blocks:
        if getattr(blk, "layer_type", None) == "spectral":
            spectral_params.extend(list(blk.mix.parameters()))
    spectral_param_ids = {id(p) for p in spectral_params}
    main_params = [
        p for p in student.parameters()
        if p.requires_grad
        and id(p) not in emb_param_ids
        and id(p) not in head_param_ids
        and id(p) not in spectral_param_ids
    ]

    optimizer = torch.optim.AdamW(
        [
            {"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.lr, "weight_decay": args.head_weight_decay},
            {"params": spectral_params, "lr": args.lr, "weight_decay": args.spectral_weight_decay},
            {"params": emb_params, "lr": args.lr * args.emb_lr_mult, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    seqs_per_epoch = max(1, (len(train_stream) - 1) // args.seq_len)
    microbatches_per_epoch = max(1, (seqs_per_epoch + args.batch_size - 1) // args.batch_size)
    updates_per_epoch = max(1, (microbatches_per_epoch + args.grad_accum_steps - 1) // args.grad_accum_steps)
    steps_per_epoch = microbatches_per_epoch
    total_optim_steps = max(1, args.epochs * updates_per_epoch)
    scheduler = build_scheduler(optimizer, warmup_steps=args.warmup_steps, total_steps=total_optim_steps)

    start_step = 0
    start_epoch = 0
    start_batch = 0
    if args.resume:
        ckpt_path = latest_checkpoint(save_dir) if args.resume == "auto" else Path(args.resume)
        if ckpt_path is not None and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu")
            if checkpoint_is_compatible(ckpt, student):
                has_optim = "optimizer_state" in ckpt
                if not has_optim and args.resume == "auto":
                    print(f"[resume] skipped {ckpt_path} (no optimizer_state; auto-resume requires optimizer state)")
                else:
                    student.load_state_dict(ckpt["student_state"])
                    if has_optim:
                        optimizer.load_state_dict(ckpt["optimizer_state"])
                    start_step = int(ckpt.get("step", 0))
                    start_microbatch = start_step * max(1, args.grad_accum_steps)
                    start_epoch = start_microbatch // max(1, steps_per_epoch)
                    start_batch = start_microbatch % max(1, steps_per_epoch)
                    for _ in range(start_step):
                        scheduler.step()
                    print(f"[resume] loaded {ckpt_path} at step {start_step}")
            else:
                print(f"[resume] skipped incompatible checkpoint {ckpt_path} (old vocab/config)")

    train_tokens = 0
    optimizer_step = start_step
    best_records: list[tuple[float, int, Path]] = []
    student.train()

    def maybe_prune_checkpoints():
        keep_n = max(1, int(args.keep_last_n))
        ckpts = sorted(save_dir.glob("step_*.pt"))
        if len(ckpts) > keep_n:
            for old in ckpts[:-keep_n]:
                safe_remove(old)

    for epoch in range(start_epoch, args.epochs):
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        accum_loss = 0.0
        accum_ce = 0.0

        batch_begin = start_batch if epoch == start_epoch else 0
        for batch_idx in range(batch_begin, steps_per_epoch):
            global_step = epoch * steps_per_epoch + batch_idx
            if args.max_train_tokens is not None and global_step * args.batch_size * args.seq_len >= args.max_train_tokens:
                break

            input_ids, labels = sample_batch(train_stream, args.batch_size, args.seq_len, global_step, device, seed_base=0)

            logits = student(input_ids)["logits"]
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

            loss = ce_loss / max(1, args.grad_accum_steps)
            loss.backward()

            accum_count += 1
            accum_loss += float(ce_loss.item())
            accum_ce += float(ce_loss.item())

            is_update = accum_count >= args.grad_accum_steps
            is_last_batch = batch_idx + 1 == steps_per_epoch

            if is_update or is_last_batch:
                next_step = optimizer_step + 1
                if args.head_probe_every > 0 and next_step % args.head_probe_every == 0:
                    # diagnostics before clipping / optimizer step
                    head_stats = tensor_stats(student.lm_head.weight)
                    emb_stats = tensor_stats(student.embed_tokens.weight)
                    head_gn = grad_norm(student.lm_head.parameters())
                    emb_gn = grad_norm(student.embed_tokens.parameters())
                    main_gn = grad_norm(main_params)
                    with torch.no_grad():
                        probe_out = student(input_ids, return_final_hidden=True)
                        hidden_stats = tensor_stats(probe_out["final_hidden"])
                        logits_stats = tensor_stats(probe_out["logits"])
                    print(
                        f"[head] step={optimizer_step} "
                        f"head_w_norm={head_stats['norm']:.4f} head_g_norm={head_gn:.4f} "
                        f"emb_w_norm={emb_stats['norm']:.4f} emb_g_norm={emb_gn:.4f} "
                        f"main_g_norm={main_gn:.4f} hidden_norm={hidden_stats['norm']:.4f} "
                        f"hidden_std={hidden_stats['std']:.4f} logits_std={logits_stats['std']:.4f} logits_max={logits_stats['max']:.4f}"
                    )

                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                optimizer_step += 1

                if args.log_every > 0 and optimizer_step % args.log_every == 0:
                    print(
                        f"step={optimizer_step} epoch={epoch+1}/{args.epochs} "
                        f"loss={accum_loss:.4f} ce={accum_ce:.4f} lr={scheduler.get_last_lr()[0]:.6g}"
                    )

                if optimizer_step % args.eval_every == 0:
                    val_ce = evaluate_ce(student, val_stream, args.batch_size, args.seq_len, device=device, vocab_size=model_vocab_size, max_batches=args.eval_batches)
                    print(f"[val] step={optimizer_step} ce={val_ce:.4f}")
                    best_records = update_best_checkpoints(
                        best_records,
                        save_dir,
                        optimizer_step,
                        val_ce,
                        student,
                        optimizer,
                        args,
                        keep_best_n=args.keep_best_n,
                    )

                if optimizer_step % args.drift_every == 0:
                    emb_drift = drift_metrics(student.embed_tokens.weight, embed_init, probe_ids)
                    head_drift = drift_metrics(student.lm_head.weight, head_init, probe_ids)
                    print(
                        f"[drift] step={optimizer_step} "
                        f"emb_cos={emb_drift['cos']:.4f} emb_rel_l2={emb_drift['rel_l2']:.4f} emb_abs_l2={emb_drift['abs_l2']:.4f} "
                        f"head_cos={head_drift['cos']:.4f} head_rel_l2={head_drift['rel_l2']:.4f} head_abs_l2={head_drift['abs_l2']:.4f}"
                    )

                if optimizer_step % args.nn_every == 0:
                    queries = [q.strip() for q in args.nn_queries.split(",") if q.strip()]
                    nearest_neighbors_report(tokenizer, student.embed_tokens.weight, queries, topk=args.nn_topk)

                if optimizer_step % args.save_every == 0:
                    ckpt_path = checkpoint_path(save_dir, optimizer_step)
                    save_checkpoint(ckpt_path, optimizer_step, student, optimizer, args, keep_optimizer=args.keep_optimizer)
                    maybe_prune_checkpoints()
                    print(f"[save] {ckpt_path}")

                accum_count = 0
                accum_loss = 0.0
                accum_ce = 0.0

        start_batch = 0

        if args.max_train_tokens is not None and (epoch + 1) * steps_per_epoch * args.batch_size * args.seq_len >= args.max_train_tokens:
            break

    final_path = save_dir / f"final_step_{optimizer_step:08d}.pt"
    save_checkpoint(final_path, optimizer_step, student, optimizer, args, keep_optimizer=args.keep_optimizer)
    maybe_prune_checkpoints()
    print(f"[done] saved {final_path}")

    val_ce = evaluate_ce(student, val_stream, args.batch_size, args.seq_len, device=device, vocab_size=model_vocab_size, max_batches=args.eval_batches)
    print(f"[final val] ce={val_ce:.4f}")
    best_records = update_best_checkpoints(
        best_records,
        save_dir,
        optimizer_step,
        val_ce,
        student,
        optimizer,
        args,
        keep_best_n=args.keep_best_n,
    )
    emb_drift = drift_metrics(student.embed_tokens.weight, embed_init, probe_ids)
    head_drift = drift_metrics(student.lm_head.weight, head_init, probe_ids)
    print(
        f"[final drift] emb_cos={emb_drift['cos']:.4f} emb_rel_l2={emb_drift['rel_l2']:.4f} emb_abs_l2={emb_drift['abs_l2']:.4f} "
        f"head_cos={head_drift['cos']:.4f} head_rel_l2={head_drift['rel_l2']:.4f} head_abs_l2={head_drift['abs_l2']:.4f}"
    )
    nearest_neighbors_report(tokenizer, student.embed_tokens.weight, [q.strip() for q in args.nn_queries.split(",") if q.strip()], topk=args.nn_topk)


if __name__ == "__main__":
    main()
