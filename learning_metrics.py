"""Batch-level learning metrics.

Three numbers per log step:

  gold_logit  mean raw LM logit of the gold token
  known       share of tokens the model assigns p > 0.5
  copy_gate   mean contribution of the copy head (0 without a copy head)

The gold logit is taken from the LM head only: the copy head can answer without
the model internalising anything, so it must not inflate the learning signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

KNOWN_PROB = 0.5


def gather_gold_logits(lm_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Raw LM logit of each gold target: [B, T, V(+1)] x [B, T] -> [B, T].

    A target id is always in [0, V), so a trailing <copy> column can never be
    read as a gold logit.
    """
    return lm_logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def known_mask(gold_logprob: torch.Tensor) -> torch.Tensor:
    """Which tokens the model is confident about: p(gold) > 0.5."""
    return gold_logprob.float().exp() > KNOWN_PROB


def gold_metrics(
    gold_logit: torch.Tensor,
    gold_logprob: torch.Tensor,
    copy_gate: torch.Tensor | None = None,
) -> dict[str, float]:
    """Log-friendly scalars: confidence, share known, copy contribution."""
    return {
        "gold_logit": gold_logit.float().mean().item(),
        "known": known_mask(gold_logprob).float().mean().item(),
        "copy_gate": copy_gate.float().mean().item() if copy_gate is not None else 0.0,
    }


def format_metrics(values: dict[str, float]) -> str:
    """`name=value` pairs for one log line."""
    return " ".join(f"{name}={value:.3f}" for name, value in values.items())


class ForgetTracker:
    """Best gold logit seen so far for each fact token, and the penalty for it.

    The model is punished for going below its own best: a fact token that was
    once predicted with logit 8 and is now at 5 adds `8 - 5 = 3` to the loss.
    Only fact tokens are tracked, so the penalty is a pure forgetting signal.
    """

    def __init__(self, vocab_size: int, device):
        self.best = torch.full((vocab_size,), -float("inf"), device=device)

    def penalty(
        self,
        targets: torch.Tensor,
        gold_logit: torch.Tensor,
        mask: torch.Tensor,
        clip: float = 1.0,
    ) -> torch.Tensor:
        """`min(clip, max(0, best - now))` on fact positions, zero elsewhere.

        No `torch.no_grad` here: the gradient must flow into `gold_logit`, that
        is the whole point of the penalty. `best` is a leaf buffer, so it only
        contributes a constant.

        The clip matters: `best` is the easiest context ever seen for that token
        id, so a hard context can be many logits below it. Without a cap the
        penalty would drown the language modelling loss.
        """
        drop = torch.clamp(self.best[targets] - gold_logit.float(), min=0.0, max=clip)
        return drop * mask

    @torch.no_grad()
    def update(self, targets: torch.Tensor, gold_logit: torch.Tensor, mask: torch.Tensor) -> None:
        """Raise the best logit for the fact tokens seen in this batch."""
        if not bool(mask.any()):
            return
        self.best.scatter_reduce_(
            0,
            targets[mask],
            gold_logit.detach().float()[mask],
            reduce="amax",
            include_self=True,
        )


def token_weight(targets: torch.Tensor, ngrams: list[tuple[int, ...]], gain: float) -> torch.Tensor:
    """Per-token loss weight: 1 + gain on fact tokens, 1 everywhere else.

    `ngrams` are token-id sequences of the fact values (e.g. `Paris`, `1789`),
    so both single-token and multi-token values match. Only raises the weight,
    never lowers it.
    """
    mask = fact_mask(targets, ngrams)
    return 1.0 + gain * mask.float()


def lr_boost(
    known_now: float,
    known_mean: float,
    known_std: float,
    gain: float = 0.5,
    max_scale: float = 2.0,
) -> float:
    """LR multiplier (>= 1) for batches the model knows less than usual.

    The gap is measured in standard deviations, so the boost adapts to the real
    spread of `known` instead of a fixed raw difference:

      z = max(0, (mean - known_now) / std)
      scale = clamp(1 + gain * z, 1, max_scale)

    Batches at or above average stay at 1.0 — the LR is never lowered.
    """
    z = max(0.0, (known_mean - known_now) / max(known_std, 1e-6))
    return min(max_scale, max(1.0, 1.0 + gain * z))


def fact_mask(targets: torch.Tensor, ngrams: list[tuple[int, ...]]) -> torch.Tensor:
    """True at every gold position that belongs to an occurrence of a fact value."""
    mask = torch.zeros_like(targets, dtype=torch.bool)
    by_length: dict[int, list[tuple[int, ...]]] = {}
    for gram in ngrams:
        if 0 < len(gram) <= targets.size(1):
            by_length.setdefault(len(gram), []).append(gram)
    for length, grams in by_length.items():
        ids = torch.tensor(grams, dtype=targets.dtype, device=targets.device)
        windows = targets.unfold(1, length, 1)  # [B, W, L]
        hit = (windows.unsqueeze(2) == ids).all(-1).any(-1)  # [B, W]
        for offset in range(length):
            mask[:, offset : offset + hit.size(1)] |= hit
    return mask


def weighted_mean(losses: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Mean of per-token losses under per-token weights, normalized by their sum."""
    return (losses * weight).sum() / weight.sum().clamp_min(1e-8)


# -----------------------------------------------------------------------------
# Re-check: does the model still remember what it saw?
# -----------------------------------------------------------------------------


@dataclass
class SeenBatch:
    """A batch the model trained on, kept so it can be scored again later."""

    step: int
    input_ids: torch.Tensor
    labels: torch.Tensor
    first_logit: float
    first_known: torch.Tensor  # bool mask, one entry per token
    first_token_logit: torch.Tensor  # per-token gold logit, one entry per token
    best_logit: float = 0.0
    last_logit: float = 0.0
    last_known: torch.Tensor | None = None
    last_token_logit: torch.Tensor | None = None
    best_token_logit: torch.Tensor | None = None
    ever_known: torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.best_logit = self.first_logit
        self.last_logit = self.first_logit
        self.last_known = self.first_known
        self.last_token_logit = self.first_token_logit
        self.best_token_logit = self.first_token_logit.clone()
        self.ever_known = self.first_known.clone()

    def observe(
        self, gold_logit: float, known: torch.Tensor, token_logit: torch.Tensor
    ) -> None:
        self.last_logit = gold_logit
        self.last_known = known
        self.last_token_logit = token_logit
        self.best_logit = max(self.best_logit, gold_logit)
        self.best_token_logit = torch.maximum(self.best_token_logit, token_logit)
        self.ever_known = self.ever_known | known

    def forget(self) -> float:
        """Gold logit lost since the best measurement (forgetting)."""
        return self.best_logit - self.last_logit

    def retained_tokens(self) -> int:
        """Tokens known now and already known when the batch was first seen."""
        return int((self.last_known & self.first_known).sum().item())


class RecheckSet:
    """A fixed sample of seen batches, re-scored to measure forgetting.

    `gold_logit` at first sighting is kept as the reference; `forget` is how
    far below the best measurement the batch has fallen. No gradients: a
    re-check is forward only.
    """

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.batches: list[SeenBatch] = []

    def remember(
        self,
        step: int,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        gold_logit: float,
        known_mask: torch.Tensor,
        token_logit: torch.Tensor | None = None,
    ) -> bool:
        """Store a batch if there is room; returns whether it was stored."""
        if len(self.batches) >= self.capacity:
            return False
        if token_logit is None:
            token_logit = torch.zeros_like(known_mask, dtype=torch.float32)
        self.batches.append(
            SeenBatch(int(step), input_ids, labels, float(gold_logit), known_mask, token_logit)
        )
        return True

    def recheck(self, measure) -> None:
        """Re-score every stored batch; `measure(input_ids, labels) -> (logit, mask, token_logit)`."""
        for batch in self.batches:
            gold_logit, known_mask, token_logit = measure(batch.input_ids, batch.labels)
            batch.observe(gold_logit, known_mask, token_logit)

    def summary(self) -> dict[str, float]:
        if not self.batches:
            return {
                "batches": 0,
                "forget": 0.0,
                "known": 0.0,
                "retention": math.nan,
            }
        known_now = sum(
            b.last_known.float().mean().item() for b in self.batches
        ) / len(self.batches)
        retained = sum(b.retained_tokens() for b in self.batches)
        known_first = sum(int(b.first_known.sum().item()) for b in self.batches)
        return {
            "batches": len(self.batches),
            "forget": sum(b.forget() for b in self.batches) / len(self.batches),
            "known": known_now,
            "retention": retained / known_first if known_first > 0 else math.nan,
        }


def select_forgotten(batches: list[SeenBatch], k: int) -> list[tuple[float, int, int, int]]:
    """Tokens known at some point but not now, biggest logit drop first.

    Returns (drop, batch_index, row, col) records, at most `k`.
    """
    found: list[tuple[float, int, int, int]] = []
    for batch_index, batch in enumerate(batches):
        mask = batch.ever_known & ~batch.last_known
        if not mask.any():
            continue
        drop = (batch.best_token_logit - batch.last_token_logit).masked_fill(
            ~mask, float("-inf")
        )
        values, flat = torch.topk(drop.reshape(-1), min(k, int(mask.sum())))
        width = drop.shape[1]
        for value, index in zip(values.tolist(), flat.tolist()):
            row, col = divmod(index, width)
            found.append((value, batch_index, row, col))
    found.sort(key=lambda record: record[0], reverse=True)
    return found[:k]


def select_hard(batches: list[SeenBatch], k: int) -> list[tuple[float, int, int, int]]:
    """Tokens the model never learned, lowest final gold logit first.

    Returns (logit, batch_index, row, col) records, at most `k`.
    """
    found: list[tuple[float, int, int, int]] = []
    for batch_index, batch in enumerate(batches):
        mask = ~batch.ever_known
        if not mask.any():
            continue
        score = batch.last_token_logit.masked_fill(~mask, float("inf"))
        values, flat = torch.topk(-score.reshape(-1), min(k, int(mask.sum())))
        width = score.shape[1]
        for value, index in zip(values.tolist(), flat.tolist()):
            row, col = divmod(index, width)
            found.append((-value, batch_index, row, col))
    found.sort(key=lambda record: record[0])
    return found[:k]


def format_recheck(summary: dict[str, float]) -> str:
    """One `[recheck]` line; retention is `-` until something is known."""
    retention = summary["retention"]
    retention_text = f"{retention:.2f}" if math.isfinite(retention) else "-"
    return (
        f"batches={summary['batches']} "
        f"forget={summary['forget']:+.3f} known={summary['known']:.3f} "
        f"retention={retention_text}"
    )
