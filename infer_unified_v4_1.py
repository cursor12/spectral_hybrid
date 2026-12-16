"""Inference CLI wrapper for `UnifiedV41StudentLM` (`sampler_v4_1/`) with CP-head Beam Search."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V41 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V41))

import torch
import torch.nn.functional as F
import inference
from model_unified_v4_1 import UnifiedV41Config, UnifiedV41StudentLM

_orig_load = inference.load_student
_orig_score = inference.score_sequence


class _FastGenWrapper(torch.nn.Module):
    def __init__(self, inner: UnifiedV41StudentLM):
        super().__init__()
        self.inner = inner
        self.cfg = inner.cfg
        self.cp_head = inner.cp_head
        self.lm_head = inner.lm_head
        self._full_logits = False

    def forward(self, input_ids: torch.Tensor, **kwargs):
        return self.inner(input_ids, logits_last_only=not self._full_logits, **kwargs)


def _wrapped_score_sequence(model, *args, **kwargs):
    if isinstance(model, _FastGenWrapper):
        model._full_logits = True
        try:
            return _orig_score(model, *args, **kwargs)
        finally:
            model._full_logits = False
    return _orig_score(model, *args, **kwargs)


def load_v41(ckpt_path: Path, device: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "unified_v4_1_config" in ck:
        cfg_dict = dict(ck["unified_v4_1_config"])
        cfg_dict["dtype"] = torch.bfloat16 if device != "cpu" else torch.float32
        cfg = UnifiedV41Config(**cfg_dict)
        model = UnifiedV41StudentLM(cfg).to(device)
        model.load_state_dict(ck["student_state"])
        model.eval()
        return _FastGenWrapper(model).eval(), cfg
    return _orig_load(ckpt_path, device)


@torch.inference_mode()
def beam_search_generate(
    model,
    prompt_ids: list[int],
    *,
    beam_width: int = 6,
    length_penalty: float = 0.7,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    temp_lm: float | None = None,
    temp_cp: float | None = None,
    sampler: str = "cp",
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    no_repeat_ngram: int = 0,
) -> list[int]:
    device = next(model.parameters()).device
    use_cp = getattr(model, "cp_head", None) is not None and sampler != "lm"
    t_lm = max(1e-3, float(temperature) if temp_lm is None else float(temp_lm))
    t_cp = max(1e-3, float(temperature) if temp_cp is None else float(temp_cp))

    prompt_len = len(prompt_ids)
    active: list[tuple[float, list[int]]] = [(0.0, list(prompt_ids))]
    finished: list[tuple[float, list[int]]] = []

    def norm_score(raw_lp: float, seq: list[int]) -> float:
        gen_len = max(1, len(seq) - prompt_len)
        return raw_lp / (gen_len ** length_penalty)

    for _ in range(max_new_tokens):
        if not active:
            break
        x = torch.tensor([seq for _, seq in active], dtype=torch.long, device=device)
        out = model(x, return_final_hidden=True)
        h_all = out["final_hidden"]
        logits_last = out["logits"][:, -1, : model.cfg.vocab_size].float()

        candidates: list[tuple[float, list[int]]] = []
        for bi, (raw_lp, seq) in enumerate(active):
            if use_cp:
                _, p_lm, p_cp, lam = model.cp_head.mixture_distribution(
                    h_all[bi, -1],
                    logits_last[bi],
                    model.cfg.vocab_size,
                    past_token_ids=x[bi],
                    h_hist=h_all[bi],
                    temp_lm=t_lm,
                    temp_cp=t_cp,
                    return_components=True,
                )
            else:
                p_lm = F.softmax(logits_last[bi] / t_lm, dim=-1)
                p_cp = torch.zeros_like(p_lm)
                lam = torch.zeros(())

            if presence_penalty or frequency_penalty or (repetition_penalty and repetition_penalty != 1.0):
                logp_lm = torch.log(p_lm.clamp_min(1e-30))
                if presence_penalty or frequency_penalty:
                    counts: dict[int, int] = {}
                    for tid in seq:
                        if tid < model.cfg.vocab_size:
                            counts[tid] = counts.get(tid, 0) + 1
                    for tid, cnt in counts.items():
                        logp_lm[tid] -= float(presence_penalty) + float(frequency_penalty) * float(cnt)
                if repetition_penalty and repetition_penalty != 1.0:
                    pen = float(torch.log(torch.tensor(float(repetition_penalty))))
                    for tid in set(seq):
                        if tid < model.cfg.vocab_size:
                            logp_lm[tid] -= pen
                p_lm = (logp_lm - torch.logsumexp(logp_lm, dim=-1)).exp()

            p = ((1.0 - lam) * p_lm + lam * p_cp) if use_cp else p_lm
            logp = torch.log((p / p.sum().clamp_min(1e-30)).clamp_min(1e-30))

            for banned_tid in inference._banned_ngram_tokens(seq, no_repeat_ngram):
                if banned_tid < logp.numel():
                    logp[banned_tid] = float("-inf")

            topv, topi = logp.topk(beam_width)
            for lv, tid in zip(topv.tolist(), topi.tolist()):
                if lv == float("-inf"):
                    continue
                new_seq = seq + [tid]
                new_lp = raw_lp + lv
                if tid == 2:
                    finished.append((new_lp, new_seq))
                else:
                    candidates.append((new_lp, new_seq))

        if not candidates:
            break
        candidates.sort(key=lambda item: norm_score(item[0], item[1]), reverse=True)
        active = candidates[:beam_width]

    pool = finished if finished else active
    best_lp, best_seq = max(pool, key=lambda item: norm_score(item[0], item[1]))
    print(f"  [beam width={beam_width}, len_pen={length_penalty}] best_score={norm_score(best_lp, best_seq):.4f} raw_logP={best_lp:.2f}")
    return best_seq


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--beam-width", type=int, default=1)
    pre.add_argument("--length-penalty", type=float, default=0.7)
    beam_args, rest_argv = pre.parse_known_args()

    sys.argv = [sys.argv[0]] + rest_argv
    inference.load_student = load_v41
    inference.score_sequence = _wrapped_score_sequence

    if beam_args.beam_width > 1:
        def _beam_dispatch(model, prompt_ids, best_of_n=1, ensemble_model=None, logit_avg=False, dola=False, dola_lambda=0.5, dola_early=3, **kwargs):
            print(f"Beam Search: width={beam_args.beam_width}, length_penalty={beam_args.length_penalty}, sampler={kwargs.get('sampler', 'cp')}")
            return beam_search_generate(
                model,
                prompt_ids,
                beam_width=beam_args.beam_width,
                length_penalty=beam_args.length_penalty,
                max_new_tokens=kwargs.get("max_new_tokens", 128),
                temperature=kwargs.get("temperature", 1.0),
                temp_lm=kwargs.get("temp_lm", None),
                temp_cp=kwargs.get("temp_cp", None),
                sampler=kwargs.get("sampler", "cp"),
                repetition_penalty=kwargs.get("repetition_penalty", 1.0),
                presence_penalty=kwargs.get("presence_penalty", 0.0),
                frequency_penalty=kwargs.get("frequency_penalty", 0.0),
                no_repeat_ngram=kwargs.get("no_repeat_ngram", 0),
            )
        inference.generate_best_of = _beam_dispatch

    inference.main()


if __name__ == "__main__":
    main()
