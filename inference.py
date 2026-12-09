"""
Inference skript pre aktuálny CE-only student model.

Použitie:
  python current_student_inference.py "Váš prompt tu"

Predvolene načíta najnovší best checkpoint z:
  checkpoints_ce_8l_tau8-12_cplm_v2/ (v `sampler/`, rovnaký ako --save_dir pri tréningu)

Ak chcete iný checkpoint, upravte `MODEL_PATH` alebo pridajte si vlastný override.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_distill_clean import StudentCausalLM, StudentConfig


TOKENIZER_NAME = "NousResearch/Llama-2-7b-hf"
CHECKPOINT_DIR = ROOT / "checkpoints_ce_8l_tau8-12_cplm_v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
REPETITION_PENALTY = 1.2
TEMPERATURE = 0.2
MAX_NEW_TOKENS = 150
PRESENCE_PENALTY = 0.0
FREQUENCY_PENALTY = 0.0


def latest_checkpoint(save_dir: Path) -> Path:
    best = sorted(save_dir.glob("best_step_*.pt"))
    if best:
        return best[-1]
    steps = sorted(save_dir.glob("step_*.pt"))
    if steps:
        return steps[-1]
    raise FileNotFoundError(f"No checkpoint found in {save_dir}")


def load_student(ckpt_path: Path, device: str):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "student_state" not in payload or "student_config" not in payload:
        raise ValueError(
            f"Expected current student checkpoint with student_state/student_config, got {type(payload)}"
        )

    cfg_dict = dict(payload["student_config"])
    cfg_dict["dtype"] = torch.bfloat16 if device != "cpu" else torch.float32
    if isinstance(cfg_dict.get("layer_types"), tuple):
        cfg_dict["layer_types"] = list(cfg_dict["layer_types"])

    cfg = StudentConfig(**cfg_dict)
    model = StudentCausalLM(cfg).to(device)
    model.load_state_dict(payload["student_state"])
    model.eval()
    return model, cfg


def filter_logits(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    if top_k and top_k > 0 and top_k < logits.numel():
        vals, idx = torch.topk(logits, k=top_k)
        filtered = torch.full_like(logits, float("-inf"))
        filtered[idx] = vals
        logits = filtered

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = sorted_probs.cumsum(dim=-1)

        keep = cumprobs <= top_p
        if keep.numel() > 0:
            keep[0] = True

        filtered = torch.full_like(logits, float("-inf"))
        filtered[sorted_idx[keep]] = logits[sorted_idx[keep]]
        logits = filtered

    return logits


def generate(
    model,
    prompt_ids,
    temperature=TEMPERATURE,
    repetition_penalty=REPETITION_PENALTY,
    max_new_tokens=MAX_NEW_TOKENS,
    top_k: int = 0,
    top_p: float = 1.0,
    presence_penalty: float = PRESENCE_PENALTY,
    frequency_penalty: float = FREQUENCY_PENALTY,
):
    generated = list(prompt_ids)
    device = next(model.parameters()).device
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            x = torch.tensor([generated], dtype=torch.long, device=device)
            if getattr(model, "cp_head", None) is not None:
                out = model(x, return_final_hidden=True)
                h_all = out["final_hidden"][0]  # [T,D]
                logits_t = out["logits"][0, -1].float()  # [V+1]
                p = model.cp_head.mixture_distribution(
                    h_all[-1], logits_t, model.cfg.vocab_size, past_token_ids=x[0], h_hist=h_all
                )  # [V] distribucia
                # temperature / penalty cez log p
                logp = torch.log(p.clamp_min(1e-30))
                if presence_penalty or frequency_penalty:
                    counts = {}
                    for token_id in generated:
                        counts[token_id] = counts.get(token_id, 0) + 1
                    for token_id, count in counts.items():
                        if token_id < model.cfg.vocab_size:
                            logp[token_id] -= float(presence_penalty) + float(frequency_penalty) * float(count)
                if temperature > 0:
                    logp = logp / temperature
                if repetition_penalty and repetition_penalty != 1.0:
                    for token_id in set(generated):
                        if token_id < model.cfg.vocab_size:
                            # delenie pravdepodobnosti repetition penalty (na logp)
                            logp[token_id] -= torch.log(torch.tensor(float(repetition_penalty)))
                logp = filter_logits(logp, top_k=top_k, top_p=top_p)
                probs = F.softmax(logp, dim=-1)
                next_token = int(torch.multinomial(probs, num_samples=1).item())
                generated.append(next_token)
                if next_token == 2:
                    break
                continue
            logits = model(x)["logits"][0, -1].float()

            if presence_penalty or frequency_penalty:
                counts = {}
                for token_id in generated:
                    counts[token_id] = counts.get(token_id, 0) + 1
                for token_id, count in counts.items():
                    logits[token_id] -= float(presence_penalty)
                    logits[token_id] -= float(frequency_penalty) * float(count)

            if temperature > 0:
                logits = logits / temperature

            if repetition_penalty and repetition_penalty != 1.0:
                for token_id in set(generated):
                    if logits[token_id] > 0:
                        logits[token_id] /= repetition_penalty
                    else:
                        logits[token_id] *= repetition_penalty

            logits = filter_logits(logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(logits, dim=-1)
            next_token = int(torch.multinomial(probs, num_samples=1).item())
            generated.append(next_token)
            if next_token == 2:
                break
    return generated


def main():
    parser = argparse.ArgumentParser(description="Inference pre current CE-only student model")
    parser.add_argument("prompt", nargs="?", default="Albert Einstein was ")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling; 0 disables it")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling; 1.0 disables it")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--repetition-penalty", type=float, default=REPETITION_PENALTY)
    parser.add_argument("--presence-penalty", type=float, default=PRESENCE_PENALTY, help="Penalty for tokens seen at least once")
    parser.add_argument("--frequency-penalty", type=float, default=FREQUENCY_PENALTY, help="Penalty per token occurrence")
    parser.add_argument("--checkpoint", type=str, default=None, help="cesta k checkpointu (inak najnovsi best z CHECKPOINT_DIR)")
    args = parser.parse_args()

    prompt = args.prompt

    print(f"Prompt: {prompt}\n")
    print("Načítavam tokenizér...")
    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint nenajdeny: {ckpt_path}")
    else:
        ckpt_path = latest_checkpoint(CHECKPOINT_DIR)
    print(f"Načítavam current model z: {ckpt_path}")
    try:
        model, cfg = load_student(ckpt_path, DEVICE)
    except Exception as e:
        print(f"Chyba pri načítavaní current modelu: {e}")
        sys.exit(1)

    print(f"Model pripravený na zariadení: {DEVICE}")
    print(f"Config: {cfg}\n")

    input_ids = tok.encode(prompt, add_special_tokens=False)
    generated = generate(
        model,
        input_ids,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
    )

    output = tok.decode(generated, skip_special_tokens=True)
    print("=" * 60)
    print("ODPOVEĎ:")
    print("=" * 60)
    print(output)
    print("=" * 60)


if __name__ == "__main__":
    main()
