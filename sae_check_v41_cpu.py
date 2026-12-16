"""CPU-only Cross-Sentence Hidden-State + TopK SAE Check for `UnifiedV41StudentLM` (`sampler_v4_1/`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V41 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V41))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from model_sparse_cplm import CausalEntityRotary
from model_unified_v4_1 import UnifiedV41Config, UnifiedV41StudentLM
from train_ce_phase2 import load_token_streams, set_seed

DCLM = "/home/opencode/workspace/clean_dataset/dclm1b_vital_pretrain.npz"
FACTS_NPZ = "/home/opencode/workspace/sampler/clean_articles_fact_blocks_dclm.npz"


class TopKSAE(nn.Module):
    def __init__(self, d_in: int = 768, n_latents: int = 4096, k: int = 16):
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.enc = nn.Linear(d_in, n_latents, bias=True)
        self.dec = nn.Linear(n_latents, d_in, bias=False)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0))
            self.enc.weight.copy_(self.dec.weight.T)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.enc(x - self.b_pre))
        vals, idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.dec(z) + self.b_pre, z

    @torch.no_grad()
    def renorm_dec(self) -> None:
        self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0))


@torch.no_grad()
def get_layers(model: UnifiedV41StudentLM, x: torch.Tensor, layers=(4, 6, 7)):
    if isinstance(model.rotary, CausalEntityRotary):
        model.rotary.set_input(x)
    h = model.embed_tokens(x)
    cos, sin = model.rotary(x.shape[1], "cpu", torch.float32)
    out = {}
    attn_acc = None
    for i, blk in enumerate(model.blocks):
        h, mix_out = blk.forward_with_mix(h, cos, sin)
        if model.attn_highway_norm is not None and blk.layer_type == "attention":
            attn_acc = mix_out if attn_acc is None else (attn_acc + mix_out)
        if i == 7 and model.attn_highway_norm is not None and attn_acc is not None:
            h_final = h + model.attn_highway_norm(attn_acc) * model.attn_highway_scale.to(h.dtype)
            out[7] = h_final.float()
        elif i in layers:
            out[i] = h.float()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints_unified_v4_1/best_step_00022500_cont_4.7134_val_3.5071.pt")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(42)
    tok = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf", use_fast=False)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = UnifiedV41Config(**ck["unified_v4_1_config"]); cfg.dtype = torch.float32
    model = UnifiedV41StudentLM(cfg); model.load_state_dict(ck["student_state"]); model.eval()
    print(f"[SAE-V41] loaded {args.checkpoint} (step={ck['step']}, hw={float(model.attn_highway_scale):+.3f})", flush=True)

    # 1. Cross-sentence entity survival across `.`
    s1 = "The capital of France is Paris. The official language in the country is"
    s2 = "The capital of Germany is Berlin. The official language in the country is"
    i1 = torch.tensor([tok.encode(s1, add_special_tokens=False)])
    i2 = torch.tensor([tok.encode(s2, add_special_tokens=False)])
    toks1 = [tok.convert_ids_to_tokens([t])[0] for t in i1[0].tolist()]

    h1 = get_layers(model, i1, (4, 6, 7))
    h2 = get_layers(model, i2, (4, 6, 7))
    print("\n=== Cross-Sentence Entity Signal Survival (`||h1 - h2|| / ||h||` and `h_cos`) ===", flush=True)
    for t in range(3, len(toks1)):
        row = []
        for li in (4, 6, 7):
            v1, v2 = h1[li][0, t], h2[li][0, t]
            rel_diff = float((v1 - v2).norm() / v1.norm().clamp_min(1e-6))
            hcos = float(F.cosine_similarity(v1, v2, dim=0))
            row.append(f"L{li}:diff={rel_diff:.2f},cos={hcos:.3f}")
        print(f"  pos={t:2d} {toks1[t]:<10} | " + " | ".join(row), flush=True)

    # Also check actual logits at Sent2_end for French vs German!
    with torch.no_grad():
        id_fr = tok.encode(" French", add_special_tokens=False)[0]
        id_de = tok.encode(" German", add_special_tokens=False)[0]
        lg1 = model(i1, logits_last_only=True)["logits"][0, -1].float()
        lg2 = model(i2, logits_last_only=True)["logits"][0, -1].float()
        p1 = F.softmax(lg1, dim=-1); p2 = F.softmax(lg2, dim=-1)
        print(
            f"\n[SENT2 LOGITS] France-> French={lg1[id_fr]:.2f}({100*p1[id_fr]:.1f}%), German={lg1[id_de]:.2f}({100*p1[id_de]:.1f}%) | "
            f"Germany-> German={lg2[id_de]:.2f}({100*p2[id_de]:.1f}%), French={lg2[id_fr]:.2f}({100*p2[id_fr]:.1f}%)",
            flush=True,
        )

    # 2. TopK SAE on L4, L6, L7 (12 batches = 24,576 vectors)
    _, dclm_val, *_ = load_token_streams(DCLM, "train", "val")
    facts_tr, _, *_ = load_token_streams(FACTS_NPZ, "train", "val")
    buf = {4: [], 6: [], 7: []}
    with torch.no_grad():
        for b in range(12):
            stream = dclm_val if (b % 2 == 0) else facts_tr
            start = (80 + b * 8) * 256
            x = torch.from_numpy(stream[start : start + 8 * 256].astype("int64").reshape(8, 256))
            hs = get_layers(model, x, (4, 6, 7))
            for li in (4, 6, 7):
                buf[li].append(hs[li].reshape(-1, 768))

    print("\n=== SAE Cross-Sentence Feature Retention (L4, L6, L7+hw) ===", flush=True)
    for li in (4, 6, 7):
        H = torch.cat(buf[li], dim=0)
        sae = TopKSAE(768, 4096, 16)
        opt = torch.optim.Adam(sae.parameters(), lr=5e-4)
        for _ in range(300):
            idx = torch.randint(0, H.shape[0], (1024,))
            xh, _ = sae(H[idx])
            loss = F.mse_loss(xh, H[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sae.renorm_dec()
        with torch.no_grad():
            xh, _ = sae(H[:2048])
            cos_rec = float(F.cosine_similarity(xh, H[:2048], dim=-1).mean())
            for pos_name, pos_idx in [("Sent1_end", 5), ("Sent2_end", -1)]:
                z1 = sae.encode(h1[li][0, pos_idx].unsqueeze(0))[0]
                z2 = sae.encode(h2[li][0, pos_idx].unsqueeze(0))[0]
                f1 = set(torch.nonzero(z1 > 0, as_tuple=False).squeeze(-1).tolist())
                f2 = set(torch.nonzero(z2 > 0, as_tuple=False).squeeze(-1).tolist())
                sh = len(f1 & f2)
                zcos = float(F.cosine_similarity(z1, z2, dim=0))
                print(f"  L{li} (cos_rec={cos_rec:.3f}) {pos_name:<9}: shared={sh:2d}/16 sae_cos={zcos:.3f}", flush=True)


if __name__ == "__main__":
    main()
