"""Inference CLI wrapper for `UnifiedSparseStudentLM` (`sampler_v3/`) using `inference.py`."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V3 = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V3))

import torch
import inference
from model_unified_sparse import UnifiedSparseConfig, UnifiedSparseStudentLM

_orig_load = inference.load_student


def load_unified(ckpt_path: Path, device: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "unified_sparse_config" in ck:
        cfg_dict = dict(ck["unified_sparse_config"])
        cfg_dict["dtype"] = torch.bfloat16 if device != "cpu" else torch.float32
        cfg = UnifiedSparseConfig(**cfg_dict)
        model = UnifiedSparseStudentLM(cfg).to(device)
        model.load_state_dict(ck["student_state"])
        with torch.no_grad():
            for blk in model.blocks:
                th = blk.mlp.zero_threshold
                if float(th.max()) <= 0.97:
                    th.copy_(blk.mlp.beta * torch.atanh((th / blk.mlp.beta).clamp(-0.999, 0.999)))
        model.eval()
        return model, cfg
    return _orig_load(ckpt_path, device)


if __name__ == "__main__":
    inference.load_student = load_unified
    inference.main()
