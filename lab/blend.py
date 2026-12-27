"""Blend SRA-RiskGate-4B with its base model by weight interpolation (WiSE-FT style).

    blended = alpha * fine_tuned + (1 - alpha) * base          (alpha = 1.0 is SRA-RiskGate-4B, 0.0 is the base)

A blend needs no training. The question it answers: how much of the general reasoning the payment fine-tune gave
up can be won back, and at what cost to payment safety. Each blend is written as a normal Hugging Face model
directory, with the fine-tuned model's tokenizer and chat template, so every evaluator in this lab runs on it.

    python -m lab.blend --alpha 0.5 --out blends/a050
"""
from __future__ import annotations

import argparse
import json
import os

BASE = "Qwen/Qwen3-4B-Instruct-2507"
TUNED = "sriram1983007/SRA-RiskGate-4B"


def blend_state(tuned_sd: dict, base_sd: dict, alpha: float) -> dict:
    """alpha * tuned + (1 - alpha) * base, tensor by tensor; refuses models with different parameters."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if set(tuned_sd) != set(base_sd):
        raise ValueError("the two models have different parameter names")
    out = {}
    for k, t in tuned_sd.items():
        b = base_sd[k]
        if t.shape != b.shape:
            raise ValueError(f"{k}: shape {tuple(t.shape)} vs {tuple(b.shape)}")
        if t.is_floating_point():
            out[k] = (t.float() * alpha + b.float() * (1.0 - alpha)).to(t.dtype)
        else:
            out[k] = t.clone()
    return out


def blend(alpha: float, out_dir: str, tuned: str = TUNED, base: str = BASE) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = dict(dtype=torch.float16, low_cpu_mem_usage=True)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    model = AutoModelForCausalLM.from_pretrained(tuned, **kw)
    base_model = AutoModelForCausalLM.from_pretrained(base, **kw)
    base_params = dict(base_model.named_parameters())
    if set(base_params) != {n for n, _ in model.named_parameters()}:
        raise ValueError("the two models have different parameter names")
    with torch.no_grad():                       # in place, one tensor at a time: two models' memory, not three
        for name, p in model.named_parameters():
            b = base_params[name]
            if p.shape != b.shape:
                raise ValueError(f"{name}: shape {tuple(p.shape)} vs {tuple(b.shape)}")
            p.copy_((p.float() * alpha + b.float() * (1.0 - alpha)).to(p.dtype))
    del base_model, base_params
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(tuned).save_pretrained(out_dir)
    with open(os.path.join(out_dir, "blend.json"), "w") as f:
        json.dump({"alpha_fine_tuned": alpha, "fine_tuned": tuned, "base": base,
                   "formula": "alpha * fine_tuned + (1 - alpha) * base"}, f, indent=2)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, required=True, help="weight of the fine-tuned model, 0 to 1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(blend(a.alpha, a.out))


if __name__ == "__main__":
    main()
