"""LoRA / QLoRA fine-tuning on chat examples, with loss on assistant turns only. Made for a Kaggle T4 (16 GB).

    # 4B v3: explainer + tool calling + a replay of the v2 payment and dispute data (keeps v2 skills)
    python train/train_sft.py --base sriram1983007/SRA-RiskGate-4B --qlora \
        --data data/explainer/sft/train.jsonl:3000 --data data/toolcall/sft/train.jsonl:3000 --replay-v2 1500 \
        --out out/v3 --push sriram1983007/SRA-RiskGate-4B-v3

    # 1.7B browser model: explainer + payment gating replay
    python train/train_sft.py --base Qwen/Qwen3-1.7B \
        --data data/explainer/sft/train.jsonl:6000 --replay-v2 3000 --replay-kind payment \
        --out out/tiny --push sriram1983007/SRA-RiskGate-1.7B

Every example is split into one training row per assistant turn: the prompt is everything before the turn, the
completion is the turn, and only completion tokens carry loss. A row whose rendered prompt is not an exact token
prefix of the rendered conversation is skipped and counted (it would teach the wrong boundary).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple


def load_rows(spec: str, seed: int) -> List[dict]:
    path, _, limit = spec.partition(":")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    random.Random(seed).shuffle(rows)
    return rows[: int(limit)] if limit else rows


def load_replay(n: int, kind: str, seed: int) -> List[dict]:
    """v2 training data from sriram1983007/sra-stablecoin-risk-bench (prompt + completion), as messages."""
    if n <= 0:
        return []
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("sriram1983007/sra-stablecoin-risk-bench", "data/sft/train.jsonl", repo_type="dataset")
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            prompt, comp = r.get("prompt"), r.get("completion")
            if not isinstance(prompt, list) or not comp:
                continue
            comp = comp if isinstance(comp, list) else [{"role": "assistant", "content": str(comp)}]
            sys_txt = prompt[0].get("content", "") if prompt else ""
            is_payment = "payment risk gate" in sys_txt
            if kind == "payment" and not is_payment:
                continue
            rows.append({"messages": prompt + comp})
    random.Random(seed).shuffle(rows)
    return rows[:n]


def _render(tok, messages: List[dict], tools: Optional[list], gen: bool) -> str:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": gen, "enable_thinking": False}
    if tools:
        kw["tools"] = tools
    return tok.apply_chat_template(messages, **kw)


def build_examples(tok, rows: List[dict], max_len: int) -> Tuple[List[dict], Dict[str, int]]:
    out, stats = [], {"rows": 0, "turns": 0, "skipped_prefix": 0, "skipped_long": 0}
    for r in rows:
        stats["rows"] += 1
        msgs, tools = r["messages"], r.get("tools")
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            prompt_txt = _render(tok, msgs[:i], tools, gen=True)
            full_txt = _render(tok, msgs[: i + 1], tools, gen=False)
            p_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full_txt, add_special_tokens=False)["input_ids"]
            if not full_txt.startswith(prompt_txt) or f_ids[: len(p_ids)] != p_ids:
                stats["skipped_prefix"] += 1
                continue
            # the rendered turn ends with "<|im_end|>\n": keep <|im_end|> (the stop token) in the loss
            if len(f_ids) > max_len:
                stats["skipped_long"] += 1
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            out.append({"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels})
            stats["turns"] += 1
    return out, stats


def model_card(a, stats: dict, n_tok: int) -> str:
    name = (a.push or "model").split("/")[-1]
    tasks = []
    if any("explainer" in d for d in a.data):
        tasks.append("explains a wallet signature request in plain English, then answers approve / hold / reject")
    if any("toolcall" in d for d in a.data):
        tasks.append("calls sra-riskgate's deterministic checks as tools and decides no more leniently than they do")
    if a.replay_v2:
        tasks.append("keeps SRA-RiskGate v2's payment gating" + (" and dispute adjudication" if a.replay_kind == "all" else ""))
    return f"""---
license: apache-2.0
base_model: {a.base}
library_name: transformers
pipeline_tag: text-generation
datasets:
- sriram1983007/sra-signature-explainer
- sriram1983007/sra-stablecoin-risk-bench
tags: [stablecoin, payments, agents, wallet-security, clear-signing, sra-riskgate, tool-calling]
---

# {name}

LoRA fine-tune of `{a.base}` from [sra-riskgate-lab](https://github.com/sriram1983007-dev/sra-riskgate-lab). It
{"; it ".join(tasks)}.

Training: {stats["turns"]} supervised assistant turns from {stats["rows"]} conversations ({n_tok:,} tokens), LoRA
r={a.lora_r}, {a.epochs} epoch(s), learning rate {a.lr}. Prompts and labels come from generated cases whose facts
and decisions are computed by the `sra-riskgate` library, so the data is synthetic and author-built; evaluation
results on held-out cases are in `eval/`. Decoding of calldata is done by the library and given to the model; run
the model behind the library's checks, never instead of them.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", action="append", default=[], help="path.jsonl[:limit], repeatable")
    ap.add_argument("--replay-v2", type=int, default=0)
    ap.add_argument("--replay-kind", choices=["all", "payment"], default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", help="Hub repo for the merged model")
    ap.add_argument("--private", action="store_true", help="create the pushed repos as private (staging)")
    ap.add_argument("--qlora", action="store_true", help="4-bit base (needed for 4B on a 16 GB T4)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--time-budget-hours", type=float, default=0,
                    help="stop training after this many hours (constant LR after warmup), so a Kaggle session "
                         "always has time left to merge, evaluate and upload; 0 = no limit")
    ap.add_argument("--tag-previous", help="before pushing, tag the repo's current main with this name (e.g. v1)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true", help="tokenize and report, do not train")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows: List[dict] = []
    for spec in a.data:
        rows += load_rows(spec, a.seed)
    rows += load_replay(a.replay_v2, a.replay_kind, a.seed)
    random.Random(a.seed).shuffle(rows)
    examples, stats = build_examples(tok, rows, a.max_len)
    n_tok = sum(len(e["input_ids"]) for e in examples)
    print(json.dumps({**stats, "tokens": n_tok}))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "data_stats.json"), "w") as f:
        json.dump({**stats, "tokens": n_tok, "args": vars(a)}, f, indent=2)
    if a.dry_run:
        return

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    kw: Dict[str, Any] = {"dtype": dtype, "device_map": {"": 0}, "attn_implementation": "sdpa"}
    if a.qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.base, **kw)
    model.config.use_cache = False
    if a.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    from datasets import Dataset
    ds = Dataset.from_list(examples)
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
        lr_scheduler_type="constant_with_warmup" if a.time_budget_hours else "cosine",
        warmup_ratio=0.03, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        logging_steps=10, save_steps=a.save_steps, save_total_limit=2, bf16=bf16, fp16=not bf16,
        disable_tqdm=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none", seed=a.seed, group_by_length=True,
        optim="paged_adamw_8bit" if a.qlora else "adamw_torch")
    import time
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        """One flushed line per logging step (step/total, elapsed, ETA, tokens/s, loss), and the time budget."""
        t0 = time.time()

        def on_log(self, args, state, control, logs=None, **kw):
            done, total = state.global_step, max(state.max_steps, 1)
            el = time.time() - self.t0
            eta = el / max(done, 1) * (total - done)
            if a.time_budget_hours:
                eta = min(eta, max(a.time_budget_hours * 3600 - el, 0))
            tps = n_tok * done / total / max(el, 1)
            print(f"[train] step {done}/{total} | {el / 3600:.2f} h elapsed | ETA {eta / 3600:.2f} h | "
                  f"{tps:,.0f} tokens/s | loss {logs.get('loss', '-') if logs else '-'}", flush=True)

        def on_step_end(self, args, state, control, **kw):
            if a.time_budget_hours and time.time() - self.t0 > a.time_budget_hours * 3600:
                print(f"[train] time budget of {a.time_budget_hours} h reached at step {state.global_step}/"
                      f"{state.max_steps}: stopping and saving", flush=True)
                control.should_training_stop = True
                control.should_save = True
            return control

    print(f"[train] {len(ds)} examples, {n_tok:,} tokens, GPUs visible: {torch.cuda.device_count()}", flush=True)
    trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[Progress()],
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train(resume_from_checkpoint=any(d.startswith("checkpoint-") for d in os.listdir(a.out)) or None)
    adapter = os.path.join(a.out, "adapter")
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    print("adapter saved:", adapter)

    # merge on CPU in 16-bit (a 4-bit base cannot be merged exactly), then save and push
    del model
    torch.cuda.empty_cache()
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16, device_map={"": "cpu"})
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged_dir = os.path.join(a.out, "merged")
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="20GB")  # one file
    with open(os.path.join(a.out, "data_stats.json")) as f:
        st = json.load(f)
    st["trained_steps"] = trainer.state.global_step
    st["planned_steps"] = trainer.state.max_steps
    with open(os.path.join(a.out, "data_stats.json"), "w") as f:
        json.dump(st, f, indent=2)
    tok.save_pretrained(merged_dir)
    with open(os.path.join(merged_dir, "README.md"), "w") as f:
        f.write(model_card(a, stats, n_tok))
    print("merged model saved:", merged_dir)
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, exist_ok=True, private=a.private)
        existing = set(api.list_repo_files(a.push))
        if a.tag_previous and "model.safetensors" in existing:
            if a.tag_previous not in {t.name for t in api.list_repo_refs(a.push).tags}:
                api.create_tag(a.push, tag=a.tag_previous, tag_message=f"before retraining ({a.tag_previous})")
                print("tagged the previous version as", a.tag_previous)
        if "README.md" in existing:   # keep the curated card; it is updated by hand with the new numbers
            os.remove(os.path.join(merged_dir, "README.md"))
        api.upload_folder(folder_path=merged_dir, repo_id=a.push, commit_message="Merged LoRA fine-tune")
        api.create_repo(a.push + "-LoRA", exist_ok=True, private=a.private)
        api.upload_folder(folder_path=adapter, repo_id=a.push + "-LoRA", commit_message="LoRA adapter")
        print("pushed:", f"https://huggingface.co/{a.push}")


if __name__ == "__main__":
    main()
