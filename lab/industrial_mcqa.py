"""Zero-shot multiple-choice evaluation on IBM's industrial benchmarks: FailureSensorIQ and DiagnosticIQ.

Purpose: measure how much general domain reasoning SRA-RiskGate-4B's payment fine-tune costs, by running the base
model (Qwen/Qwen3-4B-Instruct-2507) and SRA-RiskGate-4B with identical prompts, decoding and scoring. It is not a
claim that the payment model is meant for industrial use.

Protocol (written into every report):
- checkpoint: the exact model revision (commit sha) resolved at run time
- dataset: the exact dataset revision (commit sha) and file; for a local file (DiagnosticIQ), its SHA-256
- prompt: one fixed zero-shot user message (below), the model's own chat template, no system prompt, no examples
- decoding: greedy, at most 8 new tokens; both models are non-thinking instruct models, so there is one mode and no
  reasoning budget
- scoring: final-answer only. The first option letter in the reply is the answer; a reply with no option letter is
  counted wrong and reported as unparsable. Accuracy over all questions, plus macro accuracy (mean of per-asset
  accuracy, each asset weighted equally)
- training overlap: SRA-RiskGate-4B was fine-tuned only on synthetic stablecoin-payment data; overlap with the base
  model's pretraining is unknown

    python -m lab.industrial_mcqa --model Qwen/Qwen3-4B-Instruct-2507 --bench failuresensoriq --out base_fsiq
    python -m lab.industrial_mcqa --model sriram1983007/SRA-RiskGate-4B --bench failuresensoriq --out rg4b_fsiq
    python -m lab.industrial_mcqa --model ... --bench diagnosticiq --data-path auto --out ...   # Kaggle input
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import time
from collections import defaultdict

PROMPT = ("Answer the following multiple-choice question about industrial assets. "
          "Reply with the letter of the correct option only.\n\n"
          "Question: {question}\n\nOptions:\n{options}\n\nAnswer:")

BENCHES = {
    # repo, file, revision ("main" is resolved to a commit sha and recorded)
    "failuresensoriq": ("ibm-research/FailureSensorIQ", "failuresensoriq_standard/all.jsonl"),
}


# Benchmarks read from a local file, e.g. a Kaggle input. "auto" finds the file under /kaggle/input.
LOCAL_BENCHES = {
    "diagnosticiq": ("DiagnosticIQ (IBM Research; Kaggle dataset)", "/kaggle/input/**/DiagnosticIQ/data.jsonl"),
}


def load_local(bench: str, path: str) -> tuple[list[dict], dict]:
    name, pattern = LOCAL_BENCHES[bench]
    if path == "auto":
        found = sorted(glob.glob(pattern, recursive=True))
        if not found:
            raise SystemExit(f"{bench}: no file matches {pattern}; attach the dataset as a notebook input")
        path = found[0]
    with open(path, "rb") as f:
        raw = f.read()
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    rows.sort(key=lambda r: r["id"])                # the file is not in id order; a fixed order for --limit
    return rows, {"name": name, "file": path, "sha256": hashlib.sha256(raw).hexdigest(), "questions": len(rows)}


def load_rows(bench: str, revision: str = "main") -> tuple[list[dict], dict]:
    from huggingface_hub import HfApi, hf_hub_download
    repo, path = BENCHES[bench]
    sha = HfApi().dataset_info(repo, revision=revision).sha
    local = hf_hub_download(repo, path, repo_type="dataset", revision=sha)
    with open(local) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return rows, {"repo": repo, "file": path, "revision": sha, "questions": len(rows)}


def to_item(row: dict) -> dict:
    """One question in a common shape: text, lettered options, the correct letter, and the group for macro scores."""
    ids, opts, correct = row["option_ids"], row["options"], row["correct"]
    if sum(bool(c) for c in correct) != 1:
        raise ValueError(f"question {row.get('id')} does not have exactly one correct option")
    group = row.get("asset_name") or row.get("asset_type") or "all"
    return {"id": row["id"], "group": group, "question": row["question"],
            "option_ids": list(ids), "options": list(opts), "answer": ids[[bool(c) for c in correct].index(True)]}


def render(item: dict) -> str:
    opts = "\n".join(f"{i}. {o}" for i, o in zip(item["option_ids"], item["options"]))
    return PROMPT.format(question=item["question"].strip(), options=opts)


def parse_choice(reply: str, option_ids: list[str]) -> str | None:
    """The first option letter in the reply, as a standalone token ('B', 'B.', '(B)', 'Answer: B'); else None."""
    allowed = "".join(re.escape(i) for i in option_ids)
    m = re.search(rf"(?<![A-Za-z])([{allowed}])(?![A-Za-z])", reply.strip())
    return m.group(1) if m else None


def score(items: list[dict], replies: list[str]) -> tuple[dict, list[dict]]:
    by_group = defaultdict(lambda: [0, 0])
    preds, right, unparsable = [], 0, 0
    for it, rep in zip(items, replies):
        choice = parse_choice(rep, it["option_ids"])
        ok = choice == it["answer"]
        right += ok
        unparsable += choice is None
        by_group[it["group"]][0] += ok
        by_group[it["group"]][1] += 1
        preds.append({"id": it["id"], "group": it["group"], "answer": it["answer"], "choice": choice,
                      "correct": ok, "reply": rep})
    per_group = {g: round(100 * r / n, 2) for g, (r, n) in sorted(by_group.items())}
    n = len(items)
    return {"questions": n, "accuracy": round(100 * right / n, 2) if n else 0.0,
            "macro_accuracy": round(sum(per_group.values()) / len(per_group), 2) if per_group else 0.0,
            "unparsable": unparsable, "per_group_accuracy": per_group,
            "chance_accuracy": round(100 * sum(1 / len(i["option_ids"]) for i in items) / n, 2) if n else 0.0}, preds


def generate(model_id: str, prompts: list[str], batch: int, revision: str) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                 device_map="auto" if torch.cuda.is_available() else None).eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths per batch: less padding
    out = [""] * len(texts)
    t0 = time.time()
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: enc[k].to(model.device) for k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            out[i] = tok.decode(g, skip_special_tokens=True)
        done = b + len(idx)
        print(f"{done}/{len(texts)} questions, {time.time() - t0:.0f}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-revision", default="main")
    ap.add_argument("--bench", choices=sorted(BENCHES) + sorted(LOCAL_BENCHES), required=True)
    ap.add_argument("--data-path", default="auto", help="local benchmarks: the data.jsonl path, or auto")
    ap.add_argument("--dataset-revision", default="main")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    ap.add_argument("--out", required=True, help="writes <out>_report.json and <out>_preds.jsonl")
    a = ap.parse_args()

    import transformers
    from huggingface_hub import HfApi
    rows, data = (load_local(a.bench, a.data_path) if a.bench in LOCAL_BENCHES
                  else load_rows(a.bench, a.dataset_revision))
    items = [to_item(r) for r in rows][: a.limit]
    import os as _os
    if _os.path.isdir(a.model):          # a local model (for example a weight blend): record its own description
        info = _os.path.join(a.model, "blend.json")
        model_sha = json.load(open(info)) if _os.path.exists(info) else "local"
        replies = generate(a.model, [render(i) for i in items], a.batch, None)
    else:
        model_sha = HfApi().model_info(a.model, revision=a.model_revision).sha
        replies = generate(a.model, [render(i) for i in items], a.batch, model_sha)
    metrics, preds = score(items, replies)
    report = {"benchmark": a.bench, "model": a.model, "model_revision": model_sha, "dataset": data,
              "limit": a.limit, "prompt_template": PROMPT, "chat_template": "the model's own; no system prompt",
              "decoding": "greedy, max_new_tokens=8, one mode (non-thinking instruct model)",
              "scoring": "first option letter in the reply; none = wrong (counted as unparsable)",
              "training_overlap": ("SRA-RiskGate-4B: fine-tuned only on synthetic stablecoin-payment data; "
                                   "base-model pretraining overlap unknown"),
              "transformers_version": transformers.__version__, **metrics}
    with open(a.out + "_report.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(a.out + "_preds.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    print(json.dumps({k: report[k] for k in ("model", "questions", "accuracy", "macro_accuracy", "unparsable",
                                             "chance_accuracy")}, indent=2))


if __name__ == "__main__":
    main()
