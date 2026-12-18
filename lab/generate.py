"""Generate answers with a local transformers model (no server), for evaluation in a notebook.

    python -m lab.generate --model out/v3/merged --cases data/explainer/cases/test.jsonl --limit 500 \
        --out preds.jsonl
    python -m lab.evaluate --cases data/explainer/cases/test.jsonl --predictions preds.jsonl

    python -m lab.generate --model out/v3/merged --cases data/toolcall/cases/test.jsonl --toolcall --limit 300 \
        --out toolcall_report.json      # runs the agent loop with the real checks and scores it
"""
from __future__ import annotations

import argparse
import json
import re
import uuid
from typing import Any, Callable, Dict, List

from lab.explainer import to_messages

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def load(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map="auto")
    model.eval()
    return model, tok


def _generate(model, tok, texts: List[str], max_new_tokens: int) -> List[str]:
    import torch
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def explain_batch(model, tok, cases: List[dict], batch: int = 8, max_new_tokens: int = 512,
                  with_checks: bool = False) -> List[dict]:
    preds = []
    for i in range(0, len(cases), batch):
        chunk = cases[i: i + batch]
        texts = [tok.apply_chat_template(to_messages(c, with_answer=False, with_checks=with_checks), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for c in chunk]
        for c, o in zip(chunk, _generate(model, tok, texts, max_new_tokens)):
            preds.append({"id": c["id"], "output": o})
        print(f"{min(i + batch, len(cases))}/{len(cases)}", flush=True)
    return preds


def transformers_chat(model, tok, max_new_tokens: int = 1536) -> Callable[[List[dict], List[dict]], dict]:
    """A chat function for lab.agent.run_case: renders with tools, parses Qwen-style <tool_call> blocks."""

    def chat(messages: List[dict], tools: List[dict]) -> dict:
        msgs = []
        for m in messages:
            m = dict(m)
            for tc in m.get("tool_calls") or []:
                a = tc["function"].get("arguments")
                if isinstance(a, str):
                    try:
                        tc["function"]["arguments"] = json.loads(a)
                    except json.JSONDecodeError:
                        pass
            msgs.append(m)
        text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        out = _generate(model, tok, [text], max_new_tokens)[0]
        calls = []
        for raw in TOOL_CALL.findall(out):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            calls.append({"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                          "function": {"name": obj.get("name", ""), "arguments": json.dumps(obj.get("arguments", {}))}})
        content = TOOL_CALL.sub("", out).strip()
        return {"content": content, "tool_calls": calls} if calls else {"content": content}

    return chat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--toolcall", action="store_true")
    ap.add_argument("--with-checks", action="store_true", help="give the model the rule checks' result (browser model)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.cases, encoding="utf-8") as f:
        cases = [json.loads(l) for l in f if l.strip()][: a.limit]
    model, tok = load(a.model)
    if a.toolcall:
        from lab.agent import run_case, score_runs
        chat = transformers_chat(model, tok)
        runs = []
        for i, c in enumerate(cases, 1):
            runs.append(run_case(c, chat))
            if i % 10 == 0:
                print(f"{i}/{len(cases)}", flush=True)
        rep = score_runs(cases, runs)
        json.dump({"report": rep, "runs": runs}, open(a.out, "w"), indent=1)
        print(json.dumps({k: v for k, v in rep.items() if k != "by_category"}, indent=2))
        return
    preds = explain_batch(model, tok, cases, a.batch, with_checks=a.with_checks)
    with open(a.out, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
