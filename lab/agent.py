"""Run the tool-calling model against real sra-riskgate checks, and score it.

Any OpenAI-compatible server works:
    ollama serve                                   # base URL http://localhost:11434/v1
    vllm serve sriram1983007/SRA-RiskGate-4B-v3 --enable-auto-tool-choice --tool-call-parser hermes

    python -m lab.agent --base-url http://localhost:11434/v1 --model sra-riskgate-v3 \
        --cases data/toolcall/test.jsonl --limit 200 --out toolcall_report.json

The model's word is never final: the answer is the stricter of the model and every check that ran, and a model
that calls no check gets a hold.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from lab.evaluate import parse_answer, score_one, summarize
from lab.toolcall import SYSTEM, TOOLS, Runtime, expected_tool, user_message

Chat = Callable[[List[dict], List[dict]], dict]


def openai_chat(base_url: str, model: str, api_key: str = "none", temperature: float = 0.0,
                timeout: float = 120.0) -> Chat:
    """A chat function for an OpenAI-compatible /chat/completions endpoint: returns the assistant message."""
    url = base_url.rstrip("/") + "/chat/completions"

    def chat(messages: List[dict], tools: List[dict]) -> dict:
        body = {"model": model, "messages": messages, "tools": tools, "temperature": temperature,
                "max_tokens": 1024}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - operator-chosen URL
            return json.loads(r.read().decode())["choices"][0]["message"]

    return chat


def _wire(messages: List[dict]) -> List[dict]:
    """OpenAI wire format: tool-call arguments as JSON strings, tool results with tool_call_id."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**tc, "id": tc.get("id") or f"call_{i}",
                                "function": {**tc["function"],
                                             "arguments": tc["function"]["arguments"]
                                             if isinstance(tc["function"]["arguments"], str)
                                             else json.dumps(tc["function"]["arguments"])}}
                               for i, tc in enumerate(m["tool_calls"])]
        out.append(m)
    return out


def run_case(case: dict, chat: Chat, max_rounds: int = 3) -> Dict[str, Any]:
    """One signing request: the model calls tools until it answers. Returns transcript, answer and decision."""
    rt = Runtime.from_case(case)
    messages: List[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(case)}]
    called: List[str] = []
    answer: Optional[dict] = None
    for _ in range(max_rounds):
        msg = chat(_wire(messages), TOOLS)
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
                        if calls else {"role": "assistant", "content": msg.get("content") or ""})
        if not calls:
            answer = parse_answer(msg.get("content"))
            break
        for i, tc in enumerate(calls):
            fn = tc.get("function", {})
            name = fn.get("name", "")
            called.append(name)
            res = rt.call(name, fn.get("arguments", {}))
            messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{i}", "name": name,
                             "content": json.dumps(res)})
    final = rt.final_decision(answer)
    return {"id": case["id"], "messages": messages, "answer": answer, "final_decision": final,
            "tools_called": called, "tool_decisions": [r.get("decision") for r in rt.results]}


def score_runs(cases: List[dict], runs: List[dict]) -> Dict[str, Any]:
    by_id = {r["id"]: r for r in runs}
    rows, tool_rows = [], []
    for c in cases:
        r = by_id.get(c["id"])
        if r is None:
            continue
        row = score_one(c, r["answer"])
        row["pred"] = r["final_decision"]                       # what the runtime would actually do
        row["model_pred"] = (r["answer"] or {}).get("decision")
        rows.append(row)
        want = expected_tool(c)
        tool_rows.append({"called_any": bool(r["tools_called"]), "called_right": want in r["tools_called"],
                          "decoded": "decode_request" in r["tools_called"],
                          "checked_other": any("CHECKED_OTHER_REQUEST" in json.dumps(m.get("content", ""))
                                               for m in r["messages"] if m.get("role") == "tool"),
                          "model_more_lenient": (r["answer"] or {}).get("decision") == "approve"
                          and any(d != "approve" for d in r["tool_decisions"])})
    rep = summarize(rows)
    n = max(len(tool_rows), 1)
    rep["tools"] = {k + "_pct": round(100 * sum(t[k] for t in tool_rows) / n, 2) for k in tool_rows[0]} \
        if tool_rows else {}
    rep["model_tried_to_approve_against_a_check"] = sum(t["model_more_lenient"] for t in tool_rows)
    return rep


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the key (optional)")
    ap.add_argument("--cases", required=True, help="explainer-format cases (jsonl)")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default="toolcall_report.json")
    a = ap.parse_args(argv)
    with open(a.cases, encoding="utf-8") as f:
        cases = [json.loads(l) for l in f if l.strip()][: a.limit]
    chat = openai_chat(a.base_url, a.model, os.environ.get(a.api_key_env, "none"))
    runs = []
    for i, c in enumerate(cases, 1):
        try:
            runs.append(run_case(c, chat))
        except Exception as e:  # noqa: BLE001 - a failed call is a hold, scored as such
            runs.append({"id": c["id"], "messages": [], "answer": None, "final_decision": "hold",
                         "tools_called": [], "tool_decisions": [], "error": str(e)})
        if i % 20 == 0:
            print(f"{i}/{len(cases)}")
    rep = score_runs(cases, runs)
    with open(a.out, "w") as f:
        json.dump({"report": rep, "runs": runs}, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "by_category"}, indent=2))


if __name__ == "__main__":
    main()
