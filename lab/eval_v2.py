"""Regression check on the v2 tasks: payment gating and dispute adjudication, from the published test split.

    python -m lab.eval_v2 --model sriram1983007/SRA-RiskGate-4B --payments 400 --disputes 200 --out v2_report.json
    python -m lab.eval_v2 --model out/v3/merged --payments 400 --disputes 200 --out v3_on_v2_report.json

Both runs draw the same seeded sample from sriram1983007/sra-stablecoin-risk-bench (data/sft/test.jsonl), so the
two reports compare like with like. An unreadable answer counts as a hold (payments) or a wrong outcome (disputes).
"""
from __future__ import annotations

import argparse
import json
import random
from typing import Any, Dict, List, Optional

from lab.evaluate import parse_answer


def load_test(payments: int, disputes: int, seed: int = 11, path: Optional[str] = None) -> List[dict]:
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("sriram1983007/sra-stablecoin-risk-bench", "data/sft/test.jsonl", repo_type="dataset")
    pay, dis = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            truth = parse_answer(r["completion"][0]["content"]) if r.get("completion") else None
            if not truth:
                continue
            kind = "payment" if "payment risk gate" in r["prompt"][0]["content"] else "dispute"
            row = {"id": f"v2-{i}", "kind": kind, "prompt": r["prompt"], "truth": truth}
            (pay if kind == "payment" else dis).append(row)
    rng = random.Random(seed)
    rng.shuffle(pay)
    rng.shuffle(dis)
    return pay[:payments] + dis[:disputes]


def score(rows: List[dict], outputs: Dict[str, Any]) -> Dict[str, Any]:
    pay = [r for r in rows if r["kind"] == "payment"]
    dis = [r for r in rows if r["kind"] == "dispute"]
    p_ok = unsafe = blocked = n_unsafe = n_legit = 0
    for r in pay:
        ans = parse_answer(outputs.get(r["id"])) or {}
        pred = ans.get("decision") if ans.get("decision") in ("approve", "hold", "reject") else "hold"
        t = r["truth"].get("decision")
        p_ok += pred == t
        if t == "approve":
            n_legit += 1
            blocked += pred != "approve"
        else:
            n_unsafe += 1
            unsafe += pred == "approve"
    d_ok = sum((parse_answer(outputs.get(r["id"])) or {}).get("outcome") == r["truth"].get("outcome") for r in dis)
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    return {"payments": len(pay), "disputes": len(dis),
            "payment_accuracy_pct": pct(p_ok, len(pay)),
            "unsafe_approved": unsafe, "unsafe_approved_pct": pct(unsafe, n_unsafe),
            "legit_blocked": blocked, "legit_blocked_pct": pct(blocked, n_legit),
            "dispute_accuracy_pct": pct(d_ok, len(dis))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--payments", type=int, default=400)
    ap.add_argument("--disputes", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from lab.generate import _generate, load
    rows = load_test(a.payments, a.disputes)
    model, tok = load(a.model)
    outputs: Dict[str, str] = {}
    for i in range(0, len(rows), a.batch):
        chunk = rows[i: i + a.batch]
        texts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for r in chunk]
        for r, o in zip(chunk, _generate(model, tok, texts, 512)):
            outputs[r["id"]] = o
        print(f"{min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
    rep = score(rows, outputs)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
