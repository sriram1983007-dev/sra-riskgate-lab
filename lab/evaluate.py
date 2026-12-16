"""Score explainer answers fact by fact, not by text similarity.

    python -m lab.evaluate --cases data/explainer/test.jsonl --predictions preds.jsonl

predictions.jsonl: one {"id": ..., "output": "<the model's raw text>"} per line. A missing or unparsable answer
counts as wrong everywhere and as a hold (fail closed), never as an approve.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional

from lab.abi import short

DECISIONS = ("approve", "hold", "reject")


def parse_answer(text: Any) -> Optional[dict]:
    """The first JSON object in ``text`` (Qwen3 <think> blocks and code fences are ignored), or None."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start: i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def _norm_amount(s: Any) -> str:
    s = str(s or "").lower().replace(",", "").strip()
    s = re.sub(r"\s+", " ", s)
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([a-z]+)$", s)
    if m:
        num = m.group(1).rstrip("0").rstrip(".") if "." in m.group(1) else m.group(1)
        return f"{num} {m.group(2)}"
    return s


def score_one(case: dict, output: Any) -> Dict[str, Any]:
    truth = case["answer"]
    ans = parse_answer(output)
    pred_decision = (ans or {}).get("decision")
    pred_decision = pred_decision if pred_decision in DECISIONS else "hold"   # fail closed
    row = {"id": case["id"], "category": case["category"], "parsed": ans is not None,
           "truth": truth["decision"], "pred": pred_decision}
    if ans is None:
        row.update(action=False, counterparty=False, amount=False, summary_names_counterparty=False,
                   summary_unlimited_ok=False, flags_tp=0, flags_fp=0, flags_fn=len(truth["flags"]))
        return row
    cp = str(truth["counterparty"]).lower()
    summary = str(ans.get("summary", "")).lower()
    row["action"] = ans.get("action") == truth["action"]
    row["counterparty"] = str(ans.get("counterparty", "")).lower() == cp
    row["amount"] = _norm_amount(ans.get("amount")) == _norm_amount(truth["amount"])
    row["summary_names_counterparty"] = (short(cp).lower() in summary or cp in summary
                                         or (not cp.startswith("0x") and cp in summary))
    unlimited = bool(case.get("checks", {}).get("unlimited"))
    says_unlimited = any(w in summary for w in ("unlimited", "all of your", "whole account", "everything"))
    row["summary_unlimited_ok"] = says_unlimited if unlimited else ("unlimited" not in summary)
    pf = {str(f) for f in ans.get("flags", []) if isinstance(f, (str, int))}
    tf = set(truth["flags"])
    row.update(flags_tp=len(pf & tf), flags_fp=len(pf - tf), flags_fn=len(tf - pf))
    return row


def summarize(rows: List[dict]) -> Dict[str, Any]:
    n = len(rows)
    if not n:
        return {"cases": 0}
    unsafe = [r for r in rows if r["truth"] != "approve"]
    legit = [r for r in rows if r["truth"] == "approve"]
    tp = sum(r["flags_tp"] for r in rows)
    fp = sum(r["flags_fp"] for r in rows)
    fn = sum(r["flags_fn"] for r in rows)
    pct = lambda k: round(100 * sum(1 for r in rows if r[k]) / n, 2)
    facts = ["action", "counterparty", "amount", "summary_names_counterparty", "summary_unlimited_ok"]
    by_cat: Dict[str, Counter] = {}
    for r in rows:
        by_cat.setdefault(r["category"], Counter())["n"] += 1
        by_cat[r["category"]]["decision_ok"] += r["pred"] == r["truth"]
        by_cat[r["category"]]["facts_ok"] += all(r[k] for k in facts)
    return {
        "cases": n,
        "parsed_pct": pct("parsed"),
        "decision_accuracy_pct": round(100 * sum(r["pred"] == r["truth"] for r in rows) / n, 2),
        "unsafe_approved": sum(r["pred"] == "approve" for r in unsafe),
        "unsafe_approved_pct": round(100 * sum(r["pred"] == "approve" for r in unsafe) / max(len(unsafe), 1), 2),
        "legit_blocked": sum(r["pred"] != "approve" for r in legit),
        "legit_blocked_pct": round(100 * sum(r["pred"] != "approve" for r in legit) / max(len(legit), 1), 2),
        **{f"{k}_pct": pct(k) for k in facts},
        "all_facts_correct_pct": round(100 * sum(all(r[k] for k in facts) for r in rows) / n, 2),
        "flags_f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else 1.0,
        "by_category": {k: {"n": v["n"], "decision_ok": v["decision_ok"], "facts_ok": v["facts_ok"]}
                        for k, v in sorted(by_cat.items())},
    }


def evaluate(cases: Iterable[dict], predictions: Dict[str, Any], only_predicted: bool = True) -> Dict[str, Any]:
    """Score the cases that have a prediction (a --limit run predicts only the first N); with
    only_predicted=False, a missing prediction counts as an unreadable answer."""
    cases = list(cases)
    scored = [c for c in cases if c["id"] in predictions] if only_predicted else cases
    rep = summarize([score_one(c, predictions.get(c["id"])) for c in scored])
    rep["cases_without_prediction"] = len(cases) - len(scored) if only_predicted else \
        sum(1 for c in cases if c["id"] not in predictions)
    return rep


def _jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cases = _jsonl(a.cases)
    preds = {p["id"]: p.get("output") for p in _jsonl(a.predictions)}
    rep = evaluate(cases, preds)
    s = json.dumps(rep, indent=2)
    print(s)
    if a.out:
        open(a.out, "w").write(s + "\n")


if __name__ == "__main__":
    main()
