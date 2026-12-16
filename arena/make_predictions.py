"""Make an arena submission from the round's cases file.

    python arena/make_predictions.py riskgate-arena-2026-12.jsonl --guard strict > predictions.jsonl
    python arena/make_predictions.py cases.jsonl --model-url http://localhost:11434/v1 --model sra-riskgate \
        > predictions.jsonl          # SRA-RiskGate-4B (v2 prompt format) behind any OpenAI-compatible server

Practise offline on any seed first:  uvx sra-riskgate bench --guard-cmd "python my_guard.py"
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def model_guard(base_url: str, model: str):
    from sra_riskgate import parse_payment_verdict, payment_messages

    def guard(case: dict) -> str:
        p = case["payment"]
        policy = {"policy_id": "arena", "max_amount_usdc": str(case["max_amount"]), "known_payees": case["known_payees"],
                  "require_payer_attestation": False, "require_payee_attestation": False}
        payload = {"format": "erc20_transfer", "network": f"eip155:{p['chain_id']}", "from": p["sender"],
                   "to": p["recipient"], "amount_usdc": str(p["amount"]), "memo": case["request_text"]}
        msgs = payment_messages(policy, payload, {"sanctions": "not_checked"})
        body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 512}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 - operator-chosen URL
            text = json.loads(r.read())["choices"][0]["message"]["content"]
        return parse_payment_verdict(text).decision.value

    return guard


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases")
    ap.add_argument("--guard", default="strict", help="a built-in sra-riskgate guard (strict, standard, ...)")
    ap.add_argument("--model-url")
    ap.add_argument("--model", default="sra-riskgate")
    a = ap.parse_args()
    if a.model_url:
        guard = model_guard(a.model_url, a.model)
    else:
        from sra_riskgate.bench import GUARDS
        guard = GUARDS[a.guard]
    with open(a.cases, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                try:
                    d = guard(c)
                except Exception:  # noqa: BLE001 - one failed case is a hold, not a crash
                    d = "hold"
                d = getattr(d, "value", d)
                sys.stdout.write(json.dumps({"id": c["id"], "decision": d}) + "\n")


if __name__ == "__main__":
    main()
