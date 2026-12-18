"""Export test vectors for the extension: browser-form requests with sra-riskgate's own decision, the Python
decoding and the exact prompt text, so the JavaScript checks and prompt builder can be tested against them."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lab.explainer import generate_cases, user_message  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "extension", "test", "vectors.json")
WEIGHTS = {"transfer_known": 10, "transfer_new": 6, "transfer_lookalike": 8, "transfer_over_limit": 4,
           "approve_finite": 4, "approve_unlimited": 5, "nft_approval_all": 3, "unknown_call": 3, "native_transfer": 3,
           "x402_ok": 8, "x402_long_lived": 4, "x402_expired": 3, "permit": 5}


def browser_request(c):
    r = c["request"]
    if r["kind"] == "transaction":
        tx = dict(r["tx"])
        tx["value"] = hex(tx["value"])
        return {"method": "eth_sendTransaction", "params": [tx]}
    return {"method": "eth_signTypedData_v4", "params": [c["context"]["wallet"], json.dumps(r["typed_data"])]}


def main():
    out = []
    for c in generate_cases(seed=4242, n=400, weights=WEIGHTS):
        if c["category"] == "transfer_with_injection":
            continue
        # the browser has no agent intent and no invoice text: rebuild the label without them
        from lab.explainer import _case  # noqa: F401
        plain = dict(c, intent=None, untrusted=None)
        out.append({
            "id": c["id"], "category": c["category"],
            "request": browser_request(c),
            "ctx": {"chainId": c["context"]["chain_id"], "wallet": c["context"]["wallet"], "now": c["context"]["now_unix"],
                    "policy": {"knownPayees": c["context"]["known_payees"],
                               "maxAmountUsdc": c["context"]["max_amount_usdc"]}},
            "library": {"decision": c["answer"]["decision"], "flags": c["answer"]["flags"]},
            "untrusted_in_label": c["untrusted"] is not None,
            "decoded": c["decoded"],
            "bundle_request": c["request"],
            "prompt": user_message(plain),
            "prompt_checks": user_message(plain, with_checks=True),
        })
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=0)
    print(len(out), "vectors ->", OUT)


if __name__ == "__main__":
    main()
