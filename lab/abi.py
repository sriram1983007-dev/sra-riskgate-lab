"""Minimal ABI encoding and a deterministic decoder for the requests the lab generates.

The decoder produces the ``decoded`` view the models read next to the raw bytes. Decoding is the library's job
(deterministic, exact); explaining what it means and judging it in context is the model's job. Numbers in calldata
are never left for a language model to convert from hex.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional

MAX_UINT = 2 ** 256 - 1
UNLIMITED_FROM = 2 ** 255          # anything this large is treated as unlimited, like the library

SEL = {
    "transfer": "a9059cbb",            # transfer(address,uint256)
    "approve": "095ea7b3",             # approve(address,uint256)
    "setApprovalForAll": "a22cb465",   # setApprovalForAll(address,bool)
    "executeBatch": "34fcd5be",        # executeBatch((address,uint256,bytes)[])  (Coinbase Smart Wallet)
    "tipPage": "8b0de5cb",             # tipPage(string)
    "buyListing": "8e893f02",          # buyListing(address,string)
    "multicall": "ac9650d8",           # multicall(bytes[])  (used as an "unknown call")
}
NAME_BY_SEL = {v: k for k, v in SEL.items()}

USDC = {8453: "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913", 1: "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
        84532: "0x036cbd53842c5426634e7929541ec2318f3dcf7e"}
CHAIN_NAME = {1: "Ethereum", 8453: "Base", 84532: "Base Sepolia", 295: "Hedera", 296: "Hedera testnet"}


def word_addr(a: str) -> str:
    return a.lower().replace("0x", "").zfill(64)


def word_uint(n: int) -> str:
    return format(n, "064x")


def _bytes_tail(raw_hex: str) -> str:
    n = len(raw_hex) // 2
    return word_uint(n) + raw_hex + "0" * (-len(raw_hex) % 64)


def enc_transfer(to: str, amount: int) -> str:
    return "0x" + SEL["transfer"] + word_addr(to) + word_uint(amount)


def enc_approve(spender: str, amount: int) -> str:
    return "0x" + SEL["approve"] + word_addr(spender) + word_uint(amount)


def enc_set_approval_for_all(operator: str, approved: bool = True) -> str:
    return "0x" + SEL["setApprovalForAll"] + word_addr(operator) + word_uint(int(approved))


def enc_string_call(sel: str, text: str) -> str:
    return "0x" + sel + word_uint(32) + _bytes_tail(text.encode().hex())


def enc_buy_listing(seller: str, ref: str) -> str:
    return "0x" + SEL["buyListing"] + word_addr(seller) + word_uint(64) + _bytes_tail(ref.encode().hex())


def enc_execute_batch(calls: List[tuple]) -> str:
    """executeBatch((address target, uint256 value, bytes data)[]) with canonical ABI encoding."""
    n = len(calls)
    heads, tails, offset = [], [], 32 * n
    for target, value, data in calls:
        raw = data[2:] if data.startswith("0x") else data
        tup = word_addr(target) + word_uint(value) + word_uint(96) + _bytes_tail(raw)
        heads.append(word_uint(offset))
        tails.append(tup)
        offset += len(tup) // 2
    return "0x" + SEL["executeBatch"] + word_uint(32) + word_uint(n) + "".join(heads) + "".join(tails)


# ---------------------------------------------------------------- decoding

def _w(h: str, i: int) -> str:
    return h[64 * i: 64 * (i + 1)]


def _addr(h: str, i: int) -> str:
    return "0x" + _w(h, i)[24:]


def _uint(h: str, i: int) -> int:
    return int(_w(h, i), 16)


def _string_at(h: str, offset_bytes: int) -> str:
    start = offset_bytes * 2
    n = int(h[start: start + 64], 16)
    return bytes.fromhex(h[start + 64: start + 64 + 2 * n]).decode("utf-8", "replace")


def fmt_units(raw: int, decimals: int) -> str:
    if raw >= UNLIMITED_FROM:
        return "unlimited"
    d = Decimal(raw) / (Decimal(10) ** decimals)
    s = format(d.normalize(), "f")
    return s


def token_at(chain_id: Optional[int], contract: Optional[str]) -> Optional[str]:
    if contract and chain_id in USDC and USDC[chain_id] == contract.lower():
        return "USDC"
    return None


def decode_call(data: str, *, chain_id: Optional[int] = None, to: Optional[str] = None) -> Dict[str, Any]:
    """Decode the calldata the lab generates into named fields. Unknown selectors come back as ``unknown``."""
    if not isinstance(data, str) or not data.startswith("0x"):
        return {"function": "unreadable"}
    h = data[2:].lower()
    if not h:
        return {"function": "none"}
    sel, args = h[:8], h[8:]
    name = NAME_BY_SEL.get(sel)
    token = token_at(chain_id, to)
    dec = 6 if token == "USDC" else 18
    try:
        if name == "transfer":
            raw = _uint(args, 1)
            return {"function": "transfer(address,uint256)", "recipient": _addr(args, 0), "token": token,
                    "amount": fmt_units(raw, dec), "amount_raw": str(raw)}
        if name == "approve":
            raw = _uint(args, 1)
            return {"function": "approve(address,uint256)", "spender": _addr(args, 0), "token": token,
                    "amount": fmt_units(raw, dec), "amount_raw": str(raw)}
        if name == "setApprovalForAll":
            return {"function": "setApprovalForAll(address,bool)", "operator": _addr(args, 0),
                    "approved": bool(_uint(args, 1))}
        if name == "tipPage":
            return {"function": "tipPage(string)", "username": _string_at(args, _uint(args, 0))}
        if name == "buyListing":
            return {"function": "buyListing(address,string)", "seller": _addr(args, 0),
                    "listing_ref": _string_at(args, _uint(args, 1))}
        if name == "executeBatch":
            base = _uint(args, 0) * 2
            arr = args[base:]
            n = int(arr[:64], 16)
            body = arr[64:]
            calls = []
            for i in range(n):
                off = int(body[64 * i: 64 * (i + 1)], 16) * 2
                t = body[off:]
                target, value = "0x" + t[24:64], int(t[64:128], 16)
                dlen = int(t[192:256], 16)
                inner = "0x" + t[256: 256 + 2 * dlen]
                calls.append({"target": target, "value": str(value),
                              **decode_call(inner, chain_id=chain_id, to=target)})
            return {"function": "executeBatch((address,uint256,bytes)[])", "calls": calls}
    except (ValueError, IndexError):
        return {"function": "unreadable"}
    return {"function": "unknown", "selector": "0x" + sel}


def short(addr: str) -> str:
    """How explanations name an address: in full. A shortened 0x1234…abcd is exactly what address poisoning
    imitates (real attacks match 4 to 8 leading and 4 to 6 trailing characters), so it is never used."""
    return addr.lower() if isinstance(addr, str) else str(addr)
