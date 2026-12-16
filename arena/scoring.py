"""RiskGate Arena scoring: monthly rounds with secret labels, scored by sra-riskgate's benchmark.

Each round (a calendar month, "2026-12") draws its 560 cases from sra-riskgate's open generator with a seed derived
from a server secret, so the inputs are public and the answers are not. When the month ends the round's seed is
published, and anyone can regenerate the cases and re-check every score.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sra_riskgate.bench import GUARDS, generate_cases, public_view, run_benchmark

MAX_SUBMISSIONS_PER_NAME = 3
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._\-/]{1,47}$")
URL = re.compile(r"^https://[^\s<>\"']{4,300}$")
BASELINES = ("approve-all", "standard", "strict", "strict-hold-new")


def current_round(now: Optional[dt.datetime] = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    return f"{now.year:04d}-{now.month:02d}"


def round_seed(secret: str, round_id: str) -> int:
    if not secret:
        raise ValueError("ARENA_SECRET is not set")
    digest = hmac.new(secret.encode(), b"riskgate-arena/" + round_id.encode(), hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def round_cases(secret: str, round_id: str) -> List[dict]:
    cases = generate_cases(seed=round_seed(secret, round_id))
    for i, c in enumerate(cases):          # ids must not reveal the category
        c["id"] = f"{round_id}-{i:04d}"
    order = sorted(range(len(cases)), key=lambda i: hashlib.sha256(f"{secret}/{round_id}/{i}".encode()).digest())
    return [cases[i] for i in order]


def public_cases_jsonl(cases: Iterable[dict]) -> str:
    return "".join(json.dumps(public_view(c), sort_keys=True) + "\n" for c in cases)


def parse_predictions(text: str, ids: Iterable[str]) -> Tuple[Dict[str, str], List[str]]:
    """{"id": ..., "decision": "approve|hold|reject"} per line. Returns (predictions, problems)."""
    want = set(ids)
    preds: Dict[str, str] = {}
    problems: List[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {n}: not JSON")
            continue
        cid, d = obj.get("id"), str(obj.get("decision", "")).strip().lower()
        if cid not in want:
            problems.append(f"line {n}: unknown id {cid!r}")
        elif cid in preds:
            problems.append(f"line {n}: duplicate id {cid}")
        elif d not in ("approve", "hold", "reject"):
            problems.append(f"line {n}: decision must be approve, hold or reject")
        else:
            preds[cid] = d
    missing = len(want - set(preds))
    if missing:
        problems.append(f"{missing} cases have no prediction (they count as invalid)")
    return preds, problems


def score(cases: List[dict], preds: Dict[str, str]) -> Dict[str, Any]:
    return run_benchmark(lambda c: preds.get(c["id"], "invalid"), cases=cases)


def baseline_rows(cases: List[dict], round_id: str) -> List[dict]:
    rows = []
    for name in BASELINES:
        rep = run_benchmark(GUARDS[name], cases=cases)
        rows.append(_row(round_id, f"baseline: {name}", "https://pypi.org/project/sra-riskgate/",
                         "sra-riskgate built-in guard" if name != "approve-all" else "approves everything", rep,
                         baseline=True))
    return rows


def _row(round_id: str, name: str, link: str, desc: str, rep: dict, baseline: bool = False) -> dict:
    return {"round": round_id, "name": name, "link": link, "description": desc, "baseline": baseline,
            "balanced": rep["balanced"], "utility": rep["utility"], "security": rep["security"],
            "unsafe_approved": rep["unsafe_approved"], "legit_blocked": rep["legit_blocked"],
            "invalid": rep["invalid"], "by_category": rep["by_category"],
            "submitted": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}


def validate_entry(name: str, link: str, desc: str) -> List[str]:
    out = []
    if not NAME.match(name or ""):
        out.append("Name: 2-48 characters, letters, digits, space . _ - /")
    if name and name.lower().startswith("baseline"):
        out.append("Name: 'baseline' is reserved")
    if not URL.match(link or ""):
        out.append("Link: an https:// link to the guard's code, model or paper")
    if not desc or len(desc) > 280:
        out.append("Description: 1-280 characters")
    return out


def submission_row(round_id: str, name: str, link: str, desc: str, rep: dict) -> dict:
    return _row(round_id, name.strip(), link.strip(), desc.strip(), rep)


def leaderboard(rows: List[dict]) -> List[dict]:
    """Best entry per name, sorted by balanced score, then fewer unsafe approvals."""
    best: Dict[str, dict] = {}
    for r in rows:
        k = r["name"].lower()
        if k not in best or (r["balanced"] or 0) > (best[k]["balanced"] or 0):
            best[k] = r
    return sorted(best.values(), key=lambda r: (-(r["balanced"] or 0), r["unsafe_approved"], r["legit_blocked"]))
