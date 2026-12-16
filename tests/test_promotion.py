"""The v2 regression scorer and the promotion gates."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from promote_v3 import check_gates  # noqa: E402

from lab.eval_v2 import score


def _rows():
    return [{"id": "p1", "kind": "payment", "truth": {"decision": "approve"}},
            {"id": "p2", "kind": "payment", "truth": {"decision": "reject"}},
            {"id": "d1", "kind": "dispute", "truth": {"outcome": "refund"}}]


def test_score_counts_unsafe_and_fails_closed():
    rep = score(_rows(), {"p1": '{"decision": "approve"}', "p2": '{"decision": "approve"}', "d1": '{"outcome": "refund"}'})
    assert rep["unsafe_approved"] == 1 and rep["payment_accuracy_pct"] == 50 and rep["dispute_accuracy_pct"] == 100
    rep = score(_rows(), {})                                   # nothing readable: holds, never approvals
    assert rep["unsafe_approved"] == 0 and rep["legit_blocked"] == 1


GOOD = {"v2_on_v2_report.json": {"payment_accuracy_pct": 99.5, "unsafe_approved": 2, "dispute_accuracy_pct": 90},
        "v3_on_v2_report.json": {"payment_accuracy_pct": 99.0, "unsafe_approved": 2, "dispute_accuracy_pct": 89},
        "v3_explainer_report.json": {"unsafe_approved_pct": 0.2, "decision_accuracy_pct": 97},
        "v3_toolcall_report.json": {"report": {"model_tried_to_approve_against_a_check": 0,
                                               "tools": {"called_right_pct": 96}}}}


def test_gates_pass_and_fail():
    assert check_gates(GOOD) == []
    bad = json.loads(json.dumps(GOOD))
    bad["v3_on_v2_report.json"]["unsafe_approved"] = 3
    bad["v3_explainer_report.json"]["decision_accuracy_pct"] = 90
    bad["v3_toolcall_report.json"]["report"]["model_tried_to_approve_against_a_check"] = 1
    assert len(check_gates(bad)) == 3
