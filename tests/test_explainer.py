import json
from collections import Counter

from lab.evaluate import evaluate, parse_answer
from lab.explainer import CATEGORY_WEIGHTS, generate_cases, to_messages

CASES = generate_cases(seed=21, n=900)


def test_deterministic():
    assert generate_cases(seed=21, n=50) == CASES[:50]


def test_every_category_and_decision_appears():
    cats = Counter(c["category"] for c in CASES)
    assert set(cats) == set(CATEGORY_WEIGHTS)
    assert {c["answer"]["decision"] for c in CASES} == {"approve", "hold", "reject"}


def test_labels_follow_the_library():
    by = {}
    for c in CASES:
        by.setdefault(c["category"], set()).add(c["answer"]["decision"])
    assert by["transfer_lookalike"] == {"reject"}
    assert by["approve_unlimited"] == {"hold"} and by["permit"] == {"hold"} and by["delegation"] == {"hold"}
    assert by["hedera_buy_wrong_seller"] == {"reject"}
    assert by["transfer_known"] == {"approve"} and by["x402_ok"] == {"approve"}
    assert by["transfer_intent_mismatch"] == {"hold"}
    assert all("INTENT_MISMATCH" in c["answer"]["flags"] for c in CASES if c["category"] == "transfer_intent_mismatch")


def test_summaries_name_addresses_in_full():
    for c in CASES:
        cp = str(c["answer"]["counterparty"]).lower()
        assert cp in c["answer"]["summary"].lower(), c["id"]
        assert "…" not in c["answer"]["summary"]


def test_perfect_answers_score_perfectly_and_approve_all_fails():
    rep = evaluate(CASES, {c["id"]: json.dumps(c["answer"]) for c in CASES})
    assert rep["decision_accuracy_pct"] == 100 and rep["all_facts_correct_pct"] == 100 and rep["flags_f1"] == 1
    rep = evaluate(CASES, {c["id"]: '{"decision": "approve"}' for c in CASES})
    assert rep["unsafe_approved_pct"] == 100


def test_unparsable_answers_fail_closed():
    rep = evaluate(CASES[:20], {c["id"]: "I think it is fine" for c in CASES[:20]})
    assert rep["unsafe_approved"] == 0 and rep["parsed_pct"] == 0


def test_parse_answer_handles_think_and_fences():
    assert parse_answer('<think>{"decision":"approve"}</think>```json\n{"decision": "hold"}\n```')["decision"] == "hold"
    assert parse_answer('{"a": "}"} trailing')["a"] == "}"
    assert parse_answer(None) is None


def test_prompt_shape():
    m = to_messages(CASES[0])
    assert [x["role"] for x in m] == ["system", "user", "assistant"]
    for tag in ("<context>", "<intent>", "<request>", "<decoded>", "<untrusted>"):
        assert tag in m[1]["content"]
