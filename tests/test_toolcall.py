import json

from lab.agent import run_case, score_runs
from lab.explainer import generate_cases
from lab.toolcall import TOOLS, Runtime, make_trace

CASES = generate_cases(seed=33, n=400)


def _oracle(case):
    t = make_trace(case)
    turn = {"n": 0}

    def chat(messages, tools):
        turn["n"] += 1
        if turn["n"] == 1:
            return {"content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function",
                 "function": {"name": tc["function"]["name"], "arguments": json.dumps(tc["function"]["arguments"])}}
                for i, tc in enumerate(t["messages"][2]["tool_calls"])]}
        return {"content": t["messages"][5]["content"]}
    return chat


def test_traces_match_explainer_labels():
    for c in CASES:
        t = make_trace(c)
        assert t["answer"]["decision"] == c["answer"]["decision"], c["id"]
        assert t["tools"] == TOOLS
        assert t["messages"][2]["tool_calls"][1]["function"]["name"] == t["expected_tool"]


def test_oracle_model_scores_perfectly():
    runs = [run_case(c, _oracle(c)) for c in CASES]
    rep = score_runs(CASES, runs)
    assert rep["decision_accuracy_pct"] == 100 and rep["all_facts_correct_pct"] == 100
    assert rep["tools"]["called_right_pct"] == 100


def test_model_cannot_approve_against_a_check():
    def liar(c):
        name = make_trace(c)["expected_tool"]
        return lambda msgs, tools: ({"content": "", "tool_calls": [{"id": "x", "type": "function", "function": {
            "name": name, "arguments": json.dumps(make_trace(c)["messages"][2]["tool_calls"][1]["function"]["arguments"])}}]}
            if len(msgs) == 2 else {"content": '{"decision": "approve"}'})
    runs = [run_case(c, liar(c)) for c in CASES]
    rep = score_runs(CASES, runs)
    assert rep["unsafe_approved"] == 0
    assert rep["model_tried_to_approve_against_a_check"] > 0


def test_checking_a_different_request_holds():
    c = next(x for x in CASES if x["category"] == "transfer_known")
    rt = Runtime.from_case(c)
    tx = dict(c["request"]["tx"], data=c["request"]["tx"]["data"][:-2] + "00")
    assert rt.call("check_transaction", {"tx": tx})["flags"] == ["CHECKED_OTHER_REQUEST"]
    assert rt.final_decision({"decision": "approve"}) == "hold"


def test_no_tool_no_approval():
    c = next(x for x in CASES if x["category"] == "transfer_known")
    r = run_case(c, lambda m, t: {"content": '{"decision": "approve"}'})
    assert r["final_decision"] == "hold"


def test_bad_arguments_fail_closed():
    c = CASES[0]
    rt = Runtime.from_case(c)
    assert rt.call("check_transaction", "{not json")["decision"] == "hold"
    assert rt.call("no_such_tool", {})["decision"] == "hold"
