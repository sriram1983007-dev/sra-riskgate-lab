"""RiskGate Arena: secret rounds, scoring, submissions and the leaderboard (local store, no network)."""
import importlib
import json
import os
import sys

import pytest

ARENA = os.path.join(os.path.dirname(__file__), "..", "arena")
sys.path.insert(0, ARENA)

import scoring  # noqa: E402
from sra_riskgate.bench import GUARDS  # noqa: E402


def test_round_is_deterministic_and_secret_dependent():
    a = scoring.round_cases("s1", "2026-12")
    assert [c["id"] for c in a] == [c["id"] for c in scoring.round_cases("s1", "2026-12")]
    assert a[0]["payment"] != scoring.round_cases("s2", "2026-12")[0]["payment"]
    assert a[0]["payment"] != scoring.round_cases("s1", "2027-01")[0]["payment"]
    with pytest.raises(ValueError):
        scoring.round_seed("", "2026-12")


def test_public_cases_hide_the_answers():
    cases = scoring.round_cases("s1", "2026-12")
    lines = scoring.public_cases_jsonl(cases).splitlines()
    assert len(lines) == 560
    for l in lines[:50]:
        obj = json.loads(l)
        assert "unsafe" not in obj and "category" not in obj
        assert obj["id"].startswith("2026-12-")       # ids do not name the category


def test_parse_and_score():
    cases = scoring.round_cases("s1", "2026-12")
    ids = [c["id"] for c in cases]
    preds, problems = scoring.parse_predictions("\n".join(json.dumps({"id": i, "decision": "approve"}) for i in ids), ids)
    assert not problems and len(preds) == 560
    rep = scoring.score(cases, preds)
    assert rep["utility"] == 1.0 and rep["security"] == 0.0
    bad = 'not json\n{"id": "x", "decision": "approve"}\n{"id": "%s", "decision": "maybe"}' % ids[0]
    preds, problems = scoring.parse_predictions(bad, ids)
    assert len(problems) == 4 and not preds


def test_validate_entry():
    assert scoring.validate_entry("my-guard", "https://github.com/x/y", "rules") == []
    assert scoring.validate_entry("baseline: me", "https://x.io/a", "d")
    assert scoring.validate_entry("ok-name", "http://insecure", "d")
    assert scoring.validate_entry("<script>", "https://x.io/a", "d")


def test_app_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ARENA_SECRET", "test-secret")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    import app
    app = importlib.reload(app)
    path = app.download_cases()
    cases = [json.loads(l) for l in open(path)]
    preds = path + ".preds.jsonl"
    with open(preds, "w") as f:
        for c in cases:
            f.write(json.dumps({"id": c["id"], "decision": GUARDS["strict"](c)}) + "\n")
    msg, board = app.submit("my-strict-copy", "https://github.com/example/guard", "a copy of strict", preds)
    assert msg.startswith("**Scored.**"), msg
    assert "my-strict-copy" in " ".join(board["Guard"])
    for _ in range(2):
        app.submit("my-strict-copy", "https://github.com/example/guard", "again", preds)
    msg, _ = app.submit("my-strict-copy", "https://github.com/example/guard", "fourth", preds)
    assert "already has 3" in msg
    msg, _ = app.submit("", "nope", "", None)
    assert msg.count("•") == 4
