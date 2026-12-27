from lab.industrial_mcqa import parse_choice, render, score, to_item

ROW = {"id": 3, "question": "Which sensor detects X in a pump?", "options": ["a", "b", "c", "d", "e"],
       "option_ids": ["A", "B", "C", "D", "E"], "correct": [False, False, True, False, False], "asset_name": "pump"}


def test_parse_choice():
    ids = list("ABCDE")
    assert parse_choice("C", ids) == "C"
    assert parse_choice(" (D).", ids) == "D"
    assert parse_choice("Answer: B", ids) == "B"
    assert parse_choice("E. oil debris", ids) == "E"
    assert parse_choice("I think so", ids) is None      # 'I' is not an option; words are not letters
    assert parse_choice("F", ids) is None


def test_item_and_prompt():
    it = to_item(ROW)
    assert it["answer"] == "C" and it["group"] == "pump"
    p = render(it)
    assert "C. c" in p and p.endswith("Answer:")


def test_score_macro_and_unparsable():
    a = to_item(ROW)
    b = dict(to_item(ROW), id=4, group="fan")
    m, preds = score([a, a, b], ["C", "A", "no idea"])
    assert m["accuracy"] == 33.33 and m["unparsable"] == 1
    assert m["per_group_accuracy"] == {"fan": 0.0, "pump": 50.0} and m["macro_accuracy"] == 25.0
    assert m["chance_accuracy"] == 20.0 and preds[2]["choice"] is None


def test_diagnosticiq_local_file(tmp_path):
    import hashlib
    import json as js
    from lab.industrial_mcqa import load_local
    rows = [{"id": 1, "question": "\n## Conditions:\n- x\n\nWhat should NOT the operator look for?\n",
             "options": ["a", "b", "c"], "option_ids": ["A", "B", "C"], "correct": [False, False, True],
             "asset_type": "VAV", "question_type": "negative"},
            {"id": 0, "question": "q0", "options": ["a", "b", "c", "d"], "option_ids": list("ABCD"),
             "correct": [True, False, False, False], "asset_type": "AHU", "question_type": "positive"}]
    p = tmp_path / "DiagnosticIQ" / "data.jsonl"
    p.parent.mkdir()
    p.write_text("".join(js.dumps(r) + "\n" for r in rows))
    got, meta = load_local("diagnosticiq", str(p))
    assert [r["id"] for r in got] == [0, 1]
    assert meta["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and meta["questions"] == 2
    items = [to_item(r) for r in got]
    assert items[1]["group"] == "VAV" and items[1]["answer"] == "C"
    m, _ = score(items, ["A", "C"])
    assert m["accuracy"] == 100.0 and m["chance_accuracy"] == round(100 * (1 / 4 + 1 / 3) / 2, 2)
