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
