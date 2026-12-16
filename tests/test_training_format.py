"""The trainer's loss boundary works with both chat templates (rendered with jinja2, no GPU or download)."""
import json
import os
import sys

import jinja2
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from train_sft import build_examples  # noqa: E402

from lab.explainer import generate_cases, to_messages
from lab.toolcall import make_trace

HERE = os.path.join(os.path.dirname(__file__), "..", "train", "templates")


class FakeTok:
    """apply_chat_template via jinja2 (HF's tojson: no HTML escaping), one id per character."""

    def __init__(self, name):
        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
        self.t = env.from_string(open(os.path.join(HERE, name)).read())

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None, **kw):
        return self.t.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kw)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


@pytest.mark.parametrize("template", ["sra-riskgate-4b.jinja", "qwen3-1.7b.jinja"])
def test_every_assistant_turn_has_a_clean_boundary(template):
    tok = FakeTok(template)
    cases = generate_cases(seed=5, n=60)
    rows = [{"messages": to_messages(c)} for c in cases] + [make_trace(c) for c in cases]
    ex, stats = build_examples(tok, rows, max_len=100_000)
    assert stats["skipped_prefix"] == 0, stats
    assert stats["turns"] == 60 + 2 * 60      # explainer: 1 turn; tool calling: tool-call turn + answer
    # the supervised part of a tool-call turn is the <tool_call> block, and of an answer the JSON
    texts = ["".join(chr(i) for i, l in zip(e["input_ids"], e["labels"]) if l != -100) for e in ex]
    assert sum("<tool_call>" in t for t in texts) == 60
    assert all(t.rstrip().endswith("<|im_end|>") for t in texts)
    for t in texts:
        if "<tool_call>" not in t:
            body = t.replace("<|im_end|>", "").strip()
            assert json.loads(body)["decision"] in ("approve", "hold", "reject")
