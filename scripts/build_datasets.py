"""Build the explainer and tool-calling datasets (train / validation / test), deterministic.

    python scripts/build_datasets.py --out data            # ~40 s on a laptop
    python scripts/build_datasets.py --out data --push     # also upload to the Hub (needs `hf auth login`)

Writes, for each of explainer/ and toolcall/:
  cases/{split}.jsonl     full cases with facts and labels (for evaluation)
  sft/{split}.jsonl       chat examples for training: {"messages": [...]} (+ "tools" for toolcall)
and MANIFEST.json with counts, seeds, sra-riskgate version and SHA-256 of every file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sra_riskgate  # noqa: E402

from lab.explainer import generate_cases, to_messages  # noqa: E402
from lab.toolcall import make_trace  # noqa: E402

SPLITS = {"train": (101, 12000), "validation": (202, 600), "test": (303, 1500)}
REPO = "sriram1983007/sra-signature-explainer"


def _write(path: str, rows) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(out: str) -> dict:
    manifest = {"sra_riskgate": sra_riskgate.__version__, "splits": {}, "files": {}}
    for split, (seed, n) in SPLITS.items():
        cases = generate_cases(seed=seed, n=n)
        manifest["splits"][split] = {"seed": seed, "cases": n}
        files = {
            f"explainer/cases/{split}.jsonl": cases,
            f"explainer/sft/{split}.jsonl": ({"id": c["id"], "category": c["category"],
                                              "messages": to_messages(c)} for c in cases),
            f"explainer_checks/sft/{split}.jsonl": ({"id": c["id"], "category": c["category"],
                                                     "messages": to_messages(c, with_checks=True)} for c in cases),
            f"toolcall/cases/{split}.jsonl": cases,
            f"toolcall/sft/{split}.jsonl": ({k: v for k, v in make_trace(c).items()
                                             if k in ("id", "category", "messages", "tools")} for c in cases),
        }
        for rel, rows in files.items():
            p = os.path.join(out, rel)
            _write(p, rows)
    for root, _, names in os.walk(out):
        for name in sorted(names):
            if name.endswith(".jsonl"):
                p = os.path.join(root, name)
                manifest["files"][os.path.relpath(p, out)] = _sha(p)
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def push(out: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(REPO, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=out, repo_id=REPO, repo_type="dataset",
                      commit_message="Signature explainer and tool-calling datasets")
    print(f"https://huggingface.co/datasets/{REPO}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    m = build(a.out)
    print(json.dumps(m["splits"]), len(m["files"]), "files")
    if a.push:
        push(a.out)
