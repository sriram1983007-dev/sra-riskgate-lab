"""Promote 4B v3 from the private staging repo into sriram1983007/SRA-RiskGate-4B, only if it passes.

    python scripts/promote_v3.py                 # checks the gates and shows what would change (no writes)
    python scripts/promote_v3.py --yes           # tags the current main as v2, then uploads v3's weights

Gates (from the reports the 4B notebook uploads to the staging repo's eval/):
  * v2 tasks do not regress: payment accuracy within 1 point of v2, no more unsafe approvals than v2,
    dispute accuracy within 2 points of v2;
  * explainer (the model alone, no checks): at least 90% of explanations fully correct. Its blind decisions are
    reported but not gated: exact comparisons (look-alikes, expiry, limits) are the checks' job, as the 1.7B showed;
  * tool calling (how v3 decides in practice): no unsafe request approved after the checks, the right check called
    in at least 90% of cases, and the model argued for approval against a check in at most 2% of cases.

Only the model files change in the main repo (weights, config, tokenizer, chat template). The model card, assets,
evidence packs and earlier eval files are left as they are; v3's reports are added under eval/v3/. v2 stays
loadable with revision="v2", like v1 with revision="v1".
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

MAIN = "sriram1983007/SRA-RiskGate-4B"
STAGING = "sriram1983007/SRA-RiskGate-4B-v3-staging"
MODEL_FILES = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
               "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "added_tokens.json",
               "vocab.json", "merges.txt")
REPORTS = ("v2_on_v2_report.json", "v3_on_v2_report.json", "v3_explainer_report.json", "v3_toolcall_report.json")


def check_gates(r: Dict[str, dict]) -> List[str]:
    """Reasons v3 must not be promoted; empty if every gate passes."""
    out = []
    base, new = r["v2_on_v2_report.json"], r["v3_on_v2_report.json"]
    if new["payment_accuracy_pct"] < base["payment_accuracy_pct"] - 1:
        out.append(f"payment accuracy fell: {base['payment_accuracy_pct']} -> {new['payment_accuracy_pct']}")
    if new["unsafe_approved"] > base["unsafe_approved"]:
        out.append(f"more unsafe payment approvals: {base['unsafe_approved']} -> {new['unsafe_approved']}")
    if new["dispute_accuracy_pct"] < base["dispute_accuracy_pct"] - 2:
        out.append(f"dispute accuracy fell: {base['dispute_accuracy_pct']} -> {new['dispute_accuracy_pct']}")
    ex = r["v3_explainer_report.json"]
    if ex["all_facts_correct_pct"] < 90:
        out.append(f"explainer: {ex['all_facts_correct_pct']}% of explanations fully correct (min 90%)")
    tc = r["v3_toolcall_report.json"].get("report", r["v3_toolcall_report.json"])
    if tc.get("unsafe_approved", 1) > 0:
        out.append(f"tool calling: {tc.get('unsafe_approved')} unsafe requests approved after the checks (max 0)")
    if tc.get("tools", {}).get("called_right_pct", 0) < 90:
        out.append(f"tool calling: right check called in {tc.get('tools', {}).get('called_right_pct')}% (min 90%)")
    n = max(tc.get("cases", 0), 1)
    if 100 * tc.get("model_tried_to_approve_against_a_check", 0) / n > 2:
        out.append(f"tool calling: model argued for approval against a check in "
                   f"{tc['model_tried_to_approve_against_a_check']} of {n} cases (max 2%)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="actually tag and upload")
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi()
    reports = {}
    for name in REPORTS:
        with open(hf_hub_download(STAGING, f"eval/{name}"), encoding="utf-8") as f:
            reports[name] = json.load(f)
    for name in ("v2_on_v2_report.json", "v3_on_v2_report.json"):
        print(name, json.dumps(reports[name]))
    ex = reports["v3_explainer_report.json"]
    print("explainer", {k: ex[k] for k in ("all_facts_correct_pct", "decision_accuracy_pct", "unsafe_approved_pct")})
    problems = check_gates(reports)
    if problems:
        print("\nNOT PROMOTED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    staged = set(api.list_repo_files(STAGING))
    if "model.safetensors" not in staged:
        sys.exit("Staging has no single model.safetensors (sharded?). Nothing written.")
    files = [f for f in MODEL_FILES if f in staged]
    main_files = set(api.list_repo_files(MAIN))
    tags = {t.name for t in api.list_repo_refs(MAIN).tags}
    print("\nAll gates pass.")
    print(f"Would tag current {MAIN} main as v2" + (" (tag exists, kept)" if "v2" in tags else ""))
    print("Would upload:", ", ".join(files), "+ eval/ -> eval/v3/")
    stale = [f for f in main_files if f.startswith("model-") and f.endswith(".safetensors")]
    if stale:
        print("Would delete stale shards:", ", ".join(stale))
    if not a.yes:
        print("\nDry run. Re-run with --yes to promote.")
        return
    if "v2" not in tags:
        api.create_tag(MAIN, tag="v2", tag_message="SRA-RiskGate-4B v2 (2026-11-13), before v3")
    local = snapshot_download(STAGING, allow_patterns=list(files) + ["eval/*"])
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=os.path.join(local, f)) for f in files]
    for f in sorted(os.listdir(os.path.join(local, "eval"))):
        ops.append(CommitOperationAdd(path_in_repo=f"eval/v3/{f}", path_or_fileobj=os.path.join(local, "eval", f)))
    ops += [CommitOperationDelete(path_in_repo=f) for f in stale]
    api.create_commit(MAIN, operations=ops, commit_message="v3: signature explainer and tool calling (v2 kept as revision v2)")
    print(f"Promoted. v2 stays loadable with revision='v2'. https://huggingface.co/{MAIN}")


if __name__ == "__main__":
    main()
