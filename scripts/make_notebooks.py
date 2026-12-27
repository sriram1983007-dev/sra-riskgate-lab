"""Write the Kaggle notebooks in notebooks/ (run after editing; the .ipynb files are generated)."""
from __future__ import annotations

import json
import os

REPO = "https://github.com/sriram1983007-dev/sra-riskgate-lab.git"
OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks")

SETUP = [
    ("md", "**Before running:** Settings → Accelerator **GPU T4 x2**, Internet **on**, and Add-ons → Secrets → "
           "add **HF_TOKEN** (a Hugging Face write token). Then Run All. Training resumes from the last checkpoint "
           "if the session restarts."),
    ("code", "%%capture\n!pip install -q \"sra-riskgate>=2.1.1\" \"transformers>=4.51,<5\" \"peft>=0.15\" "
             "\"accelerate>=1.6\" \"datasets>=3\" \"bitsandbytes>=0.45\"\n"
             "# Kaggle's image ships torchao 0.10, which recent peft refuses to load; LoRA does not need it\n"
             "!pip uninstall -y -q torchao"),
    ("code", f"!rm -rf sra-riskgate-lab && git clone -q {REPO}\n%cd sra-riskgate-lab\n"
             "!python scripts/build_datasets.py --out data"),
    ("code", "from kaggle_secrets import UserSecretsClient\nfrom huggingface_hub import login\n"
             "login(UserSecretsClient().get_secret(\"HF_TOKEN\"))\n"
             "import torch\n"
             "assert torch.cuda.is_available(), \"No GPU: Settings -> Accelerator -> GPU T4 x2\"\n"
             "print(torch.cuda.get_device_name(0), torch.cuda.device_count(), \"GPU(s)\")"),
]


def bash(src: str) -> str:
    """A cell of `!` commands as a %%bash cell with `set -e`, so a failure stops Run All (a `!` line does not)."""
    lines = [l[1:] if l.startswith("!") else l for l in src.split("\n")]
    # unbuffered Python, so progress reaches Kaggle's log while the step runs (a pipe is block-buffered);
    # one GPU, so the Trainer does not wrap the model in DataParallel (slower with gradient checkpointing)
    return ("%%bash\nset -euo pipefail\nexport PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0\n" + "\n".join(lines))


def cell(kind: str, src: str) -> dict:
    lines = [l + "\n" for l in src.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    if kind == "sh":
        return cell("code", bash(src))
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def notebook(title: str, cells: list, accelerator: str = "nvidiaTeslaT4") -> dict:
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": accelerator, "isInternetEnabled": True}},
            "cells": [cell("md", f"# {title}")] + [cell(k, s) for k, s in cells]}


STAGING = "sriram1983007/SRA-RiskGate-4B-v3-staging"

NB_4B = SETUP + [
    ("md", "Session 1 of 2: **training only** (stops itself after 9 hours, so the 12-hour session always has time to "
           "merge and upload). v3 goes to a **private staging repo**; nothing changes for users of "
           "SRA-RiskGate-4B. Session 2 is `eval_4b_v3.ipynb`."),
    ("md", "## Fine-tune v3: explainer + tool calling + v2 replay (QLoRA, at most 9 hours)"),
    ("sh", "!python train/train_sft.py --base sriram1983007/SRA-RiskGate-4B --qlora --max-len 3072 \\\n"
           "    --data data/explainer/sft/train.jsonl:2000 --data data/toolcall/sft/train.jsonl:2000 \\\n"
           "    --replay-v2 1000 --batch 2 --grad-accum 8 --save-steps 50 --time-budget-hours 9 \\\n"
           f"    --out /kaggle/working/v3 --push {STAGING} --private"),
]

NB_4B_EVAL = SETUP + [
    ("md", "Session 2 of 2: evaluate v2 and the staged v3 on the same cases, upload the reports to the staging repo, "
           "and print whether v3 passes the promotion gates. About 4-5 hours."),
    ("sh", "!python -m lab.eval_v2 --model sriram1983007/SRA-RiskGate-4B --payments 300 --disputes 100 "
           "--batch 16 --out v2_on_v2_report.json\n"
           f"!python -m lab.eval_v2 --model {STAGING} --payments 300 --disputes 100 --batch 16 "
           "--out v3_on_v2_report.json"),
    ("sh", f"!python -m lab.generate --model {STAGING} --cases data/explainer/cases/test.jsonl --limit 300 "
           "--batch 16 --out v3_explainer_preds.jsonl\n"
           "!python -m lab.evaluate --cases data/explainer/cases/test.jsonl --predictions v3_explainer_preds.jsonl "
           "--out v3_explainer_report.json\n"
           f"!python -m lab.generate --model {STAGING} --cases data/toolcall/cases/test.jsonl --toolcall --limit 100 "
           "--out v3_toolcall_report.json"),
    ("code", "from huggingface_hub import HfApi\napi = HfApi()\n"
             "for f in ['v2_on_v2_report.json', 'v3_on_v2_report.json', 'v3_explainer_report.json',\n"
             "          'v3_toolcall_report.json', 'v3_explainer_preds.jsonl']:\n"
             "    api.upload_file(path_or_fileobj=f, path_in_repo='eval/' + f,\n"
             f"                    repo_id='{STAGING}', commit_message='Evaluation results')\n"
             "!python scripts/promote_v3.py   # dry run: prints whether v3 passes the gates"),
]

NB_TINY = SETUP + [
    ("md", "**v2 of the browser model.** It is shown the rule checks' result (`<checks>`, as the extension does) "
           "and explains it, instead of deciding blind; Hedera purchases now include the page owner. The current "
           "weights are tagged `v1` before the upload, so v1 stays loadable with `revision=\"v1\"`; the model card "
           "is kept and updated by hand with the new numbers."),
    ("md", "## 1. Fine-tune (LoRA, stops itself after 3 hours)"),
    ("sh", "!python train/train_sft.py --base Qwen/Qwen3-1.7B --max-len 2048 --lora-r 32 --lr 2e-4 \\\n"
           "    --data data/explainer_checks/sft/train.jsonl:4000 --batch 2 --grad-accum 8 --save-steps 50 \\\n"
           "    --time-budget-hours 3 --tag-previous v1 \\\n"
           "    --out /kaggle/working/tiny --push sriram1983007/SRA-RiskGate-1.7B"),
    ("md", "## 2. Evaluate on 300 held-out cases, in the browser format"),
    ("sh", "!python -m lab.generate --model /kaggle/working/tiny/merged --cases data/explainer/cases/test.jsonl "
           "--limit 300 --batch 16 --with-checks --out tiny_v2_preds.jsonl\n"
           "!python -m lab.evaluate --cases data/explainer/cases/test.jsonl --predictions tiny_v2_preds.jsonl "
           "--out tiny_v2_report.json"),
    ("code", "from huggingface_hub import HfApi\napi = HfApi()\n"
             "for f in ['tiny_v2_report.json', 'tiny_v2_preds.jsonl', '/kaggle/working/tiny/data_stats.json']:\n"
             "    api.upload_file(path_or_fileobj=f, path_in_repo='eval/v2/' + f.split('/')[-1],\n"
             "                    repo_id='sriram1983007/SRA-RiskGate-1.7B', commit_message='v2 evaluation results')"),
    ("md", "Then run `export_1p7b_onnx.ipynb` again (CPU) so the browser build matches these weights."),
]


NB_EXPORT = [
    ("md", "**Before running:** Settings → Accelerator **None** (CPU is enough; no GPU quota used), Internet **on**, "
           "Add-ons → Secrets → **HF_TOKEN** ticked. Then Save Version → Save & Run All (about 30-60 minutes)."),
    ("code", "%%capture\n!pip install -q \"sra-riskgate>=2.1.1\" \"transformers>=4.51,<5\" optimum-onnx "
             "\"onnx>=1.17\" \"onnxruntime>=1.20\" onnx-ir\n"
             "# optimum-onnx imports diffusers when present; Kaggle's diffusers breaks on the newer huggingface_hub\n"
             "!pip uninstall -y -q diffusers torchao"),
    ("code", f"!rm -rf sra-riskgate-lab && git clone -q {REPO}\n%cd sra-riskgate-lab"),
    ("code", "from kaggle_secrets import UserSecretsClient\nfrom huggingface_hub import login\n"
             "login(UserSecretsClient().get_secret(\"HF_TOKEN\"))"),
    ("sh", "!python export/export_onnx.py --model sriram1983007/SRA-RiskGate-1.7B --out /kaggle/working/onnx \\\n"
           "    --push sriram1983007/SRA-RiskGate-1.7B-ONNX"),
]


NB_INDUSTRIAL = [
    ("md", "**Before running:** Settings → Accelerator **GPU T4 x2**, Internet **on**, Add-ons → Secrets → "
           "**HF_TOKEN** ticked. Then Save Version → Save & Run All (about 20-30 minutes for FailureSensorIQ). Results stay private in the Output tab until you choose to publish them."),
    ("md", "Zero-shot FailureSensorIQ (IBM Research, 2,667 single-answer questions) on the base model and on "
           "SRA-RiskGate-4B, with the same prompt, decoding and scoring, to measure how much general domain "
           "reasoning the payment fine-tune costs. Protocol: `lab/industrial_mcqa.py`."),
    ("code", "%%capture\n!pip install -q \"transformers>=4.51,<5\" \"accelerate>=1.6\"\n!pip uninstall -y -q torchao"),
    ("code", f"!rm -rf sra-riskgate-lab && git clone -q {REPO}\n%cd sra-riskgate-lab"),
    ("code", "from kaggle_secrets import UserSecretsClient\nfrom huggingface_hub import login\n"
             "login(UserSecretsClient().get_secret(\"HF_TOKEN\"))\n"
             "import torch\nassert torch.cuda.is_available(), \"No GPU: Settings -> Accelerator -> GPU T4 x2\""),
    ("md", "## 1. Smoke test (50 questions) so a problem shows in a minute, not after a full run"),
    ("sh", "!python -m lab.industrial_mcqa --model sriram1983007/SRA-RiskGate-4B --bench failuresensoriq "
           "--limit 50 --out smoke"),
    ("md", "## 2. Full run: base model, then SRA-RiskGate-4B"),
    ("sh", "!python -m lab.industrial_mcqa --model Qwen/Qwen3-4B-Instruct-2507 --bench failuresensoriq "
           "--out base_failuresensoriq\n"
           "!python -m lab.industrial_mcqa --model sriram1983007/SRA-RiskGate-4B --bench failuresensoriq "
           "--out riskgate4b_failuresensoriq"),
    ("md", "## 3. Results (kept private: saved in this notebook's Output tab, nothing is uploaded)"),
    ("code", "import json, shutil\n"
             "for name in ['base_failuresensoriq', 'riskgate4b_failuresensoriq']:\n"
             "    r = json.load(open(name + '_report.json'))\n"
             "    print(f\"{r['model']}: accuracy {r['accuracy']}%, macro {r['macro_accuracy']}%, \"\n"
             "          f\"unparsable {r['unparsable']}/{r['questions']}, chance {r['chance_accuracy']}%\")\n"
             "    for ext in ('_report.json', '_preds.jsonl'):\n"
             "        shutil.copy(name + ext, '/kaggle/working/' + name + ext)"),
]


NB_DIAGNOSTICIQ = [
    ("md", "**Before running:** attach the DiagnosticIQ data (shared by IBM Research) as an input: open the shared "
           "dataset link and click New Notebook, or Add Input → Upload → the dataset zip, kept **Private**. "
           "Settings → Accelerator **GPU T4 x2** (or P100), Internet **on**. Then Save Version → Save & Run All "
           "(about 30-40 minutes). Results stay private in the Output tab; nothing is uploaded."),
    ("md", "Zero-shot DiagnosticIQ (6,690 questions, 16 asset types) on the base model and on SRA-RiskGate-4B, "
           "same protocol as FailureSensorIQ: `lab/industrial_mcqa.py`. Macro accuracy (mean over asset types) is "
           "reported alongside accuracy, as the DiagnosticIQ paper does, because AHU questions are 58% of the set."),
    ("code", "%%capture\n!pip install -q \"transformers>=4.51,<5\" \"accelerate>=1.6\"\n!pip uninstall -y -q torchao"),
    ("code", f"!rm -rf sra-riskgate-lab && git clone -q {REPO}\n%cd sra-riskgate-lab"),
    ("code", "import glob, torch\n"
             "found = glob.glob('/kaggle/input/**/DiagnosticIQ/data.jsonl', recursive=True)\n"
             "assert found, 'DiagnosticIQ not attached: Add Input -> the shared dataset (or upload the zip)'\n"
             "print('data:', found[0])\n"
             "assert torch.cuda.is_available(), 'No GPU: Settings -> Accelerator -> GPU T4 x2'"),
    ("md", "## 1. Smoke test (50 questions)"),
    ("sh", "!python -m lab.industrial_mcqa --model sriram1983007/SRA-RiskGate-4B --bench diagnosticiq "
           "--limit 50 --out smoke"),
    ("md", "## 2. Full run: base model, then SRA-RiskGate-4B"),
    ("sh", "!python -m lab.industrial_mcqa --model Qwen/Qwen3-4B-Instruct-2507 --bench diagnosticiq "
           "--out base_diagnosticiq\n"
           "!python -m lab.industrial_mcqa --model sriram1983007/SRA-RiskGate-4B --bench diagnosticiq "
           "--out riskgate4b_diagnosticiq"),
    ("md", "## 3. Results (private: this notebook's Output tab only)"),
    ("code", "import json, shutil\n"
             "for name in ['base_diagnosticiq', 'riskgate4b_diagnosticiq']:\n"
             "    r = json.load(open(name + '_report.json'))\n"
             "    print(f\"{r['model']}: accuracy {r['accuracy']}%, macro {r['macro_accuracy']}%, \"\n"
             "          f\"unparsable {r['unparsable']}/{r['questions']}, chance {r['chance_accuracy']}%\")\n"
             "    print('   per asset:', r['per_group_accuracy'])\n"
             "    for ext in ('_report.json', '_preds.jsonl'):\n"
             "        shutil.copy(name + ext, '/kaggle/working/' + name + ext)"),
]


NB_BLEND = [
    ("md", "**Before running:** Settings → Accelerator **GPU T4 x2** (or P100), Internet **on**, Add-ons → Secrets → "
           "**HF_TOKEN** ticked (model downloads only), and **+ Add Input → your private `diagnosticiq` dataset**. "
           "Then Save Version → Save & Run All (about 6-7 hours). Results stay private in the Output tab."),
    ("md", "Weight blends of SRA-RiskGate-4B and its base, Qwen3-4B-Instruct-2507: `alpha * fine_tuned + "
           "(1 - alpha) * base`. For each blend: payment and dispute decisions on the published v2 test split "
           "(all 1,175 payments, 200 disputes), then FailureSensorIQ and DiagnosticIQ. Goal: the blend that keeps "
           "payment safety and wins back the most general reasoning. alpha = 1.0 is SRA-RiskGate-4B itself (payments "
           "only; its industrial scores are already measured)."),
    ("code", "%%capture\n!pip install -q \"transformers>=4.51,<5\" \"accelerate>=1.6\" \"sra-riskgate>=2.2.0\"\n"
             "!pip uninstall -y -q torchao"),
    ("code", f"!rm -rf sra-riskgate-lab && git clone -q {REPO}\n%cd sra-riskgate-lab"),
    ("code", "from kaggle_secrets import UserSecretsClient\nfrom huggingface_hub import login\n"
             "login(UserSecretsClient().get_secret(\"HF_TOKEN\"))\n"
             "import glob, torch\nassert torch.cuda.is_available(), \"No GPU: Settings -> Accelerator -> GPU T4 x2\"\n"
             "assert glob.glob('/kaggle/input/**/DiagnosticIQ/data.jsonl', recursive=True), "
             "'Add Input -> your diagnosticiq dataset'"),
    ("md", "## 1. SRA-RiskGate-4B itself on the payment test (alpha = 1.0, the reference)"),
    ("sh", "!python -m lab.eval_v2 --model sriram1983007/SRA-RiskGate-4B --payments 1175 --disputes 200 "
           "--out /kaggle/working/payments_a100.json"),
    ("md", "## 2. Blends: build, evaluate, delete (one at a time, to fit the disk)"),
    ("sh", "!for A in 0.75 0.5 0.25; do \\\n"
           "  T=$(python -c \"print(int(float('$A')*100))\"); D=/kaggle/temp/blend_$T; \\\n"
           "  python -m lab.blend --alpha $A --out $D && \\\n"
           "  python -m lab.eval_v2 --model $D --payments 1175 --disputes 200 --out /kaggle/working/payments_a$T.json && \\\n"
           "  python -m lab.industrial_mcqa --model $D --bench failuresensoriq --out /kaggle/working/fsiq_a$T && \\\n"
           "  python -m lab.industrial_mcqa --model $D --bench diagnosticiq --out /kaggle/working/diq_a$T; \\\n"
           "  rm -rf $D; done"),
    ("md", "## 3. Results (private: this notebook's Output tab only)"),
    ("code", "import json, os\nW = '/kaggle/working/'\n"
             "ind = {100: {'fsiq': 44.36, 'fsiq_macro': 45.45, 'diq': 54.42, 'diq_macro': 57.22},  # measured earlier\n"
             "       0: {'fsiq': 50.47, 'fsiq_macro': 50.98, 'diq': 62.96, 'diq_macro': 63.08}}    # base model\n"
             "print(f\"{'alpha':>5} {'pay acc':>8} {'unsafe ok':>9} {'legit blk':>9} {'disputes':>8} {'FSIQ':>6} {'FSIQ m':>6} {'DIQ':>6} {'DIQ m':>6}\")\n"
             "for t in (100, 75, 50, 25, 0):\n"
             "    p = json.load(open(W + f'payments_a{t}.json')) if os.path.exists(W + f'payments_a{t}.json') else {}\n"
             "    i = dict(ind.get(t, {}))\n"
             "    for b, k in (('fsiq', 'fsiq'), ('diq', 'diq')):\n"
             "        f = W + f'{b}_a{t}_report.json'\n"
             "        if os.path.exists(f):\n"
             "            r = json.load(open(f)); i[k], i[k + '_macro'] = r['accuracy'], r['macro_accuracy']\n"
             "    g = lambda d, k: d.get(k, '-')\n"
             "    print(f\"{t/100:>5} {g(p,'payment_accuracy_pct'):>8} {g(p,'unsafe_approved'):>9} {g(p,'legit_blocked'):>9} \"\n"
             "          f\"{g(p,'dispute_accuracy_pct'):>8} {g(i,'fsiq'):>6} {g(i,'fsiq_macro'):>6} {g(i,'diq'):>6} {g(i,'diq_macro'):>6}\")"),
]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, title, cells in [("train_4b_v3.ipynb", "SRA-RiskGate-4B v3: training (session 1 of 2)", NB_4B),
                               ("eval_4b_v3.ipynb", "SRA-RiskGate-4B v3: evaluation and promotion check (session 2 of 2)",
                                NB_4B_EVAL),
                               ("train_1p7b_browser.ipynb", "SRA-RiskGate-1.7B: the browser model", NB_TINY),
                               ("export_1p7b_onnx.ipynb", "SRA-RiskGate-1.7B: ONNX export for the browser (CPU)",
                                NB_EXPORT),
                               ("eval_4b_industrial.ipynb", "SRA-RiskGate-4B on IBM's industrial benchmarks",
                                NB_INDUSTRIAL),
                               ("eval_4b_diagnosticiq.ipynb", "SRA-RiskGate-4B on DiagnosticIQ", NB_DIAGNOSTICIQ),
                               ("blend_4b.ipynb", "SRA-RiskGate-4B: weight blends with its base model", NB_BLEND)]:
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(notebook(title, cells, "none" if name.startswith("export") else "nvidiaTeslaT4"), f, indent=1)
        print("wrote", name)
