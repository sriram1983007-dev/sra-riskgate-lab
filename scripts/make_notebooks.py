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
    ("md", "v3 is trained into a **private staging repo**. Nothing changes for users of SRA-RiskGate-4B until "
           "`scripts/promote_v3.py` checks the reports below and promotes it (tagging the current model `v2`)."),
    ("md", "## 1. Baselines: v2 on its own tasks, and on the new explainer task"),
    ("sh", "!python -m lab.eval_v2 --model sriram1983007/SRA-RiskGate-4B --payments 400 --disputes 200 "
             "--out v2_on_v2_report.json\n"
             "!python -m lab.generate --model sriram1983007/SRA-RiskGate-4B --cases data/explainer/cases/test.jsonl "
             "--limit 200 --out base_explainer_preds.jsonl\n"
             "!python -m lab.evaluate --cases data/explainer/cases/test.jsonl --predictions base_explainer_preds.jsonl "
             "--out base_explainer_report.json"),
    ("md", "## 2. Fine-tune v3: explainer + tool calling + v2 replay (QLoRA, about 4-8 hours on a T4)"),
    ("sh", "!python train/train_sft.py --base sriram1983007/SRA-RiskGate-4B --qlora --max-len 4096 \\\n"
             "    --data data/explainer/sft/train.jsonl:3000 --data data/toolcall/sft/train.jsonl:3000 \\\n"
             f"    --replay-v2 1500 --out /kaggle/working/v3 --push {STAGING} --private"),
    ("md", "## 3. Evaluate v3: new tasks, and no regression on v2's tasks"),
    ("sh", "!python -m lab.eval_v2 --model /kaggle/working/v3/merged --payments 400 --disputes 200 "
             "--out v3_on_v2_report.json\n"
             "!python -m lab.generate --model /kaggle/working/v3/merged --cases data/explainer/cases/test.jsonl "
             "--limit 500 --out v3_explainer_preds.jsonl\n"
             "!python -m lab.evaluate --cases data/explainer/cases/test.jsonl --predictions v3_explainer_preds.jsonl "
             "--out v3_explainer_report.json\n"
             "!python -m lab.generate --model /kaggle/working/v3/merged --cases data/toolcall/cases/test.jsonl "
             "--toolcall --limit 200 --out v3_toolcall_report.json"),
    ("code", "from huggingface_hub import HfApi\napi = HfApi()\n"
             f"api.create_repo('{STAGING}', private=True, exist_ok=True)\n"
             "for f in ['v2_on_v2_report.json', 'v3_on_v2_report.json', 'base_explainer_report.json',\n"
             "          'v3_explainer_report.json', 'v3_toolcall_report.json', 'v3_explainer_preds.jsonl',\n"
             "          '/kaggle/working/v3/data_stats.json']:\n"
             "    api.upload_file(path_or_fileobj=f, path_in_repo='eval/' + f.split('/')[-1],\n"
             f"                    repo_id='{STAGING}', commit_message='Evaluation results')\n"
             "!python scripts/promote_v3.py   # dry run: prints whether v3 passes the gates"),
]

NB_TINY = SETUP + [
    ("md", "## 1. Baseline: Qwen3-1.7B on the explainer (200 cases)"),
    ("sh", "!python -m lab.generate --model Qwen/Qwen3-1.7B --cases data/explainer/cases/test.jsonl --limit 200 "
             "--out base_tiny_preds.jsonl\n"
             "!python -m lab.evaluate --cases data/explainer/cases/test.jsonl --predictions base_tiny_preds.jsonl "
             "--out base_tiny_report.json"),
    ("md", "## 2. Fine-tune the browser model: explainer + payment gating replay (LoRA, about 2-3 hours; progress lines show the ETA)"),
    ("sh", "!python train/train_sft.py --base Qwen/Qwen3-1.7B --max-len 2048 --lora-r 32 --lr 2e-4 \\\n"
             "    --data data/explainer/sft/train.jsonl:3000 --replay-v2 1000 --replay-kind payment --save-steps 100 \\\n"
             "    --out /kaggle/working/tiny --push sriram1983007/SRA-RiskGate-1.7B"),
    ("md", "## 3. Evaluate"),
    ("sh", "!python -m lab.generate --model /kaggle/working/tiny/merged --cases data/explainer/cases/test.jsonl "
             "--limit 300 --out tiny_preds.jsonl\n"
             "!python -m lab.evaluate --cases data/explainer/cases/test.jsonl --predictions tiny_preds.jsonl "
             "--out tiny_report.json"),
    ("code", "from huggingface_hub import HfApi\napi = HfApi()\n"
             "api.create_repo('sriram1983007/SRA-RiskGate-1.7B', exist_ok=True)\n"
             "for f in ['base_tiny_report.json', 'tiny_report.json', 'tiny_preds.jsonl',\n"
             "          '/kaggle/working/tiny/data_stats.json']:\n"
             "    api.upload_file(path_or_fileobj=f, path_in_repo='eval/' + f.split('/')[-1],\n"
             "                    repo_id='sriram1983007/SRA-RiskGate-1.7B', commit_message='Evaluation results')"),
    ("md", "## 4. Export for the browser (ONNX, 4-bit weights), about 20 minutes"),
    ("code", "%%capture\n!pip install -q optimum-onnx \"onnx>=1.17\" \"onnxruntime>=1.20\"\n"
             "# optimum-onnx imports diffusers when present; Kaggle's diffusers breaks on the newer huggingface_hub\n"
             "!pip uninstall -y -q diffusers"),
    ("sh", "!python export/export_onnx.py --model /kaggle/working/tiny/merged --out /kaggle/working/onnx \\\n"
             "    --push sriram1983007/SRA-RiskGate-1.7B-ONNX"),
]


NB_EXPORT = [
    ("md", "**Before running:** Settings → Accelerator **None** (CPU is enough; no GPU quota used), Internet **on**, "
           "Add-ons → Secrets → **HF_TOKEN** ticked. Then Save Version → Save & Run All (about 30-60 minutes)."),
    ("code", "%%capture\n!pip install -q \"sra-riskgate>=2.1.1\" \"transformers>=4.51,<5\" optimum-onnx "
             "\"onnx>=1.17\" \"onnxruntime>=1.20\"\n"
             "# optimum-onnx imports diffusers when present; Kaggle's diffusers breaks on the newer huggingface_hub\n"
             "!pip uninstall -y -q diffusers torchao"),
    ("code", f"!rm -rf sra-riskgate-lab && git clone -q {REPO}\n%cd sra-riskgate-lab"),
    ("code", "from kaggle_secrets import UserSecretsClient\nfrom huggingface_hub import login\n"
             "login(UserSecretsClient().get_secret(\"HF_TOKEN\"))"),
    ("sh", "!python export/export_onnx.py --model sriram1983007/SRA-RiskGate-1.7B --out /kaggle/working/onnx \\\n"
           "    --push sriram1983007/SRA-RiskGate-1.7B-ONNX"),
]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, title, cells in [("train_4b_v3.ipynb", "SRA-RiskGate-4B v3: signature explainer + tool calling", NB_4B),
                               ("train_1p7b_browser.ipynb", "SRA-RiskGate-1.7B: the browser model", NB_TINY),
                               ("export_1p7b_onnx.ipynb", "SRA-RiskGate-1.7B: ONNX export for the browser (CPU)",
                                NB_EXPORT)]:
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(notebook(title, cells, "none" if name.startswith("export") else "nvidiaTeslaT4"), f, indent=1)
        print("wrote", name)
