"""Export the fine-tuned 1.7B model for transformers.js (WebGPU in the browser).

    python export/export_onnx.py --model out/tiny/merged --out out/onnx --push sriram1983007/SRA-RiskGate-1.7B-ONNX

Writes the layout transformers.js loads (the same as onnx-community/Qwen3-1.7B-ONNX):
    config.json, generation_config.json, tokenizer files, chat_template.jinja
    onnx/model_q4.onnx       4-bit weights (MatMulNBits, block 32), fp32 activations: works everywhere
    onnx/model_q4f16.onnx    4-bit weights, fp16 activations and fp16 KV cache, as transformers.js expects for
                             q4f16: smaller and faster on WebGPU (if conversion works)

Then a CPU smoke test runs one explainer prompt through onnxruntime and checks the answer parses.
Needs: pip install optimum-onnx onnx onnxruntime onnx-ir (onnxruntime's 4-bit quantizer imports onnx_ir)  (the ONNX exporter moved out of optimum into optimum-onnx;
older environments have it as optimum.exporters.onnx inside optimum<2).
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


CARD = """---
license: apache-2.0
library_name: transformers.js
pipeline_tag: text-generation
base_model: sriram1983007/SRA-RiskGate-1.7B
tags: [onnx, webgpu, transformers.js, wallet-security, stablecoin, sra-riskgate]
---

# SRA-RiskGate-1.7B (ONNX, for the browser)

4-bit ONNX export of [SRA-RiskGate-1.7B](https://huggingface.co/sriram1983007/SRA-RiskGate-1.7B) for
[transformers.js](https://huggingface.co/docs/transformers.js) on WebGPU. It explains a wallet signature request in
plain English and answers approve / hold / reject; the SRA-RiskGate browser extension runs it on the person's own
device, behind deterministic checks that decide first.

```js
import {{ AutoModelForCausalLM, AutoTokenizer }} from "@huggingface/transformers";
const tok = await AutoTokenizer.from_pretrained("{repo}");
const model = await AutoModelForCausalLM.from_pretrained("{repo}", {{ device: "webgpu", dtype: "q4f16" }});
```
"""


def export_fp32(model: str, out_dir: str) -> str:
    from optimum.exporters.onnx import main_export
    raw = os.path.join(out_dir, "_fp32")
    # opset 18 is the minimum optimum recommends for Qwen3. no_post_process: the post-processing step that
    # de-duplicates the tied embedding / lm_head weights re-serialises the whole fp32 graph as one protobuf, which
    # fails above 2 GB ("Failed to serialize proto"). Skipping it keeps both copies of that weight; the 4-bit
    # quantisation below shrinks the lm_head copy.
    main_export(model, output=raw, task="text-generation-with-past", opset=18, device="cpu", do_validation=False,
                no_post_process=True)
    return raw


def quantize_q4(src_onnx: str, dst_onnx: str, block: int = 32) -> None:
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    m = onnx.load(src_onnx, load_external_data=True)
    q = MatMulNBitsQuantizer(m, block_size=block, is_symmetric=True, accuracy_level=4)
    q.process()
    model = q.model.model
    if model.ByteSize() < 2_000_000_000:          # one file, which transformers.js loads with no extra option
        onnx.save_model(model, dst_onnx)
    else:                                         # protobuf's 2 GB limit: weights go to <name>_data
        onnx.save_model(model, dst_onnx, save_as_external_data=True, all_tensors_to_one_file=True,
                        location=os.path.basename(dst_onnx) + "_data")
        print(f"{os.path.basename(dst_onnx)} uses external data: load it with use_external_data_format: true")


def to_fp16(src_onnx: str, dst_onnx: str) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    m = onnx.load(src_onnx, load_external_data=True)
    m16 = convert_float_to_float16(m, keep_io_types=False, disable_shape_infer=True,
                                   op_block_list=["SimplifiedLayerNormalization", "SkipSimplifiedLayerNormalization",
                                                  "RotaryEmbedding", "MultiHeadAttention"])
    onnx.save_model(m16, dst_onnx, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(dst_onnx) + "_data")


def smoke_test(out_dir: str, onnx_name: str) -> None:
    """One greedy generation on CPU through optimum's ORT wrapper; the answer must parse as the explainer JSON."""
    from optimum.onnxruntime import ORTModelForCausalLM
    from transformers import AutoTokenizer
    from lab.evaluate import parse_answer
    from lab.explainer import generate_cases, to_messages
    tok = AutoTokenizer.from_pretrained(out_dir)
    model = ORTModelForCausalLM.from_pretrained(out_dir, subfolder="onnx", file_name=onnx_name)
    case = generate_cases(seed=99, n=1)[0]
    text = tok.apply_chat_template(to_messages(case, with_answer=False), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    enc = {k: enc[k] for k in ("input_ids", "attention_mask")}
    out = model.generate(**enc, max_new_tokens=400, do_sample=False)
    ans = parse_answer(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    print("smoke test", onnx_name, "->", ans and ans.get("decision"), "(truth:", case["answer"]["decision"] + ")")
    if ans is None:
        raise SystemExit(f"{onnx_name}: the exported model did not produce a parsable answer")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged Hugging Face model folder or repo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--push")
    ap.add_argument("--skip-fp16", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "onnx"), exist_ok=True)
    raw = export_fp32(a.model, a.out)
    for f in glob.glob(os.path.join(raw, "*")):
        if not os.path.basename(f).startswith("model"):
            shutil.copy(f, a.out)
    src = os.path.join(raw, "model.onnx")
    quantize_q4(src, os.path.join(a.out, "onnx", "model_q4.onnx"))
    smoke_test(a.out, "model_q4.onnx")
    if not a.skip_fp16:
        try:
            f16 = os.path.join(raw, "model_fp16.onnx")
            to_fp16(src, f16)
            quantize_q4(f16, os.path.join(a.out, "onnx", "model_q4f16.onnx"))
            smoke_test(a.out, "model_q4f16.onnx")
        except Exception as e:  # noqa: BLE001 - q4 still works; say so
            print(f"q4f16 export failed ({type(e).__name__}: {e}); the extension will use model_q4.onnx")
            for p in glob.glob(os.path.join(a.out, "onnx", "model_q4f16*")):
                os.remove(p)
    shutil.rmtree(raw)
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(CARD.format(repo=a.push or "this repo"))
    print("exported:", sorted(os.listdir(os.path.join(a.out, "onnx"))))
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, exist_ok=True)
        api.upload_folder(folder_path=a.out, repo_id=a.push, commit_message="ONNX export for transformers.js")
        print(f"https://huggingface.co/{a.push}")


if __name__ == "__main__":
    main()
