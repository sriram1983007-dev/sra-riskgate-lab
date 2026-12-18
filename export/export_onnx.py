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
import json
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


SINGLE_FILE_LIMIT = 1_900_000_000   # protobuf cannot serialise a model of 2 GB or more into one file


def _model_bytes(model) -> int:
    """Size of the graph's weights, summed tensor by tensor: model.ByteSize() itself raises past 2 GB."""
    return sum(t.ByteSize() for t in model.graph.initializer)


def quantize_q4(src_onnx: str, dst_onnx: str, block: int = 32) -> bool:
    """4-bit weights. Returns True when the result had to be saved with an external <name>_data file."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    m = onnx.load(src_onnx, load_external_data=True)
    q = MatMulNBitsQuantizer(m, block_size=block, is_symmetric=True, accuracy_level=4)
    q.process()
    model = q.model.model
    size = _model_bytes(model)
    print(f"{os.path.basename(dst_onnx)}: {size / 1e9:.2f} GB of weights")
    if size < SINGLE_FILE_LIMIT:                  # one file, which transformers.js loads with no extra option
        onnx.save_model(model, dst_onnx)
        return False
    onnx.save_model(model, dst_onnx, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(dst_onnx) + "_data", size_threshold=0)
    print(f"{os.path.basename(dst_onnx)} saved with {os.path.basename(dst_onnx)}_data (over 2 GB)")
    return True


def mark_external(out_dir: str, names: list) -> None:
    """config.json -> transformers.js_config: which files come with a _data file, and the q4f16 KV-cache type."""
    p = os.path.join(out_dir, "config.json")
    with open(p) as f:
        cfg = json.load(f)
    js = cfg.setdefault("transformers.js_config", {})
    js["kv_cache_dtype"] = {"q4f16": "float16", "fp16": "float16"}   # q4f16 keeps its KV cache in fp16
    ext = js.get("use_external_data_format") if isinstance(js.get("use_external_data_format"), dict) else {}
    for n in names:
        ext[n] = True
    if ext:
        js["use_external_data_format"] = ext
    with open(p, "w") as f:
        json.dump(cfg, f, indent=2)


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
    external = []
    if quantize_q4(src, os.path.join(a.out, "onnx", "model_q4.onnx")):
        external.append("model_q4.onnx")
    mark_external(a.out, external)
    smoke_test(a.out, "model_q4.onnx")
    if not a.skip_fp16:
        try:
            f16 = os.path.join(raw, "model_fp16.onnx")
            to_fp16(src, f16)
            if quantize_q4(f16, os.path.join(a.out, "onnx", "model_q4f16.onnx")):
                external.append("model_q4f16.onnx")
            mark_external(a.out, external)
            smoke_test(a.out, "model_q4f16.onnx")
        except Exception as e:  # noqa: BLE001 - q4 still works; say so
            print(f"q4f16 export failed ({type(e).__name__}: {e}); the extension will use model_q4.onnx")
            for p in glob.glob(os.path.join(a.out, "onnx", "model_q4f16*")):
                os.remove(p)
            if "model_q4f16.onnx" in external:
                external.remove("model_q4f16.onnx")
                with open(os.path.join(a.out, "config.json")) as f:
                    cfg = json.load(f)
                cfg.get("transformers.js_config", {}).get("use_external_data_format", {}).pop("model_q4f16.onnx", None)
                with open(os.path.join(a.out, "config.json"), "w") as f:
                    json.dump(cfg, f, indent=2)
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
