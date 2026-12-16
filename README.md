# sra-riskgate-lab

Four additions to [SRA-RiskGate](https://huggingface.co/sriram1983007/SRA-RiskGate-4B), built on the
[`sra-riskgate`](https://pypi.org/project/sra-riskgate/) library's deterministic checks:

| | What | Where |
|---|---|---|
| 1 | **Signature explainer**: says in plain English what signing will do ("lets 0x9f… take *all* your USDC, forever"), then approve / hold / reject | `lab/explainer.py`, `lab/evaluate.py` |
| 2 | **Browser wallet firewall**: a Chrome extension that reviews every signing request on the person's device, with a 1.7B model on WebGPU | `extension/`, `export/` |
| 3 | **Tool calling**: the model calls the library's checks itself and can never be more lenient than they are | `lab/toolcall.py`, `lab/agent.py` |
| 4 | **RiskGate Arena**: a monthly leaderboard for anyone's guard, with secret answers and published seeds | `arena/` |

Training runs on a free Kaggle T4 (`notebooks/`).

## The rule that holds everything together

The model explains and judges; it never has the last word.

- **Decoding is deterministic.** Calldata, typed data and amounts are decoded by code and handed to the model. A
  language model is never asked to turn hex into numbers.
- **The library decides first.** Every label in the datasets is computed by `sra-riskgate`. In the agent and the
  extension, the final decision is the stricter of the model and the checks, and no check means no approval.
- **Addresses are shown in full.** A shortened `0x1234…abcd` is exactly what address poisoning imitates.

## Quick start (laptop, no GPU)

```bash
pip install -r requirements.txt pytest jinja2
python scripts/build_datasets.py --out data        # 12,000 / 600 / 1,500 cases, ~6 s
pytest -q                                          # datasets, evaluator, tool runtime, trainer format, arena
cd extension && npm install && npm test && npm run build
```

## 1. Signature explainer

`generate_cases(seed, n)` builds requests from known parts, covering 22 categories:

- **Transfers:** known, new, look-alike and over-limit payees, intent mismatch, and invoice text that tries to steer the decision.
- **Approvals:** finite and unlimited approvals, NFT `setApprovalForAll`, unknown calls and native transfers.
- **Smart accounts:** batches, including ones with a hidden approval.
- **Signatures:** x402 EIP-3009 authorizations (valid, long-lived, expired), EIP-2612 permits and EIP-7702 delegations.
- **Hedera:** page tips and purchases.

Each case carries its exact facts and the library's decision. The model answers:

```json
{"action": "approve", "summary": "Lets 0x9f… take all of your USDC, now and later, without asking again (unlimited approval) on Base.",
 "counterparty": "0x9f…", "amount": "unlimited USDC", "decision": "hold", "flags": ["TOKEN_APPROVAL", "UNLIMITED_APPROVAL"], "why": "…"}
```

`python -m lab.evaluate` scores answers **fact by fact**:
- the decision, with unsafe approvals and blocked legitimate payments counted separately
- the action, the counterparty and the amount
- whether the summary names the counterparty
- whether it says "unlimited" exactly when the request is unlimited
- the F1 score on flags

An unreadable answer counts as a hold, never an approval.

## 2. Browser extension (`extension/`)

- `inject.js` wraps every EIP-1193 provider: `window.ethereum` and every provider announced through EIP-6963.
- Checked methods: `eth_sendTransaction`, `wallet_sendCalls`, `eth_signTypedData_v3/v4`, `personal_sign` and `eth_sign`.
- `precheck.js` runs instantly. It applies the library's rules and flag names for:
  - look-alike payees (rejected)
  - new payees, the payment limit, approvals, permits and NFT operators
  - EIP-7702 delegations, x402 validity windows, `eth_sign` and unknown calls
- Anything the checks don't approve opens a review window. The local model streams its explanation there, and the person chooses **Block** or **Sign anyway**. A rejected request needs an explicit acknowledgement before it can be signed.
- Tests check the JavaScript against 400 vectors exported from the Python library. It must:
  - never approve what the library stopped (`npm test`)
  - decode byte for byte like the Python lab
  - build the exact training prompt
- `test/e2e_chrome.py` loads the built extension in Chrome against a fake wallet. It checks that a known payee passes, a look-alike is blocked before the wallet sees it, and an unlimited approval needs "Sign anyway".

Load it: `npm run build`, then chrome://extensions → Developer mode → **Load unpacked** → `extension/dist`. Set your
known payees in the extension's Options. The model, `sriram1983007/SRA-RiskGate-1.7B-ONNX`, downloads once (about
1.4 GB) and is cached by the browser. Without WebGPU it falls back to WebAssembly, which is slower.

## 3. Tool calling

`make_trace(case)` builds a Qwen3 tool-calling conversation: the model calls `decode_request` and the matching check, then answers. The checks are:
- `check_transaction`
- `check_x402_authorization`
- `check_user_operation`
- `check_delegation`
- `check_hedera_tip`

`Runtime` runs the real library functions with the operator's policy. The model cannot change the policy:
- If the model checks a request other than the one being signed, the result is a hold (`CHECKED_OTHER_REQUEST`).
- The agent's stated intent is compared with what the request actually pays (`INTENT_MISMATCH`).
- `final_decision` is the stricter of the model and every check.

`python -m lab.agent --base-url … --model …` runs and scores any OpenAI-compatible server (Ollama; vLLM with
`--enable-auto-tool-choice --tool-call-parser hermes`).

## Training (Kaggle, free T4)

| Notebook | Base | Data | Time (T4) | Output |
|---|---|---|---|---|
| `train_4b_v3.ipynb` | SRA-RiskGate-4B (v2) | 3,000 explainer + 3,000 tool traces + 1,500 v2 replay, QLoRA | about 4–8 h (≈11M tokens) | private `sriram1983007/SRA-RiskGate-4B-v3-staging`, then promoted (below) |
| `train_1p7b_browser.ipynb` | Qwen3-1.7B | 3,000 explainer + 1,000 v2 payment replay, LoRA r=32, max 2,048 tokens | about 2–3 h (progress lines show the ETA), plus about 30 min export | `sriram1983007/SRA-RiskGate-1.7B` and `-ONNX` |

Each notebook measures the base model first, trains, evaluates on held-out cases and uploads the reports to the
model repo's `eval/`. Loss covers assistant turns only. `tests/test_training_format.py` checks the prompt/turn
boundary against both chat templates. The times are estimates.

### Promoting 4B v3 into the main repo

v3 is not a new model repo: once it passes, it becomes the next version of `sriram1983007/SRA-RiskGate-4B`, so
downloads, likes and links stay in one place. The notebook trains into a private staging repo and runs the v2 test
split on both models (`lab/eval_v2.py`). Then `python scripts/promote_v3.py` checks the gates:
- no drop in v2 payment accuracy (more than 1 point) or dispute accuracy (more than 2 points), and no more unsafe
  approvals than v2;
- explainer: at most 0.5% unsafe approvals and at least 95% correct decisions;
- tool calling: the model never approved against a check, and it called the right check at least 90% of the time.

With `--yes` it tags the current main as `v2`, so `revision="v2"` keeps working like `revision="v1"`. It then
replaces only the model files and adds v3's reports under `eval/v3/`. The model card is left for a reviewed edit.

## 4. RiskGate Arena (`arena/`, a Gradio Space)

- **Rounds:** each calendar month is a round of 560 cases from `sra_riskgate.bench`. The seed is derived from the Space secret `ARENA_SECRET`, so the inputs are public and the answers are not.
- **Submitting:** upload one decision per case. Each name gets up to 3 submissions per round, and every entry needs a public link.
- **Scoring:** the board ranks by the average of utility and security. The library's guards appear as labelled baselines.
- **Verifying:** when a month ends, its seed is published, so anyone can regenerate the cases and re-check every score.
- **Making a submission:** `arena/make_predictions.py` writes one from a built-in guard or a model.

## Honest scope

- Every dataset here is generated, and the generator shares an author with the library that labels it. The results show the model learned these patterns. They aren't independent accuracy; that's what the Arena is for.
- Two steps haven't been run yet: training on a GPU and the ONNX export (the notebooks are written for them). The browser model's quality is unknown until the 1.7B notebook's evaluation runs.
- The extension is a developer build and hasn't been reviewed for the Chrome Web Store. It can block or warn, but it never signs anything itself.

Apache-2.0.
