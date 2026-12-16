// The review window: shows the deterministic result at once, then the model's plain-English explanation as
// it streams in (WebGPU, fully local). The person decides; the model never can.
import { AutoModelForCausalLM, AutoTokenizer, TextStreamer, env } from "@huggingface/transformers";
import { CHAIN_NAME, stricter } from "./precheck.js";
import { bundleFor, messagesFor, parseAnswer } from "./prompt.js";

export const MODEL = "sriram1983007/SRA-RiskGate-1.7B-ONNX";
const $ = (s) => document.querySelector(s);
const id = new URLSearchParams(location.search).get("id");

env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = chrome.runtime.getURL("ort/");

function decide(allow, reason) {
  chrome.runtime.sendMessage({ type: "decision", id, allow, reason });
  window.close();
}

async function loadModel(status) {
  const device = "gpu" in navigator ? "webgpu" : "wasm";
  const progress = (p) => { if (p.status === "progress" && p.total) status(`Downloading the model (once): ${Math.round((100 * p.loaded) / p.total)}%`); };
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
  let model;
  for (const dtype of ["q4f16", "q4"]) {
    try { model = await AutoModelForCausalLM.from_pretrained(MODEL, { device, dtype, progress_callback: progress }); break; } catch (e) { if (dtype === "q4") throw e; }
  }
  return { tokenizer, model, device };
}

async function explain(review) {
  const out = $("#model-text");
  const status = (t) => { $("#model-status").textContent = t; };
  status("Loading the local model…");
  const { tokenizer, model, device } = await loadModel(status);
  status(`Explaining on this device (${device})…`);
  const inputs = tokenizer.apply_chat_template(messagesFor(bundleFor(review)), { add_generation_prompt: true, enable_thinking: false, return_dict: true });
  let text = "";
  const streamer = new TextStreamer(tokenizer, { skip_prompt: true, skip_special_tokens: true, callback_function: (t) => { text += t; out.textContent = text; } });
  await model.generate({ ...inputs, max_new_tokens: 420, do_sample: false, streamer });
  const ans = parseAnswer(text);
  if (!ans) { status("The model's answer could not be read; rely on the checks above."); return; }
  out.textContent = ans.summary || "";
  $("#model-why").textContent = ans.why || "";
  const final = stricter(review.pre.decision, ["approve", "hold", "reject"].includes(ans.decision) ? ans.decision : "hold");
  status(`Model: ${ans.decision}. Combined with the checks: ${final}.`);
  setVerdict(final);
}

function setVerdict(d) {
  const v = $("#verdict");
  v.textContent = { approve: "Looks safe", hold: "Check before signing", reject: "Do not sign" }[d];
  v.className = `verdict ${d}`;
  $("#allow").textContent = d === "approve" ? "Sign" : "Sign anyway";
  $("#ack-row").hidden = d !== "reject";
  $("#allow").disabled = d === "reject" && !$("#ack").checked;
}

async function main() {
  const review = await chrome.runtime.sendMessage({ type: "get-review", id });
  if (!review) { document.body.textContent = "This request is no longer waiting."; return; }
  const { pre, payload, chainId } = review;
  $("#site").textContent = payload.origin || "unknown site";
  $("#method").textContent = `${payload.request.method} on ${CHAIN_NAME[chainId] || "chain " + chainId}`;
  $("#pre-why").textContent = pre.why;
  $("#flags").textContent = pre.flags.join(", ") || "none";
  setVerdict(pre.decision);
  $("#ack").addEventListener("change", () => setVerdict($("#verdict").classList[1]));
  $("#allow").addEventListener("click", () => decide(true, "allowed by you"));
  $("#block").addEventListener("click", () => decide(false, "blocked by you"));
  $("#block").focus();
  if (review.settings.useModel) {
    explain(review).catch((e) => { $("#model-status").textContent = `The local model could not run (${e?.message || e}); rely on the checks above.`; });
  } else {
    $("#model-status").textContent = "The local model is off (Options).";
  }
}

if (typeof chrome !== "undefined" && chrome.runtime?.id) main();
