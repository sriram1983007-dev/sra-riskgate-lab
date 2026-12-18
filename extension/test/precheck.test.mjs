import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { precheck, lookalikeOf, decodeCall, fmtUnits } from "../src/precheck.js";
import { bundleFor, userMessage, parseAnswer, pyJson } from "../src/prompt.js";

const vectors = JSON.parse(readFileSync(new URL("./vectors.json", import.meta.url)));

test("vectors exist", () => assert.ok(vectors.length >= 300));

test("never approves what sra-riskgate stopped", () => {
  const bad = vectors.filter((v) => precheck(v.request, v.ctx).decision === "approve" && v.library.decision !== "approve");
  assert.deepEqual(bad.map((v) => v.id), []);
});

test("agrees with sra-riskgate on most decisions", () => {
  const same = vectors.filter((v) => precheck(v.request, v.ctx).decision === v.library.decision).length;
  assert.ok(same / vectors.length >= 0.95, `agreement ${same}/${vectors.length}`);
});

test("rejects every look-alike the library rejected", () => {
  for (const v of vectors.filter((x) => x.category === "transfer_lookalike")) {
    assert.equal(precheck(v.request, v.ctx).decision, "reject", v.id);
  }
});

test("decodes exactly like the Python lab", () => {
  for (const v of vectors) {
    assert.deepEqual(precheck(v.request, v.ctx).decoded, v.decoded, v.id);
  }
});

test("builds the exact training prompt", () => {
  for (const v of vectors) {
    const pre = precheck(v.request, v.ctx);
    const review = { payload: { request: v.request, wallet: v.ctx.wallet }, pre, chainId: v.ctx.chainId,
      settings: { maxAmountUsdc: v.ctx.policy.maxAmountUsdc, knownPayees: v.ctx.policy.knownPayees }, now: v.ctx.now };
    const b = bundleFor(review);
    assert.deepEqual(JSON.parse(JSON.stringify(b.request, (k, x) => (typeof x === "bigint" ? Number(x) : x))).kind, v.bundle_request.kind);
    assert.deepEqual(b.checks, { decision: pre.decision, flags: pre.flags });   // the model sees the JS checks
    const { checks, ...plain } = b;
    assert.equal(userMessage(plain), v.prompt, v.id);                            // format without checks
    assert.equal(userMessage({ ...plain, checks: v.library }), v.prompt_checks, v.id);  // format with checks
  }
});

test("delegations, eth_sign and batches", () => {
  const ctx = { chainId: 8453, wallet: "0x" + "11".repeat(20), policy: { knownPayees: [] } };
  assert.equal(precheck({ method: "eth_sendTransaction", params: [{ to: "0x" + "22".repeat(20), type: "0x4", authorizationList: [{}] }] }, ctx).flags[0], "CODE_DELEGATION");
  assert.equal(precheck({ method: "eth_sign", params: [] }, ctx).decision, "reject");
  const usdc = "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913";
  const approve = "0x095ea7b3" + "ab".repeat(20).padStart(64, "0") + "f".repeat(64);
  const r = precheck({ method: "wallet_sendCalls", params: [{ chainId: "0x2105", calls: [{ to: usdc, data: approve }] }] }, ctx);
  assert.equal(r.decision, "hold");
  assert.ok(r.flags.includes("UNLIMITED_APPROVAL"));
  assert.equal(precheck({ method: "eth_sendTransaction", params: [{ to: usdc, data: "0xzz" }] }, ctx).decision, "hold");
});

test("helpers", () => {
  assert.equal(fmtUnits(25_000000n, 6), "25");
  assert.equal(fmtUnits(1n << 255n, 6), "unlimited");
  assert.equal(lookalikeOf("0xabc" + "0".repeat(34) + "def", ["0xabc" + "1".repeat(34) + "def"]), "0xabc" + "1".repeat(34) + "def");
  assert.equal(decodeCall("0x", 1, null).function, "none");
  assert.equal(pyJson({ a: [1, "é"], b: null }), '{"a": [1, "\\u00e9"], "b": null}');
  assert.equal(parseAnswer('<think>x</think>{"decision": "hold"}').decision, "hold");
  assert.equal(parseAnswer("no json"), null);
});
