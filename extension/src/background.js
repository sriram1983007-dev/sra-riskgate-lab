// Service worker: runs the deterministic checks, opens the review window when needed, and returns the
// person's choice. An approve from the checks passes silently unless "review everything" is on.
import { precheck } from "./precheck.js";

const DEFAULTS = { knownPayees: [], maxAmountUsdc: 1000, maxAuthValiditySeconds: 3600, reviewAll: false, useModel: true };
const waiting = new Map(); // review id -> resolve

async function settings() {
  const s = await chrome.storage.local.get(DEFAULTS);
  return { ...DEFAULTS, ...s };
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg?.type === "review") {
    handleReview(msg.payload, sender).then(sendResponse, () => sendResponse({ allow: false, reason: "check failed" }));
    return true; // async
  }
  if (msg?.type === "decision" && waiting.has(msg.id)) {
    waiting.get(msg.id)(msg);
    waiting.delete(msg.id);
  }
  if (msg?.type === "get-review") {
    chrome.storage.session.get(msg.id).then((r) => sendResponse(r[msg.id] || null));
    return true;
  }
  return false;
});

async function handleReview(payload, sender) {
  const s = await settings();
  const chainId = payload.chainId ? Number(BigInt(payload.chainId)) : null;
  const ctx = { chainId, wallet: payload.wallet, policy: s, now: Math.floor(Date.now() / 1000) };
  const pre = precheck(payload.request, ctx);
  if (pre.decision === "approve" && !s.reviewAll) return { allow: true, reason: "approved by the checks" };

  const id = crypto.randomUUID();
  const review = { id, payload, pre, chainId, origin: payload.origin || sender?.origin || null, settings: s };
  await chrome.storage.session.set({ [id]: review });
  const win = await chrome.windows.create({ url: chrome.runtime.getURL(`confirm.html?id=${id}`), type: "popup", width: 460, height: 720 });
  const choice = await new Promise((resolve) => {
    waiting.set(id, resolve);
    const onRemoved = (wid) => {
      if (wid === win.id && waiting.has(id)) { waiting.get(id)({ allow: false, reason: "review window closed" }); waiting.delete(id); }
    };
    chrome.windows.onRemoved.addListener(onRemoved);
  });
  await chrome.storage.session.remove(id);
  try { await chrome.windows.remove(win.id); } catch { /* already closed */ }
  return { allow: !!choice.allow, reason: choice.reason || (choice.allow ? "allowed by you" : "blocked by you") };
}
