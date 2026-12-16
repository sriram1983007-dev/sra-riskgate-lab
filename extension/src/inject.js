// Runs in the page (MAIN world) at document_start. Wraps every EIP-1193 wallet provider so signing requests
// are reviewed before the wallet sees them. Nothing is signed or sent by this script; it can only block.
(() => {
  const SENSITIVE = new Set(["eth_sendTransaction", "wallet_sendCalls", "eth_signTypedData_v4",
    "eth_signTypedData_v3", "eth_sign", "personal_sign"]);
  const TAG = "sra-riskgate";
  const pending = new Map();
  let seq = 0;

  window.addEventListener("message", (ev) => {
    const m = ev.data;
    if (ev.source !== window || !m || m.source !== TAG || m.type !== "verdict") return;
    const p = pending.get(m.id);
    if (p) { pending.delete(m.id); p(m); }
  });

  function review(payload) {
    return new Promise((resolve) => {
      const id = `${Date.now()}-${++seq}`;
      pending.set(id, resolve);
      window.postMessage({ source: TAG, type: "review", id, payload }, window.location.origin);
      // the review window can take a while (the person is reading); give up after 10 minutes: block
      setTimeout(() => { if (pending.delete(id)) resolve({ allow: false, reason: "timeout" }); }, 600000);
    });
  }

  function wrap(provider, info) {
    if (!provider || typeof provider.request !== "function" || provider.__sraWrapped) return provider;
    const original = provider.request.bind(provider);
    const guarded = async (args) => {
      if (!args || !SENSITIVE.has(args.method)) return original(args);
      let chainId = null, accounts = [];
      try { chainId = await original({ method: "eth_chainId" }); } catch { /* unknown chain: the review holds */ }
      try { accounts = await original({ method: "eth_accounts" }); } catch { /* ignore */ }
      const verdict = await review({ request: { method: args.method, params: args.params ?? [] },
        chainId, wallet: accounts?.[0] ?? null, origin: window.location.origin, wallet_name: info?.name ?? null });
      if (!verdict.allow) {
        const err = new Error("Blocked by SRA-RiskGate: " + (verdict.reason || "not approved"));
        err.code = 4001; // EIP-1193 "user rejected the request"
        throw err;
      }
      return original(args);
    };
    try {
      Object.defineProperty(provider, "request", { value: guarded, configurable: true, writable: true });
      Object.defineProperty(provider, "__sraWrapped", { value: true });
      return provider;
    } catch {
      return new Proxy(provider, { get: (t, k) => (k === "request" ? guarded : k === "__sraWrapped" ? true : Reflect.get(t, k)) });
    }
  }

  // window.ethereum, whenever the wallet defines it
  let current = window.ethereum;
  if (current) current = wrap(current, { name: "window.ethereum" });
  try {
    Object.defineProperty(window, "ethereum", {
      configurable: true,
      get: () => current,
      set: (v) => { current = wrap(v, { name: "window.ethereum" }); },
    });
  } catch { /* a wallet made it non-configurable; EIP-6963 below still covers it */ }

  // EIP-6963: every announced provider
  window.addEventListener("eip6963:announceProvider", (ev) => {
    try { wrap(ev.detail?.provider, ev.detail?.info); } catch { /* ignore */ }
  }, true);
})();
