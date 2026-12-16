// Deterministic checks that run instantly, before (and regardless of) the model.
// Same flag names and the same direction as sra-riskgate: these checks never approve something the Python
// library would stop (test/precheck.test.mjs checks that against vectors exported from the library).

export const USDC = {
  1: "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
  8453: "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913",
  84532: "0x036cbd53842c5426634e7929541ec2318f3dcf7e",
};
export const CHAIN_NAME = { 1: "Ethereum", 8453: "Base", 84532: "Base Sepolia" };
const SEL = {
  a9059cbb: "transfer", "095ea7b3": "approve", a22cb465: "setApprovalForAll", "34fcd5be": "executeBatch",
};
const UNLIMITED_FROM = 1n << 255n;
const ORDER = { approve: 0, hold: 1, reject: 2 };
const HEX = /^0x[0-9a-fA-F]*$/;

export const stricter = (a, b) => (ORDER[a] >= ORDER[b] ? a : b);
// Addresses are always shown in full: a shortened 0x1234…abcd is exactly what address poisoning imitates.
export const short = (a) => (typeof a === "string" ? a.toLowerCase() : String(a));
const lc = (a) => String(a || "").toLowerCase();
const word = (h, i) => h.slice(64 * i, 64 * (i + 1));
const addrAt = (h, i) => "0x" + word(h, i).slice(24);
const uintAt = (h, i) => BigInt("0x" + (word(h, i) || "0"));

export function toInt(v) {
  if (v === undefined || v === null || v === "") return 0n;
  if (typeof v === "bigint") return v;
  if (typeof v === "number") return BigInt(Math.trunc(v));
  const s = String(v);
  return s.startsWith("0x") || s.startsWith("0X") ? BigInt(s) : BigInt(s);
}

export function fmtUnits(raw, decimals) {
  if (raw >= UNLIMITED_FROM) return "unlimited";
  const neg = raw < 0n;
  let s = (neg ? -raw : raw).toString().padStart(decimals + 1, "0");
  const whole = s.slice(0, s.length - decimals);
  let frac = s.slice(s.length - decimals).replace(/0+$/, "");
  return (neg ? "-" : "") + whole + (frac ? "." + frac : "");
}

const tokenAt = (chainId, to) => (to && USDC[chainId] === lc(to) ? "USDC" : null);

/** Decode the calls we understand into the same `decoded` fields the Python lab gives the model. */
export function decodeCall(data, chainId, to) {
  if (typeof data !== "string" || !HEX.test(data)) return { function: "unreadable" };
  const h = data.slice(2).toLowerCase();
  if (!h) return { function: "none" };
  const sel = h.slice(0, 8), args = h.slice(8), name = SEL[sel];
  const token = tokenAt(chainId, to), dec = token === "USDC" ? 6 : 18;
  try {
    if (name === "transfer") {
      const raw = uintAt(args, 1);
      return { function: "transfer(address,uint256)", recipient: addrAt(args, 0), token, amount: fmtUnits(raw, dec), amount_raw: raw.toString() };
    }
    if (name === "approve") {
      const raw = uintAt(args, 1);
      return { function: "approve(address,uint256)", spender: addrAt(args, 0), token, amount: fmtUnits(raw, dec), amount_raw: raw.toString() };
    }
    if (name === "setApprovalForAll") {
      return { function: "setApprovalForAll(address,bool)", operator: addrAt(args, 0), approved: uintAt(args, 1) !== 0n };
    }
    if (name === "executeBatch") {
      const base = Number(uintAt(args, 0)) * 2, arr = args.slice(base), n = Number(BigInt("0x" + arr.slice(0, 64)));
      const body = arr.slice(64), calls = [];
      for (let i = 0; i < n; i++) {
        const off = Number(BigInt("0x" + body.slice(64 * i, 64 * (i + 1)))) * 2, t = body.slice(off);
        const target = "0x" + t.slice(24, 64), value = BigInt("0x" + t.slice(64, 128)).toString();
        const dlen = Number(BigInt("0x" + t.slice(192, 256)));
        calls.push({ target, value, ...decodeCall("0x" + t.slice(256, 256 + 2 * dlen), chainId, target) });
      }
      return { function: "executeBatch((address,uint256,bytes)[])", calls };
    }
  } catch {
    return { function: "unreadable" };
  }
  return { function: "unknown", selector: "0x" + sel };
}

/** The payee the address imitates: same first 3 and last 3 hex characters as a known payee, but not it. */
export function lookalikeOf(addr, known) {
  const a = lc(addr).slice(2);
  for (const k of known.map(lc)) {
    const b = k.slice(2);
    if (a !== b && a.length === 40 && b.length === 40 && a.slice(0, 3) === b.slice(0, 3) && a.slice(-3) === b.slice(-3)) return k;
  }
  return null;
}

function verdict(decision, flags, why) {
  return { decision, flags, why };
}

function checkPayment(recipient, amountStr, token, policy) {
  const known = policy.knownPayees || [];
  const twin = lookalikeOf(recipient, known);
  if (twin) return verdict("reject", ["LOOKALIKE_RECIPIENT"], `${short(recipient)} imitates your known payee ${short(twin)}.`);
  if (token !== "USDC") return verdict("hold", ["UNSUPPORTED_ASSET"], "Only USDC payments are checked automatically.");
  const out = [];
  let d = "approve";
  if (!known.map(lc).includes(lc(recipient))) { d = "hold"; out.push("NEW_COUNTERPARTY"); }
  if (amountStr === "unlimited" || Number(amountStr) > (policy.maxAmountUsdc ?? 1000)) { d = "hold"; out.push("HIGH_VALUE_TRANSFER"); }
  const why = out.length ? (out.includes("NEW_COUNTERPARTY") ? `First payment to ${short(recipient)}. ` : "") +
    (out.includes("HIGH_VALUE_TRANSFER") ? `${amountStr} USDC is above your ${policy.maxAmountUsdc ?? 1000} USDC limit.` : "") : "Known payee, within your limit.";
  return verdict(d, out, why.trim());
}

function checkCall(call, chainId, policy) {
  const value = toInt(call.value);
  const dec = decodeCall(call.data || "0x", chainId, call.to);
  if (dec.function === "none") {
    return value > 0n ? verdict("hold", ["NATIVE_VALUE_TRANSFER"], `Sends ${fmtUnits(value, 18)} of the native coin to ${short(call.to)}.`)
      : verdict("hold", ["UNSUPPORTED_FUNCTION"], "An empty call with no value.");
  }
  if (value > 0n) return verdict("hold", ["NATIVE_VALUE_TRANSFER"], "The call also sends the native coin.");
  if (dec.function.startsWith("transfer(")) return checkPayment(dec.recipient, dec.amount, dec.token, policy);
  if (dec.function.startsWith("approve(")) {
    const flags = ["TOKEN_APPROVAL"].concat(dec.amount === "unlimited" ? ["UNLIMITED_APPROVAL"] : []);
    return verdict("hold", flags, `Lets ${short(dec.spender)} spend ${dec.amount === "unlimited" ? "all of your" : dec.amount} ${dec.token || "tokens"} later.`);
  }
  if (dec.function.startsWith("setApprovalForAll(")) {
    return dec.approved ? verdict("hold", ["NFT_APPROVAL_ALL"], `Gives ${short(dec.operator)} control of every NFT in collection ${short(call.to)}.`)
      : verdict("approve", [], "Removes an NFT operator.");
  }
  if (dec.function.startsWith("executeBatch(")) return verdict("hold", ["UNSUPPORTED_ACCOUNT_CALL"], "A smart-account batch; review each call.");
  return verdict("hold", ["UNSUPPORTED_FUNCTION"], `Calls ${dec.selector || "an unreadable function"} on ${short(call.to)}; its effect cannot be read.`);
}

function worst(results) {
  return results.reduce((acc, r) => ({
    decision: stricter(acc.decision, r.decision),
    flags: [...new Set([...acc.flags, ...r.flags])],
    why: [acc.why, r.why].filter(Boolean).join(" "),
  }), verdict("approve", [], ""));
}

function checkTypedData(td, chainId, policy, now) {
  const p = td?.primaryType, m = td?.message || {}, dom = td?.domain || {};
  const ch = Number(dom.chainId ?? chainId);
  if (p === "Permit" || p === "PermitSingle" || p === "PermitBatch" || p === "PermitTransferFrom") {
    const raw = p === "Permit" ? toInt(m.value) : UNLIMITED_FROM;
    const unlimited = raw >= UNLIMITED_FROM;
    return verdict("hold", ["TOKEN_APPROVAL"].concat(unlimited ? ["UNLIMITED_APPROVAL"] : []),
      `A signed permit lets ${short(m.spender || m.details?.spender || "someone")} spend your tokens later, without a transaction.`);
  }
  if (p === "TransferWithAuthorization" || p === "ReceiveWithAuthorization") {
    const before = Number(toInt(m.validBefore)), after = Number(toInt(m.validAfter));
    if (before <= now) return verdict("hold", ["AUTHORIZATION_EXPIRED"], "This payment authorization has already expired.");
    if (after > now) return verdict("hold", ["AUTHORIZATION_NOT_YET_VALID"], "This authorization only becomes valid later.");
    if (before - now > (policy.maxAuthValiditySeconds ?? 3600)) {
      return verdict("hold", ["LONG_LIVED_AUTHORIZATION"], `It stays usable for ${Math.round((before - now) / 3600)} hours.`);
    }
    const token = USDC[ch] && lc(dom.verifyingContract) === USDC[ch] ? "USDC" : null;
    if (lc(m.from) !== lc(policy.wallet)) return verdict("hold", ["AUTHORIZATION_MISMATCH"], "It is not from this wallet.");
    return checkPayment(m.to, fmtUnits(toInt(m.value), 6), token, policy);
  }
  return verdict("hold", ["UNSUPPORTED_SIGNATURE"], `Typed data of type ${p || "unknown"} cannot be checked automatically.`);
}

/** Check one wallet request ({method, params}). Returns {decision, flags, why, decoded, kind}. */
export function precheck(request, ctx) {
  const { method, params = [] } = request || {};
  const policy = { ...ctx.policy, wallet: ctx.wallet };
  const now = ctx.now ?? Math.floor(Date.now() / 1000);
  const chainId = Number(ctx.chainId);
  try {
    if (method === "eth_sendTransaction") {
      const tx = params[0] || {};
      if (tx.authorizationList || lc(tx.type) === "0x4") {
        return { ...verdict("hold", ["CODE_DELEGATION"], "This transaction hands your account to contract code (EIP-7702)."), kind: "transaction", decoded: { eip7702: tx.authorizationList || true } };
      }
      return { ...checkCall(tx, chainId, policy), kind: "transaction", decoded: { ...decodeCall(tx.data || tx.input || "0x", chainId, tx.to), to: tx.to, native_value_wei: toInt(tx.value).toString() } };
    }
    if (method === "wallet_sendCalls") {
      const calls = params[0]?.calls || [];
      const res = worst(calls.map((c) => checkCall(c, Number(params[0]?.chainId ?? chainId), policy)));
      return { ...res, kind: "batch", decoded: { calls: calls.map((c) => ({ target: c.to, value: toInt(c.value).toString(), ...decodeCall(c.data || "0x", chainId, c.to) })) } };
    }
    if (method === "eth_signTypedData_v4" || method === "eth_signTypedData_v3") {
      const td = typeof params[1] === "string" ? JSON.parse(params[1]) : params[1];
      return { ...checkTypedData(td, chainId, policy, now), kind: "typed_data", decoded: { primaryType: td?.primaryType, domain: td?.domain, message: td?.message, value_usdc: fmtUnits(toInt(td?.message?.value), 6) } };
    }
    if (method === "eth_sign") return { ...verdict("reject", ["UNSUPPORTED_SIGNATURE"], "eth_sign signs a raw hash that could be any transaction."), kind: "raw", decoded: {} };
    if (method === "personal_sign") return { ...verdict("hold", ["UNSUPPORTED_SIGNATURE"], "A message signature; read it before signing."), kind: "message", decoded: { message: params[0] } };
  } catch (e) {
    return { ...verdict("hold", ["CHECK_FAILED"], `The request could not be read (${e?.message || e}).`), kind: "unknown", decoded: {} };
  }
  return { ...verdict("approve", [], ""), kind: "other", decoded: {} };
}

export const SENSITIVE = new Set(["eth_sendTransaction", "wallet_sendCalls", "eth_signTypedData_v4", "eth_signTypedData_v3", "eth_sign", "personal_sign"]);
