const DEFAULTS = { knownPayees: [], maxAmountUsdc: 1000, reviewAll: false, useModel: true };
const $ = (s) => document.querySelector(s);
const ADDR = /^0x[0-9a-fA-F]{40}$/;

chrome.storage.local.get(DEFAULTS).then((s) => {
  $("#payees").value = s.knownPayees.join("\n");
  $("#max").value = s.maxAmountUsdc;
  $("#all").checked = s.reviewAll;
  $("#model").checked = s.useModel;
});

$("#save").addEventListener("click", async () => {
  const lines = $("#payees").value.split(/\s+/).filter(Boolean);
  const bad = lines.filter((l) => !ADDR.test(l));
  if (bad.length) { $("#saved").textContent = `Not an address: ${bad[0]}`; return; }
  await chrome.storage.local.set({
    knownPayees: [...new Set(lines.map((l) => l.toLowerCase()))],
    maxAmountUsdc: Math.max(0, Number($("#max").value) || 0),
    reviewAll: $("#all").checked, useModel: $("#model").checked,
  });
  $("#saved").textContent = "Saved.";
});
