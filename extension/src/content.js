// Isolated-world relay between the page script (inject.js) and the extension's service worker.
const TAG = "sra-riskgate";
window.addEventListener("message", async (ev) => {
  const m = ev.data;
  if (ev.source !== window || !m || m.source !== TAG || m.type !== "review") return;
  let verdict;
  try {
    verdict = await chrome.runtime.sendMessage({ type: "review", payload: m.payload });
  } catch (e) {
    verdict = { allow: false, reason: "the extension did not answer" }; // fail closed
  }
  window.postMessage({ source: TAG, type: "verdict", id: m.id, ...verdict }, window.location.origin);
});
