// Bundles the extension into dist/ (load it with chrome://extensions → Developer mode → Load unpacked → dist).
// Everything runs from the package: Manifest V3 does not allow remotely hosted code, so transformers.js and the
// ONNX Runtime WebAssembly files are bundled; only the model weights are downloaded (from Hugging Face).
import { build } from "esbuild";
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync } from "node:fs";
import { join } from "node:path";

const out = "dist";
rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, "ort"), { recursive: true });

await build({
  entryPoints: { background: "src/background.js", confirm: "src/confirm.js", options: "src/options.js" },
  bundle: true, format: "esm", target: "chrome113", outdir: out, minify: false, sourcemap: false,
  logLevel: "info",
});
for (const f of ["inject.js", "content.js", "confirm.html", "confirm.css", "options.html"]) cpSync(join("src", f), join(out, f));
cpSync("manifest.json", join(out, "manifest.json"));

// onnxruntime-web's .wasm/.mjs runtime files, served from the extension (env.backends.onnx.wasm.wasmPaths)
const candidates = ["node_modules/onnxruntime-web/dist", "node_modules/@huggingface/transformers/dist"];
let copied = 0;
for (const dir of candidates) {
  if (!existsSync(dir)) continue;
  for (const f of readdirSync(dir)) {
    if (/^ort-wasm.*\.(wasm|mjs)$/.test(f)) { cpSync(join(dir, f), join(out, "ort", f)); copied++; }
  }
}
if (!copied) throw new Error("no ort-wasm files found: run npm install first");
console.log(`dist/ ready (${copied} ONNX Runtime files)`);
