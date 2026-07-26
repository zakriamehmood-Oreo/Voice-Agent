/* RNNoise (browser) — client-side noise cancellation, fully self-hosted.
 * Uses @sapphi-red/web-noise-suppressor's prebuilt RNNoise WASM + AudioWorklet,
 * vendored under frontend/rnnoise/ (served at /static/rnnoise/). No API key,
 * no signup. Free/open-source but lighter than DeepFilterNet/Krisp — good for
 * offloading noise cleanup to the client (no server GPU, low latency).
 *
 * Exposes window.rnnoiseProcess(stream) -> Promise<MediaStream>, which the app's
 * preprocessStream() calls when Noise suppression = "RNNoise (browser)".
 */
(function () {
  const BASE = "/static/rnnoise";
  let ctx = null, mod = null, wasmBinary = null;

  async function ensure() {
    if (!ctx) ctx = new AudioContext();
    if (ctx.state === "suspended") await ctx.resume();
    if (!mod) mod = await import(BASE + "/index.js");
    if (!wasmBinary) wasmBinary = await mod.loadRnnoise({
      url: BASE + "/rnnoise.wasm", simdUrl: BASE + "/rnnoise_simd.wasm",
    });
    if (!ctx._rnnoiseAdded) {
      await ctx.audioWorklet.addModule(BASE + "/workletProcessor.js");
      ctx._rnnoiseAdded = true;
    }
    return { ctx, mod, wasmBinary };
  }

  window.rnnoiseProcess = async function (inputStream) {
    try {
      const { ctx, mod, wasmBinary } = await ensure();
      const node = new mod.RnnoiseWorkletNode(ctx, { maxChannels: 1, wasmBinary });
      const source = ctx.createMediaStreamSource(inputStream);
      const dest = ctx.createMediaStreamDestination();
      source.connect(node).connect(dest);
      const el = document.getElementById("warn"); if (el) el.style.display = "none";
      console.log("[RNNoise] browser noise cancellation active");
      return dest.stream;
    } catch (e) {
      const el = document.getElementById("warn");
      if (el) { el.style.display = "block"; el.textContent = "RNNoise (browser) failed: " + e.message + ". Using raw mic."; }
      console.warn("[RNNoise] failed:", e);
      return inputStream;   // graceful fallback
    }
  };
})();
