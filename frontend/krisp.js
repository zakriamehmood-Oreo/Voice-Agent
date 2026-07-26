/* Krisp client-side noise cancellation — REAL integration (Krisp JS Web SDK).
 *
 * The Krisp Web SDK has NO npm package and NO runtime API key. You download the
 * SDK bundle + model files from the SDK Portal (https://sdk.krisp.ai/) using
 * your Krisp account, then self-host them. Place the downloaded files like this:
 *
 *   frontend/krisp/krispsdk.mjs
 *   frontend/krisp/models/model_bvc.kef      (background-voice cancellation)
 *   frontend/krisp/models/model_8.kef
 *   frontend/krisp/models/model_nc_mq.kef
 *
 * They are served from this origin at /static/krisp/... (the server mounts
 * frontend/ at /static). index.html loads this file:
 *   <script src="/static/krisp.js"></script>
 *
 * The app calls window.krispProcess(inputStream) whenever Noise suppression =
 * "Krisp (browser)"; we return a cleaned MediaStream. On any failure we surface
 * a message and fall back to the raw mic so calls never break.
 */
(function () {
  const SDK_URL = "/static/krisp/krispsdk.mjs";
  const MODELS = {
    modelBVC: "/static/krisp/models/model_bvc.kef",   // background-voice cancellation
    model8:   "/static/krisp/models/model_8.kef",
    modelNC:  "/static/krisp/models/model_nc_mq.kef",
  };

  let sdk = null;

  async function ensureSdk() {
    if (sdk) return sdk;
    const mod = await import(SDK_URL);          // dynamic import (lazy, on first use)
    const KrispSDK = mod.default || mod.KrispSDK || mod;
    sdk = new KrispSDK({
      params: {
        debugLogs: false,
        logProcessStats: false,
        useSharedArrayBuffer: false,
        models: MODELS,
      },
    });
    await sdk.init();
    return sdk;
  }

  function warn(msg) {
    const el = document.getElementById("warn");
    if (el) { el.style.display = "block"; el.textContent = msg; }
    console.warn("[Krisp]", msg);
  }

  window.krispProcess = async function (inputStream) {
    try {
      const s = await ensureSdk();
      const ctx = new AudioContext();
      if (ctx.state === "suspended") await ctx.resume();

      // createNoiseFilter(ctx, onReady, onDispose) -> filter node.
      // Enable BVC (background-voice cancellation) in onReady if available.
      const filterNode = await s.createNoiseFilter(
        ctx,
        function onReady() {
          try { filterNode.enable(); } catch (e) {}
          // Some SDK builds expose BVC toggles; enable if present.
          try { if (filterNode.enableBVC) filterNode.enableBVC(); } catch (e) {}
        },
        function onDispose() {}
      );

      const source = ctx.createMediaStreamSource(inputStream);
      const destination = ctx.createMediaStreamDestination();
      source.connect(filterNode).connect(destination);

      const el = document.getElementById("warn");
      if (el) el.style.display = "none";
      console.log("[Krisp] noise cancellation active");
      return destination.stream;
    } catch (e) {
      warn("Krisp SDK failed to load. Download krispsdk.mjs + .kef models from "
        + "sdk.krisp.ai into frontend/krisp/ (see krisp.js). Using raw mic. (" + e.message + ")");
      return inputStream;   // graceful fallback — call still works on raw mic
    }
  };
})();
