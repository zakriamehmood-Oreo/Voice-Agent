/* Krisp client-side noise cancellation — integration template.
 *
 * The app calls `window.krispProcess(inputStream)` (see preprocessStream() in
 * index.html) whenever Noise suppression = "Krisp (browser)". It must return a
 * cleaned MediaStream. Krisp is a LICENSED SDK — obtain access at krisp.ai,
 * then fill in the TODO below and load this file from index.html:
 *
 *     <script src="/krisp.example.js"></script>
 *   (or copy this into index.html). Also copy Krisp's SDK bundle + model/WASM
 *   assets into frontend/ so this page can load them from its own origin.
 *
 * The generic wiring (source -> Krisp filter node -> MediaStreamDestination) is
 * SDK-version-agnostic; only the "create the Krisp node" line changes per SDK.
 */
(function () {
  let audioCtx = null;
  let krisp = null;        // the Krisp SDK instance (created once)

  async function ensureKrisp(ctx) {
    if (krisp) return krisp;
    // ---- TODO: initialize the Krisp SDK you obtained from krisp.ai ----------
    // Example shape (adjust to your SDK's actual API/package):
    //
    //   krisp = new KrispSDK({
    //     params: { debugLogs: false, useBVC: true },      // BVC = background-voice cancellation
    //     models: { modelBVC: "/krisp/models/model_bvc.kw",  // assets you copied into frontend/
    //               model8:   "/krisp/models/model_8.kw",
    //               model16:  "/krisp/models/model_16.kw" },
    //   });
    //   await krisp.init();
    // -------------------------------------------------------------------------
    if (!krisp) throw new Error("Krisp SDK not initialized — fill in ensureKrisp()");
    return krisp;
  }

  // The hook the app calls. Returns a cleaned MediaStream (audio only).
  window.krispProcess = async function (inputStream) {
    audioCtx = audioCtx || new AudioContext();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    const sdk = await ensureKrisp(audioCtx);

    const source = audioCtx.createMediaStreamSource(inputStream);
    const dest = audioCtx.createMediaStreamDestination();

    // ---- TODO: create the Krisp noise-filter node and insert it -------------
    // Example shape (adjust to your SDK):
    //   const filter = await sdk.createNoiseFilter(audioCtx, { enableBVC: true });
    //   source.connect(filter.node);
    //   filter.node.connect(dest);
    //
    // Fallback (no-op) so the app still works while you wire it up:
    source.connect(dest);
    // -------------------------------------------------------------------------

    return dest.stream;   // this cleaned stream replaces the raw mic in capture
  };
})();
