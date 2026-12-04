// Web Worker: runs the OCaml training loop off the browser's main thread,
// so the page never freezes while 2000 epochs are computed.

importScripts("diffcaml.js");

self.onmessage = function (event) {
  try {
    const json = self.runDiffCaml(event.data);
    self.postMessage({ ok: true, json: json });
  } catch (error) {
    self.postMessage({ ok: false, error: String(error) });
  }
};
