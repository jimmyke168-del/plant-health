// 離線快取：第一次開啟後，把程式、模型、AI 執行環境存在手機裡，之後沒有網路也能辨識。
// 更新模型或程式後，把 VERSION 加 1，手機下次連網開啟時就會下載新版。
const VERSION = "v1";
const CACHE = "tomato-" + VERSION;
const FILES = [
  "./", "index.html", "classifier.js", "manifest.webmanifest",
  "model/tomato.onnx", "model/labels.json",
  "ort/ort.wasm.min.js", "ort/ort-wasm-simd-threaded.mjs", "ort/ort-wasm-simd-threaded.wasm",
  "icons/icon-180.png", "icons/icon-192.png", "icons/icon-512.png", "icons/icon-maskable-512.png",
];
self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  e.respondWith(caches.match(e.request, { ignoreSearch: true }).then(hit => hit || fetch(e.request)));
});
