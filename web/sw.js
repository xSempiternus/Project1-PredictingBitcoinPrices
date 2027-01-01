// Red primero, copia guardada si no hay internet.
const CACHE = "aporte-v1";
const BASE = ["./", "app.js", "manifest.webmanifest", "icono-192.png"];
self.addEventListener("install", (e) => e.waitUntil(caches.open(CACHE).then((c) => c.addAll(BASE)).then(() => self.skipWaiting())));
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET" || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith((async () => {
    const c = await caches.open(CACHE);
    try {
      const r = await fetch(e.request, { cache: "no-cache" });
      if (r.ok) await c.put(e.request, r.clone());
      return r;
    } catch (err) {
      const guardada = await c.match(e.request, { ignoreSearch: true });
      if (guardada) return guardada;
      throw err;
    }
  })());
});
