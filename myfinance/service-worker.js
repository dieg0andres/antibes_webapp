// Handle page navigations only. Never store financial records, replay writes,
// or intercept the legacy spreadsheet dashboard that shares this prefix.
const scope = new URL(self.registration.scope);
self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.mode !== "navigate" || request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== scope.origin || !url.pathname.startsWith(scope.pathname)) return;
  const page = url.pathname.slice(scope.pathname.length);
  if (!/^(?:add\/|budgets\/|transactions\/(?:\d+\/edit\/)?)?$/.test(page)) return;
  event.respondWith(fetch(request).catch(() => new Response(`<!doctype html>
    <html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>MyFinance · Offline</title>
    <style>body{background:#0b1020;color:#edf5ff;font:16px/1.6 system-ui;margin:15vh auto;padding:24px;max-width:26rem}
    a{color:#59ead1}</style>
    <h1>MyFinance</h1><p>Connect to the network to open your finances. No records are saved offline.</p>
    <a href="">Try again</a></html>`, {
    status:503, headers:{"Content-Type":"text/html; charset=utf-8","Cache-Control":"no-store"},
  })));
});
