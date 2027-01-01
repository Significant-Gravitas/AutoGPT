// A shared page shows an HTML preview in a page of its own, because a document
// a page makes itself (`blob:`) keeps that page's policy on pictures
// (`page-policy.ts`), and a preview may show pictures from other sites.

export const PREVIEW_PATH = "/api/shared-preview";
/** What the preview page tells the page that frames it. */
export const READY = "shared-preview-ready";

/** `sandbox allow-scripts`, without `allow-same-origin`, gives the page an
 *  origin of its own, so it can't read this site, in the frame or opened by its
 *  address. Only a page of this site may frame it. */
export const PREVIEW_POLICY = "sandbox allow-scripts; frame-ancestors 'self'";

/** The page before it has its content, which only the page that frames it can
 *  send, once. Opened by its address it stays empty. */
export const PREVIEW_PAGE = `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="referrer" content="no-referrer">
<title>Preview</title>
<script>
(function () {
  if (window.parent === window) return;
  function receive(event) {
    if (event.source !== window.parent) return;
    if (event.origin !== window.location.origin) return;
    if (!event.data || typeof event.data.html !== "string") return;
    window.removeEventListener("message", receive);
    document.open();
    document.write(event.data.html);
    document.close();
  }
  window.addEventListener("message", receive);
  window.parent.postMessage("${READY}", window.location.origin);
})();
</script>
</head>
<body></body>
</html>
`;

/** Gives *html* to the preview page in *frame* when it says it's ready, once:
 *  what the frame holds later may be another site's page. A preview that has to
 *  load again takes a new frame. Returns the way to stop waiting. */
export function sendPreview(frame: HTMLIFrameElement, html: string) {
  function send(event: MessageEvent) {
    if (event.source === null || event.source !== frame.contentWindow) return;
    if (event.data !== READY) return;
    stop();
    // Its origin has no name to send to. The window is the one just checked.
    frame.contentWindow.postMessage({ html }, "*");
  }
  function stop() {
    window.removeEventListener("message", send);
  }
  window.addEventListener("message", send);
  return stop;
}
