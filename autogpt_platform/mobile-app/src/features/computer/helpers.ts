// No `@/` imports: jest has no alias, and the chat's steps import this too.

// `create_preview_link` in backend/util/desktop_preview.py: the web's proxy
// path, with or without /internal, then a token only the computer's owner can redeem.
const WEB_PREVIEW_LINK = /^\/api\/proxy\/api\/(?:internal\/)?desktop-preview\?token=([A-Za-z0-9_.%-]+)$/;
// noVNC's page, where the preview link leads its owner.
const STREAM_PAGE_PATH = "/vnc.html";

export const SHOW_KEYBOARD_SCRIPT =
  "var input = document.getElementById('noVNC_keyboardinput'); if (input) input.focus(); true;";
export const HIDE_KEYBOARD_SCRIPT =
  "if (document.activeElement) document.activeElement.blur(); true;";

// What the stream page posts when its connection ends.
export const STREAM_ENDED_MESSAGE = "stream-ended";

// noVNC (updateVisualState in app/ui.js) marks <html> with one of these
// classes while a connection is starting, live or closing. None of them,
// after one was seen, means the connection is over: the box stopped or
// paused. Meant to run before the page's scripts, but Android may inject it
// later, so it also reads the state it finds on install.
export const WATCH_STREAM_SCRIPT = `(function () {
  var root = document.documentElement;
  if (!root || !window.MutationObserver) return;
  var states = ["noVNC_connecting", "noVNC_connected", "noVNC_disconnecting", "noVNC_reconnecting"];
  var started = false;
  function check() {
    var isActive = states.some(function (name) { return root.classList.contains(name); });
    if (isActive) {
      started = true;
    } else if (started && window.ReactNativeWebView) {
      started = false;
      window.ReactNativeWebView.postMessage("${STREAM_ENDED_MESSAGE}");
    }
  }
  new MutationObserver(check).observe(root, { attributes: true, attributeFilter: ["class"] });
  check();
})();
true;`;

/** The token in the owner-bound link, still URL-encoded. Any other link is refused. */
export function previewToken(link: string) {
  return WEB_PREVIEW_LINK.exec(link)?.[1] ?? null;
}

/** The stream the backend handed back, if it is an https noVNC page. */
export function streamPageURL(url: string) {
  const target = parseURL(url);
  return target?.protocol === "https:" && target.pathname === STREAM_PAGE_PATH ? url : null;
}

/** The owner-bound link in a tool result: start_desktop's, or a stream on its own. */
export function desktopStreamLink(output: unknown) {
  const record = toRecord(output);
  if (!record) return null;
  const stream = toRecord(record.desktop_stream) ?? record;
  if (stream.kind !== "desktop_stream" || typeof stream.url !== "string") return null;
  return WEB_PREVIEW_LINK.test(stream.url) ? stream.url : null;
}

/** The viewer may open the stream's own page and nothing else. */
export function isViewerNavigation(url: string, streamURL: string) {
  const target = parseURL(url);
  const stream = parseURL(streamURL);
  if (!target || !stream) return false;
  return (
    target.protocol === "https:" &&
    target.origin === stream.origin &&
    target.pathname === STREAM_PAGE_PATH
  );
}

export function computerTitle(name: string | null) {
  return name ? `${name}'s computer` : "Live screen";
}

function parseURL(url: string) {
  try {
    return new URL(url);
  } catch {
    return null;
  }
}

function toRecord(value: unknown): Record<string, unknown> | null {
  if (typeof value === "string") {
    try {
      value = JSON.parse(value) as unknown;
    } catch {
      return null;
    }
  }
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}
