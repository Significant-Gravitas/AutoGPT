// No `@/` imports: jest has no alias, and the chat's steps import this too.

// `create_preview_link` in backend/util/desktop_preview.py: the web's proxy
// path, then a token that only the computer's owner can redeem.
const WEB_PREVIEW_LINK = /^\/api\/proxy\/api\/desktop-preview\?token=([A-Za-z0-9_.%-]+)$/;
const PREVIEW_PATH = "/api/desktop-preview";
// noVNC's page, where the preview route redirects its owner.
const STREAM_PAGE_PATH = "/vnc.html";

export const SHOW_KEYBOARD_SCRIPT =
  "var input = document.getElementById('noVNC_keyboardinput'); if (input) input.focus(); true;";
export const HIDE_KEYBOARD_SCRIPT =
  "if (document.activeElement) document.activeElement.blur(); true;";

/**
 * The owner-bound link, opened on the backend itself: the app sends its own
 * bearer rather than going through the web's proxy. Any other link is refused.
 */
export function previewURL(link: string, apiURL: string) {
  const token = WEB_PREVIEW_LINK.exec(link)?.[1];
  return token ? `${apiURL}${PREVIEW_PATH}?token=${token}` : null;
}

/** The owner-bound link in a tool result: start_desktop's, or a stream on its own. */
export function desktopStreamLink(output: unknown) {
  const record = toRecord(output);
  if (!record) return null;
  const stream = toRecord(record.desktop_stream) ?? record;
  if (stream.kind !== "desktop_stream" || typeof stream.url !== "string") return null;
  return WEB_PREVIEW_LINK.test(stream.url) ? stream.url : null;
}

/** The viewer opens the preview route and the stream page it redirects to; nothing else. */
export function isViewerNavigation(url: string, startURL: string) {
  const target = parseURL(url);
  const start = parseURL(startURL);
  if (!target || !start) return false;
  if (target.origin === start.origin && target.pathname === PREVIEW_PATH) return true;
  return target.protocol === "https:" && target.pathname === STREAM_PAGE_PATH;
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
