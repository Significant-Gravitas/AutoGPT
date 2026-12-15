export type ChatImageSource =
  | { kind: "workspace"; fileID: string }
  | { kind: "web"; uri: string; host: string };

const WORKSPACE_RE = /^workspace:\/\/([A-Za-z0-9_-]+)(?:#(.*))?$/;
// Strict on purpose: the host shown in "Tap to show" must be the host the
// native loader fetches. No sign-in part, no backslashes, spaces or control
// characters, since parsers disagree on where those put the host.
const WEB_RE = /^https?:\/\/([a-z0-9-]+(?:\.[a-z0-9-]+)*)(?::\d{1,5})?(?:[/?#][^\s\\]*)?$/i;

/**
 * Where an image in a reply comes from: a file in the user's workspace, or a
 * web address. Anything else (a video, a data URI, a relative path) is null,
 * and shows as its alt text.
 */
export function chatImageSource(uri: string): ChatImageSource | null {
  const trimmed = uri.trim();
  const workspace = WORKSPACE_RE.exec(trimmed);
  if (workspace) {
    const mime = workspace[2] ?? "";
    return mime.startsWith("video/") ? null : { kind: "workspace", fileID: workspace[1] };
  }
  const web = hasControlCharacter(trimmed) ? null : WEB_RE.exec(trimmed);
  return web ? { kind: "web", uri: trimmed, host: web[1].toLowerCase() } : null;
}

function hasControlCharacter(value: string) {
  return Array.from(value).some((char) => {
    const code = char.charCodeAt(0);
    return code < 0x20 || code === 0x7f;
  });
}

/** Wide images stay readable and tall ones don't fill the screen; full screen shows all of it. */
export function inlineAspectRatio(width: number, height: number) {
  if (!width || !height) return 4 / 3;
  return Math.min(2, Math.max(0.75, width / height));
}
