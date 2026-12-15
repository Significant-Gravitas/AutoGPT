export type ChatImageSource =
  | { kind: "workspace"; fileID: string }
  | { kind: "web"; uri: string; host: string };

const WORKSPACE_RE = /^workspace:\/\/([A-Za-z0-9_-]+)(?:#(.*))?$/;
const WEB_RE = /^https?:\/\/(?:[^/?#@]*@)?([^/?#:]+)/i;

/**
 * Where an image in a reply comes from: a file in the user's workspace, or a
 * web address. Anything else (a video, a data URI, a relative path) is null,
 * and shows as its alt text.
 */
export function chatImageSource(uri: string): ChatImageSource | null {
  const workspace = WORKSPACE_RE.exec(uri.trim());
  if (workspace) {
    const mime = workspace[2] ?? "";
    return mime.startsWith("video/") ? null : { kind: "workspace", fileID: workspace[1] };
  }
  const web = WEB_RE.exec(uri.trim());
  return web ? { kind: "web", uri: uri.trim(), host: web[1].toLowerCase() } : null;
}

/** Wide images stay readable and tall ones don't fill the screen; full screen shows all of it. */
export function inlineAspectRatio(width: number, height: number) {
  if (!width || !height) return 4 / 3;
  return Math.min(2, Math.max(0.75, width / height));
}
