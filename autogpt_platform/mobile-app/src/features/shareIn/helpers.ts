import type { ShareIntent, ShareIntentFile } from "expo-share-intent";

import {
  imageTypeFromName,
  nameFromUri,
  type PickedFile,
} from "@/features/chat/attachmentHelpers";

/** What another app handed over, as the share sheet sends it. */
export interface SharedContent {
  /** A link or some text; null when files came instead. */
  text: string | null;
  files: PickedFile[];
}

export const SEND_FAILED_MESSAGE = "Couldn't send it. Try again.";
export const NOTHING_TO_SEND_MESSAGE = "There's nothing here AutoGPT can send.";

/**
 * `copyFolders` are where the share copies what it was handed (the App Group
 * on iOS, the cache on Android). Any app can send Android a file address, so a
 * file is read only when it is such a copy or sits in the phone's shared
 * storage, never elsewhere in the app's own data.
 */
export function sharedContent(intent: ShareIntent, copyFolders: string[]): SharedContent {
  const files = (intent.files ?? []).flatMap((file) =>
    file.path && mayRead(file.path, copyFolders) ? [toPickedFile(file)] : [],
  );
  if (files.length > 0) return { text: null, files };
  const body = intent.text?.trim() || intent.webUrl?.trim() || null;
  const title = intent.meta?.title?.trim();
  // A link from Safari comes with its page's title; text from elsewhere already reads as it should.
  const text = body && title && !body.includes(title) ? `${title}\n${body}` : body;
  return { text, files: [] };
}

function toPickedFile(file: ShareIntentFile): PickedFile {
  const name = file.fileName || nameFromUri(file.path, "file");
  const mimeType =
    file.mimeType || imageTypeFromName(name) || "application/octet-stream";
  const isImage = mimeType.startsWith("image/");
  return {
    name,
    uri: file.path,
    mimeType,
    size: file.size ?? undefined,
    isImage,
    // Shrunk before it uploads, as a photo picked in the app is.
    shrinkFirst: isImage,
  };
}

/** The message that goes out: the note first, then what was shared. */
export function shareMessage(note: string, text: string | null) {
  return [note.trim(), text ?? ""].filter(Boolean).join("\n\n");
}

/** One string per share, so a new share opens a fresh sheet. */
export function shareKey(content: SharedContent) {
  return [content.text ?? "", ...content.files.map((file) => file.uri)].join("\n");
}

/** The link the iOS share extension opens the app with; it names no page. */
export function isShareLink(path: string) {
  return /^[a-z][a-z0-9+.-]*:\/\/dataUrl=/i.test(path);
}

/**
 * True for a copy the share made: a file directly inside one of `roots`, the
 * way the share module names its copies. Anything else is the person's own
 * file or the app's own data, which must never be deleted.
 */
export function isOwnCopy(uri: string, roots: string[]) {
  const path = plainPath(uri);
  if (!path) return false;
  const cut = path.lastIndexOf("/");
  const folder = path.slice(0, cut);
  const name = path.slice(cut + 1);
  return (
    name !== "" &&
    roots.some((root) => {
      const rootPath = plainPath(root);
      return rootPath !== null && rootPath.replace(/\/+$/, "") === folder;
    })
  );
}

function mayRead(uri: string, copyFolders: string[]) {
  if (isOwnCopy(uri, copyFolders)) return true;
  const path = plainPath(uri);
  return path !== null && /^\/(storage|sdcard)\//.test(path);
}

/**
 * The path a file address names, or null when it is not a plain absolute path:
 * percent-escapes are decoded first, so `%2e%2e` counts as `..`.
 */
function plainPath(uri: string) {
  const raw = uri.startsWith("file://") ? uri.slice("file://".length) : uri;
  let path: string;
  try {
    path = decodeURIComponent(raw);
  } catch {
    return null;
  }
  if (!path.startsWith("/") || path.includes("\\") || path.includes("//")) return null;
  if (Array.from(path).some((char) => char.charCodeAt(0) < 0x20)) return null;
  const segments = path.split("/");
  return segments.some((segment) => segment === "." || segment === "..") ? null : path;
}
