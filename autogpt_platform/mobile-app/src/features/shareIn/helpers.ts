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

export function sharedContent(intent: ShareIntent): SharedContent {
  const files = (intent.files ?? []).flatMap((file) =>
    file.path ? [toPickedFile(file)] : [],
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
 * True for a copy the share made in a folder the app owns (the App Group's on
 * iOS, the cache on Android). Anything else is the person's own file, which
 * must never be deleted.
 */
export function isOwnCopy(uri: string, roots: string[]) {
  if (uri.includes("/../")) return false;
  return roots.some((root) => {
    const folder = root.endsWith("/") ? root : `${root}/`;
    return uri.startsWith(folder);
  });
}
