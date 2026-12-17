// Relative import: jest has no `@/` alias.
import { PLAN_REQUIRED_MESSAGE } from "./chatErrors";

export const MAX_ATTACHMENTS = 10;
// The backend takes up to 100 MB (`max_file_size_mb`); a phone keeps to less.
export const MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024;

export const TOO_LARGE_MESSAGE = "That file is too large to attach.";
export const TOO_MANY_MESSAGE = "You can attach up to 10 files.";
export const STORAGE_FULL_MESSAGE =
  "Your storage is full. Remove files on the web to attach more.";
export const REJECTED_MESSAGE = "That file can't be attached.";
export const UPLOAD_FAILED_MESSAGE = "Couldn't attach that file. Try again.";
export const CAMERA_BLOCKED_MESSAGE =
  "Allow camera access in Settings to take a photo.";

// The chat's own cap for an image it reads (`MAX_IMAGE_DIMENSION`); the model
// scales a larger one down anyway.
export const MAX_PHOTO_SIDE = 2000;
export const PHOTO_QUALITY = 0.8;

export interface Attachment {
  id: string;
  name: string;
  isImage: boolean;
  status: "uploading" | "ready" | "failed";
  fileID?: string;
  error?: string;
}

export interface PickedFile {
  name: string;
  uri: string;
  mimeType: string;
  size?: number;
  isImage: boolean;
  /** A camera or library photo not yet shrunk; it shrinks before it uploads. */
  shrinkFirst?: boolean;
}

/**
 * The picks that fit beside `count` attachments, and the line for any left
 * out. A photo is measured once shrunk, so its original size can't refuse it.
 */
export function admitPicks<T extends { size?: number; shrinkFirst?: boolean }>(
  count: number,
  picks: T[],
) {
  const accepted: T[] = [];
  let notice: string | null = null;
  for (const pick of picks) {
    if (isTooLarge(pick)) {
      notice ??= TOO_LARGE_MESSAGE;
    } else if (count + accepted.length >= MAX_ATTACHMENTS) {
      notice = TOO_MANY_MESSAGE;
    } else {
      accepted.push(pick);
    }
  }
  return { accepted, notice };
}

export function isTooLarge(file: { size?: number; shrinkFirst?: boolean }) {
  return !file.shrinkFirst && file.size !== undefined && file.size > MAX_ATTACHMENT_BYTES;
}

/**
 * The sentence for a refused upload. The upload route answers 413 for both a
 * file over its cap and a full storage quota, told apart by the detail; 400
 * is the virus scan.
 */
export function uploadErrorMessage(status: number | null, detail = "") {
  if (status === 413) {
    return detail.startsWith("Storage limit")
      ? STORAGE_FULL_MESSAGE
      : TOO_LARGE_MESSAGE;
  }
  if (status === 400) return REJECTED_MESSAGE;
  if (status === 402) return PLAN_REQUIRED_MESSAGE;
  return UPLOAD_FAILED_MESSAGE;
}

/** The last segment of a file URI, for a photo that came without a name. */
export function nameFromUri(uri: string, fallback: string) {
  const last = uri.split(/[/\\]/).pop() ?? "";
  try {
    return decodeURIComponent(last) || fallback;
  } catch {
    return last || fallback;
  }
}

/**
 * What a photo is saved as once shrunk: PNG keeps its transparency, every
 * other still image (HEIC included) becomes JPEG. A GIF would lose its
 * animation and an SVG has no pixels to shrink, so those stay as they are.
 */
export function shrinkFormat(mimeType: string): "png" | "jpeg" | null {
  const type = mimeType.toLowerCase();
  if (!type.startsWith("image/")) return null;
  if (type === "image/gif" || type.startsWith("image/svg")) return null;
  return type === "image/png" ? "png" : "jpeg";
}

const IMAGE_TYPES: Record<string, string> = {
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  png: "image/png",
  gif: "image/gif",
  webp: "image/webp",
  heic: "image/heic",
  heif: "image/heif",
};

/** An image's type read from its extension, for a picker that gave none. */
export function imageTypeFromName(name: string) {
  const dot = name.lastIndexOf(".");
  if (dot <= 0) return undefined;
  return IMAGE_TYPES[name.slice(dot + 1).toLowerCase()];
}

/** The name with its extension swapped, or added when it had none. */
export function withExtension(name: string, extension: string) {
  const dot = name.lastIndexOf(".");
  const stem = dot > 0 ? name.slice(0, dot) : name;
  return `${stem}.${extension}`;
}

/** True while the send button has to wait for an upload. */
export function isUploading(attachments: Attachment[]) {
  return attachments.some((item) => item.status === "uploading");
}

export function readyFiles(attachments: Attachment[]) {
  return attachments.flatMap((item) =>
    item.status === "ready" && item.fileID
      ? [{ id: item.fileID, name: item.name }]
      : [],
  );
}

export interface MessageFiles {
  fileIDs: string[];
  fileNames: string[];
}

export function messageFiles(metadata: unknown): MessageFiles {
  if (typeof metadata !== "object" || metadata === null) {
    return { fileIDs: [], fileNames: [] };
  }
  const { fileIDs, fileNames } = metadata as Record<string, unknown>;
  return { fileIDs: stringList(fileIDs), fileNames: stringList(fileNames) };
}

function stringList(value: unknown) {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is string => typeof item === "string");
}
