import type { FileRef } from "@/app/api/__generated__/models/fileRef";
import {
  getFileDownloadUrl,
  getFilePreviewUrl,
} from "@/app/(platform)/artifacts/components/ArtifactsList/helpers";

export const MAX_FILES_PER_CELL = 5;

/** The files a file cell holds, as the store returns them. */
export function fileRefs(value: unknown): FileRef[] {
  if (!Array.isArray(value)) return [];
  return value.filter(
    (item): item is FileRef =>
      typeof item === "object" &&
      item !== null &&
      typeof (item as { file_id?: unknown }).file_id === "string",
  );
}

/** A file the preview route draws: an image, or a PDF's first page. */
export function hasPicture(ref: FileRef) {
  return (
    !ref.removed &&
    (ref.mime.startsWith("image/") || ref.mime === "application/pdf")
  );
}

export function downloadURL(ref: FileRef) {
  return getFileDownloadUrl(ref.file_id);
}

export function pictureURL(ref: FileRef, width: number) {
  return getFilePreviewUrl(ref.file_id, { width });
}

/** The cell's first image, a card's picture. */
export function firstImage(value: unknown): FileRef | null {
  return (
    fileRefs(value).find(
      (ref) => !ref.removed && ref.mime.startsWith("image/"),
    ) ?? null
  );
}

/** A file cell as a workflow input reads it: its first file's reference. */
export function workflowInput(value: unknown): string | null {
  const first = fileRefs(value)[0];
  return first ? `workspace://${first.file_id}` : null;
}
