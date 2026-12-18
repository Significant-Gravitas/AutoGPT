import type { CollectionFileUpload } from "@/app/api/__generated__/models/collectionFileUpload";
import {
  getFileDownloadUrl,
  getFilePreviewUrl,
  getPreviewKind,
} from "@/app/(platform)/artifacts/components/ArtifactsList/helpers";

/** One file in a file cell; an upload answers with one and where it was filed. */
export type FileRef = Omit<CollectionFileUpload, "unfiled">;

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

/** A file the preview route draws: an image, or a PDF's first page, within
 *  its size limit; an SVG is previewed as text, so it draws none. */
export function hasPicture(ref: FileRef) {
  const kind = previewKind(ref);
  // The route draws a PDF by its MIME type; a ".pdf" name alone gets a 415.
  const pdf = kind === "pdf" && ref.mime.toLowerCase() === "application/pdf";
  return !ref.removed && (kind === "image" || pdf);
}

export function downloadURL(ref: FileRef) {
  return getFileDownloadUrl(ref.file_id);
}

export function pictureURL(ref: FileRef, width: number) {
  return getFilePreviewUrl(ref.file_id, { width });
}

/** The cell's first image the preview route draws, a card's picture. */
export function firstImage(value: unknown): FileRef | null {
  return (
    fileRefs(value).find(
      (ref) => !ref.removed && previewKind(ref) === "image",
    ) ?? null
  );
}

/** A file cell as a workflow input reads it: its first file's reference. */
export function workflowInput(value: unknown): string | null {
  const first = fileRefs(value)[0];
  return first ? `workspace://${first.file_id}` : null;
}

function previewKind(ref: FileRef) {
  return getPreviewKind(ref.mime, ref.size, ref.name);
}
