import { File } from "expo-file-system";

import {
  isTooLarge,
  TOO_LARGE_MESSAGE,
  UPLOAD_FAILED_MESSAGE,
  uploadErrorMessage,
  type PickedFile,
} from "@/features/chat/attachmentHelpers";
import { shrinkPhoto } from "@/features/chat/pickFiles";
import type { HomeDraft } from "@/features/home/homeDraft";
import { ApiError } from "@/lib/api/client";
import { uploadSessionFile } from "@/lib/api/workspace";
import { isSessionGone } from "@/lib/session";

export type UploadedFile = HomeDraft["files"][number];

export type UploadResult =
  | { ok: true; file: UploadedFile }
  | { ok: false; error: string };

/**
 * Uploads one shared file to the workspace, as a file attached on Home is: a
 * photo shrinks first, and a refusal comes back as the line to show. A lost
 * session throws, so the caller signs out.
 */
export async function uploadShared(
  file: PickedFile,
  isCurrent: () => boolean,
): Promise<UploadResult | null> {
  let ready = file;
  if (file.shrinkFirst) {
    try {
      ready = await shrinkPhoto(file);
    } catch {
      return { ok: false, error: UPLOAD_FAILED_MESSAGE };
    }
  }
  try {
    if (!isCurrent()) return null;
    if (isTooLarge(ready)) return { ok: false, error: TOO_LARGE_MESSAGE };
    const uploaded = await uploadSessionFile(null, ready);
    return {
      ok: true,
      file: { id: uploaded.file_id, name: ready.name, isImage: ready.isImage },
    };
  } catch (error) {
    if (isSessionGone(error)) throw error;
    const message =
      error instanceof ApiError
        ? uploadErrorMessage(error.status, error.message)
        : uploadErrorMessage(null);
    return { ok: false, error: message };
  } finally {
    if (ready.uri !== file.uri) {
      try {
        new File(ready.uri).delete();
      } catch {
        // The resized copy may already have left the cache.
      }
    }
  }
}
