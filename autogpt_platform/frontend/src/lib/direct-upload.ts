import type { CollectionFileUpload } from "@/app/api/__generated__/models/collectionFileUpload";
import type { ImportPreview } from "@/app/api/__generated__/models/importPreview";
import type { ImportResult } from "@/app/api/__generated__/models/importResult";
import { getWebSocketToken } from "@/lib/auth/actions";
import {
  ApiError,
  AuthTokenUnavailableError,
} from "@/lib/autogpt-server-api/helpers";
import { environment } from "@/services/environment";

interface WorkspaceUploadResponse {
  file_id: string;
  name: string;
  path: string;
  mime_type: string;
  size_bytes: number;
}

/**
 * Uploads here go straight to the Python backend, bypassing the Next.js
 * serverless proxy. The proxy has a ~4.5MB body size limit (Vercel) that
 * rejects larger files with HTTP 413 *before* the request reaches the backend,
 * where the 413 body carries no useful message. Going direct lets the real
 * backend size limits apply and surfaces the backend's own error messages.
 */

// Backend upload size limits (keep in sync with the backend):
// - private submission images (agent thumbnails, profile avatars): 4MB so the
//   authenticated Vercel proxy can buffer the entire response safely
// - OAuth app logos: 3MB (backend/api/features/oauth.py)
export const SUBMISSION_MEDIA_MAX_SIZE_MB = 4;
export const OAUTH_LOGO_MAX_SIZE_MB = 3;

const BYTES_PER_MB = 1024 * 1024;
const UPLOAD_TIMEOUT_MS = 5 * 60 * 1000;

/**
 * Returns a user-facing message when a file exceeds `maxSizeMB`, or null when
 * it is within the limit. Lets callers reject oversized files before uploading.
 */
export function getFileSizeError(file: File, maxSizeMB: number): string | null {
  if (file.size <= maxSizeMB * BYTES_PER_MB) return null;
  const sizeMB = (file.size / BYTES_PER_MB).toFixed(1);
  return `File is too large (${sizeMB}MB). Maximum size is ${maxSizeMB}MB — please choose a smaller file.`;
}

interface FileSizeGuardArgs {
  file: File;
  maxSizeMB: number;
  toast: (options: {
    title: string;
    description?: string;
    variant?: "destructive";
  }) => void;
}

export function isFileTooLarge({
  file,
  maxSizeMB,
  toast,
}: FileSizeGuardArgs): boolean {
  const error = getFileSizeError(file, maxSizeMB);
  if (!error) return false;
  toast({
    title: "File too large",
    description: error,
    variant: "destructive",
  });
  return true;
}

interface DirectUploadArgs {
  path: string;
  file: File;
  searchParams?: Record<string, string>;
  fields?: Record<string, string>;
}

async function postFileToBackend({
  path,
  file,
  searchParams,
  fields,
}: DirectUploadArgs): Promise<Response> {
  const { token, error: tokenError, retryable } = await getWebSocketToken();
  if (tokenError && retryable) throw new AuthTokenUnavailableError();
  if (tokenError || !token) {
    throw new Error("Authentication error — please sign in again.");
  }

  const baseURL = new URL(environment.getAGPTServerBaseUrl());
  baseURL.pathname = `${baseURL.pathname.replace(/\/$/, "")}/${path.replace(/^\//, "")}`;
  const url = baseURL;
  for (const [key, value] of Object.entries(searchParams ?? {})) {
    url.searchParams.set(key, value);
  }

  const formData = new FormData();
  formData.append("file", file);
  for (const [key, value] of Object.entries(fields ?? {})) {
    formData.append(key, value);
  }

  return fetch(url.toString(), {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
    body: formData,
    // Guard against a stalled connection leaving the UI stuck "Uploading…".
    // Generous so large (up to 50MB) uploads on slow links aren't cut off.
    signal: AbortSignal.timeout(UPLOAD_TIMEOUT_MS),
  });
}

// Keeps the status, so a caller can tell a missing plan (402) from a failure.
async function uploadError(res: Response): Promise<ApiError> {
  return new ApiError(await readUploadError(res), res.status, null);
}

interface UploadErrorBody {
  detail?: string | { message?: string };
  message?: string;
}

async function readUploadError(res: Response): Promise<string> {
  let text = "";
  try {
    text = await res.text();
  } catch {
    // A body cut off mid-read still gets the status-based message below.
  }
  let body: UploadErrorBody | null = null;
  let isJson = true;
  try {
    body = JSON.parse(text) as UploadErrorBody | null;
  } catch {
    isJson = false;
  }
  // Backend returns { detail: "..." } or { detail: { message: "..." } }. Its
  // 413s say which limit was hit: the per-file size or the storage quota.
  const detail = body?.detail;
  if (typeof detail === "string") return detail;
  if (typeof detail?.message === "string") return detail.message;
  if (typeof body?.message === "string") return body.message;
  // A proxy/ingress in front of the backend may still reject an oversized body
  // with a 413 whose payload isn't backend JSON — surface a clear size message
  // instead of a bare "HTTP 413" or the proxy's error page.
  if (res.status === 413) {
    return "File is too large. Please choose a smaller file.";
  }
  // Response body wasn't JSON — surface plain text so it reaches the toast. A
  // proxy's HTML error page would only show markup there, so it gets the
  // status instead.
  if (text && !isJson && !isMarkup(text)) return text;
  return res.statusText || `Upload failed (HTTP ${res.status})`;
}

function isMarkup(text: string): boolean {
  return text.trimStart().startsWith("<");
}

export async function uploadFileDirect(
  file: File,
  sessionID?: string,
): Promise<WorkspaceUploadResponse> {
  const res = await postFileToBackend({
    path: "/api/workspace/files/upload",
    file,
    searchParams: {
      overwrite: "true",
      ...(sessionID ? { session_id: sessionID } : {}),
    },
  });
  if (!res.ok) throw await uploadError(res);
  return res.json();
}

/** A file for a collection's file field, stored in the owner's files in the
 *  collection's folder; a same-named file is kept beside it. */
export async function uploadCollectionFileDirect(
  collectionID: string,
  file: File,
): Promise<CollectionFileUpload> {
  const res = await postFileToBackend({
    path: `/api/collections/${encodeURIComponent(collectionID)}/files`,
    file,
  });
  if (!res.ok) throw await uploadError(res);
  return res.json();
}

/** A CSV file's columns and first rows, before it is imported. */
export async function previewCollectionImportDirect(
  file: File,
  collectionID?: string,
): Promise<ImportPreview> {
  const res = await postFileToBackend({
    path: "/api/collections/import/preview",
    file,
    fields: collectionID ? { collection_id: collectionID } : undefined,
  });
  if (!res.ok) throw await uploadError(res);
  return res.json();
}

/** A CSV file's rows written into a new collection or an existing one. */
export async function importCollectionCSVDirect(
  file: File,
  settings: string,
): Promise<ImportResult> {
  const res = await postFileToBackend({
    path: "/api/collections/import",
    file,
    fields: { settings },
  });
  if (!res.ok) throw await uploadError(res);
  return res.json();
}

/**
 * Uploads store submission media (agent thumbnails, profile avatars) directly
 * to private storage through the backend. Returns its authenticated media URL.
 */
export async function uploadSubmissionMediaDirect(
  file: File,
  purpose: "submission" | "expert-avatar" = "submission",
): Promise<string> {
  const res = await postFileToBackend({
    path: "/api/store/submissions/media",
    file,
    searchParams: purpose === "expert-avatar" ? { purpose } : undefined,
  });
  if (!res.ok) throw await uploadError(res);
  // The endpoint returns the URL as a JSON string.
  const url = (await res.json()) as unknown;
  return typeof url === "string" ? url : String(url);
}

/** Uploads an OAuth application logo directly to the backend. */
export async function uploadOAuthAppLogoDirect(
  appId: string,
  file: File,
): Promise<void> {
  const res = await postFileToBackend({
    path: `/api/oauth/apps/${encodeURIComponent(appId)}/logo/upload`,
    file,
  });
  if (!res.ok) throw await uploadError(res);
}
