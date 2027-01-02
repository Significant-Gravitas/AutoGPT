import { NextResponse } from "next/server";

const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SAFE_MEDIA_PATH_COMPONENT_RE = /^(?!\.{1,2}$)[A-Za-z0-9_.-]+$/;
const SINGLE_BYTE_RANGE_RE =
  /^bytes=(?:([0-9]{1,15})-([0-9]{0,15})|-([0-9]{1,15}))$/;
// Private media up to this size is buffered before it is forwarded, below
// Vercel's 4.5 MB limit for buffered bodies, and each video range is capped to
// it so every video response stays buffered.
export const PRIVATE_MEDIA_RANGE_CHUNK_BYTES = 4 * 1024 * 1024;

// NextRequest.url is Next's normalized copy of the URL: it turns the first
// 127.x.x.x, [::1] or localhost anywhere in it, query included, into
// "localhost". The backend compares query values such as redirect_uri
// exactly, so the proxy forwards the URL the underlying Request received.
const receivedURLOf = Object.getOwnPropertyDescriptor(
  Request.prototype,
  "url",
)?.get;

export function getReceivedQueryString(req: Request): string {
  return new URL(receivedURL(req)).search;
}

function receivedURL(req: Request): string {
  try {
    const received: unknown = receivedURLOf?.call(req);
    if (typeof received === "string") return received;
  } catch {
    // The getter refuses anything that isn't a real Request.
  }
  return req.url;
}

export function isPrivateStoreMediaRequest(path: string[]): boolean {
  return (
    path.length === 7 &&
    path[0] === "api" &&
    path[1] === "store" &&
    path[2] === "submissions" &&
    path[3] === "media" &&
    SAFE_MEDIA_PATH_COMPONENT_RE.test(path[4]) &&
    (path[5] === "images" || path[5] === "videos") &&
    SAFE_MEDIA_PATH_COMPONENT_RE.test(path[6])
  );
}

// The store searches the backend limits per visitor, by the signed client IP.
export function isStoreSearchRequest(
  path: string[],
  params: URLSearchParams,
): boolean {
  const route = path.join("/");
  if (route === "api/store/search") return true;
  return (
    route === "api/store/agents" && Boolean(params.get("search_query")?.trim())
  );
}

export function isPrivateStoreVideoRequest(path: string[]): boolean {
  return isPrivateStoreMediaRequest(path) && path[5] === "videos";
}

export function getSafePrivateMediaRange(value: string | null): string | null {
  if (!value) return null;
  const match = SINGLE_BYTE_RANGE_RE.exec(value.trim());
  if (!match) return null;
  const [, startText, endText, suffixText] = match;
  if (suffixText !== undefined) {
    const suffix = Math.min(
      Number(suffixText),
      PRIVATE_MEDIA_RANGE_CHUNK_BYTES,
    );
    return `bytes=-${suffix}`;
  }
  const start = Number(startText);
  const chunkEnd = start + PRIVATE_MEDIA_RANGE_CHUNK_BYTES - 1;
  const end = endText ? Math.min(Number(endText), chunkEnd) : chunkEnd;
  return `bytes=${start}-${end}`;
}

export function shouldBufferPrivateMedia(headers: Headers): boolean {
  const header = headers.get("content-length");
  if (!header) return false;
  const length = Number(header);
  return (
    Number.isFinite(length) &&
    length >= 0 &&
    length <= PRIVATE_MEDIA_RANGE_CHUNK_BYTES
  );
}

export function isWorkspaceDownloadRequest(path: string[]): boolean {
  // api/workspace/files/{id}/download
  if (
    path.length === 5 &&
    path[0] === "api" &&
    path[1] === "workspace" &&
    path[2] === "files" &&
    UUID_RE.test(path[3]) &&
    path[4] === "download"
  ) {
    return true;
  }

  // api/public/shared/{token}/files/{id}/download
  if (
    path.length === 7 &&
    path[0] === "api" &&
    path[1] === "public" &&
    path[2] === "shared" &&
    UUID_RE.test(path[3]) &&
    path[4] === "files" &&
    UUID_RE.test(path[5]) &&
    path[6] === "download"
  ) {
    return true;
  }

  // api/public/shared/chats/{token}/files/{id}/download
  if (
    path.length === 8 &&
    path[0] === "api" &&
    path[1] === "public" &&
    path[2] === "shared" &&
    path[3] === "chats" &&
    UUID_RE.test(path[4]) &&
    path[5] === "files" &&
    UUID_RE.test(path[6]) &&
    path[7] === "download"
  ) {
    return true;
  }

  return false;
}

export function getSafeDownloadContentDisposition(
  contentDisposition: string | null,
): string {
  if (!contentDisposition) return "attachment";

  const parametersStart = contentDisposition.indexOf(";");
  return parametersStart === -1
    ? "attachment"
    : `attachment${contentDisposition.slice(parametersStart)}`;
}

// Every answer to a workspace download: a person's file, or why they can't
// have it, is kept by no cache.
const WORKSPACE_DOWNLOAD_CACHE_CONTROL = "private, no-store";

export function isWorkspaceFileId(value: string): boolean {
  return UUID_RE.test(value);
}

export function buildSafeWorkspaceDownloadHeaders(
  contentType: string | null,
  contentDisposition: string | null,
  contentLength: number,
): Record<string, string> {
  return {
    "Content-Type": contentType || "application/octet-stream",
    "Content-Length": String(contentLength),
    "Content-Disposition":
      getSafeDownloadContentDisposition(contentDisposition),
    "Content-Security-Policy": "sandbox",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": WORKSPACE_DOWNLOAD_CACHE_CONTROL,
  };
}

// Only the backend's device-login page may render as a page; any other page
// type downloads.
export function hardenRelayedResponseHeaders(
  path: string[],
  headers: Headers,
): void {
  headers.set("X-Content-Type-Options", "nosniff");
  if (
    !isDocumentContentType(headers.get("content-type")) ||
    isCodexDeviceLoginPage(path)
  ) {
    return;
  }
  headers.set(
    "Content-Disposition",
    getSafeDownloadContentDisposition(headers.get("content-disposition")),
  );
}

const DOCUMENT_CONTENT_TYPES = new Set([
  "text/html",
  "text/xsl",
  "multipart/x-mixed-replace",
]);

function isDocumentContentType(contentType: string | null): boolean {
  const type = contentType?.split(";")[0].trim().toLowerCase() ?? "";
  return (
    DOCUMENT_CONTENT_TYPES.has(type) ||
    type.endsWith("/xml") ||
    type.endsWith("+xml")
  );
}

function isCodexDeviceLoginPage(path: string[]): boolean {
  return (
    path.length === 5 &&
    path.slice(0, 4).join("/") === "api/integrations/codex/device-login"
  );
}

export function isRedirectStatus(status: number): boolean {
  return [301, 302, 303, 307, 308].includes(status);
}

export function isTransientWorkspaceDownloadStatus(status: number): boolean {
  return status === 408 || status === 429 || status >= 500;
}

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function fetchWorkspaceDownloadOnce(
  backendUrl: string,
  headers: HeadersInit,
): Promise<Response> {
  const backendResponse = await fetch(backendUrl, {
    method: "GET",
    headers,
    redirect: "manual",
  });

  if (!isRedirectStatus(backendResponse.status)) {
    return backendResponse;
  }

  const location = backendResponse.headers.get("Location");
  if (!location) return backendResponse;

  return await fetch(location, {
    method: "GET",
    redirect: "follow",
  });
}

export async function fetchWorkspaceDownloadWithRetry(
  backendUrl: string,
  headers: HeadersInit,
  maxRetries: number,
  retryDelayMs: number,
): Promise<Response> {
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const response = await fetchWorkspaceDownloadOnce(backendUrl, headers);
      if (
        response.ok ||
        !isTransientWorkspaceDownloadStatus(response.status) ||
        attempt === maxRetries
      ) {
        return response;
      }
    } catch (error) {
      if (attempt === maxRetries) throw error;
    }

    await sleep(retryDelayMs);
  }

  throw new Error("Workspace download failed after retries");
}

export function getWorkspaceDownloadErrorMessage(body: unknown): string | null {
  if (typeof body === "string") {
    const trimmed = body.trim();
    return trimmed || null;
  }

  if (!body || typeof body !== "object") return null;

  if (
    "detail" in body &&
    typeof body.detail === "string" &&
    body.detail.trim().length > 0
  ) {
    return body.detail.trim();
  }

  if (
    "error" in body &&
    typeof body.error === "string" &&
    body.error.trim().length > 0
  ) {
    return body.error.trim();
  }

  if (
    "detail" in body &&
    body.detail &&
    typeof body.detail === "object" &&
    "message" in body.detail &&
    typeof body.detail.message === "string" &&
    body.detail.message.trim().length > 0
  ) {
    return body.detail.message.trim();
  }

  return null;
}

// Statuses a response can't carry a body with; passed on as they came.
const NULL_BODY_STATUSES = new Set([204, 205, 304]);

/** What the browser gets for a workspace download the backend answered: the
 * file read whole and always served as a download, a refusal as readable
 * JSON with its status, and a status that carries no body as it came. */
export async function relayWorkspaceDownload(
  response: Response,
): Promise<NextResponse> {
  if (NULL_BODY_STATUSES.has(response.status)) {
    return new NextResponse(null, {
      status: response.status,
      headers: { "Cache-Control": WORKSPACE_DOWNLOAD_CACHE_CONTROL },
    });
  }
  if (!response.ok) return await createWorkspaceDownloadErrorResponse(response);

  // Fully buffer the response before forwarding. Passing response.body as a
  // ReadableStream causes silent truncation in Next.js / Vercel — the last
  // ~10 KB of larger files are dropped, corrupting PNGs and truncating CSVs.
  const body = await response.arrayBuffer();

  return new NextResponse(body, {
    status: 200,
    headers: buildSafeWorkspaceDownloadHeaders(
      response.headers.get("Content-Type"),
      response.headers.get("Content-Disposition"),
      body.byteLength,
    ),
  });
}

/** A workspace download that can't be served, answered as readable JSON with
 * its status rather than as a file. */
export function workspaceDownloadRefusal(
  detail: string,
  status: number,
): NextResponse {
  return NextResponse.json(
    { detail },
    {
      status,
      headers: { "Cache-Control": WORKSPACE_DOWNLOAD_CACHE_CONTROL },
    },
  );
}

async function createWorkspaceDownloadErrorResponse(
  response: Response,
): Promise<NextResponse> {
  const contentType = response.headers.get("Content-Type")?.toLowerCase() ?? "";

  try {
    if (contentType.includes("application/json")) {
      const body = await response.json();
      return NextResponse.json(body, {
        status: response.status,
        headers: { "Cache-Control": WORKSPACE_DOWNLOAD_CACHE_CONTROL },
      });
    }

    const text = await response.text();
    const detail =
      getWorkspaceDownloadErrorMessage(text) ||
      response.statusText ||
      "Failed to download file";

    return workspaceDownloadRefusal(detail, response.status);
  } catch {
    return workspaceDownloadRefusal(
      response.statusText || "Failed to download file",
      response.status,
    );
  }
}

// A backend that stays silent this long AFTER receiving the full request is
// stalled — legitimate work answers with headers well within this, while
// legitimately slow transfers (big uploads) spend their time in the upload
// phase, which this timeout deliberately excludes.
export const RESPONSE_START_TIMEOUT_MS = 30_000;
export const CODEX_LOGIN_RESPONSE_START_TIMEOUT_MS = 120_000;
// Account deletion cancels Stripe, revokes every connected app and stops the
// user's work in one request: about 120 s when every bounded step hits its
// cap, plus the Stripe calls. Giving up earlier shows an error for an account
// the backend still closes.
export const ACCOUNT_DELETION_RESPONSE_START_TIMEOUT_MS = 180_000;
// Saving the onboarding profile can synchronously run an LLM extraction of the
// business understanding. With CHAT_USE_LOCAL=true that extraction is allowed
// to take up to `local_request_timeout_s` (30 minutes by default) because a
// local model can take minutes, well past the standard 30 s budget. Give it the
// full backend-hop ceiling (matching BACKEND_FETCH_TIMEOUT_MS in route.ts) so a
// slow local model is not cut off by the proxy before the backend gives up.
export const ONBOARDING_PROFILE_RESPONSE_START_TIMEOUT_MS = 290_000;

export function getResponseStartTimeoutMs(
  path: string[],
  method: string,
): number {
  const isCodexCredentialControl =
    path.length >= 5 &&
    path.slice(0, 4).join("/") === "api/integrations/codex/credentials" &&
    ((method === "DELETE" && path.length === 5) ||
      (method === "GET" &&
        path.length === 6 &&
        (path[5] === "account" || path[5] === "rate-limits")));
  if (
    (method === "GET" && path.join("/") === "api/integrations/codex/login") ||
    isCodexCredentialControl
  ) {
    return CODEX_LOGIN_RESPONSE_START_TIMEOUT_MS;
  }
  if (method === "POST" && path.join("/") === "api/account/deletion") {
    return ACCOUNT_DELETION_RESPONSE_START_TIMEOUT_MS;
  }
  if (method === "POST" && path.join("/") === "api/onboarding/profile") {
    return ONBOARDING_PROFILE_RESPONSE_START_TIMEOUT_MS;
  }
  return RESPONSE_START_TIMEOUT_MS;
}

export function watchResponseStart(
  requestBody: ReadableStream | null,
  timeoutMs: number = RESPONSE_START_TIMEOUT_MS,
) {
  const abort = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;

  function arm() {
    timer = setTimeout(
      () =>
        abort.abort(
          new DOMException(
            "Backend sent no response within " +
              `${timeoutMs}ms of receiving the request`,
            "TimeoutError",
          ),
        ),
      timeoutMs,
    );
  }

  // With a body, the clock starts only once the upload has been fully read
  // (TransformStream flush); without one there is no upload phase, so it
  // starts immediately.
  let body: ReadableStream | undefined;
  if (requestBody) {
    body = requestBody.pipeThrough(new TransformStream({ flush: arm }));
  } else {
    arm();
  }

  return {
    body,
    signal: abort.signal,
    // Call when the backend starts responding (or errors): from that point
    // only the overall fetch ceiling applies.
    clear: () => clearTimeout(timer),
  };
}
