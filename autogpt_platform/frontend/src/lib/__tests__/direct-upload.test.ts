import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { isPaywallError } from "@/components/contextual/PaywallToast/helpers";
import { AuthTokenUnavailableError } from "@/lib/autogpt-server-api/helpers";

import {
  getFileSizeError,
  OAUTH_LOGO_MAX_SIZE_MB,
  SUBMISSION_MEDIA_MAX_SIZE_MB,
  uploadFileDirect,
  uploadOAuthAppLogoDirect,
  uploadSubmissionMediaDirect,
} from "../direct-upload";

const getTokenMock = vi.hoisted(() => vi.fn());
const getServerBaseUrlMock = vi.hoisted(() =>
  vi.fn(() => "http://backend.test"),
);
vi.mock("@/lib/auth/actions", () => ({
  getWebSocketToken: getTokenMock,
}));

beforeEach(() => {
  getTokenMock.mockResolvedValue({ token: "test-token" });
  getServerBaseUrlMock.mockReturnValue("http://backend.test");
});

// Spread the real environment: the request path reaches the org-team store,
// which asks whether it runs on the server when it loads.
vi.mock("@/services/environment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/services/environment")>();
  return {
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: getServerBaseUrlMock,
    },
  };
});

interface FakeResponse {
  ok: boolean;
  status: number;
  statusText?: string;
  json?: () => unknown;
  text?: () => string | Promise<string>;
}

function mockFetchOnce(response: FakeResponse) {
  const fetchMock = vi.fn(
    async (_url: string, _init?: RequestInit) =>
      response as unknown as Response,
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function makeFile(sizeBytes: number, type = "image/png"): File {
  return new File(["x".repeat(sizeBytes)], "logo.png", { type });
}

const ORG_SCOPE = { organizationId: "org-1", teamId: null };
const ORG_HEADERS = {
  Authorization: "Bearer test-token",
  "X-Org-Id": "org-1",
  "X-Team-Id": "",
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

describe("getFileSizeError", () => {
  it("returns null when the file is within the limit", () => {
    const file = makeFile(1024);
    expect(SUBMISSION_MEDIA_MAX_SIZE_MB).toBe(4);
    expect(getFileSizeError(file, SUBMISSION_MEDIA_MAX_SIZE_MB)).toBeNull();
  });

  it("returns a message naming the limit when the file is too large", () => {
    const file = makeFile(OAUTH_LOGO_MAX_SIZE_MB * 1024 * 1024 + 1);
    const message = getFileSizeError(file, OAUTH_LOGO_MAX_SIZE_MB);
    expect(message).toContain("too large");
    expect(message).toContain(`${OAUTH_LOGO_MAX_SIZE_MB}MB`);
  });
});

describe("uploadSubmissionMediaDirect", () => {
  it("requests review for Expert appearance uploads", async () => {
    const fetchMock = mockFetchOnce({
      ok: true,
      status: 200,
      json: () => "https://cdn.test/approved.png",
    });
    await uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE, "expert-avatar");
    expect(fetchMock.mock.calls[0]?.[0]).toBe(
      "http://backend.test/api/store/submissions/media?purpose=expert-avatar",
    );
  });

  it("bypasses the proxy and hits the backend directly", async () => {
    const fetchMock = mockFetchOnce({
      ok: true,
      status: 200,
      json: () => "https://cdn.test/uploaded.png",
    });

    const url = await uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE);

    expect(url).toBe("https://cdn.test/uploaded.png");
    expect(fetchMock).toHaveBeenCalledWith(
      "http://backend.test/api/store/submissions/media",
      expect.objectContaining({
        method: "POST",
        headers: ORG_HEADERS,
      }),
    );
    expect(fetchMock.mock.calls[0]?.[1]?.body).toBeInstanceOf(FormData);
  });

  it("preserves a same-origin backend path prefix", async () => {
    getServerBaseUrlMock.mockReturnValue("http://autogpt.test/_agpt");
    const fetchMock = mockFetchOnce({
      ok: true,
      status: 200,
      json: () => "http://autogpt.test/media/uploaded.png",
    });

    await uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE);

    expect(fetchMock).toHaveBeenCalledWith(
      "http://autogpt.test/_agpt/api/store/submissions/media",
      expect.any(Object),
    );
  });

  it("surfaces a clear size message when a proxy rejects with a non-JSON 413", async () => {
    mockFetchOnce({
      ok: false,
      status: 413,
      statusText: "Payload Too Large",
      text: () => "<html><body>413 Request Entity Too Large</body></html>",
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("File is too large. Please choose a smaller file.");
  });

  it("surfaces the backend detail message when the backend rejects the size", async () => {
    mockFetchOnce({
      ok: false,
      status: 400,
      text: () =>
        JSON.stringify({ detail: "File too large. Maximum size is 50MB" }),
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("File too large. Maximum size is 50MB");
  });

  it("keeps the status, so a missing plan reads as one", async () => {
    mockFetchOnce({
      ok: false,
      status: 402,
      text: () => JSON.stringify({ detail: "A subscription is required." }),
    });

    const error = await uploadSubmissionMediaDirect(
      makeFile(10),
      ORG_SCOPE,
    ).catch((e: unknown) => e);

    expect(isPaywallError(error)).toBe(true);
    expect((error as Error).message).toBe("A subscription is required.");
  });
});

describe("uploadOAuthAppLogoDirect", () => {
  it("posts to the app-scoped logo endpoint", async () => {
    const fetchMock = mockFetchOnce({
      ok: true,
      status: 200,
      json: () => ({}),
    });

    await uploadOAuthAppLogoDirect("app-123", makeFile(10), ORG_SCOPE);

    expect(fetchMock).toHaveBeenCalledWith(
      "http://backend.test/api/oauth/apps/app-123/logo/upload",
      expect.objectContaining({
        method: "POST",
        headers: ORG_HEADERS,
      }),
    );
    expect(fetchMock.mock.calls[0]?.[1]?.body).toBeInstanceOf(FormData);
  });

  it("throws a clear size message on 413", async () => {
    mockFetchOnce({
      ok: false,
      status: 413,
      statusText: "Payload Too Large",
      text: () => "",
    });

    await expect(
      uploadOAuthAppLogoDirect("app-123", makeFile(10), ORG_SCOPE),
    ).rejects.toThrow(/too large/i);
  });
});

describe("uploadFileDirect (workspace)", () => {
  it("hits the workspace endpoint with overwrite and session params", async () => {
    const fetchMock = mockFetchOnce({
      ok: true,
      status: 200,
      json: () => ({
        file_id: "f1",
        name: "a.png",
        path: "p",
        mime_type: "image/png",
        size_bytes: 10,
      }),
    });

    const result = await uploadFileDirect(makeFile(10), "sess-1", {
      organizationId: "org-1",
      teamId: "team-a",
    });

    expect(result.file_id).toBe("f1");
    const calledUrl = fetchMock.mock.calls[0]?.[0] as string;
    expect(calledUrl).toContain(
      "http://backend.test/api/workspace/files/upload",
    );
    expect(calledUrl).toContain("overwrite=true");
    expect(calledUrl).toContain("session_id=sess-1");
    expect(fetchMock.mock.calls[0]?.[1]?.headers).toEqual({
      Authorization: "Bearer test-token",
      "X-Org-Id": "org-1",
      "X-Team-Id": "team-a",
    });
  });

  it.each([
    "Storage limit exceeded. You've used 250 MB of your 250 MB quota. Delete some files or upgrade your plan for more storage.",
    "File exceeds maximum size of 100 MB",
    "The request is too large. The limit is 101 MB.",
  ])("surfaces the backend's 413 reason: %s", async (detail) => {
    mockFetchOnce({
      ok: false,
      status: 413,
      statusText: "Payload Too Large",
      text: () => JSON.stringify({ detail }),
    });

    await expect(
      uploadFileDirect(makeFile(10), "sess-1", ORG_SCOPE),
    ).rejects.toThrow(detail);
  });
});

describe("authentication", () => {
  it("throws an auth error when no token is available", async () => {
    getTokenMock.mockResolvedValueOnce({ token: null, error: "no session" });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow(/sign in again/i);
  });

  it("asks to try again, not to sign in, when the server cannot mint a token", async () => {
    getTokenMock.mockResolvedValueOnce({
      token: null,
      error: "connection timeout",
      retryable: true,
    });
    const fetchMock = mockFetchOnce({ ok: true, status: 200 });

    const error = await uploadSubmissionMediaDirect(
      makeFile(10),
      ORG_SCOPE,
    ).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(AuthTokenUnavailableError);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("readUploadError fallbacks", () => {
  it("surfaces the raw response body when it is not JSON", async () => {
    mockFetchOnce({
      ok: false,
      status: 500,
      statusText: "Internal Server Error",
      text: () => "upstream connection reset",
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("upstream connection reset");
  });

  it("falls back to statusText when a proxy answers with an HTML page", async () => {
    mockFetchOnce({
      ok: false,
      status: 502,
      statusText: "Bad Gateway",
      text: () => "<html><body><h1>502 Bad Gateway</h1></body></html>",
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow(/^Bad Gateway$/);
  });

  it("keeps the size message for a plain-text 413", async () => {
    mockFetchOnce({
      ok: false,
      status: 413,
      statusText: "Payload Too Large",
      text: () => "Request Entity Too Large",
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("File is too large. Please choose a smaller file.");
  });

  it("keeps the size message when a 413 body cannot be read", async () => {
    mockFetchOnce({
      ok: false,
      status: 413,
      statusText: "Payload Too Large",
      text: () => Promise.reject(new TypeError("network error")),
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("File is too large. Please choose a smaller file.");
  });

  it("falls back to statusText when the body is empty", async () => {
    mockFetchOnce({
      ok: false,
      status: 500,
      statusText: "Internal Server Error",
      text: () => "",
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("Internal Server Error");
  });

  it("falls back to the HTTP status when there is no statusText or body", async () => {
    mockFetchOnce({
      ok: false,
      status: 500,
      statusText: "",
      text: () => "",
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("Upload failed (HTTP 500)");
  });

  it("reads a nested detail.message object", async () => {
    mockFetchOnce({
      ok: false,
      status: 400,
      text: () =>
        JSON.stringify({ detail: { message: "nested detail message" } }),
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("nested detail message");
  });

  it("reads a top-level message field", async () => {
    mockFetchOnce({
      ok: false,
      status: 400,
      text: () => JSON.stringify({ message: "top level message" }),
    });

    await expect(
      uploadSubmissionMediaDirect(makeFile(10), ORG_SCOPE),
    ).rejects.toThrow("top level message");
  });
});
