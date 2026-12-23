// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";

vi.mock("@/lib/auth/server/getServerAuthToken", () => ({
  getServerAuthToken: vi.fn(),
}));

vi.mock("@/services/environment", () => ({
  environment: {
    getAGPTServerBaseUrl: vi.fn(() => "https://backend.test"),
  },
}));

import { getServerAuthToken } from "@/lib/auth/server/getServerAuthToken";
import { GET } from "../route";

const FILE_ID = "8a6e0804-2bd0-4672-b79d-d97358d55b77";
const STORED_AT = "https://storage.test/bucket/object?signature=abc";

function download(query = "", fileId = FILE_ID) {
  return GET(
    new NextRequest(
      `https://app.test/api/workspace/files/${encodeURIComponent(fileId)}/download${query}`,
    ),
    { params: Promise.resolve({ fileId }) },
  );
}

function storedFile(contentType: string | null, body: string) {
  const headers = new Headers();
  if (contentType) headers.set("content-type", contentType);
  // Bytes, which give the response no type of their own.
  return new Response(new TextEncoder().encode(body), { status: 200, headers });
}

describe("workspace file download route", () => {
  beforeEach(() => {
    vi.mocked(getServerAuthToken).mockResolvedValue("test-token");
    vi.stubGlobal("fetch", vi.fn());
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it.each([
    ["a document", "application/pdf"],
    ["an image", "image/png"],
    ["a file stored with no type", null],
  ])("serves %s as a download", async (_label, contentType) => {
    vi.mocked(fetch)
      .mockResolvedValueOnce(
        new Response(null, { status: 302, headers: { Location: STORED_AT } }),
      )
      .mockResolvedValueOnce(storedFile(contentType, "stored bytes"));

    const res = await download("?organizationId=org-1&teamId=team-1");

    expect(res.status).toBe(200);
    expect(res.headers.get("content-disposition")).toBe("attachment");
    expect(res.headers.get("content-security-policy")).toBe("sandbox");
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    expect(res.headers.get("cache-control")).toBe("private, no-store");
    expect(res.headers.get("content-type")).toBe(
      contentType ?? "application/octet-stream",
    );
    expect(await res.text()).toBe("stored bytes");

    const [backendUrl, backendInit] = vi.mocked(fetch).mock.calls[0];
    expect(String(backendUrl)).toBe(
      `https://backend.test/api/workspace/files/${FILE_ID}/download`,
    );
    expect(backendInit?.redirect).toBe("manual");
    const sent = new Headers(backendInit?.headers);
    expect(sent.get("authorization")).toBe("Bearer test-token");
    expect(sent.get("x-org-id")).toBe("org-1");
    expect(sent.get("x-team-id")).toBe("team-1");
    // The storage link is followed without the user's token.
    const [storageUrl, storageInit] = vi.mocked(fetch).mock.calls[1];
    expect(storageUrl).toBe(STORED_AT);
    expect(new Headers(storageInit?.headers).get("authorization")).toBeNull();
  });

  it("sends an organization or team only when the link gives one", async () => {
    vi.mocked(fetch).mockResolvedValueOnce(storedFile("text/plain", "bytes"));

    const res = await download("?organizationId=&teamId=");

    expect(res.status).toBe(200);
    const sent = new Headers(vi.mocked(fetch).mock.calls[0][1]?.headers);
    expect(sent.get("x-org-id")).toBeNull();
    expect(sent.get("x-team-id")).toBeNull();
  });

  it("keeps the file's own name on the download", async () => {
    vi.mocked(fetch).mockResolvedValueOnce(
      new Response("csv,data", {
        status: 200,
        headers: {
          "content-type": "text/csv",
          "content-disposition": 'inline; filename="report.csv"',
        },
      }),
    );

    const res = await download();

    expect(res.headers.get("content-disposition")).toBe(
      'attachment; filename="report.csv"',
    );
    expect(res.headers.get("content-security-policy")).toBe("sandbox");
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
  });

  it("serves a large file whole, as a download", async () => {
    const bytes = new Uint8Array(6 * 1024 * 1024).map((_, i) => i % 251);
    vi.mocked(fetch).mockResolvedValueOnce(
      new Response(bytes, {
        status: 200,
        headers: { "content-type": "application/zip" },
      }),
    );

    const res = await download();

    expect(res.status).toBe(200);
    expect(res.headers.get("content-disposition")).toBe("attachment");
    expect(res.headers.get("content-security-policy")).toBe("sandbox");
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    expect(res.headers.get("content-length")).toBe(String(bytes.byteLength));
    const served = Buffer.from(await res.arrayBuffer());
    expect(served.equals(Buffer.from(bytes))).toBe(true);
  });

  it("answers a refusal readably with its status, not as a file", async () => {
    vi.mocked(fetch).mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "File not found" }), {
        status: 404,
        headers: { "content-type": "application/json" },
      }),
    );

    const res = await download();

    expect(res.status).toBe(404);
    expect(res.headers.get("content-type")).toContain("application/json");
    expect(res.headers.get("content-disposition")).toBeNull();
    expect(res.headers.get("cache-control")).toBe("private, no-store");
    expect(await res.json()).toEqual({ detail: "File not found" });
  });

  it("answers a plain-text refusal as readable JSON", async () => {
    vi.mocked(fetch).mockResolvedValueOnce(
      new Response("Not yours", { status: 403 }),
    );

    const res = await download();

    expect(res.status).toBe(403);
    expect(res.headers.get("content-disposition")).toBeNull();
    expect(res.headers.get("cache-control")).toBe("private, no-store");
    expect(await res.json()).toEqual({ detail: "Not yours" });
  });

  it.each(["not-a-file", "../../users/me", `${FILE_ID}/x`])(
    "refuses %s as a file ID without asking the backend",
    async (fileId) => {
      const res = await download("", fileId);

      expect(res.status).toBe(400);
      expect(res.headers.get("content-disposition")).toBeNull();
      expect(res.headers.get("cache-control")).toBe("private, no-store");
      expect(await res.json()).toEqual({ detail: "Not a file ID" });
      expect(fetch).not.toHaveBeenCalled();
    },
  );

  it.each([204, 304])(
    "passes on a %d from the backend as it came",
    async (status) => {
      vi.mocked(fetch).mockResolvedValueOnce(new Response(null, { status }));

      const res = await download();

      expect(res.status).toBe(status);
      expect(res.headers.get("content-disposition")).toBeNull();
      expect(res.headers.get("cache-control")).toBe("private, no-store");
      expect(await res.text()).toBe("");
    },
  );
});
