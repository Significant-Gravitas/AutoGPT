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

function download(query = "") {
  return GET(
    new NextRequest(
      `https://app.test/api/workspace/files/${FILE_ID}/download${query}`,
    ),
    { params: Promise.resolve({ fileId: FILE_ID }) },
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

  it("passes on a refusal with the same headers", async () => {
    vi.mocked(fetch).mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "File not found" }), {
        status: 404,
        headers: { "content-type": "application/json" },
      }),
    );

    const res = await download();

    expect(res.status).toBe(404);
    expect(await res.json()).toEqual({ detail: "File not found" });
    expect(res.headers.get("content-security-policy")).toBe("sandbox");
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
  });
});
