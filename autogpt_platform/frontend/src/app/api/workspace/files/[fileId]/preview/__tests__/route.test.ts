// @vitest-environment node
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth/server/getServerAuthToken", () => ({
  getServerAuthToken: vi.fn(async () => "test-token"),
}));

vi.mock("@/services/environment", () => ({
  environment: { getAGPTServerBaseUrl: () => "https://backend.test" },
}));

import { GET } from "../route";

const FILE_ID = "8a6e0804-2bd0-4672-b79d-d97358d55b77";

function preview(query: string, fileId = FILE_ID) {
  return GET(
    new NextRequest(
      `https://app.test/api/workspace/files/${encodeURIComponent(fileId)}/preview${query}`,
    ),
    { params: Promise.resolve({ fileId }) },
  );
}

describe("workspace file preview route", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("asks for the thumbnail in the organization and team the link names", async () => {
    vi.mocked(fetch).mockResolvedValueOnce(
      new Response("webp", {
        headers: {
          "content-type": "image/webp",
          "cache-control": "private, max-age=86400",
        },
      }),
    );

    const res = await preview("?w=96&organizationId=org-1&teamId=team-1");

    expect(res.status).toBe(200);
    expect(await res.text()).toBe("webp");
    expect(res.headers.get("content-type")).toBe("image/webp");
    expect(res.headers.get("cache-control")).toBe("private, max-age=86400");
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    const [url, init] = vi.mocked(fetch).mock.calls[0];
    expect(String(url)).toBe(
      `https://backend.test/api/workspace/files/${FILE_ID}/preview?w=96`,
    );
    const sent = new Headers(init?.headers);
    expect(sent.get("authorization")).toBe("Bearer test-token");
    expect(sent.get("x-org-id")).toBe("org-1");
    expect(sent.get("x-team-id")).toBe("team-1");
  });

  it("passes a refusal on with its status", async () => {
    vi.mocked(fetch).mockResolvedValueOnce(
      Response.json({ detail: "File not found" }, { status: 404 }),
    );

    const res = await preview("?w=96&organizationId=org-1&teamId=");

    expect(res.status).toBe(404);
    expect(res.headers.get("cache-control")).toBe("private, no-store");
  });

  it("refuses anything that isn't a file ID", async () => {
    const res = await preview("", "../../orgs");

    expect(res.status).toBe(400);
    expect(fetch).not.toHaveBeenCalled();
  });
});
