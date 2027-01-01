import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth/actions", () => ({
  getWebSocketToken: async () => ({ token: "test" }),
}));

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => "http://backend",
    },
  };
});

import { synthesizeSpeech, transcribeUtterance } from "../speechApi";

function audioResponse() {
  return new Response(new Blob(["mp3"]), { status: 200 });
}

describe("synthesizeSpeech", () => {
  beforeEach(() => vi.stubGlobal("fetch", vi.fn(audioResponse)));
  afterEach(() => vi.unstubAllGlobals());

  it("posts the text and session to the backend, authenticated", async () => {
    await synthesizeSpeech("A first phrase.", "session-1", "org-acme");

    const [url, init] = vi.mocked(fetch).mock.calls[0];
    expect(url).toBe("http://backend/api/chat/speech");
    expect(JSON.parse(init!.body as string)).toEqual({
      text: "A first phrase.",
      session_id: "session-1",
    });
    const headers = new Headers(init!.headers);
    expect(headers.get("Authorization")).toBe("Bearer test");
    expect(headers.get("X-Org-Id")).toBe("org-acme");
  });

  it("surfaces the status code when synthesis is refused", async () => {
    vi.mocked(fetch).mockResolvedValueOnce(new Response("", { status: 404 }));

    await expect(synthesizeSpeech("Flag is off.", null, null)).rejects.toThrow(
      "404",
    );
  });

  it.each([
    {
      status: 429,
      message:
        "You've reached your usage limit — voice replies are paused until it resets.",
    },
    {
      status: 402,
      message: "Voice replies need an active plan.",
    },
    {
      status: 503,
      message: "Voice replies are unavailable right now. Try again shortly.",
    },
  ])(
    "explains how to recover from HTTP $status",
    async ({ status, message }) => {
      vi.mocked(fetch).mockResolvedValueOnce(new Response("", { status }));

      await expect(
        synthesizeSpeech("A reply.", "session-1", null),
      ).rejects.toThrow(new Error(message));
    },
  );

  it("repeats what the server says of the plan that is missing", async () => {
    const detail =
      "This organization needs an active plan to use this feature.";
    vi.mocked(fetch).mockResolvedValueOnce(
      Response.json({ detail }, { status: 402 }),
    );

    await expect(
      synthesizeSpeech("A reply.", "session-1", "org-acme"),
    ).rejects.toThrow(new Error(detail));
  });
});

describe("transcribeUtterance", () => {
  beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
  afterEach(() => vi.unstubAllGlobals());

  it("uploads the clip to the existing transcribe route", async () => {
    vi.mocked(fetch).mockResolvedValue(Response.json({ text: "run it" }));

    await expect(transcribeUtterance(new Blob(["wav"]))).resolves.toBe(
      "run it",
    );
    expect(vi.mocked(fetch).mock.calls[0][0]).toBe("/api/transcribe");
  });

  it("returns an empty transcript when the route sends no text", async () => {
    vi.mocked(fetch).mockResolvedValue(Response.json({}));

    await expect(transcribeUtterance(new Blob(["wav"]))).resolves.toBe("");
  });

  it("raises the route's own error message", async () => {
    vi.mocked(fetch).mockResolvedValue(
      Response.json(
        { error: "OpenAI API key not configured" },
        { status: 401 },
      ),
    );

    await expect(transcribeUtterance(new Blob(["wav"]))).rejects.toThrow(
      "OpenAI API key not configured",
    );
  });
});
