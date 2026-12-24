import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { NextRequest } from "next/server";

vi.mock("@/lib/auth/server/getServerAuthToken", () => ({
  getServerAuthToken: vi.fn(),
}));

import { getServerAuthToken } from "@/lib/auth/server/getServerAuthToken";
import { POST } from "../route";

function makeAudioRequest(type = "audio/webm", context?: string): NextRequest {
  const formData = new FormData();
  formData.append("audio", new Blob(["audio-bytes"], { type }));
  if (context !== undefined) formData.append("context", context);
  return new Request("http://localhost/api/transcribe", {
    method: "POST",
    body: formData,
  }) as NextRequest;
}

function stubOkFetch() {
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(JSON.stringify({ text: "ok" }), {
      status: 200,
      headers: { "content-type": "application/json" },
    }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("transcribe route", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.unstubAllGlobals();
    vi.mocked(getServerAuthToken).mockResolvedValue("session-token");
    delete process.env.OPENAI_API_KEY;
    delete process.env.OPENAI_API_BASE_URL;
    delete process.env.TRANSCRIPTION_API_KEY;
    delete process.env.TRANSCRIPTION_API_BASE_URL;
    delete process.env.TRANSCRIPTION_MODEL;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("sends audio to a configured OpenAI-compatible transcription endpoint", async () => {
    process.env.TRANSCRIPTION_API_BASE_URL = "http://funasr.local:8000/v1/";
    process.env.TRANSCRIPTION_MODEL = "iic/SenseVoiceSmall";
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ text: "hello from funasr" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const response = await POST(makeAudioRequest());

    expect(response.status).toBe(200);
    await expect(response.json()).resolves.toEqual({
      text: "hello from funasr",
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "http://funasr.local:8000/v1/audio/transcriptions",
      expect.objectContaining({
        method: "POST",
      }),
    );
    const fetchInit = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect(fetchInit.headers).toBeInstanceOf(Headers);
    expect((fetchInit.headers as Headers).has("Authorization")).toBe(false);
    const upstreamBody = fetchInit.body as FormData;
    expect(upstreamBody.get("model")).toBe("iic/SenseVoiceSmall");
    const file = upstreamBody.get("file") as File;
    expect(file.name).toBe("recording.webm");
  });

  it("uses a transcription API key when one is configured separately from the OpenAI key", async () => {
    process.env.TRANSCRIPTION_API_BASE_URL = "http://funasr.local:8000/v1";
    process.env.TRANSCRIPTION_API_KEY = "self-hosted-token";
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ text: "ok" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await POST(makeAudioRequest());

    const fetchInit = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect(fetchInit.headers).toBeInstanceOf(Headers);
    expect((fetchInit.headers as Headers).get("Authorization")).toBe(
      "Bearer self-hosted-token",
    );
  });

  it("uses the OpenAI API key for the default transcription endpoint", async () => {
    process.env.OPENAI_API_KEY = "openai-token";
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ text: "ok" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await POST(makeAudioRequest());

    expect(fetchMock).toHaveBeenCalledWith(
      "https://api.openai.com/v1/audio/transcriptions",
      expect.objectContaining({
        headers: expect.any(Headers),
      }),
    );
    const fetchInit = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect((fetchInit.headers as Headers).get("Authorization")).toBe(
      "Bearer openai-token",
    );
  });

  it("asks OpenAI for gpt-transcribe when no model is configured", async () => {
    process.env.OPENAI_API_KEY = "openai-token";
    const fetchMock = stubOkFetch();

    await POST(makeAudioRequest());

    const fetchInit = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect((fetchInit.body as FormData).get("model")).toBe("gpt-transcribe");
  });

  it.each([
    ["TRANSCRIPTION_API_BASE_URL", "http://localai.local:8080/v1"],
    ["OPENAI_API_BASE_URL", "http://localai.local:8080/v1"],
  ])(
    "keeps whisper-1 for a custom endpoint set with %s and no model",
    async (variable, url) => {
      process.env[variable] = url;
      const fetchMock = stubOkFetch();

      await POST(makeAudioRequest());

      const fetchInit = fetchMock.mock.calls[0]?.[1] as RequestInit;
      expect((fetchInit.body as FormData).get("model")).toBe("whisper-1");
    },
  );

  it("sends the configured model to OpenAI's own endpoint", async () => {
    process.env.OPENAI_API_KEY = "openai-token";
    process.env.TRANSCRIPTION_MODEL = "some-newer-transcribe";
    const fetchMock = stubOkFetch();

    await POST(makeAudioRequest());

    const fetchInit = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect((fetchInit.body as FormData).get("model")).toBe(
      "some-newer-transcribe",
    );
  });

  it("does not send the OpenAI API key to a custom transcription endpoint", async () => {
    process.env.TRANSCRIPTION_API_BASE_URL = "http://funasr.local:8000/v1";
    process.env.OPENAI_API_KEY = "openai-token-for-other-features";
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ text: "ok" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await POST(makeAudioRequest());

    const fetchInit = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect(fetchInit.headers).toBeInstanceOf(Headers);
    expect((fetchInit.headers as Headers).has("Authorization")).toBe(false);
  });

  it("returns upstream transcription API error messages", async () => {
    process.env.OPENAI_API_KEY = "openai-token";
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({ error: { message: "model is unavailable" } }),
        {
          status: 503,
          headers: { "content-type": "application/json" },
        },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    const response = await POST(makeAudioRequest());

    expect(response.status).toBe(503);
    await expect(response.json()).resolves.toEqual({
      error: "model is unavailable",
    });
  });

  it("explains an audio rejection in plain words and marks it unreadable", async () => {
    process.env.OPENAI_API_KEY = "openai-token";
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error: {
              message: "Invalid file format. Supported formats: [webm]",
            },
          }),
          { status: 400, headers: { "content-type": "application/json" } },
        ),
      ),
    );

    const response = await POST(makeAudioRequest());

    expect(response.status).toBe(400);
    await expect(response.json()).resolves.toEqual({
      error: "We couldn't read that recording. Try recording again.",
      code: "unreadable_recording",
    });
  });

  it("forwards the composer draft as the transcription prompt", async () => {
    process.env.OPENAI_API_KEY = "openai-token";
    const fetchMock = stubOkFetch();

    await POST(makeAudioRequest("audio/webm", "  Ship the Q3 recap  "));

    const upstreamBody = (fetchMock.mock.calls[0]?.[1] as RequestInit)
      .body as FormData;
    expect(upstreamBody.get("prompt")).toBe("Ship the Q3 recap");
  });

  it("sends no prompt when the request carries no draft", async () => {
    process.env.OPENAI_API_KEY = "openai-token";
    const fetchMock = stubOkFetch();

    await POST(makeAudioRequest("audio/webm", "   "));

    const upstreamBody = (fetchMock.mock.calls[0]?.[1] as RequestInit)
      .body as FormData;
    expect(upstreamBody.get("prompt")).toBeNull();
  });

  it("trims an oversized draft to the tail the model actually reads", async () => {
    process.env.OPENAI_API_KEY = "openai-token";
    const fetchMock = stubOkFetch();

    await POST(makeAudioRequest("audio/webm", `${"a".repeat(900)}tail`));

    const upstreamBody = (fetchMock.mock.calls[0]?.[1] as RequestInit)
      .body as FormData;
    const prompt = upstreamBody.get("prompt") as string;
    expect(prompt).toHaveLength(800);
    expect(prompt.endsWith("tail")).toBe(true);
  });

  it.each([
    ["audio/webm;codecs=opus", "recording.webm"],
    ["audio/mp4", "recording.mp4"],
    ["audio/wav", "recording.wav"],
    ["audio/x-wav", "recording.wav"],
    ["audio/mpeg", "recording.mp3"],
  ])(
    "names a %s upload with an extension the model accepts",
    async (type, name) => {
      process.env.OPENAI_API_KEY = "openai-token";
      const fetchMock = stubOkFetch();

      await POST(makeAudioRequest(type));

      const upstreamBody = (fetchMock.mock.calls[0]?.[1] as RequestInit)
        .body as FormData;
      expect((upstreamBody.get("file") as File).name).toBe(name);
    },
  );

  it("keeps requiring an API key for the default OpenAI transcription endpoint", async () => {
    const response = await POST(makeAudioRequest());

    expect(response.status).toBe(401);
    await expect(response.json()).resolves.toEqual({
      error: "OpenAI API key not configured",
    });
  });
});
