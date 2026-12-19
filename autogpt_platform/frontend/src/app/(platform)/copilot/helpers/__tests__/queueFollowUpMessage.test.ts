import { ApiError } from "@/lib/api-error";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  QueueFollowUpNotActiveError,
  queueFollowUpMessage,
} from "../queueFollowUpMessage";

const validateSession = vi.hoisted(() => vi.fn().mockResolvedValue(true));

vi.mock("@/lib/auth/hooks/useAuthStore", () => ({
  useAuthStore: { getState: () => ({ validateSession }) },
}));

vi.mock("@/services/environment", () => ({
  environment: {
    getAGPTServerBaseUrl: () => "https://api.example.test",
  },
}));

vi.mock("../../helpers", () => ({
  getCopilotAuthHeaders: async () => ({ Authorization: "Bearer test-token" }),
}));

describe("queueFollowUpMessage", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("POSTs to /messages/pending and returns queued state on 200", async () => {
    const fetchMock = vi.mocked(global.fetch);
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          buffer_length: 2,
          max_buffer_length: 10,
          turn_in_flight: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const result = await queueFollowUpMessage("sess-1", "hello");

    expect(result).toEqual({
      buffer_length: 2,
      max_buffer_length: 10,
      turn_in_flight: true,
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(
      "https://api.example.test/api/chat/sessions/sess-1/messages/pending",
    );
    expect(init?.method).toBe("POST");
    const headers = init?.headers as Record<string, string>;
    expect(headers["Content-Type"]).toBe("application/json");
    expect(headers.Authorization).toBe("Bearer test-token");
    expect(JSON.parse(init?.body as string)).toEqual({
      message: "hello",
      context: null,
      file_ids: null,
      message_id: expect.stringMatching(
        /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
      ),
    });
  });

  it("sends a fresh idempotency key for every queued message", async () => {
    const fetchMock = vi.mocked(global.fetch);
    for (let i = 0; i < 2; i++) {
      fetchMock.mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            buffer_length: i + 1,
            max_buffer_length: 10,
            turn_in_flight: true,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    }

    await queueFollowUpMessage("sess-1", "same text");
    await queueFollowUpMessage("sess-1", "same text");

    const ids = fetchMock.mock.calls.map(
      ([, init]) => JSON.parse(init?.body as string).message_id,
    );
    expect(ids[0]).not.toEqual(ids[1]);
  });

  it("treats a 200 inactive response as not active", async () => {
    const fetchMock = vi.mocked(global.fetch);
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          buffer_length: 0,
          max_buffer_length: 10,
          turn_in_flight: false,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    await expect(queueFollowUpMessage("sess-1", "hi")).rejects.toBeInstanceOf(
      QueueFollowUpNotActiveError,
    );
  });

  it("throws a typed error when there is no active turn to queue against", async () => {
    const fetchMock = vi.mocked(global.fetch);
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "no active turn" }), {
        status: 409,
      }),
    );

    await expect(queueFollowUpMessage("sess-1", "hi")).rejects.toBeInstanceOf(
      QueueFollowUpNotActiveError,
    );
  });

  it("throws when response is not 200", async () => {
    const fetchMock = vi.mocked(global.fetch);
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "boom" }), { status: 500 }),
    );

    await expect(queueFollowUpMessage("sess-1", "hi")).rejects.toThrow(
      /Expected 200 from \/messages\/pending; got 500/,
    );
  });

  it("preserves the payment refusal before a message can be queued", async () => {
    vi.mocked(global.fetch).mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Payment required" }), {
        status: 402,
      }),
    );

    const queued = queueFollowUpMessage("sess-1", "hi");
    await expect(queued).rejects.toBeInstanceOf(ApiError);
    await expect(queued).rejects.toMatchObject({ status: 402 });
  });

  it("checks the session with the auth backend when the one behind the token has ended", async () => {
    const replace = vi.fn();
    vi.stubGlobal("location", { pathname: "/copilot", replace });
    vi.mocked(global.fetch).mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          detail: { code: "session_revoked", message: "Session ended" },
        }),
        { status: 401, headers: { "Content-Type": "application/json" } },
      ),
    );

    await expect(queueFollowUpMessage("sess-1", "hi")).rejects.toThrow(
      /got 401/,
    );
    await vi.waitFor(() =>
      expect(validateSession).toHaveBeenCalledWith({ force: true }),
    );
    expect(replace).not.toHaveBeenCalled();
  });

  it("stays signed in on a 401 that is not an ended session", async () => {
    const replace = vi.fn();
    vi.stubGlobal("location", { pathname: "/copilot", replace });
    vi.mocked(global.fetch).mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Not authenticated" }), {
        status: 401,
      }),
    );

    await expect(queueFollowUpMessage("sess-1", "hi")).rejects.toThrow(
      /got 401/,
    );
    expect(replace).not.toHaveBeenCalled();
  });

  it("throws on 429 rate-limit response", async () => {
    const fetchMock = vi.mocked(global.fetch);
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "too many" }), { status: 429 }),
    );

    await expect(queueFollowUpMessage("sess-1", "hi")).rejects.toThrow(
      /got 429/,
    );
  });

  it("explains a temporary outage without exposing the endpoint", async () => {
    vi.mocked(global.fetch).mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Service unavailable" }), {
        status: 503,
        headers: { "Retry-After": "5" },
      }),
    );

    await expect(queueFollowUpMessage("sess-1", "keep this")).rejects.toThrow(
      "This conversation is temporarily unavailable; try again shortly",
    );
  });

  it("reports a full buffer with guidance to wait for earlier messages", async () => {
    vi.mocked(global.fetch).mockResolvedValueOnce(
      new Response(
        JSON.stringify({ detail: "Pending message buffer is full." }),
        {
          status: 429,
          headers: {
            "X-Error-Code": "pending_buffer_full",
            "Retry-After": "5",
          },
        },
      ),
    );
    await expect(
      queueFollowUpMessage("sess-1", "keep this"),
    ).rejects.toMatchObject({
      name: "QueueFollowUpFullError",
      message: expect.stringMatching(
        /too many messages waiting; wait for earlier/,
      ),
    });
  });
});
