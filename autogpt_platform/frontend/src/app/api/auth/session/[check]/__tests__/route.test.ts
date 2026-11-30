// @vitest-environment node
import { APIError } from "better-auth/api";
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const readSession = vi.hoisted(() => vi.fn());

vi.mock("@/lib/auth/server/getServerSession", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/lib/auth/server/getServerSession")
  >()),
  getServerSession: () => readSession(),
  readServerSession: () => readSession(),
}));

import { SESSION_LOOKUP_TIMEOUT_MS } from "@/lib/auth/server/session-checks";
import * as route from "../route";
import { POST } from "../route";

const sessionUser = {
  id: "user-1",
  email: "user@example.com",
  name: "Test User",
  role: "user",
  createdAt: new Date("2026-01-02T03:04:05.000Z"),
};

const mappedUser = {
  id: "user-1",
  email: "user@example.com",
  role: "authenticated",
  created_at: "2026-01-02T03:04:05.000Z",
  user_metadata: { name: "Test User", email: "user@example.com" },
};

function ask(check: string, body: string = "{}") {
  return POST(
    new NextRequest(`http://localhost/api/auth/session/${check}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body,
    }),
    { params: Promise.resolve({ check }) },
  );
}

async function answer(check: string, body?: string) {
  const response = await ask(check, body);
  expect(response.status).toBe(200);
  return await response.json();
}

function validate(path: unknown) {
  return answer("validate", JSON.stringify({ path }));
}

beforeEach(() => {
  readSession.mockReset();
  vi.spyOn(console, "error").mockImplementation(() => undefined);
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("POST /api/auth/session/validate", () => {
  it("returns the mapped user and marks the session valid", async () => {
    readSession.mockResolvedValue({ user: sessionUser });

    expect(await validate("/copilot")).toEqual({
      user: mappedUser,
      isValid: true,
    });
  });

  it("redirects protected paths to login when there is no session", async () => {
    readSession.mockResolvedValue(null);

    expect(await validate("/copilot?tab=runs")).toEqual({
      user: null,
      isValid: false,
      redirectPath: `/login?next=${encodeURIComponent("/copilot?tab=runs")}`,
    });
  });

  it("omits the redirect for public paths when there is no session", async () => {
    readSession.mockResolvedValue(null);

    expect(await validate("/marketplace")).toEqual({
      user: null,
      isValid: false,
    });
  });

  it("reports the session as unavailable, not invalid, when the lookup throws", async () => {
    readSession.mockRejectedValue(new Error("db unavailable"));

    expect(await validate("/library")).toEqual({
      user: null,
      isValid: false,
      isUnavailable: true,
    });
  });

  it("treats an auth-backend 401 as an invalid session", async () => {
    readSession.mockRejectedValue(new APIError("UNAUTHORIZED"));

    expect(await validate("/library")).toEqual({
      user: null,
      isValid: false,
      redirectPath: `/login?next=${encodeURIComponent("/library")}`,
    });
  });

  it.each([
    ["no path", "{}", "undefined"],
    ["a path that isn't a string", JSON.stringify({ path: 42 }), "number"],
    ["a body that isn't JSON", "not json", "undefined"],
  ])(
    "answers invalid without a redirect for %s",
    async (_, body, loggedType) => {
      const warn = vi
        .spyOn(console, "warn")
        .mockImplementation(() => undefined);
      readSession.mockResolvedValue(null);

      expect(await answer("validate", body)).toEqual({
        user: null,
        isValid: false,
      });
      expect(warn).toHaveBeenCalledWith(
        "validateSession called without a valid currentPath:",
        loggedType,
      );
    },
  );

  it("logs only the type of a path it can't use, never what was sent", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    readSession.mockResolvedValue(null);
    const sent = { padding: "x".repeat(100_000) };

    await validate(sent);

    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0]).toEqual([
      "validateSession called without a valid currentPath:",
      "object",
    ]);
  });

  it("answers unavailable when the lookup throws and there is no path", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    readSession.mockRejectedValue(new Error("db unavailable"));

    expect(await answer("validate")).toEqual({
      user: null,
      isValid: false,
      isUnavailable: true,
    });
  });
});

describe("POST /api/auth/session/current-user", () => {
  it("maps the session user", async () => {
    readSession.mockResolvedValue({ user: sessionUser });

    expect(await answer("current-user")).toEqual({ user: mappedUser });
  });

  it("returns a null user without an error when there is no session", async () => {
    readSession.mockResolvedValue(null);

    expect(await answer("current-user")).toEqual({ user: null });
  });

  it("answers a fixed error when the session lookup throws", async () => {
    readSession.mockRejectedValue(new Error("session store down"));

    expect(await answer("current-user")).toEqual({
      user: null,
      error: "Session lookup failed",
    });
  });
});

describe("POST /api/auth/session/refresh", () => {
  it("returns the mapped user when the session is still active", async () => {
    readSession.mockResolvedValue({ user: sessionUser });

    expect(await answer("refresh")).toEqual({ user: mappedUser });
  });

  it("returns an error when there is no active session", async () => {
    readSession.mockResolvedValue(null);

    expect(await answer("refresh")).toEqual({
      user: null,
      error: "No active session",
    });
  });

  it("treats an auth-backend 401 as no active session", async () => {
    readSession.mockRejectedValue(new APIError("UNAUTHORIZED"));

    expect(await answer("refresh")).toEqual({
      user: null,
      error: "No active session",
    });
  });

  it("answers a fixed error, as unavailable, when the session lookup throws", async () => {
    readSession.mockRejectedValue(new Error("connection reset"));

    expect(await answer("refresh")).toEqual({
      user: null,
      error: "Session lookup failed",
      isUnavailable: true,
    });
  });
});

describe("POST /api/auth/session/[check]", () => {
  it("answers 404, uncacheable, for a check it doesn't know", async () => {
    const response = await ask("everything");

    expect(response.status).toBe(404);
    expect(response.headers.get("cache-control")).toBe("no-store");
    expect(readSession).not.toHaveBeenCalled();
  });

  it.each(["current-user", "validate", "refresh"])(
    "marks the %s answer uncacheable",
    async (check) => {
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      readSession.mockResolvedValue(null);

      const response = await ask(check);

      expect(response.headers.get("cache-control")).toBe("no-store");
    },
  );

  // Next answers a method the module doesn't export with 405. A GET handler
  // would let a link or an image ask for a session answer with the session
  // cookie attached (SameSite=Lax sends it on top-level GETs).
  it("answers POST and nothing else", () => {
    const methods = [
      "GET",
      "HEAD",
      "POST",
      "PUT",
      "PATCH",
      "DELETE",
      "OPTIONS",
    ];

    expect(methods.filter((method) => method in route)).toEqual(["POST"]);
  });
});

describe("a session lookup the auth database never finishes", () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    readSession.mockReturnValue(new Promise(() => {}));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it.each([
    [
      "validate",
      JSON.stringify({ path: "/library" }),
      { user: null, isValid: false, isUnavailable: true },
    ],
    [
      "refresh",
      "{}",
      { user: null, error: "Session lookup failed", isUnavailable: true },
    ],
    ["current-user", "{}", { user: null, error: "Session lookup failed" }],
  ])(
    "stops waiting at the deadline, and %s answers that it couldn't tell",
    async (check, body, unanswered) => {
      let settled = false;
      const response = ask(check, body).then((reply) => {
        settled = true;
        return reply;
      });

      await vi.advanceTimersByTimeAsync(SESSION_LOOKUP_TIMEOUT_MS - 1);
      expect(settled).toBe(false);
      await vi.advanceTimersByTimeAsync(1);

      const reply = await response;
      expect(reply.status).toBe(200);
      expect(await reply.json()).toEqual(unanswered);
    },
  );
});
