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
  vi.unstubAllEnvs();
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
    ["no path", "{}", undefined],
    ["a path that isn't a string", JSON.stringify({ path: 42 }), 42],
    ["a body that isn't JSON", "not json", undefined],
  ])("answers invalid without a redirect for %s", async (_, body, sentPath) => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    readSession.mockResolvedValue(null);

    expect(await answer("validate", body)).toEqual({
      user: null,
      isValid: false,
    });
    expect(warn).toHaveBeenCalledWith(
      "validateSession called without a valid currentPath:",
      sentPath,
    );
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

  it("surfaces the error message when the session lookup throws", async () => {
    readSession.mockRejectedValue(new Error("session store down"));

    expect(await answer("current-user")).toEqual({
      user: null,
      error: "session store down",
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

  it("returns the error message when the session lookup throws", async () => {
    readSession.mockRejectedValue(new Error("connection reset"));

    expect(await answer("refresh")).toEqual({
      user: null,
      error: "connection reset",
      isUnavailable: true,
    });
  });
});

describe("POST /api/auth/session/[check]", () => {
  it("answers 404 for a check it doesn't know", async () => {
    const response = await ask("everything");

    expect(response.status).toBe(404);
    expect(readSession).not.toHaveBeenCalled();
  });

  it.each(["current-user", "validate", "refresh"])(
    "marks the %s answer uncacheable and names the build that gave it",
    async (check) => {
      vi.stubEnv("NEXT_PUBLIC_REVISION", "0123abcd");
      vi.spyOn(console, "warn").mockImplementation(() => undefined);
      readSession.mockResolvedValue(null);

      const response = await ask(check);

      expect(response.headers.get("cache-control")).toBe("no-store");
      expect(response.headers.get("x-revision")).toBe("0123abcd");
    },
  );
});
