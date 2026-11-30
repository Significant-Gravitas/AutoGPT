import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  getCurrentUser,
  isDeploymentSkew,
  refreshSession,
  validateSession,
} from "../session-checks";

const user = {
  id: "user-1",
  email: "user@example.com",
  role: "authenticated",
  user_metadata: {},
};

function signal() {
  return new AbortController().signal;
}

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("the session checks' requests", () => {
  it("send the page's path in the body, never in the URL", async () => {
    let sent: { url: string; method: string; body: unknown } | null = null;
    server.use(
      http.post("*/api/auth/session/validate", async ({ request }) => {
        sent = {
          url: request.url,
          method: request.method,
          body: await request.json(),
        };
        return HttpResponse.json({ user, isValid: true });
      }),
    );
    const path = "/reset-password?token=secret-token";

    expect(await validateSession(path, signal())).toEqual({
      user,
      isValid: true,
    });
    expect(sent).toMatchObject({ method: "POST", body: { path } });
    expect(sent!.url).not.toContain("secret-token");
  });

  it.each([
    ["getCurrentUser", "current-user", () => getCurrentUser(signal())],
    ["refreshSession", "refresh", () => refreshSession(signal())],
  ])("%s returns the server's answer", async (_, route, ask) => {
    server.use(
      http.post(`*/api/auth/session/${route}`, () =>
        HttpResponse.json({ user }),
      ),
    );

    expect(await ask()).toEqual({ user });
  });

  it("can be cancelled while the server hasn't answered", async () => {
    const release = Promise.withResolvers<void>();
    let reached: Request | null = null;
    server.use(
      http.post("*/api/auth/session/current-user", async ({ request }) => {
        reached = request;
        await release.promise;
        return HttpResponse.json({ user });
      }),
    );
    const controller = new AbortController();

    try {
      const answer = getCurrentUser(controller.signal);
      await vi.waitFor(() => expect(reached).not.toBeNull());
      controller.abort();

      await expect(answer).rejects.toMatchObject({ name: "AbortError" });
      expect(reached!.signal.aborted).toBe(true);
    } finally {
      controller.abort();
      release.resolve();
    }
  });
});

describe("what doesn't count as the server's answer", () => {
  it.each([
    ["a 503", () => new HttpResponse("Service Unavailable", { status: 503 })],
    ["a 404", () => new HttpResponse("Not Found", { status: 404 })],
    ["a page that isn't JSON", () => HttpResponse.text("<html></html>")],
    ["an empty answer", () => HttpResponse.json({})],
    ["an answer with no verdict", () => HttpResponse.json({ user: null })],
  ])(
    "a validation that gets %s throws rather than say anything",
    async (_, reply) => {
      server.use(http.post("*/api/auth/session/validate", reply));

      await expect(validateSession("/library", signal())).rejects.toThrow();
    },
  );

  it("a lost connection throws", async () => {
    server.use(
      http.post("*/api/auth/session/current-user", () => HttpResponse.error()),
    );

    await expect(getCurrentUser(signal())).rejects.toThrow();
  });
});

describe("telling a tab left open across a deploy", () => {
  function answerFrom(revision: string, status = 200) {
    server.use(
      http.post("*/api/auth/session/validate", () =>
        HttpResponse.json(
          status === 200 ? { user, isValid: true } : { error: "Unknown" },
          { status, headers: { "x-revision": revision } },
        ),
      ),
    );
  }

  function skewOf(answer: Promise<unknown>) {
    return answer.then(
      () => false,
      (thrown: unknown) => isDeploymentSkew(thrown),
    );
  }

  it("treats an answer from another build as deployment skew", async () => {
    vi.stubEnv("NEXT_PUBLIC_REVISION", "0123abcd");
    answerFrom("4567ef01");

    expect(await skewOf(validateSession("/library", signal()))).toBe(true);
  });

  it("takes an answer from this tab's own build", async () => {
    vi.stubEnv("NEXT_PUBLIC_REVISION", "0123abcd");
    answerFrom("0123abcd");

    expect(await validateSession("/library", signal())).toEqual({
      user,
      isValid: true,
    });
  });

  it("takes an answer from a server that doesn't know its build", async () => {
    vi.stubEnv("NEXT_PUBLIC_REVISION", "0123abcd");
    answerFrom("");

    expect(await validateSession("/library", signal())).toEqual({
      user,
      isValid: true,
    });
  });

  // A local or self-hosted build often has no revision; it must never take
  // the server's for a newer one, or it would reload for nothing.
  it("takes the answer when this tab's own build doesn't know its revision", async () => {
    vi.stubEnv("NEXT_PUBLIC_REVISION", "");
    answerFrom("4567ef01");

    expect(await validateSession("/library", signal())).toEqual({
      user,
      isValid: true,
    });
  });

  it("treats a 404 from another build as deployment skew, not as no answer", async () => {
    vi.stubEnv("NEXT_PUBLIC_REVISION", "0123abcd");
    answerFrom("4567ef01", 404);

    expect(await skewOf(validateSession("/library", signal()))).toBe(true);
  });
});
