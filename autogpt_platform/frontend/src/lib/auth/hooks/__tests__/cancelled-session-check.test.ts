import type BackendAPI from "@/lib/autogpt-server-api/client";
import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";
import type { AppRouterInstance } from "next/dist/shared/lib/app-router-context.shared-runtime";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { User } from "../../types";

// The store, its helpers and the session checks' requests all run as shipped;
// only the server's answers are faked (#17028).
vi.mock("@/lib/react-query/queryClient", () => ({
  getQueryClient: () => ({ clear: vi.fn(), invalidateQueries: vi.fn() }),
}));
vi.mock("@/services/analytics/reset-identity", () => ({
  resetAnalyticsIdentity: vi.fn(),
}));
const toast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  toast,
}));

import { SESSION_CHECK_DEADLINE_MS } from "../session-check-deadline";
import { useAuthStore } from "../useAuthStore";

const member = {
  id: "user-1",
  email: "member@example.com",
  role: "authenticated",
  user_metadata: {},
} as User;
const signedIn = { user: member, isValid: true };
const signedOut = {
  user: null,
  isValid: false,
  redirectPath: "/login?next=%2Flibrary",
};

const releaseHeldAnswers: Array<() => void> = [];

// Answers every request to one check, except the first, which the server
// takes and never answers.
function answerAllButTheFirst(check: string, answer: object) {
  const neverAnswered = Promise.withResolvers<void>();
  const requests: Request[] = [];
  server.use(
    http.post(`*/api/auth/session/${check}`, async ({ request }) => {
      requests.push(request);
      if (requests.length === 1) await neverAnswered.promise;
      return HttpResponse.json(answer);
    }),
  );
  releaseHeldAnswers.push(neverAnswered.resolve);
  return requests;
}

function makeRouter() {
  return {
    push: vi.fn(),
    replace: vi.fn(),
    refresh: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    prefetch: vi.fn(),
  } as unknown as AppRouterInstance;
}

function startUp(router = makeRouter()) {
  return useAuthStore.getState().initialize({
    api: { disconnectWebSocket: vi.fn() } as unknown as BackendAPI,
    router,
    path: "/library",
  });
}

async function signInAt(router: AppRouterInstance) {
  useAuthStore.setState({ user: member, hasLoadedUser: true });
  await startUp(router);
}

function validate() {
  return useAuthStore.getState().validateSession({ force: true });
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  vi.spyOn(console, "warn").mockImplementation(() => undefined);
});

afterEach(() => {
  releaseHeldAnswers.splice(0).forEach((release) => release());
  useAuthStore.getState().cleanup();
  useAuthStore.setState({
    user: null,
    hasLoadedUser: false,
    isUserLoading: true,
    isValidating: false,
    lastValidation: 0,
    routerRef: null,
    apiRef: null,
    currentPath: "",
    initializationPromise: null,
    sessionEpoch: useAuthStore.getState().sessionEpoch + 1,
  });
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

describe("a session check the server takes and never answers", () => {
  it("is cancelled at its deadline, and the next check goes straight out", async () => {
    const router = makeRouter();
    await signInAt(router);
    const requests = answerAllButTheFirst("validate", signedIn);

    void validate();
    await vi.advanceTimersByTimeAsync(0);
    expect(requests).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(SESSION_CHECK_DEADLINE_MS);

    expect(requests[0].signal.aborted).toBe(true);
    document.dispatchEvent(new Event("visibilitychange"));
    // Answered while the first request is still the server's to answer.
    await vi.waitFor(() =>
      expect(useAuthStore.getState().isValidating).toBe(false),
    );
    expect(requests).toHaveLength(2);
    expect(requests[1].signal.aborted).toBe(false);
    expect(useAuthStore.getState().user).toBe(member);
    expect(router.push).not.toHaveBeenCalled();
  });

  it("lets start-up ask again at once: the lookup is cancelled and the fallback answers", async () => {
    const lookups = answerAllButTheFirst("current-user", { user: member });
    const fallbacks: Request[] = [];
    server.use(
      http.post("*/api/auth/session/validate", ({ request }) => {
        fallbacks.push(request);
        return HttpResponse.json(signedIn);
      }),
    );

    const started = startUp();
    await vi.advanceTimersByTimeAsync(SESSION_CHECK_DEADLINE_MS - 1);
    expect(useAuthStore.getState().isUserLoading).toBe(true);
    expect(fallbacks).toHaveLength(0);

    await vi.advanceTimersByTimeAsync(1);
    // Start-up is over as soon as the fallback answers, with no second
    // deadline to wait out.
    await started;

    expect(lookups[0].signal.aborted).toBe(true);
    expect(fallbacks).toHaveLength(1);
    expect(useAuthStore.getState()).toMatchObject({
      user: member,
      isUserLoading: false,
      isValidating: false,
    });
  });
});

describe("an answer the store can't trust", () => {
  // A rollback to a build without the route: its 404 says nothing about the
  // session. The tab moves to the build the server runs the way the
  // live-updates connection moves it: a hidden tab reloads, and one the user
  // is looking at is asked to refresh.
  it.each([
    { tab: "hidden", reloads: 1, asks: 0 },
    { tab: "visible", reloads: 0, asks: 1 },
  ] as const)(
    "from a server without the check moves a $tab tab to the new build once, quietly",
    async ({ tab, reloads, asks }) => {
      toast.mockClear();
      vi.spyOn(document, "visibilityState", "get").mockReturnValue(tab);
      const reload = vi.fn();
      const nativeReload = Object.getOwnPropertyDescriptor(
        window.location,
        "reload",
      );
      Object.defineProperty(window.location, "reload", {
        configurable: true,
        value: reload,
      });
      const warn = vi
        .spyOn(console, "warn")
        .mockImplementation(() => undefined);
      const router = makeRouter();
      await signInAt(router);
      server.use(
        http.post("*/api/auth/session/validate", () =>
          HttpResponse.json({ error: "Not found" }, { status: 404 }),
        ),
      );

      try {
        await validate();
        // A second check meets the same deploy and changes nothing.
        await vi.advanceTimersByTimeAsync(1_000);
        await validate();

        expect(reload).toHaveBeenCalledTimes(reloads);
        expect(toast).toHaveBeenCalledTimes(asks);
        expect(useAuthStore.getState().user).toBe(member);
        expect(router.push).not.toHaveBeenCalled();
        expect(warn).not.toHaveBeenCalled();
      } finally {
        if (nativeReload) {
          Object.defineProperty(window.location, "reload", nativeReload);
        }
        sessionStorage.clear();
      }
    },
  );

  it("that isn't the auth backend's keeps the user signed in and retries", async () => {
    const router = makeRouter();
    await signInAt(router);
    let asked = 0;
    server.use(
      http.post("*/api/auth/session/validate", () => {
        asked += 1;
        return asked === 1
          ? HttpResponse.json({})
          : HttpResponse.json(signedIn);
      }),
    );

    await validate();

    expect(useAuthStore.getState().user).toBe(member);
    expect(router.push).not.toHaveBeenCalled();
    expect(useAuthStore.getState().retryTimer).not.toBeNull();
    await vi.advanceTimersByTimeAsync(1_000);
    await vi.waitFor(() => expect(asked).toBe(2));
    expect(useAuthStore.getState().user).toBe(member);
  });
});

describe("a sign-in", () => {
  it("cancels a check in flight, whose late answer then changes nothing", async () => {
    const router = makeRouter();
    await signInAt(router);
    // The check was sent with the session from before the sign-in.
    const answerLate = Promise.withResolvers<void>();
    const requests: Request[] = [];
    server.use(
      http.post("*/api/auth/session/validate", async ({ request }) => {
        requests.push(request);
        await answerLate.promise;
        return HttpResponse.json(signedOut);
      }),
    );
    releaseHeldAnswers.push(answerLate.resolve);

    void validate();
    await vi.advanceTimersByTimeAsync(0);
    expect(requests).toHaveLength(1);
    await useAuthStore.getState().runSignIn(async () => undefined);

    // Aborted, so the browser drops its response, cookies included.
    expect(requests[0].signal.aborted).toBe(true);
    answerLate.resolve();
    await vi.advanceTimersByTimeAsync(0);
    expect(useAuthStore.getState().user).toBe(member);
    expect(router.push).not.toHaveBeenCalled();
  });

  it("starts no check until the sign-in has answered", async () => {
    await signInAt(makeRouter());
    const requests: Request[] = [];
    server.use(
      http.post("*/api/auth/session/validate", ({ request }) => {
        requests.push(request);
        return HttpResponse.json(signedIn);
      }),
    );
    const signInAnswers = Promise.withResolvers<void>();

    const signingIn = useAuthStore
      .getState()
      .runSignIn(() => signInAnswers.promise);
    document.dispatchEvent(new Event("visibilitychange"));
    await vi.advanceTimersByTimeAsync(0);
    expect(requests).toHaveLength(0);

    signInAnswers.resolve();
    await signingIn;
    document.dispatchEvent(new Event("visibilitychange"));
    await vi.waitFor(() => expect(requests).toHaveLength(1));
  });
});
