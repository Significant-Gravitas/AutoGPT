import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { act, render, waitFor } from "@testing-library/react";
import OnboardingProvider from "../onboarding-provider";

// Stable across renders like the real router and BackendAPI instance, so an
// effect re-runs only when its real inputs change.
const { routerReplace, router, api } = vi.hoisted(() => {
  const replace = vi.fn();
  return {
    routerReplace: replace,
    router: { replace, push: () => {}, refresh: () => {} },
    api: { onWebSocketMessage: () => () => {}, connectWebSocket: () => {} },
  };
});
const toast = vi.hoisted(() => vi.fn());
let completionError: Error | null = null;

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast }),
}));
let mockPathname = "/signup";

vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => mockPathname,
  useSearchParams: () => new URLSearchParams(window.location.search),
}));

let mockIsLoggedIn = true;
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    isLoggedIn: mockIsLoggedIn,
    isUserLoading: false,
    user: mockIsLoggedIn ? { id: "test-user", email: "u@example.com" } : null,
  }),
}));

vi.mock("@/lib/autogpt-server-api/context", () => ({
  useBackendAPI: () => api,
}));

vi.mock("@/hooks/useOnboardingTimezoneDetection", () => ({
  useOnboardingTimezoneDetection: () => undefined,
}));

let mockIsCompleted = false;
const completedCallCount = { value: 0 };
const stateCallCount = { value: 0 };
vi.mock("@/app/api/__generated__/endpoints/onboarding/onboarding", () => ({
  getV1CheckIfOnboardingIsCompleted: () => {
    completedCallCount.value += 1;
    if (completionError) {
      const error = completionError;
      completionError = null;
      return Promise.reject(error);
    }
    return Promise.resolve({
      status: 200,
      data: { is_completed: mockIsCompleted },
    });
  },
  getV1OnboardingState: () => {
    stateCallCount.value += 1;
    return Promise.resolve({ status: 200, data: { completedSteps: [] } });
  },
  patchV1UpdateOnboardingState: () => Promise.resolve({ status: 200 }),
  postV1CompleteOnboardingStep: () => Promise.resolve({ status: 200 }),
}));

describe("OnboardingProvider routing — logged-in user", () => {
  afterEach(() => vi.restoreAllMocks());

  beforeEach(() => {
    routerReplace.mockClear();
    toast.mockClear();
    completionError = null;
    window.history.replaceState(null, "", "/");
    mockPathname = "/signup";
    mockIsLoggedIn = true;
    mockIsCompleted = false;
    completedCallCount.value = 0;
    stateCallCount.value = 0;
  });

  test("silences cancellation and retries initialization after navigation", async () => {
    mockPathname = "/onboarding";
    completionError = new DOMException("Navigation cancelled", "AbortError");
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});
    const { rerender } = render(
      <OnboardingProvider>
        <div />
      </OnboardingProvider>,
    );
    await act(async () => {});

    expect(completedCallCount.value).toBe(1);
    expect(toast).not.toHaveBeenCalled();
    expect(consoleError).not.toHaveBeenCalled();

    mockPathname = "/marketplace";
    rerender(
      <OnboardingProvider>
        <div />
      </OnboardingProvider>,
    );
    await waitFor(() => expect(completedCallCount.value).toBe(2));
    expect(routerReplace).toHaveBeenCalledWith("/onboarding");
    consoleError.mockRestore();
  });

  test("retries a dropped request without alarming the user", async () => {
    mockPathname = "/marketplace";
    completionError = new TypeError("Failed to fetch");
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});
    render(
      <OnboardingProvider>
        <div />
      </OnboardingProvider>,
    );

    await waitFor(() => expect(completedCallCount.value).toBe(2), {
      timeout: 3000,
    });
    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/onboarding"),
    );
    expect(toast).not.toHaveBeenCalled();
    expect(consoleError).not.toHaveBeenCalled();
  });

  test("still reports a genuine initialization failure", async () => {
    mockPathname = "/onboarding";
    const error = new Error("Connection failed");
    completionError = error;
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});
    render(
      <OnboardingProvider>
        <div />
      </OnboardingProvider>,
    );
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith({
        title: "Failed to initialize onboarding",
        variant: "destructive",
      }),
    );
    expect(consoleError).toHaveBeenCalledWith(
      "Failed to initialize onboarding:",
      error,
    );
    consoleError.mockRestore();
  });

  test("incomplete user on /signup is redirected to /onboarding", async () => {
    mockPathname = "/signup";
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/onboarding"),
    );
  });

  test("completed user on /signup is redirected to /home", async () => {
    mockPathname = "/signup";
    mockIsCompleted = true;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
  });

  test("completed user on /login is redirected to /home", async () => {
    mockPathname = "/login";
    mockIsCompleted = true;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
  });

  test("a safe ?next= deep link defers to the auth page — no redirect from provider", async () => {
    mockPathname = "/login";
    // The provider reads `next` off the committed URL, not useSearchParams.
    window.history.replaceState(null, "", "/login?next=%2Flibrary");
    mockIsCompleted = true;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    // Wait long enough for any pending async redirect to land
    await new Promise((r) => setTimeout(r, 30));
    expect(routerReplace).not.toHaveBeenCalled();
    // The completion check should also be skipped — we never hit the API.
    expect(completedCallCount.value).toBe(0);
  });

  test("dropping ?next= on the same auth page re-runs the redirect", async () => {
    mockPathname = "/login";
    window.history.replaceState(null, "", "/login?next=%2Flibrary");
    mockIsCompleted = true;
    const { rerender } = render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );
    await new Promise((r) => setTimeout(r, 30));
    expect(routerReplace).not.toHaveBeenCalled();

    window.history.replaceState(null, "", "/login");
    rerender(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
  });

  test("an unsafe ?next= value is treated as no deep link and the provider routes normally", async () => {
    // `sanitizeAuthNext` drops absolute URLs as null. Without the alignment
    // fix, OnboardingProvider would defer (assuming the auth page handles it)
    // while the auth page silently drops the value — deadlocking the user.
    mockPathname = "/signup";
    window.history.replaceState(
      null,
      "",
      `/signup?next=${encodeURIComponent("https://phishing.site")}`,
    );
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/onboarding"),
    );
  });

  // SECRT-3384: `?next=/home` is only the default landing. The auth pages
  // drop it, so the provider must route the user itself instead of waiting on
  // a deep-link redirect that never comes.
  test.each(["/signup", "/login"])(
    "incomplete user on %s?next=/home is redirected to /onboarding, not left waiting",
    async (path) => {
      mockPathname = path;
      window.history.replaceState(null, "", `${path}?next=%2Fhome`);
      mockIsCompleted = false;

      render(
        <OnboardingProvider>
          <div data-testid="child" />
        </OnboardingProvider>,
      );

      await waitFor(() =>
        expect(routerReplace).toHaveBeenCalledWith("/onboarding"),
      );
      expect(routerReplace).not.toHaveBeenCalledWith("/home");
    },
  );

  test.each([
    [false, "/signup", "/onboarding?utm_source=newsletter"],
    [true, "/login", "/home?utm_source=newsletter"],
  ])(
    "leaving an auth page keeps a campaign link's tracking params (completed: %s, %s)",
    async (isCompleted, path, expected) => {
      mockPathname = path;
      window.history.replaceState(
        null,
        "",
        `${path}?next=${encodeURIComponent("/home?utm_source=newsletter")}`,
      );
      mockIsCompleted = isCompleted;

      render(
        <OnboardingProvider>
          <div data-testid="child" />
        </OnboardingProvider>,
      );

      await waitFor(() => expect(routerReplace).toHaveBeenCalledWith(expected));
    },
  );

  test("completed user on /login?next=/copilot is redirected to /home", async () => {
    mockPathname = "/login";
    window.history.replaceState(null, "", "/login?next=%2Fcopilot");
    mockIsCompleted = true;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/home"));
  });

  test("incomplete user on /reset-password stays put (recovery session must set password first)", async () => {
    // A Supabase recovery link signs the user in and lands them on
    // /reset-password. Bouncing them to /onboarding would skip the password
    // change entirely, turning the reset link into a one-time sign-in link.
    mockPathname = "/reset-password";
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await new Promise((r) => setTimeout(r, 30));
    expect(routerReplace).not.toHaveBeenCalled();
    expect(completedCallCount.value).toBe(0);
  });

  test.each([
    "/link/abc123",
    "/link/slack/installed",
    // Someone who signs up from an invitation's link comes back here to
    // accept it; onboarding comes after.
    "/org/invite/3b2f8f0e-6a1d-4b7e-9c61-2f0e8a7d5c11",
  ])(
    "incomplete user on %s stays put (link token must not be lost to onboarding)",
    async (path) => {
      mockPathname = path;
      mockIsCompleted = false;

      render(
        <OnboardingProvider>
          <div data-testid="child" />
        </OnboardingProvider>,
      );

      await new Promise((r) => setTimeout(r, 30));
      expect(routerReplace).not.toHaveBeenCalled();
      expect(completedCallCount.value).toBe(0);
    },
  );

  test("leaving /link/<token> for another page still redirects to /onboarding", async () => {
    mockPathname = "/link/abc123";
    mockIsCompleted = false;
    const { rerender } = render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );
    await new Promise((r) => setTimeout(r, 30));
    expect(routerReplace).not.toHaveBeenCalled();

    mockPathname = "/home";
    rerender(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/onboarding"),
    );
  });

  // SECRT-3983: the app that opened its approval page is waiting on the
  // answer, a program on a computer for five minutes, and the wizard never
  // comes back to the page.
  test("incomplete user on an app's approval page stays put (the app is waiting on the answer)", async () => {
    mockPathname = "/auth/authorize";
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await new Promise((r) => setTimeout(r, 30));
    expect(routerReplace).not.toHaveBeenCalled();
    expect(completedCallCount.value).toBe(0);
  });

  test("a page whose address only begins like the approval page's is redirected as any other", async () => {
    mockPathname = "/auth/authorize-elsewhere";
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/onboarding"),
    );
  });

  test("a page under the approval page's address stays put with it", async () => {
    mockPathname = "/auth/authorize/consent";
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await new Promise((r) => setTimeout(r, 30));
    expect(routerReplace).not.toHaveBeenCalled();
    expect(completedCallCount.value).toBe(0);
  });

  test("leaving the approval page for another page still redirects to /onboarding", async () => {
    mockPathname = "/auth/authorize";
    mockIsCompleted = false;
    const { rerender } = render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );
    await new Promise((r) => setTimeout(r, 30));
    expect(routerReplace).not.toHaveBeenCalled();

    mockPathname = "/home";
    rerender(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/onboarding"),
    );
  });

  // Pages that share the folder, such as a connection's own callback, are not
  // an app waiting on an answer.
  test("incomplete user on another /auth page is still redirected to /onboarding", async () => {
    mockPathname = "/auth/integrations/setup-wizard";
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() =>
      expect(routerReplace).toHaveBeenCalledWith("/onboarding"),
    );
  });

  test("incomplete user already on /onboarding stays put", async () => {
    mockPathname = "/onboarding";
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    // Give async work time to resolve, then assert no redirect.
    await new Promise((r) => setTimeout(r, 30));
    expect(routerReplace).not.toHaveBeenCalled();
  });

  test("leaves an unfinished user's state to the wizard instead of reading it again", async () => {
    mockPathname = "/onboarding";
    mockIsCompleted = false;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );

    await waitFor(() => expect(completedCallCount.value).toBe(1));
    await new Promise((r) => setTimeout(r, 30));
    expect(stateCallCount.value).toBe(0);
  });

  test("still reads the state of a finished user outside the wizard", async () => {
    mockPathname = "/home";
    mockIsCompleted = true;

    render(
      <OnboardingProvider>
        <div data-testid="child" />
      </OnboardingProvider>,
    );
    await waitFor(() => expect(stateCallCount.value).toBe(1));
  });
});
