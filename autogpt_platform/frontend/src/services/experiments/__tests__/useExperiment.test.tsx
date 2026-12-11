import { getGetExperimentsGetExperimentAssignmentMockHandler } from "@/app/api/__generated__/endpoints/experiments/experiments.msw";
import { Experiment } from "@/app/api/__generated__/models/experiment";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { resetPostHogCaptureQueueForTests } from "@/services/analytics/posthog-capture";
import { environment } from "@/services/environment";
import {
  configureCookiebot,
  installCookiebot,
  removeCookiebot,
} from "@/tests/integrations/cookiebot";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useExperiment } from "../useExperiment";

const posthogJS = vi.hoisted(() => ({
  __loaded: true,
  capturing: true,
  // posthog-js returns the event it takes, and nothing when it drops one.
  capture: vi.fn((event: string) => ({ event })),
  is_capturing() {
    return this.capturing;
  },
}));
vi.mock("posthog-js", () => ({ default: posthogJS }));

const NO_CHARGE_COPY = Experiment.TRIAL_CHECKOUT_NO_CHARGE_COPY;

beforeEach(() => {
  signIn("user-1");
  posthogJS.capture.mockClear();
  posthogJS.capturing = true;
  sessionStorage.clear();
  vi.spyOn(environment, "isPostHogEnabled").mockReturnValue("phc_test");
});

afterEach(() => {
  resetPostHogCaptureQueueForTests();
  removeCookiebot();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  useAuthStore.setState({ user: null });
});

describe("useExperiment", () => {
  it("serves the arm the backend assigned and reports the exposure", async () => {
    serveArms(["no-charge-copy"]);

    const { result } = renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });

    expect(result.current.isResolved).toBe(false);
    await waitFor(() =>
      expect(result.current).toEqual({
        variant: "no-charge-copy",
        isResolved: true,
        isError: false,
      }),
    );
    expect(posthogJS.capture).toHaveBeenCalledWith("$feature_flag_called", {
      $feature_flag: NO_CHARGE_COPY,
      $feature_flag_response: "no-charge-copy",
    });
  });

  // On a full page load the arm can arrive before PostHog has opted in,
  // when posthog-js would drop the event.
  it("holds the exposure of a consented user until PostHog captures", async () => {
    configureCookiebot();
    installCookiebot({ statistics: true });
    posthogJS.capturing = false;
    serveArms(["no-charge-copy"]);

    const { result } = renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });
    await waitFor(() => expect(result.current.variant).toBe("no-charge-copy"));
    expect(posthogJS.capture).not.toHaveBeenCalled();

    posthogJS.capturing = true;

    await waitFor(() =>
      expect(posthogJS.capture).toHaveBeenCalledExactlyOnceWith(
        "$feature_flag_called",
        {
          $feature_flag: NO_CHARGE_COPY,
          $feature_flag_response: "no-charge-copy",
        },
        { timestamp: expect.any(Date) },
      ),
    );
  });

  it("reports the exposure once per tab, however often the page remounts", async () => {
    serveArms(["no-charge-copy", "no-charge-copy"]);

    const first = renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });
    await waitFor(() => expect(posthogJS.capture).toHaveBeenCalledTimes(1));
    first.unmount();
    const second = renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });
    await waitFor(() =>
      expect(second.result.current.variant).toBe("no-charge-copy"),
    );

    expect(posthogJS.capture).toHaveBeenCalledTimes(1);
  });

  it("reports each user's exposure, even when they share an arm", async () => {
    serveArms(["control", "control"]);

    renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });
    await waitFor(() => expect(posthogJS.capture).toHaveBeenCalledTimes(1));
    act(() => signIn("user-2"));

    await waitFor(() => expect(posthogJS.capture).toHaveBeenCalledTimes(2));
  });

  it("resolves to no arm, and reports nothing, for a user it did not enrol", async () => {
    serveArms([null]);

    const { result } = renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });

    await waitFor(() => expect(result.current.isResolved).toBe(true));
    expect(result.current.variant).toBeNull();
    expect(result.current.isError).toBe(false);
    expect(posthogJS.capture).not.toHaveBeenCalled();
  });

  it("asks nothing, and resolves to nothing, while the read is held", async () => {
    const requests = serveArms(["no-charge-copy"]);

    const { result, rerender } = renderHook(
      ({ enabled }) => useExperiment(NO_CHARGE_COPY, { enabled }),
      { wrapper: withQueryClient(), initialProps: { enabled: false } },
    );

    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(requests.count).toBe(0);
    expect(result.current).toEqual({
      variant: null,
      isResolved: false,
      isError: false,
    });

    rerender({ enabled: true });

    await waitFor(() => expect(result.current.variant).toBe("no-charge-copy"));
    expect(requests.count).toBe(1);
  });

  it("tells a read that failed from a user it did not enrol", async () => {
    server.use(
      http.get("*/api/internal/experiments/assignments/:experiment", () =>
        HttpResponse.json({ detail: "unavailable" }, { status: 500 }),
      ),
    );

    const { result } = renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });

    await waitFor(() => expect(result.current.isError).toBe(true));
    expect(result.current.variant).toBeNull();
    expect(result.current.isResolved).toBe(true);
    expect(posthogJS.capture).not.toHaveBeenCalled();
  });

  it("asks nothing for a signed-out visitor", async () => {
    const requests = serveArms(["no-charge-copy"]);
    useAuthStore.setState({ user: null, isUserLoading: false });

    const { result } = renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });

    expect(result.current).toEqual({
      variant: null,
      isResolved: true,
      isError: false,
    });
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(requests.count).toBe(0);
  });

  it("reads each signed-in user's own arm", async () => {
    const requests = serveArms(["control", "no-charge-copy"]);

    const { result } = renderHook(() => useExperiment(NO_CHARGE_COPY), {
      wrapper: withQueryClient(),
    });
    await waitFor(() => expect(result.current.variant).toBe("control"));
    act(() => signIn("user-2"));

    await waitFor(() => expect(result.current.variant).toBe("no-charge-copy"));
    expect(requests.count).toBe(2);
  });
});

function serveArms(arms: Array<string | null>) {
  const requests = { count: 0 };
  server.use(
    getGetExperimentsGetExperimentAssignmentMockHandler(() => {
      const variant = arms[requests.count++];
      return variant === null
        ? null
        : {
            experiment_key: NO_CHARGE_COPY,
            variant,
            source: "backend",
            assigned_at: new Date("2026-10-11T00:00:00Z"),
          };
    }),
  );
  return requests;
}

function signIn(userID: string) {
  useAuthStore.setState({
    user: { id: userID, email: `${userID}@example.com`, user_metadata: {} },
    isUserLoading: false,
  });
}

function withQueryClient() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return function Wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
  };
}
