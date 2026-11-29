import { act, render, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { ApiError, type WebSocketNotification } from "@/lib/autogpt-server-api";
import OnboardingProvider, { useOnboarding } from "../onboarding-provider";

// Stable across renders, like the real module-level `toast` and the memoised
// BackendAPI instance.
const { onboardingState, notificationHandlers, toast, api } = vi.hoisted(() => {
  const handlers: Array<(n: WebSocketNotification) => void> = [];
  return {
    onboardingState: {
      completedSteps: ["WELCOME"] as string[],
      walletShown: false,
    },
    notificationHandlers: handlers,
    toast: () => {},
    api: {
      onWebSocketMessage: (
        _type: string,
        handler: (n: WebSocketNotification) => void,
      ) => {
        handlers.push(handler);
        return () => {};
      },
      connectWebSocket: () => {},
    },
  };
});

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast }),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), refresh: vi.fn() }),
  usePathname: () => "/marketplace",
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isLoggedIn: true, isUserLoading: false }),
}));

vi.mock("@/lib/autogpt-server-api/context", () => ({
  useBackendAPI: () => api,
}));

vi.mock("@/hooks/useOnboardingTimezoneDetection", () => ({
  useOnboardingTimezoneDetection: () => undefined,
}));

const getOnboardingState = vi.fn(() =>
  // A fresh object every call, as each response is.
  Promise.resolve({ status: 200, data: structuredClone(onboardingState) }),
);
vi.mock("@/app/api/__generated__/endpoints/onboarding/onboarding", () => ({
  getV1CheckIfOnboardingIsCompleted: () =>
    Promise.resolve({ status: 200, data: { is_completed: true } }),
  getV1OnboardingState: () => getOnboardingState(),
  patchV1UpdateOnboardingState: () => Promise.resolve({ status: 200 }),
  postV1CompleteOnboardingStep: () => Promise.resolve({ status: 200 }),
}));

const contextValues: Array<ReturnType<typeof useOnboarding>> = [];
function Consumer() {
  contextValues.push(useOnboarding());
  return null;
}
const consumer = <Consumer />;

async function mountLoaded() {
  const view = render(<OnboardingProvider>{consumer}</OnboardingProvider>);
  await waitFor(() =>
    expect(contextValues[contextValues.length - 1]?.state).not.toBeNull(),
  );
  return view;
}

async function pushOnboardingNotification() {
  const calls = getOnboardingState.mock.calls.length;
  await act(async () => {
    notificationHandlers[notificationHandlers.length - 1]({
      type: "onboarding",
    } as WebSocketNotification);
  });
  await waitFor(() =>
    expect(getOnboardingState.mock.calls.length).toBe(calls + 1),
  );
  await act(async () => undefined);
}

beforeEach(() => {
  contextValues.length = 0;
  notificationHandlers.length = 0;
  // Also drops a one-off failure a failed test left unused.
  getOnboardingState.mockReset();
  onboardingState.completedSteps = ["WELCOME"];
});

describe("OnboardingProvider context identity", () => {
  test("keeps the context value across a provider re-render with unchanged state", async () => {
    const view = await mountLoaded();
    const value = contextValues[contextValues.length - 1];
    const renders = contextValues.length;

    view.rerender(<OnboardingProvider>{consumer}</OnboardingProvider>);

    expect(contextValues.length).toBe(renders);
    expect(contextValues[contextValues.length - 1]).toBe(value);
  });

  test("an onboarding notification with identical data does not re-render consumers", async () => {
    await mountLoaded();
    const renders = contextValues.length;

    await pushOnboardingNotification();

    expect(contextValues.length).toBe(renders);
  });

  test("an onboarding notification with new data still reaches consumers", async () => {
    await mountLoaded();
    onboardingState.completedSteps = ["WELCOME", "MARKETPLACE_VISIT"];

    await pushOnboardingNotification();

    expect(
      contextValues[contextValues.length - 1].state?.completedSteps,
    ).toEqual(["WELCOME", "MARKETPLACE_VISIT"]);
  });
});

// Every open page re-reads onboarding on a notification, so a user who leaves
// the page mid-read cuts it off. The browser's console.warn and console.error
// both become Sentry events.
describe("OnboardingProvider refresh after an onboarding notification", () => {
  afterEach(() => vi.restoreAllMocks());

  test.each([
    ["a dropped connection", new TypeError("Failed to fetch")],
    ["an abort", new DOMException("The user aborted a request.", "AbortError")],
  ])(
    "a read cut off by %s, as when the user leaves the page, logs nothing",
    async (_, error) => {
      await mountLoaded();
      const consoleError = vi
        .spyOn(console, "error")
        .mockImplementation(() => {});
      const consoleWarn = vi
        .spyOn(console, "warn")
        .mockImplementation(() => {});
      getOnboardingState.mockRejectedValueOnce(error);

      await pushOnboardingNotification();

      expect(consoleError).not.toHaveBeenCalled();
      expect(consoleWarn).not.toHaveBeenCalled();
    },
  );

  test("still reports a read the server fails", async () => {
    await mountLoaded();
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});
    const error = new ApiError("Internal Server Error", 500, {});
    getOnboardingState.mockRejectedValueOnce(error);

    await pushOnboardingNotification();

    expect(consoleError).toHaveBeenCalledWith(
      "Failed to refresh onboarding after notification:",
      error,
    );
  });
});
