import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, render, waitFor } from "@testing-library/react-native";

import { getPlatformConfig } from "@/lib/api/billing";
import { registerLiveActivity } from "@/lib/api/liveActivities";

import { TaskActivityGate } from "../TaskActivityGate";
import { endTaskActivities } from "../taskActivity";

type Listener = (event: Record<string, unknown>) => void;

// Built inside the mock, since the module under test reads it on import.
jest.mock("expo", () => {
  const listeners = new Map<string, Listener>();
  const native = {
    isEnabled: () => true,
    generation: () => 0,
    invalidate: () => undefined,
    start: async () => "activity-1",
    resume: jest.fn(async () => undefined),
    end: async () => undefined,
    endAll: async () => undefined,
    addListener: (event: string, listener: Listener) => {
      listeners.set(event, listener);
      return { remove: () => listeners.delete(event) };
    },
  };
  return { requireOptionalNativeModule: () => native, listeners, native };
});
jest.mock("@/lib/api/billing", () => ({ getPlatformConfig: jest.fn() }));
jest.mock("@/lib/api/liveActivities", () => ({
  registerLiveActivity: jest.fn(async () => undefined),
  removeLiveActivity: jest.fn(async () => undefined),
}));
jest.mock("@/features/push/pushState", () => ({ showPreviews: () => true }));
jest.mock("@/lib/api/chat", () => ({ getSession: jest.fn() }));
jest.mock("@/lib/api/reviews", () => ({ listChatReviews: jest.fn() }));

const { listeners, native } = jest.requireMock<{
  listeners: Map<string, Listener>;
  native: { resume: jest.Mock };
}>("expo");

const TOKEN = { activityId: "activity-1", sessionId: "chat-1", token: "ab12", startedAt: 1700 };

async function renderGate() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  await render(
    <QueryClientProvider client={client}>
      <TaskActivityGate />
    </QueryClientProvider>,
  );
}

async function sendToken() {
  await act(async () => {
    listeners.get("onPushToken")?.(TOKEN);
  });
}

afterEach(async () => {
  await cleanup();
  endTaskActivities();
  listeners.clear();
  jest.clearAllMocks();
});

test("hands push tokens to the server when it takes them", async () => {
  jest.mocked(getPlatformConfig).mockResolvedValue({
    payment_enabled: false,
    live_activities_enabled: true,
  });
  await renderGate();

  await waitFor(() => expect(native.resume).toHaveBeenCalled());
  await sendToken();

  expect(registerLiveActivity).toHaveBeenCalledWith(
    expect.objectContaining({ activity_id: "activity-1", push_token: "ab12" }),
  );
});

test.each([
  ["the server has no APNs key", async () => ({ payment_enabled: false, live_activities_enabled: false })],
  ["the server predates the switch", async () => ({ payment_enabled: false })],
  [
    "the request fails",
    async () => {
      throw new Error("offline");
    },
  ],
])("registers nothing when %s", async (_case, answer) => {
  jest.mocked(getPlatformConfig).mockImplementation(answer);
  await renderGate();

  await waitFor(() => expect(getPlatformConfig).toHaveBeenCalled());
  await sendToken();

  expect(listeners.has("onPushToken")).toBe(false);
  expect(native.resume).not.toHaveBeenCalled();
  expect(registerLiveActivity).not.toHaveBeenCalled();
});
