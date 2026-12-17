import { showPreviews } from "@/features/push/pushState";
import { registerLiveActivity, removeLiveActivity } from "@/lib/api/liveActivities";

import {
  endTaskActivities,
  endTaskActivity,
  startTaskActivity,
  watchTaskActivities,
} from "../taskActivity";

type Listener = (event: Record<string, unknown>) => void;

// Built inside the mock, since the module under test reads it on import.
jest.mock("expo", () => {
  const listeners = new Map<string, Listener>();
  const native = {
    isEnabled: jest.fn(() => true),
    start: jest.fn(async (_options: Record<string, unknown>) => "activity-1"),
    resume: jest.fn(async () => undefined),
    end: jest.fn(async (_sessionId: string) => undefined),
    endAll: jest.fn(async () => undefined),
    addListener: (event: string, listener: Listener) => {
      listeners.set(event, listener);
      return { remove: () => listeners.delete(event) };
    },
  };
  return { requireOptionalNativeModule: () => native, listeners, native };
});
jest.mock("@/lib/api/liveActivities", () => ({
  registerLiveActivity: jest.fn(async () => undefined),
  removeLiveActivity: jest.fn(async () => undefined),
}));
jest.mock("@/features/push/pushState", () => ({ showPreviews: jest.fn(() => true) }));

const { listeners: mockListeners, native: mockNative } = jest.requireMock<{
  listeners: Map<string, Listener>;
  native: {
    isEnabled: jest.Mock<boolean, []>;
    start: jest.Mock<Promise<string>, [Record<string, unknown>]>;
    end: jest.Mock<Promise<undefined>, [string]>;
    endAll: jest.Mock<Promise<undefined>, []>;
  };
}>("expo");

const TOKEN = {
  activityId: "activity-1",
  sessionId: "chat-1",
  token: "ab12",
  startedAt: 1700.5,
};

async function settle() {
  await new Promise<void>((resolve) => setImmediate(resolve));
}

async function emit(event: string, payload: Record<string, unknown>) {
  mockListeners.get(event)?.(payload);
  await settle();
}

let stopWatching: () => void;

beforeEach(() => {
  stopWatching = watchTaskActivities();
});

afterEach(() => {
  stopWatching();
  endTaskActivities();
  jest.clearAllMocks();
  jest.mocked(showPreviews).mockReturnValue(true);
});

test("puts a task started on the phone on the lock screen", async () => {
  await startTaskActivity({ sessionID: "chat-1", expertID: null, experts: undefined });

  expect(mockNative.start).toHaveBeenCalledWith(
    expect.objectContaining({
      sessionId: "chat-1",
      name: "Otto",
      link: "autogpt-app://chat/chat-1",
    }),
  );
});

test("starts nothing when Live Activities are off, and never throws", async () => {
  mockNative.isEnabled.mockReturnValueOnce(false);
  await startTaskActivity({ sessionID: "chat-1", expertID: null, experts: undefined });
  expect(mockNative.start).not.toHaveBeenCalled();

  mockNative.start.mockRejectedValueOnce(new Error("too many"));
  await expect(
    startTaskActivity({ sessionID: "chat-1", expertID: null, experts: undefined }),
  ).resolves.toBeUndefined();
});

test("hands each push token to the server once, with the previews choice", async () => {
  await emit("onPushToken", TOKEN);
  await emit("onPushToken", TOKEN);

  expect(registerLiveActivity).toHaveBeenCalledTimes(1);
  expect(registerLiveActivity).toHaveBeenCalledWith({
    activity_id: "activity-1",
    session_id: "chat-1",
    push_token: "ab12",
    show_previews: true,
    started_at: 1700.5,
  });

  jest.mocked(showPreviews).mockReturnValue(false);
  await emit("onPushToken", TOKEN);

  expect(registerLiveActivity).toHaveBeenCalledTimes(2);
  expect(registerLiveActivity).toHaveBeenLastCalledWith(
    expect.objectContaining({ show_previews: false }),
  );
});

test("sends a token again after a failed registration", async () => {
  jest.mocked(registerLiveActivity).mockRejectedValueOnce(new Error("offline"));
  await emit("onPushToken", TOKEN);
  await emit("onPushToken", TOKEN);

  expect(registerLiveActivity).toHaveBeenCalledTimes(2);
});

test("tells the server when an activity ends", async () => {
  await emit("onPushToken", TOKEN);
  await emit("onEnd", { activityId: "activity-1", sessionId: "chat-1" });

  expect(removeLiveActivity).toHaveBeenCalledWith("activity-1");
  await emit("onPushToken", TOKEN);
  expect(registerLiveActivity).toHaveBeenCalledTimes(2);
});

test("an end waits for the start it follows", async () => {
  let finishStart: (id: string) => void = () => undefined;
  mockNative.start.mockReturnValueOnce(
    new Promise<string>((resolve) => {
      finishStart = resolve;
    }),
  );

  const start = startTaskActivity({ sessionID: "chat-1", expertID: null, experts: undefined });
  const end = endTaskActivity("chat-1");
  await settle();
  expect(mockNative.end).not.toHaveBeenCalled();

  finishStart("activity-1");
  await Promise.all([start, end]);
  expect(mockNative.end).toHaveBeenCalledWith("chat-1");
});

test("sign-out ends every activity and forgets what the server had", async () => {
  await emit("onPushToken", TOKEN);

  endTaskActivities();
  await emit("onPushToken", TOKEN);

  expect(mockNative.endAll).toHaveBeenCalled();
  expect(registerLiveActivity).toHaveBeenCalledTimes(2);
});
