import { showPreviews } from "@/features/push/pushState";
import { getSession } from "@/lib/api/chat";
import { registerLiveActivity, removeLiveActivity } from "@/lib/api/liveActivities";
import { listChatReviews, type PendingReview } from "@/lib/api/reviews";

import {
  endSeenTaskActivity,
  endTaskActivities,
  endTaskActivity,
  resumeTaskActivities,
  startTaskActivity,
  watchTaskActivities,
} from "../taskActivity";

type Listener = (event: Record<string, unknown>) => void;

// Built inside the mock, since the module under test reads it on import.
jest.mock("expo", () => {
  const listeners = new Map<string, Listener>();
  const native = {
    isEnabled: jest.fn(() => true),
    isRunning: jest.fn((_sessionId: string) => true),
    generation: jest.fn(() => 7),
    invalidate: jest.fn(),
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
jest.mock("@/lib/api/reviews", () => ({ listChatReviews: jest.fn(async () => []) }));
jest.mock("@/lib/api/chat", () => ({ getSession: jest.fn(async () => ({ metadata: {} })) }));

const { listeners: mockListeners, native: mockNative } = jest.requireMock<{
  listeners: Map<string, Listener>;
  native: {
    isEnabled: jest.Mock<boolean, []>;
    isRunning: jest.Mock<boolean, [string]>;
    invalidate: jest.Mock<void, []>;
    start: jest.Mock<Promise<string>, [Record<string, unknown>]>;
    resume: jest.Mock<Promise<undefined>, []>;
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
let clock: jest.SpyInstance<number, []>;

beforeEach(() => {
  // The phone's clock reads 4.5 s after the activity started.
  clock = jest.spyOn(Date, "now").mockReturnValue(1705_000);
  stopWatching = watchTaskActivities();
});

afterEach(() => {
  stopWatching();
  endTaskActivities();
  jest.clearAllMocks();
  clock.mockRestore();
  jest.mocked(showPreviews).mockReturnValue(true);
});

test("puts a task started on the phone on the lock screen", async () => {
  await startTaskActivity({ sessionID: "chat-1", expertID: null, experts: undefined });

  expect(mockNative.start).toHaveBeenCalledWith(
    expect.objectContaining({
      sessionId: "chat-1",
      name: "Otto",
      link: "autogpt-app://chat/chat-1",
      // As read when the start was asked for, so a later sign-out refuses it.
      generation: 7,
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
    started_seconds_ago: 4.5,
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
  // A token for an activity that ended is never registered again.
  await emit("onPushToken", TOKEN);
  expect(registerLiveActivity).toHaveBeenCalledTimes(1);
});

test("an activity ended mid-registration is removed after it", async () => {
  const order: string[] = [];
  let finishRegistration: () => void = () => undefined;
  jest.mocked(registerLiveActivity).mockImplementationOnce(
    () =>
      new Promise<undefined>((resolve) => {
        finishRegistration = () => {
          order.push("register");
          resolve(undefined);
        };
      }),
  );
  jest.mocked(removeLiveActivity).mockImplementationOnce(async () => {
    order.push("remove");
    return undefined;
  });

  await emit("onPushToken", TOKEN);
  await emit("onEnd", { activityId: "activity-1", sessionId: "chat-1" });
  expect(removeLiveActivity).not.toHaveBeenCalled();
  finishRegistration();
  await settle();

  expect(order).toEqual(["register", "remove"]);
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

  expect(mockNative.invalidate).toHaveBeenCalled();
  expect(mockNative.endAll).toHaveBeenCalled();
  expect(registerLiveActivity).toHaveBeenCalledTimes(2);
});

test("going back to an earlier previews choice reaches the server too", async () => {
  for (const previews of [false, true, false]) {
    jest.mocked(showPreviews).mockReturnValue(previews);
    await emit("onPushToken", TOKEN);
  }

  expect(jest.mocked(registerLiveActivity).mock.calls.map(([body]) => body.show_previews)).toEqual(
    [false, true, false],
  );
});

test("an older registration never lands after a newer one", async () => {
  let finishFirst: () => void = () => undefined;
  jest.mocked(registerLiveActivity).mockReturnValueOnce(
    new Promise<undefined>((resolve) => {
      finishFirst = () => resolve(undefined);
    }),
  );
  await emit("onPushToken", TOKEN);
  jest.mocked(showPreviews).mockReturnValue(false);
  await emit("onPushToken", TOKEN);

  // The second waits for the first.
  expect(registerLiveActivity).toHaveBeenCalledTimes(1);
  finishFirst();
  await settle();

  expect(registerLiveActivity).toHaveBeenCalledTimes(2);
  expect(registerLiveActivity).toHaveBeenLastCalledWith(
    expect.objectContaining({ show_previews: false }),
  );
});

test("coming back to the app sends every token again", async () => {
  await emit("onPushToken", TOKEN);

  resumeTaskActivities();
  await emit("onPushToken", TOKEN);

  expect(mockNative.resume).toHaveBeenCalled();
  expect(registerLiveActivity).toHaveBeenCalledTimes(2);
});

const WAITING_REVIEW: PendingReview = {
  node_exec_id: "exec-1",
  graph_exec_id: null,
  session_id: "chat-1",
  payload: {},
  status: "WAITING",
  created_at: "2026-12-17T10:00:00Z",
};

test("a reply seen in the app ends its task", async () => {
  await endSeenTaskActivity("chat-1");

  expect(getSession).toHaveBeenCalledWith("chat-1", { limit: 1 });
  expect(mockNative.end).toHaveBeenCalledWith("chat-1");
});

test("a reply seen in a chat with no task asks the server nothing", async () => {
  mockNative.isRunning.mockReturnValueOnce(false);

  await endSeenTaskActivity("chat-1");

  expect(listChatReviews).not.toHaveBeenCalled();
  expect(getSession).not.toHaveBeenCalled();
  expect(mockNative.end).not.toHaveBeenCalled();
});

test.each([
  ["an approval waits", () => jest.mocked(listChatReviews).mockResolvedValueOnce([WAITING_REVIEW])],
  [
    "a question waits",
    () =>
      jest
        .mocked(getSession)
        .mockResolvedValueOnce({ metadata: { pending_question: { text: "Which inbox?" } } } as never),
  ],
  ["the chat can't be read", () => jest.mocked(getSession).mockRejectedValueOnce(new Error("offline"))],
])("a seen reply keeps Needs you when %s", async (_case, arrange) => {
  arrange();

  await endSeenTaskActivity("chat-1");

  expect(mockNative.end).not.toHaveBeenCalled();
});

test("a seen reply's check never ends the chat's next task", async () => {
  let answer: (reviews: PendingReview[]) => void = () => undefined;
  jest.mocked(listChatReviews).mockReturnValueOnce(
    new Promise<PendingReview[]>((resolve) => {
      answer = resolve;
    }),
  );

  const check = endSeenTaskActivity("chat-1");
  await settle();
  // The person sends the next task before the server answers.
  await startTaskActivity({ sessionID: "chat-1", expertID: null, experts: undefined });
  answer([]);
  await check;

  expect(mockNative.end).not.toHaveBeenCalled();
});

test("an end waiting on a start leaves a task started meanwhile", async () => {
  let finishStart: (id: string) => void = () => undefined;
  mockNative.start.mockReturnValueOnce(
    new Promise<string>((resolve) => {
      finishStart = resolve;
    }),
  );
  const first = startTaskActivity({ sessionID: "chat-1", expertID: null, experts: undefined });
  const end = endTaskActivity("chat-1");
  await settle();

  const second = startTaskActivity({ sessionID: "chat-1", expertID: null, experts: undefined });
  finishStart("activity-1");
  await Promise.all([first, second, end]);

  expect(mockNative.end).not.toHaveBeenCalled();
});
