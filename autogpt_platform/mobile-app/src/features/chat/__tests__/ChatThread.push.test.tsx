import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";
import type { UIMessage } from "ai";
import { AppState } from "react-native";

import { hasAskedForPush, isPushOff } from "@/features/push/pushState";
import { pushStatus } from "@/features/push/registerForPush";
import { liveActivityKeys } from "@/features/taskActivity/liveActivitySwitch";
import { endTaskActivity, startTaskActivity } from "@/features/taskActivity/taskActivity";
import { getSession, type SessionDetail } from "@/lib/api/chat";
import { queryClient } from "@/lib/session";

import { ChatThread } from "../components/ChatThread";
import { setPendingFirstMessage } from "../pendingFirstMessage";

const SESSION = "0b6f3c1e-5d2a-4c8b-9f1e-2a3b4c5d6e7f";
const PRIMER = "Know when your team needs you";

// The SDK's chat, cut down to what the thread reads: a send lands the
// message at once, and the stream never starts, or fails with the error a
// test sets.
let mockSendError: Error | null = null;
jest.mock("@ai-sdk/react", () => {
  class Chat {
    messages: UIMessage[];
    status = "ready";
    error: Error | undefined = undefined;
    onError: (error: Error) => void;
    constructor({
      messages,
      onError,
    }: {
      messages: UIMessage[];
      onError: (error: Error) => void;
    }) {
      this.messages = messages;
      this.onError = onError;
    }
    async sendMessage({ text }: { text: string }) {
      this.messages = [
        ...this.messages,
        { id: `sent-${this.messages.length}`, role: "user", parts: [{ type: "text", text }] },
      ];
      if (!mockSendError) return;
      this.error = mockSendError;
      this.onError(mockSendError);
    }
    async stop() {}
    async resumeStream() {}
    clearError() {
      this.error = undefined;
    }
  }
  return {
    Chat,
    useChat: ({ chat }: { chat: Chat }) => ({
      messages: chat.messages,
      status: chat.status,
      error: chat.error,
      setMessages: jest.fn(),
    }),
  };
});
jest.mock("../transport", () => ({ createChatTransport: jest.fn(() => ({})) }));
jest.mock("../useAttachments", () => ({
  useAttachments: () => ({
    message: null,
    attachments: [],
    readyFiles: [],
    attach: jest.fn(),
    clear: jest.fn(),
    remove: jest.fn(),
    retry: jest.fn(),
  }),
}));
jest.mock("../useMessageList", () => ({
  useMessageList: () => ({
    isAtEnd: true,
    anchorNextTurn: jest.fn(),
    handleComposerLayout: jest.fn(),
  }),
}));
jest.mock("../components/MessageList", () => ({ MessageList: () => null }));
jest.mock("../components/ApprovalQueue/ApprovalQueue", () => ({ ApprovalQueue: () => null }));
// Both animate with Reanimated, which has no native side here; neither shows in these tests.
jest.mock("../components/ScrollToEndButton", () => ({ ScrollToEndButton: () => null }));
jest.mock("@/components/Toast", () => ({ Toast: () => null }));
jest.mock("../components/Composer", () => {
  const { Pressable: Button, Text: Label } = jest.requireActual("react-native");
  return {
    Composer: ({ onSend }: { onSend: (text: string) => boolean }) => (
      <Button accessibilityRole="button" onPress={() => onSend("Plan my week")}>
        <Label>Send</Label>
      </Button>
    ),
  };
});
jest.mock("@/lib/session", () => ({
  queryClient: new (jest.requireActual("@tanstack/react-query").QueryClient)(),
  sessionGeneration: () => 1,
  isSessionGone: () => false,
  signOut: jest.fn(),
}));
jest.mock("@/lib/api/chat", () => ({
  chatKeys: {
    sessions: ["chat", "sessions"],
    session: (id: string) => ["chat", "session", id],
  },
  getSession: jest.fn(),
  cancelSession: jest.fn(),
}));
jest.mock("@/lib/api/home", () => ({ homeKeys: { dashboard: ["home", "dashboard"] } }));
jest.mock("@/lib/api/reviews", () => ({
  reviewKeys: { session: (id: string) => ["reviews", "session", id] },
}));
jest.mock("@/lib/haptics", () => ({
  tapSend: jest.fn(),
  tapStop: jest.fn(),
  tapReply: jest.fn(),
}));
jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("react-native-keyboard-controller", () =>
  jest.requireActual("react-native-keyboard-controller/jest"),
);
jest.mock("@/features/push/registerForPush", () => ({
  pushStatus: jest.fn(),
  registerForPush: jest.fn(async () => "on"),
  turnPushOff: jest.fn(async () => undefined),
}));
jest.mock("@/features/push/pushState", () => ({
  hasAskedForPush: jest.fn(),
  markAskedForPush: jest.fn(),
  showPreviews: jest.fn(() => true),
  saveShowPreviews: jest.fn(),
  isPushOff: jest.fn(),
  savePushOff: jest.fn(),
}));

jest.mock("@/features/taskActivity/taskActivity", () => ({
  startTaskActivity: jest.fn(async () => undefined),
  endTaskActivity: jest.fn(async () => undefined),
  endSeenTaskActivity: jest.fn(async () => undefined),
}));

function detailWith(messages: unknown[]): SessionDetail {
  return {
    id: SESSION,
    messages,
    active_stream: null,
    expert_id: null,
    has_more_messages: false,
    oldest_sequence: messages.length ? 1 : null,
  };
}

async function renderThread(detail: SessionDetail) {
  await render(
    <ChatThread sessionID={SESSION} detail={detail} isCached={false} recipientName={null} />,
  );
}

async function send() {
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
}

beforeEach(() => {
  queryClient.clear();
  jest.mocked(hasAskedForPush).mockReturnValue(false);
  jest.mocked(isPushOff).mockReturnValue(false);
  jest.mocked(pushStatus).mockResolvedValue("off");
});

afterEach(async () => {
  await cleanup();
  jest.clearAllMocks();
  jest.useRealTimers();
  mockSendError = null;
});

it("offers push after the first message of a new chat, and only then", async () => {
  await renderThread(detailWith([]));
  expect(pushStatus).not.toHaveBeenCalled();
  expect(screen.queryByText(PRIMER)).toBeNull();

  await send();

  expect(await screen.findByText(PRIMER)).toBeTruthy();
  await send();
  expect(pushStatus).toHaveBeenCalledTimes(1);
});

it("offers push once the first message typed on Home goes out", async () => {
  setPendingFirstMessage(SESSION, { text: "Plan my week", files: [] });
  await renderThread(detailWith([]));

  expect(await screen.findByText(PRIMER)).toBeTruthy();
  await send();
  expect(pushStatus).toHaveBeenCalledTimes(1);
});

it("does not offer push in a chat that already has a message from you", async () => {
  await renderThread(
    detailWith([
      { role: "user", content: "Hi", sequence: 1 },
      { role: "assistant", content: "Hello", sequence: 2 },
    ]),
  );

  await send();

  await waitFor(() => expect(screen.queryByText(PRIMER)).toBeNull());
  expect(pushStatus).not.toHaveBeenCalled();
});

it("does not offer push in a chat whose earlier messages are not loaded yet", async () => {
  await renderThread({
    ...detailWith([{ role: "assistant", content: "Here is the plan", sequence: 40 }]),
    has_more_messages: true,
    oldest_sequence: 40,
  });

  await send();

  await waitFor(() => expect(screen.queryByText(PRIMER)).toBeNull());
  expect(pushStatus).not.toHaveBeenCalled();
});

it("puts the task on the lock screen when a message goes out", async () => {
  queryClient.setQueryData(liveActivityKeys.config, {
    payment_enabled: false,
    live_activities_enabled: true,
  });
  await renderThread(detailWith([]));
  expect(startTaskActivity).not.toHaveBeenCalled();

  await send();

  expect(startTaskActivity).toHaveBeenCalledWith(
    expect.objectContaining({ sessionID: SESSION, expertID: null }),
  );
});

it.each([
  ["the server has no APNs key", { payment_enabled: false, live_activities_enabled: false }],
  ["the server predates the switch", { payment_enabled: false }],
  ["the switch hasn't loaded", undefined],
])("starts no lock screen task when %s", async (_case, config) => {
  if (config) queryClient.setQueryData(liveActivityKeys.config, config);
  await renderThread(detailWith([]));

  await send();

  expect(startTaskActivity).not.toHaveBeenCalled();
});

it("takes the task off the lock screen when the server refuses the send", async () => {
  mockSendError = new Error("You have reached your usage limit. Try again later.");
  await renderThread(detailWith([]));

  await send();

  await waitFor(() => expect(endTaskActivity).toHaveBeenCalledWith(SESSION));
});

it("takes the task off the lock screen when a failed send never reached the server", async () => {
  jest.useFakeTimers();
  mockSendError = new Error("Can't reach AutoGPT. Check your connection and try again.");
  jest.mocked(getSession).mockResolvedValue(detailWith([]));
  await renderThread(detailWith([]));

  await send();
  expect(endTaskActivity).not.toHaveBeenCalled();
  await act(async () => {
    await jest.advanceTimersByTimeAsync(2000);
  });

  expect(getSession).toHaveBeenCalledWith(SESSION);
  expect(endTaskActivity).toHaveBeenCalledWith(SESSION);
});

it("keeps the task on the lock screen when a failed stream's turn is running", async () => {
  jest.useFakeTimers();
  mockSendError = new Error("Can't reach AutoGPT. Check your connection and try again.");
  jest.mocked(getSession).mockResolvedValue({
    ...detailWith([{ role: "user", content: "Plan my week", sequence: 1 }]),
    active_stream: { turn_id: "turn-1", started_at: "2026-12-21T10:00:00Z" },
  });
  await renderThread(detailWith([]));

  await send();
  await act(async () => {
    await jest.advanceTimersByTimeAsync(2000);
  });

  expect(getSession).toHaveBeenCalledWith(SESSION);
  expect(endTaskActivity).not.toHaveBeenCalled();
});

it("takes the task off the lock screen once a send that failed offline is back online", async () => {
  jest.useFakeTimers();
  let comeBack = () => {};
  const appState = jest
    .spyOn(AppState, "addEventListener")
    .mockImplementation((_event, listener) => {
      comeBack = () => {
        listener("background");
        listener("active");
      };
      return { remove: jest.fn() };
    });
  mockSendError = new Error("Can't reach AutoGPT. Check your connection and try again.");
  jest.mocked(getSession).mockRejectedValue(new Error("Network request failed"));
  await renderThread(detailWith([]));

  await send();
  await act(async () => {
    await jest.advanceTimersByTimeAsync(2000);
  });
  expect(endTaskActivity).not.toHaveBeenCalled();

  jest.mocked(getSession).mockResolvedValue(detailWith([]));
  await act(async () => {
    comeBack();
    await jest.advanceTimersByTimeAsync(0);
  });

  expect(endTaskActivity).toHaveBeenCalledWith(SESSION);
  appState.mockRestore();
});
