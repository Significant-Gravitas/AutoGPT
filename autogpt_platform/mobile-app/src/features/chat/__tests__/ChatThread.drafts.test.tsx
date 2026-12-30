import { act, cleanup, fireEvent, render, screen } from "@testing-library/react-native";
import Storage from "expo-sqlite/kv-store";
import type { UIMessage } from "ai";

import { chooseAction } from "@/lib/actionMenu";
import type { SessionDetail } from "@/lib/api/chat";

import { ChatThread } from "../components/ChatThread";
import { clearAllDrafts, flushDrafts } from "../drafts";

const SESSION = "0b6f3c1e-5d2a-4c8b-9f1e-2a3b4c5d6e7f";
const OTHER_SESSION = "1c7a4d2f-6e3b-4d9c-8a2f-3b4c5d6e7f80";
const REPLY = "Here is the plan.\nBook the venue by Friday.\nThen send invites.";

// The phone's key-value store, as a map that outlives the screens.
const mockStored = new Map<string, string>();
jest.mock("expo-sqlite/kv-store", () => ({
  __esModule: true,
  default: {
    getItemSync: jest.fn((key: string) => mockStored.get(key) ?? null),
    setItemSync: jest.fn((key: string, value: string) => mockStored.set(key, value)),
    removeItemSync: jest.fn((key: string) => mockStored.delete(key)),
  },
}));
// The SDK's chat, cut down to what the thread reads: a send lands at once.
jest.mock("@ai-sdk/react", () => {
  class Chat {
    messages: UIMessage[];
    status = "ready";
    error = undefined;
    constructor({ messages }: { messages: UIMessage[] }) {
      this.messages = messages;
    }
    async sendMessage({ text }: { text: string }) {
      this.messages = [
        ...this.messages,
        { id: `sent-${this.messages.length}`, role: "user", parts: [{ type: "text", text }] },
      ];
    }
    async stop() {}
    async resumeStream() {}
    clearError() {}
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
// One reply, held down for the message menu the real list opens.
jest.mock("../components/MessageList", () => {
  const { Pressable, Text } = jest.requireActual("react-native");
  const { openMessageActions } = jest.requireActual("../messageActions");
  return {
    MessageList: ({ onSelectText }: { onSelectText: (text: string) => void }) => (
      <Pressable onLongPress={() => openMessageActions(REPLY, onSelectText)}>
        <Text>Reply</Text>
      </Pressable>
    ),
  };
});
jest.mock("@/lib/actionMenu", () => ({ chooseAction: jest.fn() }));
jest.mock("../components/ApprovalQueue/ApprovalQueue", () => ({ ApprovalQueue: () => null }));
jest.mock("../components/ScrollToEndButton", () => ({ ScrollToEndButton: () => null }));
jest.mock("../components/DictationField", () => ({ DictationField: () => null }));
jest.mock("../useDictation", () => ({
  useDictation: () => ({
    recorder: {},
    isActive: false,
    isTranscribing: false,
    error: null,
    start: jest.fn(),
    cancel: jest.fn(),
    confirm: jest.fn(),
  }),
}));
jest.mock("@/components/Toast", () => ({ Toast: () => null }));
jest.mock("@/features/push/PushPrimer", () => ({ PushPrimer: () => null }));
jest.mock("@/features/push/usePushPrimer", () => ({
  usePushPrimer: () => ({ isVisible: false, offer: jest.fn(), close: jest.fn() }),
}));
jest.mock("@/lib/session", () => ({
  queryClient: {
    invalidateQueries: jest.fn(),
    setQueryData: jest.fn(),
    getQueryData: jest.fn(),
    getQueryState: jest.fn(),
  },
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
  tapMenu: jest.fn(),
}));
jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("react-native-keyboard-controller", () =>
  jest.requireActual("react-native-keyboard-controller/jest"),
);

function detailFor(id: string): SessionDetail {
  return {
    id,
    messages: [],
    active_stream: null,
    expert_id: null,
    has_more_messages: false,
    oldest_sequence: null,
  };
}

async function openThread(id = SESSION) {
  await render(
    <ChatThread sessionID={id} detail={detailFor(id)} isCached={false} recipientName={null} />,
  );
}

// Leaving the chat, then coming back to it.
async function reopenThread(id = SESSION) {
  await cleanup();
  await openThread(id);
}

function composer() {
  return screen.getByLabelText("Message");
}

async function selectText() {
  jest.mocked(chooseAction).mockResolvedValueOnce("select");
  await fireEvent(screen.getByText("Reply"), "longPress");
  return screen.findByLabelText("Message text");
}

afterEach(async () => {
  await cleanup();
  clearAllDrafts();
  jest.clearAllMocks();
});

// First in the file, so the drafts have not been read yet, as at launch.
test("a draft saved before the app closed is in the composer when the chat opens", async () => {
  mockStored.set("autogpt.chatDrafts", JSON.stringify({ [SESSION]: "Half a thought" }));

  await openThread();

  expect(composer()).toHaveDisplayValue("Half a thought");
});

test("text left in a chat's composer is there when you come back, and only in that chat", async () => {
  await openThread();
  await fireEvent.changeText(composer(), "Draft for");
  expect(composer()).toHaveDisplayValue("Draft for");
  await fireEvent.changeText(composer(), "Draft for Friday");
  expect(composer()).toHaveDisplayValue("Draft for Friday");

  await reopenThread(OTHER_SESSION);
  expect(composer()).toHaveDisplayValue("");

  await reopenThread();
  expect(composer()).toHaveDisplayValue("Draft for Friday");
  expect(JSON.parse(mockStored.get("autogpt.chatDrafts") ?? "{}")).toEqual({
    [SESSION]: "Draft for Friday",
  });
});

test("sending a message clears the chat's draft", async () => {
  await openThread();
  await fireEvent.changeText(composer(), "Book the venue");
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
  expect(composer()).toHaveDisplayValue("");

  await reopenThread();
  expect(composer()).toHaveDisplayValue("");
  flushDrafts();
  expect(JSON.parse(mockStored.get("autogpt.chatDrafts") ?? "{}")).toEqual({});
});

test("Add to chat quotes the selected part after what is already in the composer", async () => {
  await openThread();
  await fireEvent.changeText(composer(), "About this:");

  const field = await selectText();
  expect(field).toHaveDisplayValue(REPLY);
  const start = REPLY.indexOf("Book");
  // Testing Library sends no events to a field that can't be edited, which
  // is how iOS shows it; the phone still reports the selection.
  await act(() =>
    field.props.onSelectionChange({
      nativeEvent: { selection: { start, end: start + "Book the venue by Friday.".length } },
    }),
  );
  await fireEvent.press(screen.getByRole("button", { name: "Add to chat" }));

  expect(screen.queryByLabelText("Message text")).toBeNull();
  expect(composer()).toHaveDisplayValue("About this:\n\n> Book the venue by Friday.\n\n");

  await reopenThread();
  expect(composer()).toHaveDisplayValue("About this:\n\n> Book the venue by Friday.\n\n");
});

test("Add to chat with nothing selected quotes the whole message", async () => {
  await openThread();

  await selectText();
  await fireEvent.press(screen.getByRole("button", { name: "Add to chat" }));

  expect(composer()).toHaveDisplayValue(
    "> Here is the plan.\n> Book the venue by Friday.\n> Then send invites.\n\n",
  );
});

test("closing the sheet leaves the composer as it was", async () => {
  await openThread();
  await fireEvent.changeText(composer(), "Keep me");

  await selectText();
  await fireEvent.press(screen.getByRole("button", { name: "Close" }));

  expect(screen.queryByLabelText("Message text")).toBeNull();
  expect(composer()).toHaveDisplayValue("Keep me");
  expect(Storage.removeItemSync).not.toHaveBeenCalled();
});
