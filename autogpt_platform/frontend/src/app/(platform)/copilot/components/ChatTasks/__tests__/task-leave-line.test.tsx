import { cleanup, screen, within } from "@/tests/integrations/test-utils";
import type { ComponentProps } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { ChatMessagesContainer } from "../../ChatMessagesContainer/ChatMessagesContainer";
import { assistantRow, chatTasks, taskView, userRow } from "./fixtures";
import { flags, renderChat, serveChat } from "./chatHarness";

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) =>
  (await import("./chatMocks")).flagMock(importOriginal as never),
);
vi.mock(
  "use-stick-to-bottom",
  async () => (await import("./chatMocks")).stickToBottomMock,
);
vi.mock(
  "@/components/organisms/Conversation/Conversation",
  async () => (await import("./chatMocks")).conversationMock,
);
vi.mock(
  "../../ChatMessagesContainer/components/ChainMessageParts",
  async () => (await import("./chatMocks")).chainMock,
);
vi.mock(
  "../../ChatMessagesContainer/components/AssistantMessageActions",
  async () => (await import("./chatMocks")).actionsMock,
);
vi.mock(
  "framer-motion",
  async () =>
    (await import("../../ExpertTaskCard/__tests__/framerMotionMock"))
      .framerMotionMock,
);

type ChatProps = Partial<ComponentProps<typeof ChatMessagesContainer>>;

const ROWS = [
  userRow(0, "Can you follow up on the quotes nobody answered?"),
  assistantRow(1, "All three are done: the follow-ups went out."),
];

// Every step ticked; the keeper has not written Done yet.
function allTicked(chatRunning: boolean) {
  return taskView({
    start_sequence: 0,
    chat_running: chatRunning,
    steps: [
      { name: "Find the quotes nobody answered", state: "done" },
      { name: "Write a follow-up to each person", state: "done" },
      { name: "Send the follow-ups you approve", state: "done" },
    ],
    steps_done: 3,
    steps_total: 3,
  });
}

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  cleanup();
});

describe("the leave line shows only while a reply runs", () => {
  test.each<[string, boolean, ChatProps]>([
    ["the task list still says the chat runs", true, { status: "ready" }],
    [
      "the page is still probing the finished turn",
      false,
      { status: "ready", isTurnSettling: true },
    ],
    [
      "the session still says the chat runs",
      false,
      { status: "ready", sessionChatStatus: "running" },
    ],
  ])(
    "once the reply has ended, no leave line though %s",
    async (_, chatRunning, props) => {
      serveChat({ tasks: chatTasks([allTicked(chatRunning)]) });
      renderChat(ROWS, props);

      const card = await findCard();
      expect(card.dataset.status).toBe("working");
      expect(within(card).queryByText(/^You can leave/)).toBeNull();
    },
  );

  test("while the reply streams, the card says the customer can leave", async () => {
    serveChat({ tasks: chatTasks([allTicked(false)]) });
    renderChat(ROWS, { status: "streaming" });

    const card = await findCard();
    expect(card.dataset.status).toBe("working");
    expect(within(card).getByText(/^You can leave/)).toBeDefined();
  });
});
