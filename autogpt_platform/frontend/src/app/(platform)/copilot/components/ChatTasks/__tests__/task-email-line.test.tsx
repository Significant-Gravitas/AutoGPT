import { cleanup, screen, within } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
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

const ROWS = [
  userRow(0, "Can you follow up on the quotes nobody answered?"),
  assistantRow(1, "I'm on it."),
];

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  cleanup();
});

describe("where a running task's card says the result will be", () => {
  test.each([
    [true, "You can leave. You'll get an email when it's ready."],
    [
      false,
      "You can leave. It'll be on Home when I need you or when it's done.",
    ],
  ])(
    "follows the server's answer on the task email (reachable: %s)",
    async (reachable, line) => {
      serveChat({
        tasks: chatTasks(
          [taskView({ start_sequence: 0, chat_running: true })],
          [],
          reachable,
        ),
      });
      // The line shows only while a reply runs.
      renderChat(ROWS, { status: "streaming" });

      const card = await screen.findByRole("article", {
        name: "Follow up on 10 open quotes",
      });
      expect(card.dataset.status).toBe("working");
      expect(within(card).getByText(line)).toBeDefined();
    },
  );
});
