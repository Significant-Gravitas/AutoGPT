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

const ON_IT = "3 approved. Max is on it.";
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

describe("the task card while the Expert carries on with an answer", () => {
  test("says what was approved and reads as working, not as your call", async () => {
    serveChat({
      tasks: chatTasks([
        taskView({
          start_sequence: 0,
          status: "NEEDS_YOU",
          live_status: "WORKING",
          waiting_on: "Your OK on 5 actions",
          standing: ON_IT,
          answered: { approved: 3, declined: 2, line: ON_IT },
          approvals: ["r1", "r2", "r3", "r4", "r5"].map((id) => ({
            review_id: id,
            tool_call_id: `call-${id}`,
            tool: "create_folder",
            headline: `Create folder ${id}`,
            state: "waiting",
            waiting: false,
          })),
        }),
      ]),
    });
    renderChat(ROWS);

    const card = await screen.findByRole("article", {
      name: "Follow up on 10 open quotes",
    });
    expect(card.getAttribute("data-status")).toBe("working");
    expect(within(card).getByText(ON_IT)).toBeDefined();
    expect(within(card).queryByText(/I need your OK/)).toBeNull();
  });
});
