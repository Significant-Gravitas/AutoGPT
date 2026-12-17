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

// An Expert's opening question, then the person's "Skip questions": the
// Expert's reply to it is running.
const ROWS = [
  assistantRow(1, "Hi, I'm Max. Which outcome should I start with?"),
  userRow(2, "Let's skip the setup questions for now."),
];

// The task list as read before the person wrote: the opening question's
// task still waits on their answer.
const GETTING_STARTED = taskView({
  title: "Getting started",
  origin: "WAITING",
  status: "NEEDS_YOU",
  live_status: "NEEDS_YOU",
  waiting_on: "Your answer",
  standing: "Waiting on your answer",
  steps: [],
  steps_done: 0,
  steps_total: 0,
  start_message_id: null,
  start_sequence: 0,
});

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  cleanup();
});

describe("a question answered in the chat while the reply runs", () => {
  test("the card reads Working and never says it waits on the answer", async () => {
    serveChat({ tasks: chatTasks([GETTING_STARTED]) });
    renderChat(ROWS, { status: "streaming" });

    const card = await screen.findByRole("article", {
      name: "Getting started",
    });
    expect(card.dataset.status).toBe("working");
    expect(within(card).queryByText(/Waiting on/)).toBeNull();
    expect(within(card).queryByText("I need your answer.")).toBeNull();
    // A Working card with no list yet says so.
    expect(within(card).getByText("No to-do list yet.")).toBeDefined();
  });
});
