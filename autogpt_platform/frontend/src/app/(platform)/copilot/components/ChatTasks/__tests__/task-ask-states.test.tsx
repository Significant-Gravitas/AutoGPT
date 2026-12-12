import { server } from "@/mocks/mock-server";
import { cleanup, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { folder } from "../../ApprovalQueue/__tests__/fixtures";
import { chatActions, flags, renderChat, serveChat } from "./chatHarness";
import { assistantRow, chatTasks, taskView, userRow } from "./fixtures";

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
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I need one thing from you to keep going."),
];
const CARD_QUEUE = "What Max needs for Follow up on 10 open quotes";
const QUOTES = folder("q1", "Quotes");

function waitingOn(reviewId: string, overrides = {}) {
  return taskView({
    start_sequence: 2,
    status: "NEEDS_YOU",
    live_status: "NEEDS_YOU",
    waiting_on: "Your OK on 1 action",
    approvals: [
      { review_id: reviewId, tool_call_id: "call-q1", waiting: true },
    ],
    ...overrides,
  });
}

beforeEach(() => {
  flags.tasks = true;
  chatActions.onBackendTurn.mockReset();
});

afterEach(() => {
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

describe("the card's ask while its approvals load", () => {
  test("a failed load says so, and trying again shows the ask", async () => {
    serveChat({ tasks: chatTasks([waitingOn(QUOTES.node_exec_id)]) });
    let fail = true;
    server.use(
      http.get("/api/proxy/api/review/session/:sessionId", () =>
        fail
          ? HttpResponse.json({ detail: "Boom" }, { status: 500 })
          : HttpResponse.json([QUOTES]),
      ),
    );
    renderChat(ROWS);
    const card = await findCard();
    expect(
      await within(card).findByText(
        "Couldn't load what this task needs from you.",
      ),
    ).toBeDefined();
    fail = false;
    await userEvent.click(
      within(card).getByRole("button", { name: "Try again" }),
    );
    expect(
      await within(card).findByRole("region", { name: CARD_QUEUE }),
    ).toBeDefined();
  });

  test("an approval already answered elsewhere says the Expert picks it up", async () => {
    serveChat({
      reviews: [],
      tasks: chatTasks([waitingOn(QUOTES.node_exec_id)]),
    });
    renderChat(ROWS);
    const card = await findCard();
    expect(
      await within(card).findByText(
        "Already answered. Max picks it up from here.",
      ),
    ).toBeDefined();
  });
});
