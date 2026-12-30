import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { cleanup, screen, within } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { folder } from "../../ApprovalQueue/__tests__/fixtures";
import { flags, renderChat, serveChat } from "./chatHarness";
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

// A card whose main button answers with a rule for the whole chat says so
// inside a task card too, in place of the action's verb ("Create it").

const ROWS = [
  userRow(2, "Can you sort the quotes into folders?"),
  assistantRow(3, "I'm on it."),
];

function folders(count: number, coversChat: boolean) {
  return Array.from({ length: count }, (_, i): PendingHumanReviewModel => {
    const review = folder(`f${i}`, `Quotes ${i + 1}`);
    return {
      ...review,
      payload: {
        ...Object(review.payload),
        chat_rules_allowed: ["allow"],
        approve_covers_chat: coversChat,
      },
    };
  });
}

function waitingOn(reviews: PendingHumanReviewModel[]) {
  return taskView({
    start_sequence: 2,
    status: "NEEDS_YOU",
    live_status: "NEEDS_YOU",
    approvals: reviews.map((review, i) => ({
      review_id: review.node_exec_id,
      tool_call_id: `call-f${i}`,
      waiting: true,
    })),
  });
}

async function renderCard(count: number, coversChat: boolean) {
  const reviews = folders(count, coversChat);
  serveChat({ reviews, tasks: chatTasks([waitingOn(reviews)]) });
  renderChat(ROWS);
  const card = await screen.findByRole("article", {
    name: "Follow up on 10 open quotes",
  });
  await within(card).findByText("Quotes 1");
  return card;
}

beforeEach(() => {
  flags.tasks = true;
});

afterEach(() => {
  cleanup();
});

describe("a task card's card that approves for the whole chat", () => {
  test("one card says Approve for this chat", async () => {
    const card = await renderCard(1, true);

    expect(
      within(card).getByRole("button", { name: "Approve for this chat" }),
    ).toBeDefined();
    expect(
      within(card).queryByRole("button", { name: "Create it" }),
    ).toBeNull();
  });

  test("a compact line says Approve for this chat", async () => {
    const card = await renderCard(4, true);

    expect(
      within(card).getAllByRole("button", { name: "Approve for this chat" }),
    ).toHaveLength(4);
    expect(
      within(card).queryByRole("button", { name: "Create it" }),
    ).toBeNull();
  });

  test("approving them together says for this chat", async () => {
    const card = await renderCard(2, true);

    expect(
      within(card).getByRole("button", { name: "Approve both for this chat" }),
    ).toBeDefined();
    expect(
      within(card).queryByRole("button", { name: "Create both" }),
    ).toBeNull();
  });

  test("a compact batch says for this chat", async () => {
    const card = await renderCard(4, true);

    expect(
      within(card).getByRole("button", { name: "Approve all 4 for this chat" }),
    ).toBeDefined();
  });
});

describe("a task card's card for one call", () => {
  test.each([
    [1, "Create it"],
    [2, "Create both"],
    [4, "Create all 4"],
  ])("with %i cards names the action", async (count, label) => {
    const card = await renderCard(count, false);

    expect(
      within(card).getAllByRole("button", { name: label }).length,
    ).toBeGreaterThan(0);
    expect(
      within(card).queryByRole("button", { name: /for this chat/ }),
    ).toBeNull();
  });
});
