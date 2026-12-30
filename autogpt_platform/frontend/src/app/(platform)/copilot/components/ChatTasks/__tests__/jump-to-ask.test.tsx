import { cleanup, screen, waitFor } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { JUMP_ATTRIBUTE } from "../../ExpertTaskCard/jumpHighlight";
import {
  flags,
  renderChat,
  scrollAreaScrolls,
  scrolledTo,
  serveChat,
} from "./chatHarness";
import { assistantRow, chatTasks, taskView, userRow } from "./fixtures";

// Home's "Answer in the chat" and "Open in chat" link a task waiting on the
// person (`#task-<id>`); the chat lands on the open question, the real
// ChainActionCard drawn under the Expert's last reply, not on the task card
// below it. A task waiting on an approval lands on its card, which holds it.

const QUESTION = vi.hoisted(() => "Which outcome should I start with?");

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
// The reply's text, and under the reply that asks, its open question as the
// chain draws it: the ChainActionCard, which can still be answered only on
// the chat's last reply.
vi.mock(
  "../../ChatMessagesContainer/components/ChainMessageParts",
  async () => {
    const { ChainActionCard } = await import(
      "../../ChainActionCard/ChainActionCard"
    );
    return {
      ChainMessageParts({
        parts,
        canActOnCards,
      }: {
        parts: { type: string; text?: string }[];
        canActOnCards: boolean;
      }) {
        const text = parts.map((part) => part.text ?? "").join("");
        return (
          <div>
            {text}
            {text === QUESTION ? (
              <ChainActionCard
                connectors={[]}
                mcp={[]}
                inputs={[]}
                questions={[
                  {
                    id: "questions-1",
                    questions: [{ question: QUESTION, keyword: "outcome" }],
                    answers: {},
                    onAnswer: () => {},
                    onSkip: () => {},
                  },
                ]}
                manualProceed={false}
                canProceed={canActOnCards}
                isReady={false}
                onProceed={() => {}}
              />
            ) : null}
          </div>
        );
      },
    };
  },
);
vi.mock(
  "../../ChatMessagesContainer/components/AssistantMessageActions",
  async () => (await import("./chatMocks")).actionsMock,
);
vi.mock("../../ExpertTaskCard/jumpHighlight", async (importOriginal) =>
  (await import("./chatMocks")).jumpHighlightMock(importOriginal as never),
);
vi.mock(
  "framer-motion",
  async () =>
    (await import("../../ExpertTaskCard/__tests__/framerMotionMock"))
      .framerMotionMock,
);

const ROWS = [
  userRow(0, "Write the weekly report."),
  assistantRow(1, QUESTION),
];

const WAITING_ON_ANSWER = taskView({
  title: "Write the weekly report",
  status: "NEEDS_YOU",
  live_status: "NEEDS_YOU",
  start_sequence: 0,
  start_message_id: null,
  waiting_on: "Your answer",
  approvals: [],
});

beforeEach(() => {
  flags.tasks = true;
  scrolledTo.length = 0;
  scrollAreaScrolls.length = 0;
  window.location.hash = "#task-task-1";
});

afterEach(() => {
  window.location.hash = "";
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Write the weekly report" });
}

function openQuestion() {
  return document.querySelector("[data-chat-ask]");
}

describe("a link to a task that waits on the person", () => {
  test("lands on the open question, marks it and the card, and puts focus on the question", async () => {
    serveChat({ tasks: chatTasks([WAITING_ON_ANSWER]) });
    renderChat(ROWS);
    const card = await findCard();
    await waitFor(() => expect(scrolledTo).toHaveLength(1));
    const question = openQuestion();
    expect(question?.textContent).toContain(QUESTION);
    expect(scrolledTo[0]).toBe(question);
    expect(scrollAreaScrolls).toEqual([
      { top: expect.any(Number), behavior: "smooth" },
    ]);
    expect(question?.getAttribute(JUMP_ATTRIBUTE)).toBe("on");
    expect(card.getAttribute(JUMP_ATTRIBUTE)).toBe("on");
    expect(document.activeElement).toBe(question);
  });

  test("waiting on an approval, it lands on the card, which holds the approval", async () => {
    serveChat({
      tasks: chatTasks([
        {
          ...WAITING_ON_ANSWER,
          waiting_on: "Your OK on 1 action",
          approvals: [
            { review_id: "review-1", tool_call_id: "call-1", waiting: true },
          ],
        },
      ]),
    });
    renderChat(ROWS);
    const card = await findCard();
    await waitFor(() => expect(scrolledTo).toHaveLength(1));
    expect(openQuestion()).not.toBeNull();
    expect(scrolledTo[0]).toBe(card);
    expect(document.activeElement).toBe(card);
  });
});
