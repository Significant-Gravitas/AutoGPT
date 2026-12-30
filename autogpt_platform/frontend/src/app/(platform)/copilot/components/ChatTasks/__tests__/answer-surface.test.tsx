import { getPostV2ProcessReviewActionMockHandler200 } from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { getAnswerNextStepMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { folder } from "../../ApprovalQueue/__tests__/fixtures";
import { rememberTaskEmailChat } from "../../../taskEmailLanding";
import { flags, renderChat, serveChat } from "./chatHarness";
import {
  SESSION,
  assistantRow,
  chatTasks,
  taskView,
  userRow,
} from "./fixtures";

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

// Where an answer given in the chat was given, for the task events: the
// chat, or the email when this tab opened the chat from Otto's task email.

const EMAIL = "4f9c2b1e-8d3a-4c67-9e21-5b7a0d6f3c18";
const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I'm on it."),
];
const INVOICES = folder("other", "Invoices");

beforeEach(() => {
  flags.tasks = true;
  window.sessionStorage.clear();
});

afterEach(() => {
  cleanup();
  flags.tasks = true;
});

function recordAnswers() {
  const posted: Record<string, unknown>[] = [];
  server.use(
    getPostV2ProcessReviewActionMockHandler200(async ({ request }) => {
      posted.push((await request.json()) as Record<string, unknown>);
      return { approved_count: 1, rejected_count: 0, failed_count: 0 };
    }),
  );
  return posted;
}

async function approveInTheQueue() {
  const queue = await screen.findByRole("region", { name: "Waiting for you" });
  await userEvent.click(
    await within(queue).findByRole("button", { name: "Approve" }),
  );
}

describe("an approval answered in the chat", () => {
  test("says it was given in the chat", async () => {
    serveChat({ reviews: [INVOICES], tasks: chatTasks([]) });
    const posted = recordAnswers();
    renderChat(ROWS);

    await approveInTheQueue();

    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0].surface).toBe("chat");
  });

  test("says email when this tab opened the chat from the task email", async () => {
    rememberTaskEmailChat(INVOICES.session_id!, EMAIL);
    serveChat({ reviews: [INVOICES], tasks: chatTasks([]) });
    const posted = recordAnswers();
    renderChat(ROWS);

    await approveInTheQueue();

    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0].surface).toBe("email");
  });

  test("with tasks off, sends what it sent before", async () => {
    flags.tasks = false;
    rememberTaskEmailChat(INVOICES.session_id!, EMAIL);
    serveChat({ reviews: [INVOICES] });
    const posted = recordAnswers();
    renderChat(ROWS);

    await approveInTheQueue();

    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0]).not.toHaveProperty("surface");
  });
});

describe("a next step taken up in the chat", () => {
  const done = taskView({
    status: "DONE",
    live_status: "DONE",
    seen: true,
    result: { summary: "10 follow-ups sent." },
    next_step: {
      ask: "Want me to check for replies every weekday?",
      button: "Yes, every weekday",
      title: "Check for replies",
      prompt: "Check for replies",
      cron: "0 9 * * 1-5",
      state: "offered",
    },
  });

  test.each([
    [false, "chat"],
    [true, "email"],
  ] as const)(
    "from the task email in this tab: %s, says %s",
    async (fromEmail, surface) => {
      if (fromEmail) rememberTaskEmailChat(SESSION, EMAIL);
      serveChat({ tasks: chatTasks([done]) });
      const bodies: unknown[] = [];
      server.use(
        getAnswerNextStepMockHandler(async ({ request }) => {
          bodies.push(await request.json());
          return { task: done, next_task: null, turn_started: false };
        }),
      );
      renderChat(ROWS);

      await userEvent.click(
        await screen.findByRole("button", { name: "Yes, every weekday" }),
      );

      await waitFor(() => expect(bodies).toEqual([{ accept: true, surface }]));
    },
  );
});
