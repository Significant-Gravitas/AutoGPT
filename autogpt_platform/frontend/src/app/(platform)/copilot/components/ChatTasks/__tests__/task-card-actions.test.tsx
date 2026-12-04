import {
  getAnswerNextStepMockHandler,
  getGetTaskMockHandler,
  getReassignTaskMockHandler,
  getStopTrackingTaskMockHandler,
  getTrackChatMockHandler,
} from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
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
import { chatActions, flags, renderChat, serveChat } from "./chatHarness";
import {
  SAM,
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

const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I need one thing from you to keep going."),
];

beforeEach(() => {
  flags.tasks = true;
  chatActions.onSend.mockReset();
  chatActions.onBackendTurn.mockReset();
});

afterEach(() => {
  cleanup();
});

async function findCard() {
  return screen.findByRole("article", { name: "Follow up on 10 open quotes" });
}

/** Serves the list from a variable the test changes as the server would. */
function serveLive(initial: TaskView[]) {
  const state = { tasks: initial };
  serveChat({ tasks: () => chatTasks(state.tasks) });
  return state;
}

describe("approvals the task waits on", () => {
  test("sit in the card's ask, and the chat's queue leaves them out", async () => {
    const review = folder("q1", "Quotes");
    serveChat({
      reviews: [review, folder("other", "Invoices")],
      tasks: chatTasks([
        taskView({
          status: "NEEDS_YOU",
          live_status: "NEEDS_YOU",
          approvals: [
            {
              review_id: review.node_exec_id,
              tool_call_id: "call-q1",
              waiting: true,
            },
          ],
        }),
      ]),
    });
    renderChat(ROWS);
    const card = await findCard();
    const ask = await within(card).findByRole("region", {
      name: "Waiting for you",
    });
    expect(within(ask).getByText("Quotes")).toBeDefined();
    expect(within(ask).queryByText("Invoices")).toBeNull();
    const queues = await screen.findAllByRole("region", {
      name: "Waiting for you",
    });
    expect(queues).toHaveLength(2);
    const chatQueue = queues.find((queue) => !card.contains(queue));
    expect(
      within(chatQueue as HTMLElement).getByText("Invoices"),
    ).toBeDefined();
    expect(within(chatQueue as HTMLElement).queryByText("Quotes")).toBeNull();
  });
});

describe("the next step a finished task offers", () => {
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

  test("yes starts it and follows the turn it starts", async () => {
    const state = serveLive([done]);
    const answers: boolean[] = [];
    server.use(
      getAnswerNextStepMockHandler(async ({ request }) => {
        answers.push(((await request.json()) as { accept: boolean }).accept);
        state.tasks = [
          { ...done, next_step: { ...done.next_step!, state: "accepted" } },
        ];
        return { task: state.tasks[0], next_task: null, turn_started: true };
      }),
    );
    renderChat(ROWS);
    await userEvent.click(
      await screen.findByRole("button", { name: "Yes, every weekday" }),
    );
    await waitFor(() => expect(answers).toEqual([true]));
    await waitFor(() => expect(chatActions.onBackendTurn).toHaveBeenCalled());
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Yes, every weekday" }),
      ).toBeNull(),
    );
  });

  test("not now records the answer and the offer goes", async () => {
    const state = serveLive([done]);
    server.use(
      getAnswerNextStepMockHandler(() => {
        state.tasks = [
          { ...done, next_step: { ...done.next_step!, state: "declined" } },
        ];
        return { task: state.tasks[0], next_task: null, turn_started: false };
      }),
    );
    renderChat(ROWS);
    await userEvent.click(
      await screen.findByRole("button", { name: "Not now" }),
    );
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: "Not now" })).toBeNull(),
    );
    expect(chatActions.onBackendTurn).not.toHaveBeenCalled();
  });
});

describe("stop tracking and track again", () => {
  test("stopping turns it back into a plain chat, and tracking starts a task", async () => {
    const state = serveLive([taskView()]);
    server.use(
      getStopTrackingTaskMockHandler(() => {
        state.tasks = [
          taskView({ status: "CANCELLED", live_status: "CANCELLED" }),
        ];
        return state.tasks[0];
      }),
      getGetTaskMockHandler({
        ...taskView({ status: "CANCELLED", live_status: "CANCELLED" }),
        events: [
          {
            id: "e1",
            kind: "cancelled",
            data: { reason: "untracked" },
            created_at: new Date(),
          },
        ],
      }),
      getTrackChatMockHandler(() => {
        const tracked = taskView({ id: "task-2", origin: "TRACKED" });
        state.tasks = [state.tasks[0], tracked];
        return tracked;
      }),
    );
    renderChat(ROWS);
    const card = await findCard();
    await userEvent.click(
      within(card).getByRole("button", { name: "More for this task" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Stop tracking" }),
    );
    expect(await within(card).findByText("Stopped tracking")).toBeDefined();
    expect(
      within(card).getByText(
        "Max will answer here in the chat and nothing shows on Home.",
      ),
    ).toBeDefined();
    await userEvent.click(
      within(card).getByRole("button", { name: "Track this chat" }),
    );
    await waitFor(() => expect(screen.getAllByRole("article")).toHaveLength(2));
    expect(
      within(card).queryByRole("button", { name: "Track this chat" }),
    ).toBeNull();
  });

  test("a stuck task's try again asks the Expert in the chat", async () => {
    serveChat({
      tasks: chatTasks([
        taskView({
          status: "STUCK",
          live_status: "STUCK",
          waiting_on: "9 sent, 1 failed.",
        }),
      ]),
    });
    renderChat(ROWS);
    await userEvent.click(
      await screen.findByRole("button", { name: "Ask Max to try again" }),
    );
    expect(chatActions.onSend).toHaveBeenCalledWith("Please try that again.");
  });
});

describe("giving the task to someone else from its own chat", () => {
  const moved = new Date("2026-12-04T10:00:00Z");
  const closed = taskView({
    status: "CANCELLED",
    live_status: "CANCELLED",
    finished_at: moved,
  });

  test("the new owner's pointer takes the card's place", async () => {
    const state = { tasks: [taskView()], pointers: [] as TaskView[] };
    serveChat({ tasks: () => chatTasks(state.tasks, state.pointers) });
    server.use(
      getReassignTaskMockHandler(() => {
        const next = taskView({
          id: "task-sam",
          expert: SAM,
          session_id: "chat-sam",
          from_session_id: SESSION,
          created_at: moved,
        });
        state.tasks = [closed];
        state.pointers = [next];
        return next;
      }),
    );
    renderChat(ROWS);
    const card = await findCard();
    await userEvent.click(
      within(card).getByRole("button", { name: "More for this task" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Give it to someone else" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: /^Give it to Sam,/ }),
    );
    const pointer = await screen.findByTestId("task-pointer-card");
    expect(within(pointer).getByText("It runs in Sam's chat.")).toBeDefined();
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
  });

  test("a task handed out from another chat says who has it now", async () => {
    serveChat({
      tasks: chatTasks([{ ...closed, from_session_id: "chat-otto" }]),
    });
    server.use(
      getGetTaskMockHandler({
        ...closed,
        events: [
          {
            id: "e1",
            kind: "reassigned",
            data: {
              to_task_id: "task-sam",
              to_session_id: "chat-sam",
              to_expert_id: "expert-sam",
            },
            created_at: moved,
          },
          {
            id: "e2",
            kind: "cancelled",
            data: { reason: "reassigned" },
            created_at: moved,
          },
        ],
      }),
    );
    renderChat(ROWS);
    const card = await findCard();
    expect(await within(card).findByText("Given to Sam")).toBeDefined();
    expect(
      within(card)
        .getByRole("link", { name: "Open Sam's chat" })
        .getAttribute("href"),
    ).toBe("/copilot?sessionId=chat-sam#task-task-sam");
    expect(within(card).getByText("Status: Given to Sam")).toBeDefined();
  });
});
