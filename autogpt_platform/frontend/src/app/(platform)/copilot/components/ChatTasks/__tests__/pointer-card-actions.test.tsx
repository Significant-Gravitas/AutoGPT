import {
  getAnswerNextStepMockHandler,
  getGetTaskMockHandler,
  getReassignTaskMockHandler,
  getStopTrackingTaskMockHandler,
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
import { chatActions, flags, renderChat, serveChat } from "./chatHarness";
import {
  OTTO_SESSION,
  SAM,
  chatTasks,
  handoffRow,
  taskView,
  userRow,
} from "./fixtures";

const toast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast,
  useToast: () => ({ toast }),
}));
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
  {
    ...userRow(0, "Can someone follow up with yesterday's quote requests?"),
    id: `${OTTO_SESSION}-seq-0`,
  },
  handoffRow(1, "chat-max"),
];

function pointer(overrides: Partial<TaskView> = {}) {
  return taskView({
    id: "task-max",
    title: "Follow up with yesterday's quote requests",
    session_id: "chat-max",
    from_session_id: OTTO_SESSION,
    origin: "HANDOFF",
    standing: "Reading the 8 requests",
    ...overrides,
  });
}

beforeEach(() => {
  flags.tasks = true;
  toast.mockReset();
});

afterEach(() => {
  cleanup();
});

async function findPointer(name = "Follow up with yesterday's quote requests") {
  return screen.findByRole("article", { name });
}

async function giveTo(card: HTMLElement, name: string) {
  await userEvent.click(
    within(card).getByRole("button", { name: "Give it to someone else" }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", {
      name: new RegExp(`^Give it to ${name},`),
    }),
  );
}

describe("acting on the pointer card", () => {
  test("giving it to someone else moves the pointer to them", async () => {
    const state = { pointers: [pointer()] };
    serveChat({ tasks: () => chatTasks([], state.pointers) });
    const moved = new Date("2026-12-04T10:00:00Z");
    const requests: unknown[] = [];
    server.use(
      getReassignTaskMockHandler(async ({ request }) => {
        requests.push(await request.json());
        const next = pointer({
          id: "task-sam",
          expert: SAM,
          session_id: "chat-sam",
          created_at: moved,
          standing: null,
        });
        state.pointers = [
          pointer({
            status: "CANCELLED",
            live_status: "CANCELLED",
            finished_at: moved,
          }),
          next,
        ];
        return next;
      }),
    );
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    await giveTo(await findPointer(), "Sam");
    await waitFor(() =>
      expect(requests).toEqual([{ expert_id: "expert-sam" }]),
    );
    await waitFor(() =>
      expect(
        screen
          .getByRole("link", { name: "Open Sam's chat" })
          .getAttribute("href"),
      ).toBe("/copilot?sessionId=chat-sam#task-task-sam"),
    );
    expect(screen.getAllByTestId("task-pointer-card")).toHaveLength(1);
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Sam has the task now." }),
    );
    // The picked menu item went with the old pointer: focus goes to the new.
    await waitFor(() =>
      expect(document.activeElement?.id).toBe("task-task-sam"),
    );
  });
  test("stop tracking from the pointer stops the task and says where it stays", async () => {
    const state = { pointers: [pointer()] };
    serveChat({ tasks: () => chatTasks([], state.pointers) });
    const stopped: string[] = [];
    const closed = pointer({
      status: "CANCELLED",
      live_status: "CANCELLED",
      cancel_reason: "untracked",
    });
    const taskReads: string[] = [];
    server.use(
      getStopTrackingTaskMockHandler(({ params }) => {
        stopped.push(String(params.taskId));
        state.pointers = [closed];
        return closed;
      }),
      getGetTaskMockHandler(({ params }) => {
        taskReads.push(String(params.taskId));
        return { ...closed, events: [] };
      }),
    );
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const card = await findPointer();
    await userEvent.click(
      within(card).getByRole("button", { name: "Stop tracking" }),
    );
    expect(await within(card).findByText("Stopped tracking")).toBeDefined();
    expect(stopped).toEqual(["task-max"]);
    expect(
      within(card).getByText(
        "It stays in Max's chat, and nothing shows on Home.",
      ),
    ).toBeDefined();
    expect(
      within(card).getByRole("link", { name: "Open Max's chat" }),
    ).toBeDefined();
    expect(
      within(card).getByRole("button", { name: "Track it" }),
    ).toBeDefined();
    await waitFor(() => expect(document.activeElement).toBe(card));
    // The list says why it closed: no card reads its task again.
    expect(taskReads).toEqual([]);
  });
});

describe("the next step on a finished handed-out task's pointer", () => {
  const STEP = {
    ask: "Want me to draft a reply to each request?",
    button: "Yes, draft the replies",
    title: "Replies to the requests",
    prompt: "Yes, draft the replies",
    cron: null,
    state: "offered" as const,
  };
  const done = pointer({
    status: "DONE",
    live_status: "DONE",
    seen: true,
    standing: null,
    result: { summary: "Finished", files: [] },
    plain_result: true,
    result_lead: "Every request has a named contact.",
    next_step: STEP,
  });

  test("shows as the quiet row, under the result's lead", async () => {
    serveChat({ tasks: () => chatTasks([], [done]) });
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const card = await findPointer();

    expect(
      within(card).getByText("Every request has a named contact."),
    ).toBeDefined();
    const row = within(card).getByRole("group", { name: STEP.ask });
    const yes = within(row).getByRole("button", { name: STEP.button });
    expect(yes.classList.contains("bg-surface")).toBe(true);
    expect(yes.classList.contains("bg-action")).toBe(false);
    expect(within(row).getByRole("button", { name: "Not now" })).toBeDefined();
  });

  test("a yes is answered from here, and its turn runs in the other chat, not this one", async () => {
    const state = { pointers: [done] };
    serveChat({ tasks: () => chatTasks([], state.pointers) });
    const answers: boolean[] = [];
    server.use(
      getAnswerNextStepMockHandler(async ({ request }) => {
        answers.push(((await request.json()) as { accept: boolean }).accept);
        state.pointers = [
          { ...done, next_step: { ...STEP, state: "accepted" } },
        ];
        return { task: state.pointers[0], next_task: null, turn_started: true };
      }),
    );
    chatActions.onBackendTurn.mockReset();
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const card = await findPointer();

    await userEvent.click(
      within(card).getByRole("button", { name: STEP.button }),
    );

    await waitFor(() => expect(answers).toEqual([true]));
    await waitFor(() =>
      expect(within(card).queryByRole("group", { name: STEP.ask })).toBeNull(),
    );
    expect(chatActions.onBackendTurn).not.toHaveBeenCalled();
  });
});
