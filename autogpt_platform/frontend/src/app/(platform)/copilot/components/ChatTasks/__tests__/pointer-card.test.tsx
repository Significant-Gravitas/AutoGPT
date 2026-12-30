import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { getMarkTaskSeenMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import { flags, renderChat, serveChat } from "./chatHarness";
import { ShownAtOnce } from "./chatMocks";
import {
  OTTO_SESSION,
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
  vi.unstubAllGlobals();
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

describe("the pointer card in the chat that handed the work over", () => {
  test("says who has it, where it stands and links to their chat", async () => {
    serveChat({ tasks: chatTasks([], [pointer()]) });
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const card = await findPointer();
    expect(within(card).getByText("Max, Sales Development Rep")).toBeDefined();
    expect(within(card).getByText("Reading the 8 requests")).toBeDefined();
    expect(within(card).getByText("It runs in Max's chat.")).toBeDefined();
    const link = within(card).getByRole("link", { name: "Open Max's chat" });
    expect(link.getAttribute("href")).toBe(
      "/home?sessionId=chat-max#task-task-max",
    );
    // Max's chat lands on the card itself: Next's own scroll to the
    // `#task-` mark would first scroll the card, and the boxes around it,
    // into view.
    expect(link.getAttribute("data-scroll")).toBe("false");
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
  });
  test("a pointer to a chat in another team opens it in that team", async () => {
    serveChat({
      tasks: chatTasks(
        [],
        [pointer({ organization_id: "org-acme", team_id: "team-ops" })],
      ),
    });
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const card = await findPointer();
    const link = within(card).getByRole("link", { name: "Open Max's chat" });
    expect(link.getAttribute("href")).toBe(
      "/home?sessionId=chat-max&organizationId=org-acme&teamId=team-ops#task-task-max",
    );
  });
  test("Otto's pointer showing a finished result marks it seen", async () => {
    const seen: string[] = [];
    vi.stubGlobal("IntersectionObserver", ShownAtOnce);
    const finished = pointer({
      status: "DONE",
      live_status: "DONE",
      result: {
        summary: "8 follow-ups sent.",
        files: [{ id: "file-1", name: "follow-ups.csv" }],
      },
    });
    server.use(
      getMarkTaskSeenMockHandler(({ params }) => {
        seen.push(String(params.taskId));
        return { ...finished, seen: true };
      }),
    );
    serveChat({ tasks: chatTasks([], [finished]) });
    renderChat(ROWS, { sessionID: OTTO_SESSION });

    const card = await findPointer();
    expect(within(card).getByText("8 follow-ups sent.")).toBeDefined();
    await waitFor(() => expect(seen).toEqual(["task-max"]));
  });
  test("Otto's pointer to a result already seen does not mark it again", async () => {
    const seen: string[] = [];
    vi.stubGlobal("IntersectionObserver", ShownAtOnce);
    server.use(
      getMarkTaskSeenMockHandler(({ params }) => {
        seen.push(String(params.taskId));
        return pointer({ status: "DONE", live_status: "DONE", seen: true });
      }),
    );
    serveChat({
      tasks: chatTasks(
        [],
        [
          pointer({
            status: "DONE",
            live_status: "DONE",
            seen: true,
            result: { summary: "8 follow-ups sent.", files: [] },
          }),
        ],
      ),
    });
    renderChat(ROWS, { sessionID: OTTO_SESSION });

    const card = await findPointer();
    expect(within(card).getByText("8 follow-ups sent.")).toBeDefined();
    expect(seen).toEqual([]);
  });
  test("its dot is still while the other chat runs no turn", async () => {
    serveChat({ tasks: chatTasks([], [pointer({ chat_running: false })]) });
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const line = within(await findPointer()).getByTestId("expert-task-line");
    expect(line.querySelector(".motion-safe\\:animate-pulse")).toBeNull();
  });
  test("its dot pulses while the other chat runs a turn", async () => {
    serveChat({ tasks: chatTasks([], [pointer({ chat_running: true })]) });
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const line = within(await findPointer()).getByTestId("expert-task-line");
    expect(line.querySelector(".motion-safe\\:animate-pulse")).not.toBeNull();
  });
  test("its dot never pulses while the task waits for the person", async () => {
    serveChat({
      tasks: chatTasks(
        [],
        [
          pointer({
            status: "NEEDS_YOU",
            live_status: "NEEDS_YOU",
            chat_running: true,
            waiting_on: "Your answer",
          }),
        ],
      ),
    });
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const line = within(await findPointer()).getByTestId("expert-task-line");
    expect(line.querySelector(".motion-safe\\:animate-pulse")).toBeNull();
  });
  test.each([
    ["Your answer", "Waiting on your answer"],
    ["Your OK on 1 action", "Waiting on your OK on 1 action"],
    ["You to connect an account", "Waiting on you to connect an account"],
  ])(
    "a task waiting on %j says so as a fact, not in the Expert's voice",
    async (waitingOn, line) => {
      // The Expert speaks in its own chat; here the card only reports.
      serveChat({
        tasks: chatTasks(
          [],
          [
            pointer({
              status: "NEEDS_YOU",
              live_status: "NEEDS_YOU",
              waiting_on: waitingOn,
            }),
          ],
        ),
      });
      renderChat(ROWS, { sessionID: OTTO_SESSION });
      const card = await findPointer();
      expect(within(card).getByText(line)).toBeDefined();
      expect(within(card).queryByText(/^I need/)).toBeNull();
      expect(within(card).getByText("It runs in Max's chat.")).toBeDefined();
    },
  );
  test("a task that repeats on a schedule is not offered to anyone else", async () => {
    serveChat({
      tasks: chatTasks(
        [],
        [pointer({ status: "SCHEDULED", live_status: "SCHEDULED" })],
      ),
    });
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const card = await findPointer();
    expect(
      within(card).getByRole("button", { name: "Stop tracking" }),
    ).toBeDefined();
    expect(
      within(card).queryByRole("button", { name: "Give it to someone else" }),
    ).toBeNull();
  });
  test.each([
    [
      "Wait until the current step finishes, then try again.",
      "Max is in the middle of a step. Try again when it's done.",
    ],
    [
      "This task repeats on a schedule, so it stays with its Expert.",
      "It repeats on a schedule, so it stays with Max.",
    ],
  ])(
    "a refused move (%s) is explained in plain words",
    async (detail, said) => {
      serveChat({ tasks: chatTasks([], [pointer()]) });
      server.use(
        http.post("/api/proxy/api/tasks/:taskId/reassign", () =>
          HttpResponse.json({ detail }, { status: 409 }),
        ),
      );
      renderChat(ROWS, { sessionID: OTTO_SESSION });
      await giveTo(await findPointer(), "Sam");
      await waitFor(() =>
        expect(toast).toHaveBeenCalledWith({
          title: "Couldn't give it to Sam",
          description: said,
          variant: "destructive",
        }),
      );
      expect(await findPointer()).toBeDefined();
    },
  );
  test("the team to pick from leaves out who has it now", async () => {
    serveChat({ tasks: chatTasks([], [pointer()]) });
    renderChat(ROWS, { sessionID: OTTO_SESSION });
    const card = await findPointer();
    await userEvent.click(
      within(card).getByRole("button", { name: "Give it to someone else" }),
    );
    const items = await screen.findAllByRole("menuitem");
    expect(items.map((item) => item.getAttribute("aria-label"))).toEqual([
      "Give it to Sam, Executive Assistant",
    ]);
  });
});
