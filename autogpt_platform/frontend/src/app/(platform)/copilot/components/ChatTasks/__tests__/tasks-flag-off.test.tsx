import { server } from "@/mocks/mock-server";
import { cleanup, screen, waitFor } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { folder } from "../../ApprovalQueue/__tests__/fixtures";
import { flags, renderChat, serveChat } from "./chatHarness";
import {
  SESSION,
  assistantRow,
  chatTasks,
  resultRow,
  taskView,
  userRow,
  wakeRow,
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

const ROWS = [
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I need one thing from you to keep going."),
  userRow(4, "Different topic: how fast should I answer?"),
  assistantRow(5, "One working day."),
  wakeRow(6),
  resultRow(7, "review-1"),
  assistantRow(8, "All 10 are sent."),
];

const requested: string[] = [];
function record({ request }: { request: Request }) {
  requested.push(new URL(request.url).pathname);
}

beforeEach(() => {
  flags.tasks = false;
  requested.length = 0;
  server.events.on("request:start", record);
});

afterEach(() => {
  server.events.removeListener("request:start", record);
  cleanup();
  flags.tasks = true;
});

describe("the chat with tasks off", () => {
  test("asks for no tasks and draws no task card, quote or pointer", async () => {
    const review = folder("q1", "Quotes");
    serveChat({
      reviews: [review],
      tasks: chatTasks(
        [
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
          taskView({ id: "task-stuck", status: "STUCK", live_status: "STUCK" }),
        ],
        [
          taskView({
            id: "task-pointer",
            session_id: "chat-sam",
            from_session_id: SESSION,
            status: "CANCELLED",
            live_status: "CANCELLED",
            cancel_reason: "untracked",
          }),
        ],
      ),
    });
    const { container } = renderChat(ROWS);

    // The chat's own approval queue shows every card, as it always has.
    expect(
      await screen.findByRole("region", { name: "Waiting for you" }),
    ).toBeDefined();
    expect(screen.getByText("Quotes")).toBeDefined();
    await waitFor(() =>
      expect(requested.some((path) => path.includes("/api/review/"))).toBe(
        true,
      ),
    );

    expect(requested.filter((path) => path.includes("/api/tasks"))).toEqual([]);
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
    expect(screen.queryByTestId("task-pointer-card")).toBeNull();
    expect(screen.queryByTestId("task-quote")).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Track this chat" }),
    ).toBeNull();
    expect(screen.queryByRole("button", { name: "Track it" })).toBeNull();
    expect(screen.queryByRole("button", { name: /try again/i })).toBeNull();
    expect(requested.filter((path) => path.endsWith("/continue"))).toEqual([]);
    // Each transcript row holds just its message, nothing around it.
    for (const row of container.querySelectorAll("[data-key]")) {
      expect(row.children).toHaveLength(1);
    }
  });

  test("a shared, read-only chat asks for no tasks even with tasks on", async () => {
    flags.tasks = true;
    serveChat({ tasks: chatTasks([taskView()]) });
    renderChat(ROWS, { readOnly: true });
    await screen.findByText("All 10 are sent.");
    expect(requested.filter((path) => path.includes("/api/tasks"))).toEqual([]);
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
  });

  test("when the flag answers on, the transcript stays mounted and adds the cards", async () => {
    serveChat({ tasks: chatTasks([taskView({ start_sequence: 2 })]) });
    const view = renderChat(ROWS);
    const before = await screen.findByText("All 10 are sent.");
    flags.tasks = true;
    view.rerenderChat(ROWS);
    expect(
      await screen.findByRole("article", {
        name: "Follow up on 10 open quotes",
      }),
    ).toBeDefined();
    // The same node: the chat kept its place, scroll and state.
    expect(screen.getByText("All 10 are sent.")).toBe(before);
  });
});
