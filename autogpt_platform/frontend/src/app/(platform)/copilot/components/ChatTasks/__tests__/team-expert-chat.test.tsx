import { server } from "@/mocks/mock-server";
import { cleanup, screen, waitFor } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { renderChat, serveChat } from "./chatHarness";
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

// A chat with a team's Expert works for the team, so the person cannot
// track it as a task of theirs: with tasks on it reads as with tasks off.

const ROWS = [
  userRow(2, "Send the weekly numbers to the team."),
  assistantRow(3, "Sent to the team."),
];

const requested: string[] = [];
function record({ request }: { request: Request }) {
  requested.push(new URL(request.url).pathname);
}

beforeEach(() => {
  requested.length = 0;
  server.events.on("request:start", record);
});

afterEach(() => {
  server.events.removeListener("request:start", record);
  cleanup();
});

describe("a chat with a team's Expert, with tasks on", () => {
  test("asks for no tasks and offers no task card or Track this chat", async () => {
    serveChat({
      tasks: chatTasks([
        taskView({ status: "NEEDS_YOU", live_status: "NEEDS_YOU" }),
        taskView({
          id: "task-untracked",
          status: "CANCELLED",
          live_status: "CANCELLED",
          cancel_reason: "untracked",
        }),
      ]),
    });
    renderChat(ROWS, { isTeamExpertChat: true });

    await screen.findByText("Sent to the team.");
    // The chat's own approval queue still asks, as it always has.
    await waitFor(() =>
      expect(requested.some((path) => path.includes("/api/review/"))).toBe(
        true,
      ),
    );
    expect(requested.filter((path) => path.includes("/api/tasks"))).toEqual([]);
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
    expect(screen.queryByTestId("task-pointer-card")).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Track this chat" }),
    ).toBeNull();
  });
});
