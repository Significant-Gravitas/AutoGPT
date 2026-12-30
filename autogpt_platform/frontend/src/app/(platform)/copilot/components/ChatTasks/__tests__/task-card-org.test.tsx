import { getGetV2GetPendingReviewsForChatSessionMockHandler } from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { cleanup, screen, within } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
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

// A task card in a team's chat reads its approvals where the chat's own
// queue reads them: in the chat's organization and team.

const ROWS = [
  userRow(2, "Can you sort the quotes into folders?"),
  assistantRow(3, "I'm on it."),
];
const QUOTES = folder("q1", "Quotes");

beforeEach(() => {
  flags.tasks = true;
  useOrgTeamStore.setState({
    activeOrgID: "org-acme",
    activeTeamID: "team-sales",
    isLoaded: true,
  });
});

afterEach(() => {
  cleanup();
});

test("a task card in a team's chat shows the approval it waits on", async () => {
  serveChat({
    tasks: chatTasks([
      taskView({
        start_sequence: 2,
        status: "NEEDS_YOU",
        live_status: "NEEDS_YOU",
        approvals: [
          {
            review_id: QUOTES.node_exec_id,
            tool_call_id: "call-q1",
            waiting: true,
          },
        ],
      }),
    ]),
  });
  const asked: (string | null)[] = [];
  server.use(
    getGetV2GetPendingReviewsForChatSessionMockHandler(({ request }) => {
      const org = request.headers.get("X-Org-Id");
      const team = request.headers.get("X-Team-Id");
      asked.push(`${org}/${team}`);
      return org === "org-acme" && team === "team-sales" ? [QUOTES] : [];
    }),
  );
  renderChat(ROWS);

  const card = await screen.findByRole("article", {
    name: "Follow up on 10 open quotes",
  });
  expect(await within(card).findByText("Quotes")).toBeDefined();
  expect(within(card).queryByText(/Already answered/)).toBeNull();
  expect(asked.every((scope) => scope === "org-acme/team-sales")).toBe(true);
});
