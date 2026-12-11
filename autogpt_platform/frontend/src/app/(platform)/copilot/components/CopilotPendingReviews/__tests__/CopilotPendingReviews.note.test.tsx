import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, expect, test, vi } from "vitest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import type { RunReviewTarget } from "../../ChatMessagesContainer/helpers";
import { CopilotPendingReviews } from "../CopilotPendingReviews";
import { personsWords } from "../helpers";

const { toastSpy } = vi.hoisted(() => ({ toastSpy: vi.fn() }));
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: toastSpy,
  useToast: () => ({ toast: toastSpy, dismiss: vi.fn() }),
}));

beforeEach(() => sessionStorage.clear());

// The yellow "Your review is needed" card, as an MCP call raises it.
function mcpReview(
  overrides: Partial<PendingHumanReviewModel> = {},
): PendingHumanReviewModel {
  return {
    node_exec_id: "copilot-node-mcp:ab12",
    node_id: "copilot-node-mcp",
    user_id: "u-1",
    session_id: "chat-1",
    graph_exec_id: null,
    graph_id: null,
    graph_version: null,
    payload: { title: "Fix the login page" },
    instructions: "create_issue on mcp.linear.app",
    editable: false,
    status: "WAITING",
    created_at: new Date(),
    ...overrides,
  };
}

function serve(reviews: PendingHumanReviewModel[]) {
  const sent: Record<string, unknown>[] = [];
  let waiting = reviews;
  const list = () => HttpResponse.json(waiting);
  server.use(
    http.get("*/api/review/session/chat-1", list),
    http.get("*/api/review/execution/:id", list),
    http.post("*/api/review/action", async ({ request }) => {
      const body = (await request.json()) as {
        reviews: { node_exec_id: string; approved: boolean }[];
      };
      sent.push(...body.reviews);
      const ids = body.reviews.map((r) => r.node_exec_id);
      waiting = waiting.filter((r) => !ids.includes(r.node_exec_id));
      return HttpResponse.json({
        approved_count: ids.length,
        rejected_count: 0,
        failed_count: 0,
      });
    }),
  );
  return sent;
}

function renderChat({
  assistantName = "Otto",
  runs,
}: { assistantName?: string; runs?: RunReviewTarget[] } = {}) {
  const onSend = vi.fn();
  render(
    <CopilotChatActionsProvider
      onSend={onSend}
      onBackendTurn={vi.fn()}
      assistantName={assistantName}
    >
      {runs ? (
        <CopilotPendingReviews runs={runs} />
      ) : (
        <CopilotPendingReviews chatSessionId="chat-1" />
      )}
    </CopilotChatActionsProvider>,
  );
  return onSend;
}

async function sentMessage(onSend: ReturnType<typeof vi.fn>) {
  await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1), {
    timeout: 5000,
  });
  return onSend.mock.calls[0][0] as string;
}

test("a rejection's note is the person's message, in the one turn it starts", async () => {
  const sent = serve([mcpReview()]);
  const onSend = renderChat();

  await userEvent.type(
    await screen.findByRole("textbox", { name: "Note for Otto" }),
    " Use the shared drive instead ",
  );
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  expect(await sentMessage(onSend)).toBe(
    "Rejected: Use the shared drive instead",
  );
  expect(sent).toEqual([
    expect.objectContaining({
      approved: false,
      message: "Use the shared drive instead",
    }),
  ]);
});

test("an approval's note opens the message that resumes the call", async () => {
  const sent = serve([mcpReview()]);
  const onSend = renderChat();

  await userEvent.type(
    await screen.findByRole("textbox", { name: "Note for Otto" }),
    "Then assign it to Sam",
  );
  await userEvent.click(screen.getByRole("button", { name: "Approve" }));

  const message = await sentMessage(onSend);
  expect(message).toMatch(/^Approved: Then assign it to Sam\n\n/);
  expect(message).toContain("resume_capability");
  expect(message).not.toContain("no further action is needed");
  // Otto reads all of it; the chat draws only what the person wrote.
  expect(personsWords(message)).toBe("Approved: Then assign it to Sam");
  expect(sent[0]).toMatchObject({ message: "Then assign it to Sam" });
});

test.each(["Approve", "Reject"])(
  "%s with a blank note sends what it sent before",
  async (button) => {
    const sent = serve([mcpReview()]);
    const onSend = renderChat();

    await userEvent.type(
      await screen.findByRole("textbox", { name: "Note for Otto" }),
      "   ",
    );
    await userEvent.click(screen.getByRole("button", { name: button }));

    expect(await sentMessage(onSend)).toBe(
      "All pending reviews have been processed. " +
        "For any approved reviews, call resume_capability with the corresponding review_id to execute them. " +
        "For rejected reviews, no further action is needed.",
    );
    expect(sent[0]).not.toHaveProperty("message");
  },
);

const slackReview = mcpReview({
  node_exec_id: "copilot-node-mcp2:cd34",
  node_id: "copilot-node-mcp2",
  instructions: "send_message on mcp.slack.com",
});

test("a note is sent at once while other reviews wait, so leaving the chat can't lose it", async () => {
  serve([mcpReview(), slackReview]);
  const onSend = renderChat();

  const [first] = await screen.findAllByRole("textbox", {
    name: "Note for Otto",
  });
  await userEvent.type(first, "Use the shared drive instead");
  await userEvent.click(screen.getAllByRole("button", { name: "Reject" })[0]);

  expect(await sentMessage(onSend)).toBe(
    "Rejected “create_issue on mcp.linear.app”: Use the shared drive instead",
  );
  await userEvent.click(screen.getByRole("button", { name: "Approve" }));
  await waitFor(() => expect(onSend).toHaveBeenCalledTimes(2), {
    timeout: 5000,
  });
  expect(onSend.mock.calls[1][0]).toMatch(
    /^All pending reviews have been processed\. .*resume_capability/,
  );
});

test.each([
  ["", false],
  [", after a reload", true],
])(
  "a last rejection's note still has an earlier approval resumed%s",
  async (_when, reload) => {
    serve([mcpReview(), slackReview]);
    let onSend = renderChat();

    await userEvent.click(
      (await screen.findAllByRole("button", { name: "Approve" }))[0],
    );
    await waitFor(() =>
      expect(screen.getAllByRole("button", { name: "Approve" })).toHaveLength(
        1,
      ),
    );
    // Settled: the chat knows an answer waits for the review still here.
    await waitFor(
      () =>
        expect(sessionStorage.getItem("chat_unheard_answers")).toBe("chat-1"),
      { timeout: 5000 },
    );
    expect(onSend).not.toHaveBeenCalled();
    if (reload) {
      cleanup();
      onSend = renderChat();
    }
    const field = await screen.findByRole("textbox", { name: "Note for Otto" });
    await waitFor(() =>
      expect((field as HTMLInputElement).disabled).toBe(false),
    );
    await userEvent.type(field, "Email them instead");
    await userEvent.click(screen.getByRole("button", { name: "Reject" }));

    expect(await sentMessage(onSend)).toMatch(
      /^Rejected “send_message on mcp\.slack\.com”: Email them instead\n\n.*resume_capability/,
    );
  },
);

test("another service's long title is quoted as one short line", async () => {
  serve([
    mcpReview({ instructions: `Run\n\nthis tool ${"x".repeat(200)}` }),
    slackReview,
  ]);
  const onSend = renderChat();

  const [first] = await screen.findAllByRole("textbox", {
    name: "Note for Otto",
  });
  await userEvent.type(first, "No");
  await userEvent.click(screen.getAllByRole("button", { name: "Reject" })[0]);

  const message = await sentMessage(onSend);
  expect(message).toMatch(/^Rejected “Run this tool x+…”: No$/);
  expect(message.length).toBeLessThan(110);
});

test("a note the chat fails to send is handed back to the person", async () => {
  serve([mcpReview()]);
  const onSend = renderChat();
  onSend.mockRejectedValue(new Error("offline"));

  await userEvent.type(
    await screen.findByRole("textbox", { name: "Note for Otto" }),
    "Use the shared drive instead",
  );
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await waitFor(
    () =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Your answer was saved, but your note wasn't sent",
          description:
            "Send it as a message: Rejected: Use the shared drive instead",
        }),
      ),
    { timeout: 5000 },
  );
});

test("a workflow run's note opens the message about the run", async () => {
  const sent = serve([
    mcpReview({
      session_id: null,
      graph_exec_id: "exec-9",
      graph_id: "g-1",
      graph_version: 1,
      action: "Send Email",
    }),
  ]);
  const onSend = renderChat({ runs: [{ graphExecId: "exec-9" }] });

  await userEvent.type(
    await screen.findByRole("textbox", { name: "Note for Otto" }),
    "Wrong customer",
  );
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  const message = await sentMessage(onSend);
  expect(message).toMatch(/^Rejected: Wrong customer\n\n/);
  expect(message).toContain('execution_id="exec-9"');
  expect(personsWords(message)).toBe("Rejected: Wrong customer");
  expect(sent[0]).toMatchObject({ message: "Wrong customer" });
});

test("in an Expert's chat the note is for the Expert, and keeps what is typed", async () => {
  serve([mcpReview()]);
  renderChat({ assistantName: "Frankie" });

  const field = (await screen.findByRole("textbox", {
    name: "Note for Frankie",
  })) as HTMLInputElement;
  await expectTypingKept(field, "共有ドライブを使って");
  expect(screen.queryByRole("textbox", { name: "Note for Otto" })).toBeNull();
});
