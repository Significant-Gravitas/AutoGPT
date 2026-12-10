import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, expect, test, vi } from "vitest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "../../CopilotPendingReviews/CopilotPendingReviews";
import { useHeldAnswersStore } from "../heldAnswersStore";
import { CHAT_SESSION, folder, heldReview } from "./fixtures";

type Sent = { reviews: Record<string, unknown>[] };

function serve(review: PendingHumanReviewModel = folder("a", "Q3 reports")) {
  const sent: Sent[] = [];
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json([review]),
    ),
    http.post("*/api/review/action", async ({ request }) => {
      sent.push((await request.json()) as Sent);
      return HttpResponse.json({
        approved_count: 1,
        rejected_count: 0,
        failed_count: 0,
      });
    }),
  );
  return sent;
}

function renderQueue(expertName: string | null = null) {
  render(
    <CopilotChatActionsProvider onSend={vi.fn()} onBackendTurn={vi.fn()}>
      <CopilotPendingReviews
        chatSessionId={CHAT_SESSION}
        expertName={expertName}
      />
    </CopilotChatActionsProvider>,
  );
}

async function openNote(reader = "Otto") {
  await userEvent.click(
    await screen.findByRole("button", { name: "Add a note" }),
  );
  return screen.getByRole("textbox", { name: `Note for ${reader}` });
}

afterEach(() => {
  useHeldAnswersStore.setState({ answers: {} });
});

test("a card answered without a note sends what it sent before", async () => {
  const sent = serve();
  renderQueue();

  expect(
    await screen.findByRole("button", { name: "Add a note" }),
  ).toBeDefined();
  expect(screen.queryByRole("textbox")).toBeNull();
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].reviews).toEqual([
    {
      node_exec_id: "copilot-node-gate-create_folder:a",
      approved: false,
      chat_rule: null,
    },
  ]);
});

test.each([
  ["Reject", false],
  ["Approve", true],
])(
  "%s sends the note with the decision, in one request",
  async (button, approved) => {
    const sent = serve();
    renderQueue();

    const field = await openNote();
    await userEvent.type(field, "  Use the shared drive instead ");
    await userEvent.click(screen.getByRole("button", { name: button }));

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0].reviews).toEqual([
      expect.objectContaining({
        node_exec_id: "copilot-node-gate-create_folder:a",
        approved,
        message: "Use the shared drive instead",
      }),
    ]);
  },
);

test("a note left empty sends no message", async () => {
  const sent = serve();
  renderQueue();

  const field = await openNote();
  await userEvent.type(field, "   ");
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].reviews[0]).not.toHaveProperty("message");
});

test("the note field keeps what was typed, and Enter answers nothing", async () => {
  const sent = serve();
  renderQueue();

  const field = (await openNote()) as HTMLInputElement;
  expect(document.activeElement).toBe(field);
  await expectTypingKept(field, "共有ドライブを使って");
  await userEvent.type(field, "{Enter}");

  expect(sent).toHaveLength(0);
  expect(field.value).toBe("共有ドライブを使って");
});

test("Escape on an empty note puts the link back", async () => {
  serve();
  renderQueue();

  await openNote();
  await userEvent.keyboard("{Escape}");

  expect(screen.queryByRole("textbox")).toBeNull();
  expect(screen.getByRole("button", { name: "Add a note" })).toBeDefined();
});

test("in an Expert's chat the note is addressed to the Expert", async () => {
  serve();
  renderQueue("Frankie");

  expect(await openNote("Frankie")).toBeDefined();
});

test("a workflow step's card offers no note, since its answer goes to the run", async () => {
  serve(heldReview({ id: "step", tool: "workflow_step", args: { input: {} } }));
  renderQueue();

  await screen.findByRole("button", { name: "Reject" });
  expect(screen.queryByRole("button", { name: "Add a note" })).toBeNull();
});
