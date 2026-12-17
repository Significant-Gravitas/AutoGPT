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

function serve(
  reviews: PendingHumanReviewModel[] = [folder("a", "Q3 reports")],
  failFirst = false,
) {
  const sent: Sent[] = [];
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json(reviews),
    ),
    http.post("*/api/review/action", async ({ request }) => {
      sent.push((await request.json()) as Sent);
      if (failFirst && sent.length === 1)
        return HttpResponse.json({ detail: "unavailable" }, { status: 503 });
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

async function noteField(reader = "Otto") {
  return screen.findByRole("textbox", { name: `Note for ${reader}` });
}

afterEach(() => {
  useHeldAnswersStore.setState({ answers: {} });
});

test("a card answered without a note sends what it sent before", async () => {
  const sent = serve();
  renderQueue();

  expect(((await noteField()) as HTMLInputElement).value).toBe("");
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
  ["Reject", false, "Rejected"],
  ["Approve", true, "Approved"],
])(
  "%s sends the note with the decision, in one request, and shows it",
  async (button, approved, receipt) => {
    const sent = serve();
    renderQueue();

    await userEvent.type(await noteField(), "  Use the shared drive instead ");
    await userEvent.click(screen.getByRole("button", { name: button }));

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0].reviews).toEqual([
      expect.objectContaining({
        node_exec_id: "copilot-node-gate-create_folder:a",
        approved,
        message: "Use the shared drive instead",
      }),
    ]);
    // The answer's receipt keeps the note in view until the chat shows it.
    expect(await screen.findByText(`· ${receipt}`)).toBeDefined();
    expect(screen.getByText("“Use the shared drive instead”")).toBeDefined();
  },
);

test("a note left blank sends no message", async () => {
  const sent = serve();
  renderQueue();

  await userEvent.type(await noteField(), "   ");
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].reviews[0]).not.toHaveProperty("message");
});

test("the note field keeps what was typed, and Enter answers nothing", async () => {
  const sent = serve();
  renderQueue();

  const field = (await noteField()) as HTMLInputElement;
  await expectTypingKept(field, "共有ドライブを使って");
  await userEvent.type(field, "{Enter}");

  // Still waiting for an answer: nothing sent, nothing in flight.
  expect(
    (screen.getByRole("button", { name: "Reject" }) as HTMLButtonElement)
      .disabled,
  ).toBe(false);
  expect(screen.getByRole("article").getAttribute("aria-busy")).toBe("false");
  expect(sent).toHaveLength(0);
  expect(screen.queryByText("· Rejected")).toBeNull();
  expect(field.value).toBe("共有ドライブを使って");
});

test("in an Expert's chat the card names the Expert, not Otto", async () => {
  serve([folder("a", "Q3 reports", 6), folder("b", "Invoices", 5)]);
  renderQueue("Frankie");

  expect(
    await screen.findAllByRole("textbox", { name: "Note for Frankie" }),
  ).toHaveLength(2);
  expect(
    screen.getByText(
      "Ask First is on, so Frankie asks before changing anything outside the workspace.",
    ),
  ).toBeDefined();
  await userEvent.click(screen.getByRole("button", { name: "Reject all 2…" }));
  expect(
    screen.getByText("Reject all 2? Frankie will be told none of them ran."),
  ).toBeDefined();
  expect(screen.queryByText(/Otto/)).toBeNull();
});

test("a workflow step's note is sent as the person's message, since its answer wakes no turn", async () => {
  const sent = serve([
    heldReview({
      id: "step",
      tool: "workflow_step",
      args: { input: {} },
      headline: { ask: "Run", object: "Gmail Send" },
    }),
  ]);
  const onSend = vi.fn();
  const onBackendTurn = vi.fn();
  render(
    <CopilotChatActionsProvider onSend={onSend} onBackendTurn={onBackendTurn}>
      <CopilotPendingReviews chatSessionId={CHAT_SESSION} />
    </CopilotChatActionsProvider>,
  );

  await userEvent.type(await noteField(), "Use the shared inbox");
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await waitFor(() =>
    expect(onSend).toHaveBeenCalledWith(
      "Rejected “Run Gmail Send”: Use the shared inbox",
    ),
  );
  expect(onSend).toHaveBeenCalledTimes(1);
  expect(onBackendTurn).not.toHaveBeenCalled();
  expect(sent).toHaveLength(1);
});

test("a batch of a noted step and a held call follows the held call's turn too", async () => {
  serve([
    folder("a", "Q3 reports", 6),
    heldReview({
      id: "step",
      tool: "workflow_step",
      headline: { ask: "Run", object: "Gmail Send" },
    }),
  ]);
  const onSend = vi.fn();
  const onBackendTurn = vi.fn();
  render(
    <CopilotChatActionsProvider onSend={onSend} onBackendTurn={onBackendTurn}>
      <CopilotPendingReviews chatSessionId={CHAT_SESSION} />
    </CopilotChatActionsProvider>,
  );

  const fields = await screen.findAllByRole("textbox", {
    name: "Note for Otto",
  });
  await userEvent.type(fields[1], "Use the shared inbox");
  await userEvent.click(screen.getByRole("button", { name: "Reject all 2…" }));
  await userEvent.click(screen.getByRole("button", { name: "Reject all" }));

  await waitFor(() =>
    expect(onSend).toHaveBeenCalledWith(
      "Rejected “Run Gmail Send”: Use the shared inbox",
    ),
  );
  expect(onBackendTurn).toHaveBeenCalledTimes(1);
});

test("a line with a note keeps its card open, so the note is never sent unseen", async () => {
  serve(
    ["A", "B", "C", "D"].map((name, i) =>
      folder(name, `Folder ${name}`, 9 - i),
    ),
  );
  renderQueue();

  await userEvent.click(
    await screen.findByRole("button", { name: /Folder A$/ }),
  );
  await userEvent.type(await noteField(), "Put it under Finance");
  await userEvent.click(screen.getByRole("button", { name: /Folder B$/ }));

  await waitFor(() =>
    expect(
      screen.getAllByRole("textbox", { name: "Note for Otto" }),
    ).toHaveLength(2),
  );
});

test("a held call's own note is never sent as a second message", async () => {
  const sent = serve();
  const onSend = vi.fn();
  render(
    <CopilotChatActionsProvider onSend={onSend} onBackendTurn={vi.fn()}>
      <CopilotPendingReviews chatSessionId={CHAT_SESSION} />
    </CopilotChatActionsProvider>,
  );

  await userEvent.type(await noteField(), "Use the shared drive instead");
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await screen.findByText("· Rejected");
  expect(sent).toHaveLength(1);
  expect(onSend).not.toHaveBeenCalled();
});

test("a send that failed keeps the note, and the retry sends it", async () => {
  const sent = serve(undefined, true);
  renderQueue();

  await userEvent.type(await noteField(), "Use the shared drive instead");
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));
  await screen.findByRole("alert");

  expect(((await noteField()) as HTMLInputElement).value).toBe(
    "Use the shared drive instead",
  );
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await waitFor(() => expect(sent).toHaveLength(2));
  expect(sent[1].reviews[0]).toMatchObject({
    message: "Use the shared drive instead",
  });
});

test("answering several cards at once sends each card's own note", async () => {
  const sent = serve([
    folder("a", "Q3 reports", 6),
    folder("b", "Invoices", 5),
  ]);
  renderQueue();

  const [first] = await screen.findAllByRole("textbox", {
    name: "Note for Otto",
  });
  await userEvent.type(first, "Put it under Finance");
  await userEvent.click(screen.getByRole("button", { name: "Approve both" }));

  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].reviews).toEqual([
    expect.objectContaining({
      node_exec_id: "copilot-node-gate-create_folder:a",
      message: "Put it under Finance",
    }),
    expect.not.objectContaining({ message: expect.anything() }),
  ]);
});
