import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "../../CopilotPendingReviews/CopilotPendingReviews";
import { useHeldAnswersStore } from "../heldAnswersStore";
import { CHAT_SESSION, folder } from "./fixtures";

// The server's list: a review leaves it once it is answered.
let waiting: PendingHumanReviewModel[] = [];

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json(waiting),
    ),
    http.post("*/api/review/action", async ({ request }) => {
      const { reviews } = (await request.json()) as {
        reviews: { node_exec_id: string }[];
      };
      const answered = new Set(reviews.map((r) => r.node_exec_id));
      waiting = waiting.filter((r) => !answered.has(r.node_exec_id));
      return HttpResponse.json({
        approved_count: reviews.length,
        rejected_count: 0,
        failed_count: 0,
      });
    }),
  );
});

afterEach(() => {
  vi.useRealTimers();
  useHeldAnswersStore.setState({ answers: {} });
});

test("the box leaves about a second after its last card is answered", async () => {
  waiting = [folder("a", "Q3 reports")];
  const user = renderQueue();

  await approve(user, "Create library folder Q3 reports");
  const answeredAt = Date.now();
  for (let i = 0; i < 30 && box(); i++) await advance(100);

  expect(box()).toBeNull();
  expect(Date.now() - answeredAt).toBeGreaterThanOrEqual(900);
});

test("the box and its receipts stay while a card still waits", async () => {
  waiting = [folder("a", "Q3 reports"), folder("b", "Invoices")];
  const user = renderQueue();

  await approve(user, "Create library folder Q3 reports");
  await advance(5000);

  expect(box()).not.toBeNull();
  expect(screen.getByText("· Approved")).toBeDefined();
  expect(
    screen.getByRole("heading", { name: "Create library folder Invoices" }),
  ).toBeDefined();
});

test("a new held call brings the box back without the earlier receipt", async () => {
  waiting = [folder("a", "Q3 reports")];
  const user = renderQueue();

  await approve(user, "Create library folder Q3 reports");
  await advance(1500);
  expect(box()).toBeNull();

  waiting = [folder("b", "Invoices")];
  await advance(2500);

  expect(
    await screen.findByRole("heading", {
      name: "Create library folder Invoices",
    }),
  ).toBeDefined();
  expect(screen.queryByText("· Approved")).toBeNull();
});

test.each([
  ["answered here", true, "· Approved"],
  ["answered elsewhere", false, "· Answered elsewhere"],
])(
  "a call %s that Otto asks again under the same id waits again",
  async (_, answerHere, receipt) => {
    const name = "Create library folder Q3 reports";
    const asked = folder("a", "Q3 reports");
    const other = folder("b", "Invoices");
    waiting = [asked, other];
    const user = renderQueue();
    await screen.findByRole("heading", { name });
    if (answerHere) await approve(user, name);
    waiting = [other];
    await advance(2500);
    expect(await screen.findByText(receipt)).toBeDefined();
    expect(screen.queryByRole("heading", { name })).toBeNull();

    // The gate deletes a decided card, so the same call gets its old id back.
    waiting = [other, asked];
    await advance(2500);
    expect(await findApproveButton(name)).toBeDefined();
    expect(screen.queryByText(receipt)).toBeNull();

    waiting = [other];
    await advance(2500);
    expect(await screen.findByText("· Answered elsewhere")).toBeDefined();
  },
);

test("an answered card stays answered while the server's list still has it", async () => {
  server.use(
    http.post("*/api/review/action", () =>
      HttpResponse.json({
        approved_count: 1,
        rejected_count: 0,
        failed_count: 0,
      }),
    ),
  );
  waiting = [folder("a", "Q3 reports"), folder("b", "Invoices")];
  const user = renderQueue();

  await approve(user, "Create library folder Q3 reports");
  await advance(5000);

  expect(screen.getByText("· Approved")).toBeDefined();
  expect(screen.getAllByRole("button", { name: "Approve" })).toHaveLength(1);
});

test("an answer to a call asked again can be continued with, as the first was", async () => {
  let continues = 0;
  server.use(
    http.post(`*/api/review/session/${CHAT_SESSION}/continue`, () => {
      continues += 1;
      return new HttpResponse(null, { status: 204 });
    }),
  );
  const asked = folder("a", "Q3 reports");
  const other = folder("b", "Invoices");
  waiting = [asked, other];
  const user = renderQueue();
  await approve(user, "Create library folder Q3 reports");
  await user.click(
    await screen.findByRole("button", { name: "Close and continue" }),
  );
  await waitFor(() => expect(continues).toBe(1));
  await advance(2500);

  waiting = [other, asked];
  await advance(2500);
  await user.click(await findApproveButton("Create library folder Q3 reports"));
  // Only the card left waiting before is left, so the box folds over it again.
  await user.click(
    await screen.findByRole("button", { name: "Show waiting cards" }),
  );
  await user.click(
    await screen.findByRole("button", { name: "Close and continue" }),
  );

  await waitFor(() => expect(continues).toBe(2));
});

test("an open review dialog keeps its answers past the linger, and the box leaves once it closes", async () => {
  waiting = [folder("a", "Q3 reports"), folder("b", "Invoices")];
  const user = renderQueue();

  await user.click(await screen.findByRole("button", { name: "Review all" }));
  const dialog = await screen.findByRole("dialog");
  await user.click(within(dialog).getByRole("button", { name: "Approve" }));
  await within(dialog).findByRole("heading", {
    name: "Create library folder Invoices",
  });
  await user.click(within(dialog).getByRole("button", { name: "Approve" }));
  await within(dialog).findByText("All 2 reviewed");
  await advance(3000);

  expect(within(dialog).getByText("All 2 reviewed")).toBeDefined();
  expect(box()).not.toBeNull();

  await user.click(within(dialog).getByRole("button", { name: "Done" }));
  await advance(1500);

  expect(box()).toBeNull();
});

function renderQueue() {
  render(
    <CopilotChatActionsProvider onSend={vi.fn()} onBackendTurn={vi.fn()}>
      <CopilotPendingReviews
        organizationId={null}
        teamId={null}
        chatSessionId={CHAT_SESSION}
      />
    </CopilotChatActionsProvider>,
  );
  return userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
}

function box() {
  return screen.queryByRole("region", { name: "Waiting for you" });
}

async function approve(user: ReturnType<typeof userEvent.setup>, name: string) {
  await user.click(await findApproveButton(name));
  await screen.findByText("· Approved");
}

async function findApproveButton(name: string) {
  const card = (await screen.findByRole("heading", { name })).closest("li")!;
  return within(card).findByRole("button", { name: "Approve" });
}

async function advance(ms: number) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}
