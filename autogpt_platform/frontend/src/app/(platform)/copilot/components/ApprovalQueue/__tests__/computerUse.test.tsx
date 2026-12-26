import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, test, vi } from "vitest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "../../CopilotPendingReviews/CopilotPendingReviews";
import { CHAT_SESSION, realCard } from "./fixtures";

const COMPUTER_USE = "computer use on “OFFICE-PC”";

function copies(story: string, count: number) {
  return Array.from({ length: count }, (_, i) => {
    const review = realCard(story);
    return { ...review, node_exec_id: `${review.node_exec_id}${i}` };
  });
}

function renderQueue(reviews: PendingHumanReviewModel[]) {
  const sent: { reviews: Record<string, unknown>[] }[] = [];
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json(reviews),
    ),
    http.post("*/api/review/action", async ({ request }) => {
      sent.push((await request.json()) as (typeof sent)[number]);
      return HttpResponse.json({
        approved_count: 1,
        rejected_count: 0,
        failed_count: 0,
      });
    }),
  );
  render(
    <CopilotChatActionsProvider onSend={vi.fn()} onBackendTurn={vi.fn()}>
      <CopilotPendingReviews
        organizationId={null}
        teamId={null}
        chatSessionId={CHAT_SESSION}
      />
    </CopilotChatActionsProvider>,
  );
  return sent;
}

async function openMenu() {
  await userEvent.click(
    await screen.findByRole("button", { name: "More ways to approve" }),
  );
}

test("the main button says its yes is for the chat, and sends just that", async () => {
  const review = realCard("Computer Use");
  const sent = renderQueue([review]);

  await userEvent.click(
    await screen.findByRole("button", { name: "Approve for this chat" }),
  );

  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].reviews).toEqual([
    {
      node_exec_id: review.node_exec_id,
      approved: true,
      chat_rule: "allow",
      chat_rule_scope: "chat",
    },
  ]);
});

test("a no sends no rule", async () => {
  const review = realCard("Computer Use");
  const sent = renderQueue([review]);

  await userEvent.click(await screen.findByRole("button", { name: "Reject" }));

  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].reviews).toEqual([
    { node_exec_id: review.node_exec_id, approved: false, chat_rule: null },
  ]);
});

test("the card says what computer use is, and nothing of the driver's call", async () => {
  const review = realCard("Computer Use");
  expect(JSON.stringify(review.payload)).toMatch(/get_window_state.*4821/);
  renderQueue([review]);

  expect(
    await screen.findByRole("heading", { name: "Use your computer OFFICE-PC" }),
  ).toBeDefined();
  const card = screen.getByRole("region", { name: "Waiting for you" });
  expect(card.textContent).toContain(
    "Otto can see what is on this computer's screen, and click and type in its apps. That reaches past the folder you shared, so he asks first.",
  );
  expect(card.textContent).not.toMatch(
    /get_window_state|4821|Pid|Window id|Tool|Arguments/,
  );
});

test.each([
  ["This chat", `Approve ${COMPUTER_USE} from now on`, "chat", "allow"],
  [
    "Otto, every chat",
    `Approve ${COMPUTER_USE} from now on`,
    "expert",
    "allow",
  ],
  [
    "Otto, every chat",
    `Let Otto judge ${COMPUTER_USE} from now on`,
    "expert",
    "judge",
  ],
  [
    "Every Expert on my team",
    `Approve ${COMPUTER_USE} from now on`,
    "team",
    "allow",
  ],
])(
  "a pick from the menu is what is sent: %s, %s",
  async (applies, item, scope, rule) => {
    const sent = renderQueue([realCard("Computer Use")]);

    await openMenu();
    await userEvent.click(
      await screen.findByRole("menuitemradio", { name: applies }),
    );
    await userEvent.click(await screen.findByText(item));

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0].reviews).toEqual([
      expect.objectContaining({
        approved: true,
        chat_rule: rule,
        chat_rule_scope: scope,
      }),
    ]);
  },
);

test("in a team organization the menu says which one the yes is for", async () => {
  renderQueue([realCard("Computer Use In A Team")]);

  await openMenu();

  expect(
    await screen.findByText(`Approve ${COMPUTER_USE} in Acme from now on`),
  ).toBeDefined();
  expect(
    screen.getByText(`Let Otto judge ${COMPUTER_USE} in Acme from now on`),
  ).toBeDefined();
});

test.each([
  ["Computer Use Clipboard", "INV-2044"],
  ["Computer Use Script", 'await cua.getApp("Calculator")'],
])(
  "a %s card is for its one call and shows what it will do",
  async (story, content) => {
    renderQueue([realCard(story)]);

    expect(
      await screen.findByRole("button", { name: "Approve" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Approve for this chat" }),
    ).toBeNull();
    expect(
      screen.getByRole("region", { name: "Waiting for you" }).textContent,
    ).toContain(content);
  },
);

test.each([
  [2, "Approve both for this chat"],
  [3, "Approve all 3 for this chat"],
])("%i cards at once are approved for the chat too", async (count, label) => {
  const reviews = copies("Computer Use", count);
  const sent = renderQueue(reviews);

  await userEvent.click(await screen.findByRole("button", { name: label }));

  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].reviews).toEqual(
    reviews.map((review) => ({
      node_exec_id: review.node_exec_id,
      approved: true,
      chat_rule: "allow",
      chat_rule_scope: "chat",
    })),
  );
});

test("cards whose yes differs are not approved by one button", async () => {
  const [first, second] = copies("Computer Use", 2);
  renderQueue([
    first,
    {
      ...second,
      payload: { ...Object(second.payload), approve_covers_chat: false },
    },
  ]);

  expect(await screen.findAllByRole("button", { name: "Reject" })).toHaveLength(
    2,
  );
  expect(screen.queryByRole("button", { name: /^Approve both/ })).toBeNull();
});
