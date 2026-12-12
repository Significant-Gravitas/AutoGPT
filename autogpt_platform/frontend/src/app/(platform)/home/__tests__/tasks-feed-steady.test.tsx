import { focusManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { server } from "@/mocks/mock-server";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
import { renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  approvalsCard,
  askCard,
  emailPart,
  frankie,
  homeFeed,
  hoursAgo,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { capturePosts, serveFeeds } from "./taskFeed";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
  focusManager.setFocused(undefined);
});

async function refocus() {
  await act(async () => {
    focusManager.setFocused(false);
    focusManager.setFocused(true);
  });
}

const emails = taskView("t-emails", { title: "Quote follow-ups" });
const refund = taskView("t-refund", { title: "Refund", expert: frankie });
const three = approvalsCard(emails, [
  emailPart("a1", "a@example.com"),
  emailPart("a2", "b@example.com"),
  emailPart("a3", "c@example.com"),
]);

describe("A feed read never moves what the person is on", () => {
  test("a new ask from the same task is a new card, and the old one says it was answered elsewhere", async () => {
    const first = askCard(
      "question",
      refund,
      "Should the refund go back to the card?",
      {
        created_at: hoursAgo(3),
      },
    );
    const again = askCard(
      "question",
      refund,
      "Which card, the Visa or the Amex?",
      {
        created_at: hoursAgo(0.01),
      },
    );
    serveFeeds(
      homeFeed({ cards: [first, three] }),
      homeFeed({ cards: [again, three] }),
    );
    renderTasksFeed();
    await screen.findByRole("article", {
      name: "Should the refund go back to the card?",
    });

    await refocus();

    expect(await screen.findByText("Answered elsewhere")).toBeDefined();
    expect(screen.getByText("1 done")).toBeDefined();
    expect(
      await screen.findByRole("article", {
        name: "Which card, the Visa or the Amex?",
      }),
    ).toBeDefined();
  });

  test("a card that comes in ranked first waits behind the one being answered", async () => {
    const pricing = askCard(
      "question",
      taskView("t-q", { title: "Pricing" }),
      "Which price list should I use?",
      { holds: 3, why_now: "Holding up 3 approvals" },
    );
    serveFeeds(
      homeFeed({ cards: [three] }),
      homeFeed({ cards: [pricing, three] }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await screen.findByRole("article", {
      name: "OK to send these 3 emails?",
    });
    await user.click(
      within(card).getByRole("checkbox", { name: "Include b@example.com" }),
    );
    await refocus();
    const steps = await screen.findByRole("group", { name: "Cards" });

    expect(
      within(steps)
        .getByRole("button", { current: "step" })
        .getAttribute("aria-label"),
    ).toMatch(/^3 emails: .*, card 2 of 2$/);
    const still = screen.getByRole("article", {
      name: "OK to send these 3 emails?",
    });
    expect(
      within(still).getByRole("button", { name: "Send 2 of 3" }),
    ).toBeDefined();
  });

  test("focus in a card answered elsewhere goes to the card that takes its place", async () => {
    const question = askCard(
      "question",
      refund,
      "Should the refund go back to the card?",
    );
    serveFeeds(
      homeFeed({ cards: [three, question] }),
      homeFeed({ cards: [question] }),
    );
    renderTasksFeed();

    const card = await screen.findByRole("article", {
      name: "OK to send these 3 emails?",
    });
    within(card)
      .getByRole("checkbox", { name: "Include a@example.com" })
      .focus();
    await refocus();

    const heading = await screen.findByRole("heading", {
      name: "Should the refund go back to the card?",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });
});

describe("A card that needs you shows in front under Needs you when it arrives", () => {
  const report = taskView("t-report", {
    title: "Weekly sales report",
    status: "DONE",
    live_status: "DONE",
    finished_at: hoursAgo(1),
    steps: [{ name: "Pull this week's sales", state: "done" }],
    result: { summary: "Sales are up 4% on last week." },
    next_step: {
      ask: "Want me to send it every Monday?",
      button: "Yes, every Monday",
      title: "Weekly sales report",
      prompt: "Write the weekly sales report.",
      cron: "0 8 * * 1",
      state: "offered",
    },
  });
  const result = askCard("result", report, "I finished “Weekly sales report”.");

  function region(name: string) {
    return screen.getByRole("region", { name });
  }

  test("a new ask shows under Needs you while a result is open, and the result stays under Ready for you", async () => {
    serveFeeds(
      homeFeed({ cards: [result] }),
      homeFeed({ cards: [three, result] }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();
    await screen.findByRole("article", {
      name: "I finished “Weekly sales report”.",
    });

    await refocus();

    const needs = await screen.findByRole("region", { name: "Needs you" });
    expect(
      await within(needs).findByRole("article", {
        name: "OK to send these 3 emails?",
      }),
    ).toBeDefined();
    expect(
      within(region("Ready for you")).getByRole("article", {
        name: "I finished “Weekly sales report”.",
      }),
    ).toBeDefined();
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "One decision is waiting",
      }),
    ).toBeDefined();
    expect(screen.getByText("One result is ready.")).toBeDefined();
    // One ask: no steps, and the result is never one of them.
    expect(screen.queryByRole("group", { name: "Cards" })).toBeNull();
  });

  test("focus inside the result stays there when an ask arrives", async () => {
    serveFeeds(
      homeFeed({ cards: [result] }),
      homeFeed({ cards: [three, result] }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();
    const card = await screen.findByRole("article", {
      name: "I finished “Weekly sales report”.",
    });
    const open = within(card).getByRole("button", { name: "Open in chat" });
    open.focus();

    await refocus();

    expect(
      await screen.findByRole("heading", {
        level: 4,
        name: "OK to send these 3 emails?",
      }),
    ).toBeDefined();
    expect(document.activeElement).toBe(open);
  });

  test("an ask that arrives skipped still shows under Needs you, marked Skipped", async () => {
    serveFeeds(
      homeFeed({ cards: [result] }),
      homeFeed({ cards: [{ ...three, skipped: true }, result] }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();
    await screen.findByRole("article", {
      name: "I finished “Weekly sales report”.",
    });

    await refocus();

    const needs = await screen.findByRole("region", { name: "Needs you" });
    const ask = await within(needs).findByRole("article", {
      name: "OK to send these 3 emails?",
    });
    expect(within(ask).getByText("Skipped")).toBeDefined();
    expect(
      screen.getByText("You skipped it for now. It waits at the back."),
    ).toBeDefined();
  });

  test("the steps count the asks only: a result is never one of them", async () => {
    const pricing = askCard(
      "question",
      taskView("t-q", { title: "Pricing" }),
      "Which price list should I use?",
    );
    serveFeeds(homeFeed({ cards: [three, pricing, result] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send these 3 emails?" });
    const steps = screen.getByRole("group", { name: "Cards" });
    expect(
      within(steps)
        .getAllByRole("button")
        .map((step) => step.getAttribute("aria-label")),
    ).toEqual([
      expect.stringMatching(/, card 1 of 2$/),
      expect.stringMatching(/: Pricing, card 2 of 2$/),
    ]);
  });

  test("an ask that arrives while a result's next-step answer is on its way shows at once, and the result keeps its answer going", async () => {
    const feeds = serveFeeds(
      homeFeed({ cards: [result] }),
      homeFeed({ cards: [three, result] }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    server.use(
      http.post(/\/api\/tasks\/[^/]+\/next-step$/, async () => {
        await held;
        return HttpResponse.json({
          task: { ...report, created_at: NOW.toISOString() },
          routine_id: null,
          turn_started: false,
        });
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();
    const card = await screen.findByRole("article", {
      name: "I finished “Weekly sales report”.",
    });
    await user.click(within(card).getByRole("button", { name: "Not now" }));

    await refocus();
    await waitFor(() => expect(feeds.length).toBeGreaterThanOrEqual(2));
    expect(
      await screen.findByRole("article", {
        name: "OK to send these 3 emails?",
      }),
    ).toBeDefined();
    expect(card.getAttribute("aria-busy")).toBe("true");

    await act(async () => release());

    await waitFor(() =>
      expect(
        screen.queryByRole("article", {
          name: "I finished “Weekly sales report”.",
        }),
      ).toBeNull(),
    );
    expect(
      screen.getByRole("article", { name: "OK to send these 3 emails?" }),
    ).toBeDefined();
  });
});

describe("Skipping one card of a task", () => {
  test("leaves the task's other card in its place", async () => {
    const groupA = approvalsCard(emails, [emailPart("a1", "a@example.com")], {
      id: "approvals-t-emails-gA",
      ask: "OK to send the first email?",
    });
    const groupB = approvalsCard(emails, [emailPart("b1", "b@example.com")], {
      id: "approvals-t-emails-gB",
      ask: "OK to send the second email?",
    });
    const other = approvalsCard(
      taskView("t-intro", { title: "Intro" }),
      [emailPart("i1", "i@example.com")],
      { id: "approvals-t-intro-g1", ask: "OK to send the intro email?" },
    );
    const feeds = serveFeeds(
      homeFeed({ cards: [groupA, groupB, other] }),
      homeFeed({
        cards: [
          { ...groupA, skipped: true },
          { ...groupB, skipped: true },
          other,
        ],
      }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/skip$/);
    const user = userEvent.setup();
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send the first email?" });
    await user.click(screen.getByRole("button", { name: "Skip for now" }));
    await screen.findByRole("article", {
      name: "OK to send the second email?",
    });
    await refocus();
    await waitFor(() => expect(feeds).toHaveLength(2));
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });

    const steps = screen.getByRole("group", { name: "Cards" });
    await waitFor(() =>
      expect(
        within(steps)
          .getAllByRole("button")
          .map((step) => step.getAttribute("aria-label")),
      ).toEqual([
        expect.stringMatching(/Quote follow-ups, card 1 of 3$/),
        expect.stringMatching(/Intro, card 2 of 3$/),
        expect.stringMatching(/Quote follow-ups, card 3 of 3$/),
      ]),
    );
    expect(
      within(
        screen.getByRole("article", { name: "OK to send the second email?" }),
      ).queryByText("Skipped"),
    ).toBeNull();
  });
});

describe("What else needs you, answered on Home", () => {
  const approval: HomeAttentionItem = {
    id: "approval-1",
    kind: "approval",
    priority: "high",
    title: "Approve the invoice step",
    description: "Max is waiting on your decision.",
    why_it_matters: "The run is paused until you decide.",
    primary_action: { label: "Review", href: "/library/runs/run-1" },
    created_at: hoursAgo(1),
    review: {
      node_exec_id: "node-exec-1",
      graph_exec_id: "graph-exec-1",
      graph_id: "graph-1",
      graph_version: 1,
      user_id: "user-1",
      payload: {},
      editable: false,
      status: "WAITING",
      created_at: NOW,
    },
  };

  test("reads the Home feed again, and the answered row goes", async () => {
    const feeds = serveFeeds(homeFeed({ attention: [approval] }), homeFeed());
    capturePosts(/\/api\/review\/action$/, 200, {
      approved_count: 1,
      rejected_count: 0,
      failed_count: 0,
    });
    const user = userEvent.setup();
    renderTasksFeed();

    const rows = await screen.findByRole("region", { name: /needs you$/i });
    await user.click(
      within(rows).getByRole("button", {
        name: "Approve: Approve the invoice step",
      }),
    );

    await waitFor(() => expect(feeds.length).toBeGreaterThanOrEqual(2));
    await waitFor(() =>
      expect(screen.queryByText("Approve the invoice step")).toBeNull(),
    );
    expect(
      await screen.findByRole("heading", { name: "You're clear" }),
    ).toBeDefined();
  });
});
