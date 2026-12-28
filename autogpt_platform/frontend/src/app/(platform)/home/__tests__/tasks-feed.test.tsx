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
  max,
  member,
  remy,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { capturePosts, serveFeeds } from "./taskFeed";

const push = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push, replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  push.mockClear();
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
});

const emails = taskView("t-emails", { title: "Quote follow-ups" });
const refund = taskView("t-refund", {
  title: "Refund for Brightline",
  expert: frankie,
});
const books = taskView("t-books", {
  title: "Connect the books",
  expert: frankie,
  steps: [
    { name: "Read last month's invoices", state: "done" },
    { name: "Match payments", state: "doing" },
  ],
});

const busyCards = [
  approvalsCard(emails, [emailPart("e1", "priya@example.com")]),
  askCard("question", refund, "Should the refund go back to the card?"),
  askCard("setup", books, "Can you connect the account I need?"),
];
const busy = homeFeed({
  cards: busyCards,
  team: [
    member(max, "needs_you", { needs_you: 1 }),
    member(frankie, "needs_you", { needs_you: 2 }),
    member(null, "ready"),
  ],
});

const credits: HomeAttentionItem = {
  id: "credits",
  kind: "credits",
  priority: "high",
  title: "You're out of credits",
  description: "Top up to keep your team working.",
  why_it_matters: "Nothing runs without credits.",
  primary_action: { label: "Top up", href: "/settings/billing" },
  created_at: hoursAgo(1),
};

function card(name: string) {
  return screen.findByRole("article", { name });
}

describe("Needs you, one decision at a time", () => {
  test("shows the first card in feed order, with steps to the others", async () => {
    serveFeeds(busy);
    const user = userEvent.setup();
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", {
        name: "Three decisions are waiting",
      }),
    ).toBeDefined();
    const first = await card("OK to send this email?");
    expect(within(first).getByText("Max")).toBeDefined();
    expect(within(first).getByText("Waiting since yesterday")).toBeDefined();
    expect(screen.getAllByRole("article")).toHaveLength(1);

    const steps = screen.getByRole("group", { name: "Cards" });
    expect(
      within(steps).getByRole("button", {
        name: /Quote follow-ups, card 1 of 3$/,
      }),
    ).toBeDefined();
    await user.click(
      within(steps).getByRole("button", {
        name: /Refund for Brightline, card 2 of 3$/,
      }),
    );
    expect(await card("Should the refund go back to the card?")).toBeDefined();
  });

  test("Skip for now sends the card to the back, marks it, and saves it", async () => {
    serveFeeds(busy);
    const posts = capturePosts(/\/api\/tasks\/[^/]+\/skip$/);
    const user = userEvent.setup();
    renderTasksFeed();

    await card("OK to send this email?");
    await user.click(screen.getByRole("button", { name: "Skip for now" }));

    expect(await card("Should the refund go back to the card?")).toBeDefined();
    expect(
      screen.getByText("Moved to the back. It still needs you."),
    ).toBeDefined();
    await waitFor(() => expect(posts.urls).toHaveLength(1));
    expect(posts.urls[0]).toMatch(/\/api\/tasks\/t-emails\/skip$/);

    await user.click(
      screen.getByRole("button", { name: /Quote follow-ups, card 3 of 3$/ }),
    );
    const skipped = await card("OK to send this email?");
    expect(within(skipped).getByText("Skipped")).toBeDefined();
  });

  test("a card answered in its chat says so and the next one comes", async () => {
    const later = homeFeed({ ...busy, cards: busyCards.slice(1) });
    serveFeeds(busy, later);
    renderTasksFeed();
    await card("OK to send this email?");

    await act(async () => {
      focusManager.setFocused(false);
      focusManager.setFocused(true);
    });

    expect(await screen.findByText("Answered elsewhere")).toBeDefined();
    expect(await card("Should the refund go back to the card?")).toBeDefined();
    expect(screen.getByText("1 done")).toBeDefined();
    focusManager.setFocused(undefined);
  });

  test("Open in chat opens the task's chat at its card", async () => {
    serveFeeds(busy);
    const user = userEvent.setup();
    renderTasksFeed();

    const first = await card("OK to send this email?");
    await user.click(
      within(first).getByRole("button", { name: "Open in chat" }),
    );
    // The chat lands on the card itself: Next's own scroll to the `#task-`
    // mark would first scroll the card, and the boxes around it, into view.
    expect(push).toHaveBeenCalledWith(
      "/home?sessionId=chat-t-emails#task-t-emails",
      { scroll: false },
    );
  });

  test("a card opens its chat in the chat's own team", async () => {
    const elsewhere = taskView("t-ops", {
      title: "Quote follow-ups",
      organization_id: "org-acme",
      team_id: "team-ops",
    });
    serveFeeds(
      homeFeed({
        cards: [
          approvalsCard(elsewhere, [emailPart("e1", "priya@example.com")]),
        ],
        team: [member(max, "needs_you", { needs_you: 1 })],
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const first = await card("OK to send this email?");
    await user.click(
      within(first).getByRole("button", { name: "Open in chat" }),
    );
    expect(push).toHaveBeenCalledWith(
      "/home?sessionId=chat-t-ops&organizationId=org-acme&teamId=team-ops#task-t-ops",
      { scroll: false },
    );
  });

  test("reads the feed again every minute", async () => {
    vi.useFakeTimers({
      toFake: [
        "Date",
        "setTimeout",
        "clearTimeout",
        "setInterval",
        "clearInterval",
      ],
      now: NOW,
    });
    const feeds = serveFeeds(busy);
    renderTasksFeed();
    await vi.waitFor(() => expect(feeds).toHaveLength(1));

    await act(async () => {
      await vi.advanceTimersByTimeAsync(59_000);
    });
    expect(feeds).toHaveLength(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_000);
    });
    expect(feeds).toHaveLength(2);
  });

  test("a question opens its chat; a setup card connects in the chat", async () => {
    serveFeeds(homeFeed({ cards: busyCards.slice(1) }));
    const user = userEvent.setup();
    renderTasksFeed();

    const question = await card("Should the refund go back to the card?");
    await user.click(
      within(question).getByRole("button", { name: "Answer in the chat" }),
    );
    expect(push).toHaveBeenCalledWith(
      "/home?sessionId=chat-t-refund#task-t-refund",
      { scroll: false },
    );
    expect(
      within(question).queryByRole("button", { name: "Open in chat" }),
    ).toBeNull();

    await user.click(
      screen.getByRole("button", { name: /Connect the books, card 2 of 2$/ }),
    );
    const setup = await card("Can you connect the account I need?");
    expect(
      within(setup).getByRole("button", { name: "Connect it in the chat" }),
    ).toBeDefined();
    expect(within(setup).getByText("Match payments")).toBeDefined();
  });

  test("a stuck task offers to try the step again in its chat", async () => {
    const stuck = taskView("t-stuck", {
      status: "STUCK",
      live_status: "STUCK",
      expert: remy,
      title: "December newsletter",
      steps: [
        { name: "Draft the newsletter", state: "done" },
        { name: "Upload to Mailchimp", state: "failed" },
      ],
    });
    serveFeeds(
      homeFeed({
        cards: [
          askCard(
            "stuck",
            stuck,
            "I got stuck at “Upload to Mailchimp”. Can you take a look?",
          ),
        ],
      }),
    );
    const posts = capturePosts(/\/api\/chat\/sessions\/[^/]+\/continue$/, 202, {
      turn_id: "turn-1",
    });
    const user = userEvent.setup();
    renderTasksFeed();

    const stuckCard = await card(
      "I got stuck at “Upload to Mailchimp”. Can you take a look?",
    );
    expect(within(stuckCard).getByText("Upload to Mailchimp")).toBeDefined();
    await user.click(
      within(stuckCard).getByRole("button", { name: "Try that step again" }),
    );

    await waitFor(() => expect(posts.urls).toHaveLength(1));
    expect(posts.urls[0]).toMatch(/chat-t-stuck\/continue$/);
    expect(await screen.findByText("Remy is trying again.")).toBeDefined();
    expect(
      await screen.findByRole("heading", { name: "You're clear" }),
    ).toBeDefined();
  });
});

describe("The heading sums up the page in one sentence", () => {
  function finishedCard(id: string, summary: string) {
    return askCard(
      "result",
      taskView(id, {
        status: "DONE",
        live_status: "DONE",
        finished_at: hoursAgo(1),
        result: { summary, files: [] },
      }),
      summary,
    );
  }
  function inMotion(count: number) {
    return Array.from({ length: count }, (_, index) =>
      taskView(`t-moving-${index}`, {
        title: `Moving ${index}`,
        status: "WORKING",
        live_status: "WORKING",
      }),
    );
  }

  test("One decision is waiting, then the rest in one sentence", async () => {
    serveFeeds(
      homeFeed({
        cards: [
          busyCards[0],
          finishedCard("t-r1", "Buffer fits a team of two."),
          finishedCard("t-r2", "Reliability beat features."),
        ],
        in_motion: inMotion(3),
      }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", {
        level: 2,
        name: "One decision is waiting",
      }),
    ).toBeDefined();
    expect(
      screen.getByText("Two results are ready and three tasks are in motion."),
    ).toBeDefined();
  });

  test("the heading never says You're clear while a task is in motion", async () => {
    serveFeeds(
      homeFeed({
        in_motion: inMotion(1),
        team: [member(max, "working", { working: 1 })],
      }),
    );
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", {
        level: 2,
        name: "One task is in motion",
      }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Nothing needs you yet. It'll show here when something does.",
      ),
    ).toBeDefined();
    expect(screen.queryByText("You're clear")).toBeNull();
  });

  test("counts in words up to ten", async () => {
    serveFeeds(homeFeed({ cards: busyCards, in_motion: inMotion(11) }));
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", {
        level: 2,
        name: "Three decisions are waiting",
      }),
    ).toBeDefined();
    expect(screen.getByText("11 tasks are in motion.")).toBeDefined();
  });
});

describe("Home's tasks while loading, empty or failing", () => {
  test("shows a skeleton while the feed loads", () => {
    server.use(
      http.get(/\/api\/proxy\/api\/tasks\/home$/, () => new Promise(() => {})),
    );
    renderTasksFeed();

    expect(
      screen.getByRole("status", { name: "Loading your tasks" }),
    ).toBeDefined();
  });

  test("says you're clear when nothing needs you", async () => {
    serveFeeds(homeFeed());
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", { name: "You're clear" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Nothing needs you. Give the team a task whenever you're ready.",
      ),
    ).toBeDefined();
  });

  test("offers a retry when the feed can't be read", async () => {
    let fail = true;
    server.use(
      http.get(/\/api\/proxy\/api\/tasks\/home$/, () =>
        fail
          ? HttpResponse.json({ detail: "boom" }, { status: 500 })
          : HttpResponse.json(homeFeed()),
      ),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Couldn't load your tasks.");
    fail = false;
    await user.click(within(alert).getByRole("button", { name: "Try again" }));
    expect(
      await screen.findByRole("heading", { name: "You're clear" }),
    ).toBeDefined();
  });

  test("shows what else needs you under the card, as the old Home's rows", async () => {
    serveFeeds(
      homeFeed({
        attention: [credits],
      }),
    );
    renderTasksFeed();

    const rows = await screen.findByRole("region", { name: "Needs you" });
    expect(within(rows).getByText("You're out of credits")).toBeDefined();
    expect(
      screen.getByRole("heading", { level: 2, name: "One thing needs you" }),
    ).toBeDefined();
  });

  test("under a decision, the rows sit in Needs you after its card, counted with it", async () => {
    serveFeeds(
      homeFeed({ cards: busyCards.slice(0, 1), attention: [credits] }),
    );
    renderTasksFeed();

    const needs = await screen.findByRole("region", { name: "Needs you" });
    const card = await within(needs).findByRole("article", {
      name: "OK to send this email?",
    });
    const row = within(needs).getByText("You're out of credits");
    expect(
      card.compareDocumentPosition(row) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(within(needs).getByText("2")).toBeDefined();
    expect(
      screen.getByRole("heading", { level: 2, name: "Two things need you" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Also needs you" })).toBeNull();
  });

  test("beside a result, which asks nothing, the rows are what needs you", async () => {
    const found = taskView("t-found", {
      title: "Berlin design agencies",
      status: "DONE",
      live_status: "DONE",
      finished_at: hoursAgo(1),
      result: { summary: "I found 20 agencies.", files: [] },
    });
    serveFeeds(
      homeFeed({
        cards: [askCard("result", found, "I found 20 agencies.")],
        attention: [credits],
      }),
    );
    renderTasksFeed();

    const rows = await screen.findByRole("region", { name: "Needs you" });
    expect(within(rows).getByText("You're out of credits")).toBeDefined();
    expect(
      within(screen.getByRole("region", { name: "Ready for you" })).getByRole(
        "article",
        { name: "I found 20 agencies." },
      ),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Also needs you" })).toBeNull();
  });
});
