import { focusManager, QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { server } from "@/mocks/mock-server";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
import { renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  askCard,
  homeFeed,
  hoursAgo,
  member,
  max,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { ShownAtOnce } from "./onScreen";
import { capturePosts, serveFeeds } from "./taskFeed";

const { push } = vi.hoisted(() => ({ push: vi.fn() }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push, replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  push.mockReset();
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  // Every result drawn is on screen, so each is seen as it is drawn.
  vi.stubGlobal("IntersectionObserver", ShownAtOnce);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  focusManager.setFocused(undefined);
});

const agencies = taskView("t-agencies", {
  title: "Berlin design agencies",
  status: "DONE",
  live_status: "DONE",
  finished_at: hoursAgo(1),
  steps: [
    { name: "Search for agencies", state: "done" },
    { name: "Save the list to Files", state: "done" },
  ],
  result: {
    summary: "I found 20 design agencies in Berlin, each with a contact.",
    files: [{ id: "file-1", name: "berlin-agencies.csv" }],
  },
  next_step: {
    ask: "Want me to look for new ones every Monday?",
    button: "Yes, every Monday",
    title: "New Berlin agencies",
    prompt: "Look for new design agencies in Berlin.",
    cron: "0 9 * * 1",
    state: "offered",
  },
});

const resultCard = askCard(
  "result",
  agencies,
  "I found 20 design agencies in Berlin, each with a contact.",
  { why_now: "1 file saved" },
);

const withResult = homeFeed({
  cards: [resultCard],
  team: [member(max, "new_result", { new_results: 1 }), member(null, "ready")],
});

/** A client that sends a failed report again at once, not after the
 *  backoff a browser waits. */
function retryAtOnce() {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retryDelay: 0 },
    },
  });
}

async function refocus() {
  await act(async () => {
    focusManager.setFocused(false);
    focusManager.setFocused(true);
  });
}

describe("A finished task's result on Home", () => {
  test("is marked seen when shown, and stays until you move on", async () => {
    serveFeeds(withResult, homeFeed());
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await screen.findByRole("article", {
      name: "I found 20 design agencies in Berlin, each with a contact.",
    });
    // The file row says what was saved; the steps wait behind What I did.
    expect(within(card).queryByText("1 file saved")).toBeNull();
    expect(
      within(card).getByRole("button", { name: "Open berlin-agencies.csv" }),
    ).toBeDefined();
    expect(
      within(card).getByRole("button", { name: "What I did" }),
    ).toBeDefined();
    await waitFor(() => expect(seen.urls).toHaveLength(1));
    expect(seen.urls[0]).toMatch(/t-agencies\/seen$/);

    await refocus();
    await waitFor(() => expect(seen.urls).toHaveLength(1));
    expect(
      screen.getByRole("article", {
        name: "I found 20 design agencies in Berlin, each with a contact.",
      }),
    ).toBeDefined();
    expect(screen.queryByText("Answered elsewhere")).toBeNull();
    const team = screen.getByRole("region", { name: "Your team" });
    expect(
      within(team).getByRole("button", { name: "Max, New result" }),
    ).toBeDefined();
  });

  test("seen here, it stays even when the next read says it was seen and finished yesterday", async () => {
    const lateLastNight = { ...agencies, finished_at: hoursAgo(17) };
    const before = askCard("result", lateLastNight, resultCard.ask);
    const after = askCard(
      "result",
      { ...lateLastNight, seen: true },
      before.ask,
    );
    serveFeeds(homeFeed({ cards: [before] }), homeFeed({ cards: [after] }));
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await screen.findByRole("article", { name: before.ask });
    expect(within(card).getByText("New")).toBeDefined();
    await waitFor(() => expect(seen.urls).toHaveLength(1));

    await refocus();
    await waitFor(() =>
      expect(
        within(screen.getByRole("article", { name: before.ask })).queryByText(
          "New",
        ),
      ).toBeNull(),
    );
    expect(seen.urls).toHaveLength(1);
  });

  test("is still marked seen when the first report fails", async () => {
    serveFeeds(withResult);
    const seen: string[] = [];
    server.use(
      http.post(/\/api\/tasks\/[^/]+\/seen$/, ({ request }) => {
        seen.push(request.url);
        return seen.length === 1
          ? HttpResponse.json({ detail: "boom" }, { status: 503 })
          : HttpResponse.json({ ...agencies, seen: true });
      }),
    );
    renderTasksFeed(undefined, { queryClient: retryAtOnce() });

    await screen.findByRole("article", {
      name: "I found 20 design agencies in Berlin, each with a contact.",
    });
    await waitFor(() => expect(seen).toHaveLength(2));
    expect(seen[1]).toMatch(/t-agencies\/seen$/);
    // Once one lands, it is not sent again.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(seen).toHaveLength(2);
  });

  test("offers its one next step, and a yes sets up the repeat", async () => {
    serveFeeds(withResult);
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    const answers = capturePosts(/\/api\/tasks\/[^/]+\/next-step$/, 200, {
      task: { ...agencies, created_at: NOW.toISOString() },
      routine_id: "routine-1",
      turn_started: false,
    } as never);
    const user = userEvent.setup();
    renderTasksFeed();

    expect(
      await screen.findByText("Want me to look for new ones every Monday?"),
    ).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Yes, every Monday" }));

    await waitFor(() =>
      expect(answers.bodies).toEqual([{ accept: true, surface: "home" }]),
    );
    expect(answers.urls[0]).toMatch(/t-agencies\/next-step$/);
    expect(
      await screen.findByText("Max will do this on a schedule now."),
    ).toBeDefined();
  });
});

describe("A result seen once stays seen", () => {
  const refund = taskView("t-refund", { title: "Refund for Brightline" });
  const question = askCard(
    "question",
    refund,
    "Should the refund go back to the card?",
  );
  const behind = homeFeed({
    cards: [question, resultCard],
    team: [
      member(max, "needs_you", { needs_you: 1, new_results: 1 }),
      member(null, "ready"),
    ],
  });

  test("a result opened in the chat from a teammate's sheet is marked seen", async () => {
    serveFeeds(behind);
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    const user = userEvent.setup();
    renderTasksFeed();

    await screen.findByRole("article", {
      name: "Should the refund go back to the card?",
    });
    const team = screen.getByRole("region", { name: "Your team" });
    await user.click(within(team).getByRole("button", { name: /^Max, / }));
    const sheet = await screen.findByRole("dialog", { name: /Max/ });
    await user.click(
      within(sheet).getByRole("button", {
        name: /^I found 20 design agencies in Berlin/,
      }),
    );

    await waitFor(() => expect(seen.urls).toHaveLength(1));
    expect(seen.urls[0]).toMatch(/\/api\/tasks\/t-agencies\/seen$/);
    await waitFor(() =>
      expect(push).toHaveBeenCalledWith(
        "/home?sessionId=chat-t-agencies#task-t-agencies",
        { scroll: false },
      ),
    );
  });

  test("a result shown beside an ask stays when a read drops it, and never counts as done", async () => {
    serveFeeds(
      behind,
      homeFeed({
        // Its why-now line moves, so the test sees this read land.
        cards: [{ ...question, why_now: "Asked again today" }],
        team: [
          member(max, "needs_you", { needs_you: 1 }),
          member(null, "ready"),
        ],
      }),
    );
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    await screen.findByRole("article", {
      name: "Should the refund go back to the card?",
    });
    const ready = screen.getByRole("region", { name: "Ready for you" });
    expect(
      within(ready).getByRole("article", {
        name: "I found 20 design agencies in Berlin, each with a contact.",
      }),
    ).toBeDefined();
    await waitFor(() => expect(seen.urls).toHaveLength(1));
    await refocus();
    expect(await screen.findByText("Asked again today")).toBeDefined();

    expect(screen.queryByText("1 done")).toBeNull();
    expect(screen.queryByText("Answered elsewhere")).toBeNull();
    expect(
      screen.getByRole("article", {
        name: "I found 20 design agencies in Berlin, each with a contact.",
      }),
    ).toBeDefined();
    expect(
      screen.getByRole("article", {
        name: "Should the refund go back to the card?",
      }),
    ).toBeDefined();
  });
});

describe("What the answers came to", () => {
  test("partial sends, a failed part and a lost result each say so", async () => {
    const partial = taskView("t-partial", {
      status: "DONE",
      live_status: "DONE",
      result: { sent: 8, not_sent: 2 },
    });
    const failed = taskView("t-failed", {
      title: "Invoice reminders",
      status: "STUCK",
      live_status: "STUCK",
      result: { sent: 9, failed: 1 },
    });
    const lost = taskView("t-lost", {
      title: "Order updates",
      result: { sent: 4, unconfirmed: 1 },
    });
    serveFeeds(
      homeFeed({
        cards: [
          askCard(
            "stuck",
            failed,
            "I got stuck and stopped. Can you take a look?",
          ),
          askCard("question", lost, "I can't confirm 1. Please check."),
          askCard("result", partial, "I finished “Quote follow-ups”.", {
            why_now: "8 sent, 2 not sent",
          }),
        ],
      }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    const user = userEvent.setup();
    renderTasksFeed();

    const stuck = await screen.findByRole("article", {
      name: "I got stuck and stopped. Can you take a look?",
    });
    // What the answers came to is one plain line on the card's left side.
    expect(within(stuck).getByText("So far: 9 sent, 1 failed")).toBeDefined();

    // The result is not a step: it waits under Ready for you.
    const result = within(
      screen.getByRole("region", { name: "Ready for you" }),
    ).getByRole("article", { name: "I finished “Quote follow-ups”." });
    expect(within(result).getByText("8 sent, 2 not sent")).toBeDefined();

    await user.click(
      screen.getByRole("button", { name: /Order updates, card 2 of 2$/ }),
    );
    const question = await screen.findByRole("article", {
      name: "I can't confirm 1. Please check.",
    });
    expect(
      within(question).getByText("So far: 4 sent, can't confirm 1"),
    ).toBeDefined();
  });
});
