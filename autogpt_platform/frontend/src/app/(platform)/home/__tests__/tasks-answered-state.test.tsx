import { focusManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { getGetHomeFeedMockHandler200 } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import { server } from "@/mocks/mock-server";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
import { renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  approvalsCard,
  askCard,
  emailPart,
  homeFeed,
  hoursAgo,
  max,
  member,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { capturePosts, serveFeeds } from "./taskFeed";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

// The clock moves: an answer is told apart from the read before it by time.
beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW, shouldAdvanceTime: true });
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

const ON_IT = "3 approved. Max is on it.";
const STALE_ASK = "I need your OK in the chat.";
const follow = taskView("t-follow", { title: "Quote follow-ups" });
const three = approvalsCard(follow, [
  emailPart("a1", "a@example.com"),
  emailPart("a2", "b@example.com"),
  emailPart("a3", "c@example.com"),
]);
const asking = homeFeed({
  cards: [three],
  team: [member(max, "needs_you", { needs_you: 1 }), member(null, "ready")],
});
// What the server says once it reads the answers, until the reply lands.
const carrying = homeFeed({
  team: [
    member(max, "working", { working: 1, line: ON_IT }),
    member(null, "ready"),
  ],
  in_motion: [
    {
      ...follow,
      status: "WORKING",
      live_status: "WORKING",
      standing: ON_IT,
      answered: { approved: 3, declined: 0, line: ON_IT },
    },
  ],
  summary: { needs_you: 0, new_results: 0, working: 1, carrying_on: 1 },
});
// What a feed built from the task's stale wait said before the fix.
const staleAsk = askCard("question", follow, STALE_ASK, {
  created_at: hoursAgo(1),
});
const otherResult = askCard(
  "result",
  taskView("t-numbers", {
    title: "Weekly numbers",
    status: "DONE",
    live_status: "DONE",
    finished_at: hoursAgo(0.01),
  }),
  "This week's numbers are in the sheet.",
);

/** Serves `first`, then holds every later read until `release` names the
 *  feed it answers with. */
function serveThenHold(first: HomeFeed) {
  let release: (feed: HomeFeed) => void = () => undefined;
  const held = new Promise<HomeFeed>((resolve) => {
    release = resolve;
  });
  const reads: Request[] = [];
  server.use(
    getGetHomeFeedMockHandler200(({ request }) => {
      reads.push(request);
      return reads.length === 1 ? first : held;
    }),
  );
  return { reads, release: (feed: HomeFeed) => release(feed) };
}

function answeredFine() {
  return capturePosts(/\/api\/review\/action$/, 200, {
    approved_count: 3,
    rejected_count: 0,
    failed_count: 0,
  });
}

function teamMember(name: string) {
  return within(screen.getByRole("region", { name: "Your team" })).queryByRole(
    "button",
    { name },
  );
}

describe("Between an answer on Home and the Expert's reply", () => {
  test("after Send all 3, Max is on it until the reply lands", async () => {
    const feeds = serveThenHold(asking);
    answeredFine();
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(await screen.findByRole("button", { name: "Send all 3" }));
    await waitFor(() => expect(feeds.reads.length).toBe(2));

    await waitFor(() => expect(teamMember(`Max, ${ON_IT}`)).not.toBeNull());
    expect(teamMember("Max, Ready")).toBeNull();
    expect(screen.queryByText(/Give the team a task/)).toBeNull();
    // Before any read says so, In motion lists the answered task with what
    // the answer said, and the heading never reads as clear.
    expect(
      screen.getByRole("heading", { level: 2, name: "One task is in motion" }),
    ).toBeDefined();
    const motion = screen.getByRole("region", { name: "In motion" });
    expect(within(motion).getByText("Quote follow-ups")).toBeDefined();
    expect(within(motion).getByText(ON_IT)).toBeDefined();

    feeds.release(carrying);
    await waitFor(() => expect(teamMember(`Max, ${ON_IT}`)).not.toBeNull());
    expect(
      within(screen.getByRole("region", { name: "In motion" })).getAllByRole(
        "listitem",
      ),
    ).toHaveLength(1);
    expect(screen.queryByRole("article", { name: STALE_ASK })).toBeNull();
    expect(screen.queryByText(STALE_ASK)).toBeNull();
  });

  test("after answering a task's approvals here, a question card for that task that comes and goes leaves quietly", async () => {
    serveFeeds(
      asking,
      homeFeed({ cards: [staleAsk] }),
      homeFeed({ cards: [otherResult] }),
    );
    answeredFine();
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(await screen.findByRole("button", { name: "Send all 3" }));
    expect(
      await screen.findByRole("article", { name: STALE_ASK }),
    ).toBeDefined();
    await refocus();

    expect(
      await screen.findByRole("article", {
        name: "This week's numbers are in the sheet.",
      }),
    ).toBeDefined();
    expect(screen.queryByText("Answered elsewhere")).toBeNull();
    // Nothing asks any more, so Needs you is gone, and with it the steps.
    expect(screen.queryByRole("region", { name: "Needs you" })).toBeNull();
  });

  test("a needs-you card one read carried and the next read drops is never on screen as a live ask", async () => {
    serveFeeds(
      homeFeed({ cards: [staleAsk, otherResult] }),
      homeFeed({ cards: [otherResult] }),
    );
    renderTasksFeed();
    await screen.findByRole("article", { name: STALE_ASK });

    await refocus();

    expect(await screen.findByText("Answered elsewhere")).toBeDefined();
    expect(
      await screen.findByRole("article", {
        name: "This week's numbers are in the sheet.",
      }),
    ).toBeDefined();
    expect(screen.queryByRole("article", { name: STALE_ASK })).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Answer in the chat" }),
    ).toBeNull();
    expect(screen.queryByRole("region", { name: "Needs you" })).toBeNull();
  });
});
