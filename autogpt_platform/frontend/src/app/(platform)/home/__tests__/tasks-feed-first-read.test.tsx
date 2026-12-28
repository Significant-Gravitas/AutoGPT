import { focusManager, QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { getGetHomeFeedQueryKey } from "@/app/api/__generated__/endpoints/tasks/tasks";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import { server } from "@/mocks/mock-server";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { HomeTasksFeed } from "../components/HomeTasksFeed/HomeTasksFeed";
import {
  NOW,
  askCard,
  homeFeed,
  hoursAgo,
  max,
  member,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { ShownAtOnce } from "./onScreen";
import { fakeSuggestions } from "./renderTasksFeed";
import { capturePosts } from "./taskFeed";

const { capture } = vi.hoisted(() => ({ capture: vi.fn() }));
vi.mock("posthog-js", () => ({ default: { capture } }));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  capture.mockReset();
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  // Every card drawn is on screen, so a result drawn is seen at once.
  vi.stubGlobal("IntersectionObserver", ShownAtOnce);
});

const teardowns: (() => void)[] = [];

afterEach(() => {
  teardowns.splice(0).forEach((teardown) => teardown());
  vi.useRealTimers();
  vi.unstubAllGlobals();
  focusManager.setFocused(undefined);
});

const QUESTION = "Which outcome should I start with?";
const RESULT = "I found 20 design agencies in Berlin, each with a contact.";
const FRESH = "Should the refund go back to the card?";

// The card the tester saw: a question from the last visit, skipped then.
const lastVisit = homeFeed({
  cards: [
    askCard(
      "question",
      taskView("t-kickoff", { title: "Pick an outcome" }),
      QUESTION,
      {
        skipped: true,
      },
    ),
  ],
  team: [member(max, "needs_you", { needs_you: 1 }), member(null, "ready")],
});

const agencies = taskView("t-agencies", {
  title: "Berlin design agencies",
  status: "DONE",
  live_status: "DONE",
  finished_at: hoursAgo(1),
  result: {
    summary: RESULT,
    files: [{ id: "file-1", name: "berlin-agencies.csv" }],
  },
});

const withResult = homeFeed({
  cards: [askCard("result", agencies, RESULT)],
  tasks_group: "on",
  team: [member(max, "new_result", { new_results: 1 }), member(null, "ready")],
});

const today = homeFeed({
  cards: [
    askCard(
      "question",
      taskView("t-refund", { title: "Refund for Brightline" }),
      FRESH,
    ),
  ],
  team: [member(max, "needs_you", { needs_you: 1 }), member(null, "ready")],
});

/** Serves each read the answer `respond` gives for it, after `hold()`
 *  only once `release()` is called. */
function serveHeld(respond: (index: number) => Response) {
  const reads: Request[] = [];
  let gate: Promise<void> | null = null;
  let open = () => {};
  server.use(
    http.get(/\/api\/proxy\/api\/tasks\/home$/, async ({ request }) => {
      const index = reads.push(request) - 1;
      if (gate) await gate;
      return respond(index);
    }),
  );
  return {
    reads,
    hold() {
      gate = new Promise((resolve) => {
        open = resolve;
      });
    },
    release() {
      gate = null;
      open();
    },
  };
}

function feedsInTurn(...feeds: HomeFeed[]) {
  return (index: number) =>
    HttpResponse.json(feeds[Math.min(index, feeds.length - 1)]);
}

function newClient() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  teardowns.push(() => queryClient.clear());
  return queryClient;
}

function renderHome(queryClient: QueryClient) {
  const view = render(
    <HomeTasksFeed
      suggestions={fakeSuggestions()}
      canStartIdeas
      onMessageExpert={vi.fn()}
    />,
    { queryClient },
  );
  teardowns.unshift(() => view.unmount());
  return view;
}

/** A feed the cache holds from before this visit, as a response, under
 *  the key Home reads for the workspace in view (the personal one). */
function seed(queryClient: QueryClient, feed: HomeFeed) {
  queryClient.setQueryData(
    getTeamScopedQueryKey(getGetHomeFeedQueryKey(), null, null),
    { status: 200, data: feed, headers: new Headers() },
  );
}

function loading() {
  return screen.queryByRole("status", { name: "Loading your tasks" });
}

function teamMember(name: string) {
  const team = screen.queryByRole("region", { name: "Your team" });
  return team ? within(team).queryByRole("button", { name }) : null;
}

function sent(event: string) {
  return capture.mock.calls.filter(([name]) => name === event);
}

async function refocus() {
  await act(async () => {
    focusManager.setFocused(false);
    focusManager.setFocused(true);
  });
}

describe("Home draws only the feed it read during this visit", () => {
  test("opening Home again never draws the last visit's cards", async () => {
    const feed = serveHeld(feedsInTurn(lastVisit, today));
    const queryClient = newClient();
    const first = renderHome(queryClient);
    const old = await screen.findByRole("article", { name: QUESTION });
    expect(within(old).getByText("Skipped")).toBeDefined();
    first.unmount();

    feed.hold();
    renderHome(queryClient);

    await waitFor(() => expect(feed.reads).toHaveLength(2));
    expect(loading()).not.toBeNull();
    expect(screen.queryByRole("article", { name: QUESTION })).toBeNull();
    expect(screen.queryByText("Skipped")).toBeNull();
    expect(screen.queryByText("New")).toBeNull();

    feed.release();
    expect(await screen.findByRole("article", { name: FRESH })).toBeDefined();
    expect(screen.queryByRole("article", { name: QUESTION })).toBeNull();
  });

  test("a result seen on the last visit never shows as new on return", async () => {
    const feed = serveHeld(feedsInTurn(withResult, homeFeed()));
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    const queryClient = newClient();
    const first = renderHome(queryClient);
    await screen.findByRole("article", { name: RESULT });
    await waitFor(() => expect(seen.urls).toHaveLength(1));
    first.unmount();

    feed.hold();
    renderHome(queryClient);

    await waitFor(() => expect(feed.reads).toHaveLength(2));
    expect(loading()).not.toBeNull();
    expect(screen.queryByText("New")).toBeNull();
    expect(teamMember("Max, New result")).toBeNull();

    feed.release();
    expect(
      await screen.findByRole("heading", { name: "You're clear" }),
    ).toBeDefined();
    expect(screen.queryByText("New")).toBeNull();
    expect(teamMember("Max, New result")).toBeNull();
    expect(screen.queryByText("Answered elsewhere")).toBeNull();
  });

  test("a feed already in the cache is drawn only once this visit's read lands", async () => {
    const feed = serveHeld(feedsInTurn(today));
    const queryClient = newClient();
    seed(queryClient, lastVisit);
    feed.hold();
    renderHome(queryClient);

    await waitFor(() => expect(feed.reads).toHaveLength(1));
    expect(loading()).not.toBeNull();
    expect(screen.queryByRole("article", { name: QUESTION })).toBeNull();

    feed.release();
    expect(await screen.findByRole("article", { name: FRESH })).toBeDefined();
    expect(screen.queryByRole("article", { name: QUESTION })).toBeNull();
    expect(loading()).toBeNull();
  });

  test("when this visit's read fails, Home says Couldn't load your tasks, not the cached cards", async () => {
    serveHeld(() => HttpResponse.json({ detail: "boom" }, { status: 500 }));
    const queryClient = newClient();
    seed(queryClient, lastVisit);
    renderHome(queryClient);

    await waitFor(() =>
      expect(
        screen
          .getAllByRole("alert")
          .map((alert) => alert.textContent)
          .join(" "),
      ).toContain("Couldn't load your tasks."),
    );
    expect(screen.queryByRole("article", { name: QUESTION })).toBeNull();
  });

  test("nothing from a cached feed is marked seen or reported shown", async () => {
    const feed = serveHeld(feedsInTurn(homeFeed({ tasks_group: "on" })));
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    const queryClient = newClient();
    seed(queryClient, withResult);
    feed.hold();
    renderHome(queryClient);

    await waitFor(() => expect(feed.reads).toHaveLength(1));
    // Long enough for an effect and a post to have gone out.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(seen.urls).toEqual([]);
    expect(sent("home_task_card_shown")).toEqual([]);
    expect(sent("home_viewed")).toEqual([]);

    feed.release();
    expect(
      await screen.findByRole("heading", { name: "You're clear" }),
    ).toBeDefined();
    expect(seen.urls).toEqual([]);
    expect(sent("home_task_card_shown")).toEqual([]);
    await waitFor(() => expect(sent("home_viewed")).toHaveLength(1));
  });

  test("a refresh during the visit keeps the cards on screen", async () => {
    const feed = serveHeld(feedsInTurn(today));
    const queryClient = newClient();
    renderHome(queryClient);
    await screen.findByRole("article", { name: FRESH });

    feed.hold();
    await refocus();

    await waitFor(() => expect(feed.reads).toHaveLength(2));
    expect(screen.getByRole("article", { name: FRESH })).toBeDefined();
    expect(loading()).toBeNull();

    feed.release();
    await waitFor(() =>
      expect(
        queryClient.isFetching({ queryKey: getGetHomeFeedQueryKey() }),
      ).toBe(0),
    );
    expect(screen.getByRole("article", { name: FRESH })).toBeDefined();
  });
});
