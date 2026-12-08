import { QueryClient } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { getGetHomeFeedQueryKey } from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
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
import { fakeSuggestions } from "./renderTasksFeed";
import { capturePosts, serveFeeds } from "./taskFeed";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true, now: NOW });
});

// Unmount and drop each read's cache before the clock goes back to real
// time, so no poll or cache timer outlives the test.
const teardowns: (() => void)[] = [];

afterEach(() => {
  teardowns.splice(0).forEach((teardown) => teardown());
  vi.useRealTimers();
});

const RESULT = "This week's numbers are in the sheet.";

const working = homeFeed({
  team: [
    member(max, "working", { working: 1, line: "Gather the numbers" }),
    member(null, "ready"),
  ],
  summary: { needs_you: 0, new_results: 0, working: 1 },
});

const numbers = taskView("t-numbers", {
  title: "Weekly numbers",
  status: "DONE",
  live_status: "DONE",
  finished_at: hoursAgo(0.01),
});

const finished = homeFeed({
  cards: [askCard("result", numbers, RESULT)],
  team: [member(max, "new_result", { new_results: 1 }), member(null, "ready")],
});

function renderFeed(...feeds: HomeFeed[]) {
  const reads = serveFeeds(...feeds);
  capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const view = render(
    <HomeTasksFeed
      suggestions={fakeSuggestions()}
      canStartIdeas
      onMessageExpert={vi.fn()}
    />,
    { queryClient },
  );
  teardowns.push(() => {
    view.unmount();
    queryClient.clear();
  });

  // Moves the clock on, then waits out any read it started.
  async function wait(ms: number) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms);
    });
    await waitFor(() =>
      expect(
        queryClient.isFetching({ queryKey: getGetHomeFeedQueryKey() }),
      ).toBe(0),
    );
  }

  return { reads, wait };
}

function teamMember(name: string) {
  return within(screen.getByRole("region", { name: "Your team" })).getByRole(
    "button",
    { name },
  );
}

describe("Home reads the feed sooner while someone works", () => {
  test("a result shows within 15 seconds of the work finishing", async () => {
    const { reads, wait } = renderFeed(working, finished);
    expect(
      await screen.findByRole("button", { name: "Max, Gather the numbers" }),
    ).toBeDefined();
    expect(reads).toHaveLength(1);

    await wait(16_000);

    expect(reads).toHaveLength(2);
    expect(await screen.findByRole("article", { name: RESULT })).toBeDefined();
    expect(teamMember("Max, New result")).toBeDefined();
  });

  test("once nobody works it goes back to reading once a minute", async () => {
    const { reads, wait } = renderFeed(working, finished);
    await screen.findByRole("button", { name: "Max, Gather the numbers" });
    await wait(16_000);
    await screen.findByRole("article", { name: RESULT });

    await wait(16_000);
    expect(reads).toHaveLength(2);

    await wait(45_000);
    expect(reads).toHaveLength(3);
  });

  test("while a task carries an answer, Home reads every 5 seconds until the reply lands", async () => {
    const carrying = homeFeed({
      team: [
        member(max, "working", {
          working: 1,
          line: "3 approved. Max is on it.",
        }),
        member(null, "ready"),
      ],
      summary: { needs_you: 0, new_results: 0, working: 1, carrying_on: 1 },
    });
    const { reads, wait } = renderFeed(carrying, finished);
    await screen.findByRole("button", {
      name: "Max, 3 approved. Max is on it.",
    });
    expect(reads).toHaveLength(1);

    await wait(6_000);

    expect(reads).toHaveLength(2);
    expect(await screen.findByRole("article", { name: RESULT })).toBeDefined();

    await wait(6_000);
    expect(reads).toHaveLength(2);
  });

  test("with nobody working it reads once a minute", async () => {
    const { reads, wait } = renderFeed(homeFeed());
    await screen.findByRole("button", { name: "Otto, Ready" });
    expect(reads).toHaveLength(1);

    await wait(16_000);
    expect(reads).toHaveLength(1);

    await wait(45_000);
    expect(reads).toHaveLength(2);
  });
});
