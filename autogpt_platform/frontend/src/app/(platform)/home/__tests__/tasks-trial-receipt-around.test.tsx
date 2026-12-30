import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { Key } from "@/services/storage/local-storage";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import {
  NOW,
  askCard,
  homeFeed,
  hoursAgo,
  idea,
  max,
  member,
  remy,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import {
  done,
  receipt,
  studiosIdea,
  trialEmptyWeekFeed,
  trialWeekFeed,
  trialWeekWithCardFeed,
  weekScheduled,
} from "../components/HomeTasksFeed/__fixtures__/feedReceipt";
import { ShownAtOnce } from "./onScreen";
import { facts, receiptCard } from "./receiptQueries";
import { renderTasksFeed } from "./renderTasksFeed";
import { capturePosts, serveFeeds } from "./taskFeed";

// What sits around the receipt while it leads Home: the cards behind it,
// the rows under it, and the week whose work is not done yet.

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  window.localStorage.clear();
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const WEEK = "Your first week with the team";
const NOT_DURING = "The team hasn't finished a task during your trial";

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

const result = askCard(
  "result",
  taskView("t-result", {
    title: "Studio replies",
    status: "DONE",
    live_status: "DONE",
    finished_at: hoursAgo(1),
    result: { summary: "Four studios wrote back." },
  }),
  "Four studios wrote back.",
);

describe("behind the receipt", () => {
  test("the rows under it read as what needs you, since no card above asks", async () => {
    serveFeeds(homeFeed({ ...trialWeekWithCardFeed, attention: [credits] }));
    renderTasksFeed();

    await receiptCard(WEEK);
    expect(
      await screen.findByRole("region", { name: "Needs you" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Also needs you" })).toBeNull();
  });

  test("a new result behind it is not marked seen until it is shown", async () => {
    // Whatever is drawn is on screen: only the receipt hides the result.
    vi.stubGlobal("IntersectionObserver", ShownAtOnce);
    serveFeeds(homeFeed({ ...trialWeekFeed, cards: [result] }));
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await receiptCard(WEEK);
    // Give a shown card's report every chance to go out.
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(seen.urls).toEqual([]);

    await user.click(
      within(card).getByRole("button", { name: "Keep my team" }),
    );
    expect(
      await screen.findByRole("article", { name: "Four studios wrote back." }),
    ).toBeDefined();
    await waitFor(() => expect(seen.urls).toHaveLength(1));
    expect(seen.urls[0]).toMatch(/t-result\/seen$/);
  });

  test("Show what needs you lets the waiting card through for this visit only", async () => {
    serveFeeds(trialWeekWithCardFeed);
    const user = userEvent.setup();
    const { unmount } = renderTasksFeed();

    expect(
      await screen.findByText(
        "Before the card is charged, here is what the week added up to. 1 thing needs you after this.",
      ),
    ).toBeDefined();
    const card = await receiptCard(WEEK);
    await user.click(
      within(card).getByRole("button", { name: "Show what needs you" }),
    );

    expect(
      await screen.findByRole("article", { name: "OK to send this email?" }),
    ).toBeDefined();
    const heading = screen.getByRole("heading", {
      name: "One decision is waiting",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));
    // Nothing was decided about the plan, so nothing is said or kept.
    expect(screen.queryByRole("status")?.textContent ?? "").toBe("");
    expect(window.localStorage.getItem(Key.HOME_TRIAL_RECEIPT_KEPT)).toBeNull();

    unmount();
    renderTasksFeed();
    expect(await receiptCard(WEEK)).toBeDefined();
  });
});

describe("a trial with nothing finished yet", () => {
  test("with a task under way, it says so, offers no second task, and lets Home carry on", async () => {
    serveFeeds(
      homeFeed({
        ...trialEmptyWeekFeed,
        idea: null,
        team: [
          member(null, "ready"),
          member(max, "working", { working: 1 }),
          member(remy, "ready"),
        ],
        summary: { needs_you: 0, new_results: 0, working: 1 },
        receipt: receipt({
          finished: 0,
          scheduled: 0,
          started: 1,
          finished_tasks: [],
          scheduled_tasks: [],
          starter: idea("idea-next", "Plan the January newsletter", remy),
        }),
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    expect(
      await screen.findByText(
        "Max is on a task now. You'll see it here when it's done.",
      ),
    ).toBeDefined();
    const card = await receiptCard(NOT_DURING);
    expect(
      within(card).queryByRole("button", { name: /this task/ }),
    ).toBeNull();
    expect(
      within(card).getByRole("link", { name: "Change plan or cancel" }),
    ).toBeDefined();

    await user.click(
      within(card).getByRole("button", { name: "Keep my team" }),
    );
    expect(
      await screen.findByRole("heading", { name: "One task is in motion" }),
    ).toBeDefined();
    expect(screen.queryByText("You're clear")).toBeNull();
    expect(screen.queryByRole("article", { name: NOT_DURING })).toBeNull();
  });

  test("tasks from before the trial are not counted, and the card doesn't say there were none", async () => {
    const earlier = [1, 2, 3].map((n) =>
      done(`e${n}`, max, `Earlier task ${n}`, "Done", hoursAgo(24 * 7 + n)),
    );
    serveFeeds(
      homeFeed({
        ...trialEmptyWeekFeed,
        finished_this_week: 3,
        finished: earlier,
        receipt: receipt({
          finished: 0,
          scheduled: 0,
          started: 0,
          has_had_task: true,
          finished_tasks: [],
          scheduled_tasks: [],
          starter: studiosIdea,
        }),
      }),
    );
    renderTasksFeed();

    expect(
      await screen.findByText(
        "Nothing finished during your trial. One task now would show you what the team is for.",
      ),
    ).toBeDefined();
    const card = await receiptCard(NOT_DURING);
    expect(
      within(card).getByRole("button", { name: "Give Max this task" }),
    ).toBeDefined();
    // The links under the team row count the trial, as the card does.
    expect(screen.queryByRole("button", { name: /tasks finished/ })).toBeNull();
  });

  test("a trial whose only work repeats gets the receipt, not a starter", async () => {
    serveFeeds(
      homeFeed({
        ...trialWeekFeed,
        finished_this_week: 0,
        finished: [],
        receipt: receipt({
          finished: 0,
          scheduled: 1,
          started: 1,
          finished_tasks: [],
          scheduled_tasks: [weekScheduled[0]],
        }),
      }),
    );
    renderTasksFeed();

    const card = await receiptCard(WEEK);
    expect(facts(card)).toEqual([
      ["Tasks finished", "0"],
      ["Now running on a schedule", "1"],
    ]);
    expect(
      within(card).queryByRole("region", { name: "What the team finished" }),
    ).toBeNull();
    expect(
      within(card).getByRole("region", { name: "Runs on its own from now on" }),
    ).toBeDefined();
    expect(
      within(card).getByRole("button", { name: "Keep my team" }),
    ).toBeDefined();
  });
});
