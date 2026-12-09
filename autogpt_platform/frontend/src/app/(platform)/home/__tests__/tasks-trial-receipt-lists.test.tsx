import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { screen, within } from "@/tests/integrations/test-utils";
import {
  NOW,
  frankie,
  homeFeed,
  hoursAgo,
  max,
  remy,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import {
  done,
  receipt,
  repeats,
  trialWeekFeed,
  weekScheduled,
} from "../components/HomeTasksFeed/__fixtures__/feedReceipt";
import { facts, receiptCard, rows, sheetRows } from "./receiptQueries";
import { renderTasksFeed } from "./renderTasksFeed";
import { serveFeeds } from "./taskFeed";

// The receipt's lists: what the card shows, and what "See all" and the
// links under the team row open. Every count is the server's; every list
// behind a button is the receipt's own, never the feed's general ones.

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
});

const WEEK = "Your first week with the team";

/** Finished during the trial, newest first, as the server sends them. */
function trialDone(count: number) {
  return Array.from({ length: count }, (_, n) =>
    done(`t${n}`, max, `Trial task ${n}`, `Result ${n}`, hoursAgo(n + 1)),
  );
}

/** Finished a month before the trial began. */
const beforeTrial = Array.from({ length: 11 }, (_, n) =>
  done(
    `b${n}`,
    remy,
    `Earlier task ${n}`,
    "Done",
    new Date("2026-11-01T10:00:00Z"),
  ),
);

describe("the receipt's finished list", () => {
  test("the facts are the server's counts, whatever rows came with them", async () => {
    serveFeeds(
      homeFeed({
        ...trialWeekFeed,
        receipt: receipt({
          finished: 12,
          scheduled: 3,
          finished_tasks: trialDone(10),
          scheduled_tasks: weekScheduled,
        }),
      }),
    );
    renderTasksFeed();

    const card = await receiptCard(WEEK);
    expect(facts(card)).toEqual([
      ["Tasks finished", "12"],
      ["Now running on a schedule", "3"],
    ]);
    const finished = within(card).getByRole("region", {
      name: "What the team finished",
    });
    // The newest eight, in the order they finished.
    expect(rows(finished)).toHaveLength(8);
    expect(rows(finished)[7]).toMatch(/^Trial task 0/);
    // The sheet holds the ten sent, not the twelve counted: it says so.
    expect(
      within(card).getByRole("button", {
        name: "See the newest 10 finished tasks",
      }),
    ).toBeDefined();
    expect(within(card).queryByRole("button", { name: /^See all/ })).toBeNull();
  });

  test("See all opens the trial's own list, not the feed's newest", async () => {
    serveFeeds(
      homeFeed({
        ...trialWeekFeed,
        finished_this_week: 9,
        // The feed's own newest finished, from any date.
        finished: [...trialDone(9), ...beforeTrial],
        receipt: receipt({ finished: 25, finished_tasks: trialDone(25) }),
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await receiptCard(WEEK);
    await user.click(
      within(card).getByRole("button", { name: "See all 25 finished tasks" }),
    );

    const sheet = await screen.findByRole("dialog", {
      name: "Finished during your trial",
    });
    const listed = sheetRows(sheet);
    expect(listed).toHaveLength(25);
    expect(listed[0]).toMatch(/^Trial task 0/);
    expect(listed.some((row) => row?.startsWith("Earlier task"))).toBe(false);
  });

  test("past what the server sent, the button and the sheet say how many they hold", async () => {
    serveFeeds(
      homeFeed({
        ...trialWeekFeed,
        receipt: receipt({ finished: 60, finished_tasks: trialDone(50) }),
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await receiptCard(WEEK);
    await user.click(
      within(card).getByRole("button", {
        name: "See the newest 50 finished tasks",
      }),
    );

    const sheet = await screen.findByRole("dialog", {
      name: "Finished during your trial",
    });
    expect(within(sheet).getByText("The newest 50 of 60.")).toBeDefined();
    expect(sheetRows(sheet)).toHaveLength(50);
  });
});

describe("the receipt's repeating list", () => {
  test("past eight, See all opens every repeating task the server sent", async () => {
    const repeating = Array.from({ length: 12 }, (_, n) =>
      repeats(`r${n}`, frankie, `Repeat ${n}`, null, "30 8 * * *"),
    );
    serveFeeds(
      homeFeed({
        ...trialWeekFeed,
        receipt: receipt({ scheduled: 12, scheduled_tasks: repeating }),
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await receiptCard(WEEK);
    const repeatsRegion = within(card).getByRole("region", {
      name: "Runs on its own from now on",
    });
    expect(rows(repeatsRegion)).toHaveLength(8);
    await user.click(
      within(card).getByRole("button", { name: "See all 12 always-on tasks" }),
    );

    const sheet = await screen.findByRole("dialog", { name: "Always on" });
    const listed = sheetRows(sheet);
    expect(listed).toHaveLength(12);
    expect(listed[11]).toBe("Repeat 11Every day at 8:30 AM");
  });

  test("a task the scheduler could not read says when it runs next, else that it runs on its own", async () => {
    serveFeeds(
      homeFeed({
        ...trialWeekFeed,
        receipt: receipt({
          scheduled: 2,
          scheduled_tasks: [
            repeats("n1", frankie, "Stock check", hoursAgo(-20)),
            repeats("n2", remy, "Weekly report", null),
          ],
        }),
      }),
    );
    renderTasksFeed();

    const card = await receiptCard(WEEK);
    expect(
      rows(
        within(card).getByRole("region", {
          name: "Runs on its own from now on",
        }),
      ),
    ).toEqual([
      "Stock checkNext run tomorrow 11:00 AM",
      "Weekly reportRuns on its own",
    ]);
  });
});

test("the links under the team row count what the receipt counts, and open its lists", async () => {
  serveFeeds(
    homeFeed({
      ...trialWeekFeed,
      // The feed's week and its always-on list (one repeat is running now,
      // so the feed lists only the other).
      finished_this_week: 20,
      finished: [...trialDone(9), ...beforeTrial],
      scheduled: [weekScheduled[1]],
      receipt: receipt({
        finished: 9,
        scheduled: 2,
        finished_tasks: trialDone(9),
      }),
    }),
  );
  const user = userEvent.setup();
  renderTasksFeed();

  await receiptCard(WEEK);
  expect(
    screen.queryByRole("button", { name: /finished this week/ }),
  ).toBeNull();
  await user.click(
    screen.getByRole("button", { name: "9 tasks finished during your trial" }),
  );
  const finished = await screen.findByRole("dialog", {
    name: "Finished during your trial",
  });
  expect(sheetRows(finished)).toHaveLength(9);
  await user.keyboard("{Escape}");

  await user.click(screen.getByRole("button", { name: "2 always-on tasks" }));
  const always = await screen.findByRole("dialog", { name: "Always on" });
  expect(sheetRows(always)).toHaveLength(2);
});

test("the links under the team row read at a passing contrast, with the receipt and after it, when Every week takes the repeats", async () => {
  serveFeeds(trialWeekFeed);
  const user = userEvent.setup();
  renderTasksFeed();

  // The muted grey reads at about 3.7:1 on the page, under the 4.5:1 that
  // text this size needs. Below 580 px these are the way into the lists.
  function expectReadable(name: string) {
    const link = screen.getByRole("button", { name });
    expect(link.className).not.toMatch(/(^|\s)text-foreground-tertiary/);
  }
  const card = await receiptCard(WEEK);
  expectReadable("5 tasks finished during your trial");
  expectReadable("2 always-on tasks");

  await user.click(within(card).getByRole("button", { name: "Keep my team" }));
  expectReadable("5 tasks finished this week");
  // After it, Every week lists the repeats, so no link opens them again.
  expect(screen.getByRole("region", { name: "Every week" })).toBeDefined();
  expect(
    screen.queryByRole("button", { name: "2 always-on tasks" }),
  ).toBeNull();
});
