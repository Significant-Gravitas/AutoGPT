import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { ExpertTaskResult } from "@/app/api/__generated__/models/expertTaskResult";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
import { renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  askCard,
  homeFeed,
  hoursAgo,
  max,
  member,
  remy,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import {
  ShownAtOnce,
  ShownOnCue,
  forgetWatches,
  scrollIntoView,
} from "./onScreen";
import { capturePosts, serveFeeds } from "./taskFeed";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  vi.stubGlobal("IntersectionObserver", ShownAtOnce);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  forgetWatches();
});

const FOUND = "Buffer is the best fit for a team of two.";
const POINTS = [
  "Lowest cost at your size, and it posts to all five of your channels.",
  "Later is stronger if Instagram becomes your main channel.",
  "I could not read the review sites, so the review notes are unverified.",
];

/** A finished task as the server sends it: its result, the lead the server
 *  picked for it (`result_lead`), its steps and the one next step. */
function finished(
  id: string,
  result: ExpertTaskResult,
  lead: string,
  overrides: Partial<TaskView> = {},
) {
  return taskView(id, {
    title: "Social scheduling tools",
    expert: remy,
    status: "DONE",
    live_status: "DONE",
    finished_at: hoursAgo(1),
    steps: [
      { name: "Listed the tools teams of two use", state: "done" },
      { name: "Compared prices at your size", state: "done" },
    ],
    result,
    result_lead: lead,
    next_step: {
      ask: "Re-check these prices?",
      button: "Yes, every quarter",
      title: "Scheduling tool prices",
      prompt: "Check the scheduling tools' prices again.",
      cron: "0 9 1 */3 *",
      state: "offered",
    },
    ...overrides,
  });
}

/** Home's result card for it: the server asks with the lead, and its
 *  why-now line is the result line, else how many files were saved. */
function resultCardFor(task: TaskView, whyNow = "") {
  return askCard("result", task, task.result_lead!, { why_now: whyNow });
}

const report = { id: "file-1", name: "social-scheduler-comparison.md" };

async function readyCard(name: string) {
  const ready = await screen.findByRole("region", { name: "Ready for you" });
  return within(ready).getByRole("article", { name });
}

/** The card's own words, in the order a screen reader reads them. */
function readingOrder(card: HTMLElement, texts: string[]) {
  const all = card.textContent ?? "";
  return texts.map((text) => all.indexOf(text));
}

describe("Ready for you: a result card", () => {
  test("a result leads with what was found, then its points, its file and one next step", async () => {
    const task = finished(
      "t-tools",
      {
        summary: "I compared five scheduling tools.",
        found: FOUND,
        points: POINTS,
        files: [report],
      },
      FOUND,
    );
    serveFeeds(homeFeed({ cards: [resultCardFor(task, "1 file saved")] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(FOUND);
    expect(within(card).getByRole("heading", { level: 4 }).textContent).toBe(
      FOUND,
    );
    const points = within(card).getByRole("list", { name: "What I found" });
    expect(
      within(points)
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual(POINTS);
    expect(
      within(card).getByRole("button", {
        name: "Open social-scheduler-comparison.md",
      }),
    ).toBeDefined();
    const offer = within(card).getByRole("group", {
      name: "Re-check these prices?",
    });
    expect(
      within(offer).getByRole("button", { name: "Yes, every quarter" }),
    ).toBeDefined();

    const order = readingOrder(card, [
      FOUND,
      POINTS[0],
      POINTS[2],
      report.name,
      "Re-check these prices?",
    ]);
    expect(order).toEqual([...order].sort((a, b) => a - b));
    expect(order.every((index) => index >= 0)).toBe(true);
    // The file row says what was saved; no line repeats it.
    expect(within(card).queryByText("1 file saved")).toBeNull();
  });

  test("a result with no found sentence leads with the Expert's result line", async () => {
    const line = "I compared five scheduling tools and saved the table.";
    const task = finished("t-tools", { summary: line, files: [report] }, line);
    serveFeeds(homeFeed({ cards: [resultCardFor(task, "1 file saved")] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(line);
    expect(within(card).getByRole("heading", { level: 4 }).textContent).toBe(
      line,
    );
    expect(
      within(card).getByRole("button", {
        name: "Open social-scheduler-comparison.md",
      }),
    ).toBeDefined();
    expect(within(card).queryByText("1 file saved")).toBeNull();
  });

  test("a result with neither leads with I finished …", async () => {
    const lead = "I finished “Social scheduling tools”.";
    const task = finished(
      "t-tools",
      { summary: "Finished", files: [report], sent: 4, verb: "posted" },
      lead,
      { plain_result: true },
    );
    serveFeeds(homeFeed({ cards: [resultCardFor(task, "4 posted")] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(lead);
    expect(within(card).getByRole("heading", { level: 4 }).textContent).toBe(
      lead,
    );
    // What the answered actions came to stays, as one grey line.
    expect(within(card).getByText("4 posted")).toBeDefined();
    expect(within(card).queryByText("Finished")).toBeNull();
    expect(
      within(card).queryByRole("list", { name: "What I found" }),
    ).toBeNull();
    expect(
      within(card).getByRole("button", { name: "What I did" }),
    ).toBeDefined();
  });

  test("a result with no points shows no list", async () => {
    const withPoints = finished(
      "t-tools",
      { found: FOUND, points: POINTS.slice(0, 2), files: [] },
      FOUND,
    );
    const bare = "Every total in this week's numbers adds up.";
    const without = finished(
      "t-totals",
      { found: bare, points: [], files: [] },
      bare,
      { title: "Weekly totals", expert: max },
    );
    serveFeeds(
      homeFeed({
        cards: [resultCardFor(withPoints), resultCardFor(without)],
      }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const listed = await readyCard(FOUND);
    expect(
      within(
        within(listed).getByRole("list", { name: "What I found" }),
      ).getAllByRole("listitem"),
    ).toHaveLength(2);
    const plain = await readyCard(bare);
    expect(within(plain).queryAllByRole("list")).toEqual([]);
    expect(within(plain).queryAllByRole("listitem")).toEqual([]);
  });

  test("at most three points show", async () => {
    const task = finished(
      "t-tools",
      { found: FOUND, points: [...POINTS, "A fourth point."], files: [] },
      FOUND,
    );
    serveFeeds(homeFeed({ cards: [resultCardFor(task)] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(FOUND);
    const points = within(card).getByRole("list", { name: "What I found" });
    expect(within(points).getAllByRole("listitem")).toHaveLength(3);
    expect(within(card).queryByText("A fourth point.")).toBeNull();
  });

  test("the next step is a secondary button and Not now is ghost", async () => {
    const task = finished("t-tools", { found: FOUND, files: [] }, FOUND);
    serveFeeds(homeFeed({ cards: [resultCardFor(task)] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(FOUND);
    const offer = within(card).getByRole("group", {
      name: "Re-check these prices?",
    });
    const yes = within(offer).getByRole("button", {
      name: "Yes, every quarter",
    });
    const notNow = within(offer).getByRole("button", { name: "Not now" });
    expect(yes.classList.contains("bg-action")).toBe(false);
    expect(yes.classList.contains("bg-surface")).toBe(true);
    expect(notNow.classList.contains("bg-transparent")).toBe(true);
    expect(notNow.classList.contains("bg-surface")).toBe(false);
    // A quiet row under a hairline, not a tinted box.
    expect(offer.className).toMatch(/border-t/);
    expect(offer.className).not.toMatch(/bg-/);
  });

  // A server-worded button ("Yes, every Monday at 8:00 AM") can be too long
  // to sit beside the question in a half-width card or on a phone. The row
  // then wraps the two buttons together under the question, never Not now
  // alone on a line of its own.
  test("the next step's two buttons wrap as one, under the question", async () => {
    const task = finished("t-tools", { found: FOUND, files: [] }, FOUND);
    serveFeeds(homeFeed({ cards: [resultCardFor(task)] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(FOUND);
    const offer = within(card).getByRole("group", {
      name: "Re-check these prices?",
    });
    const question = within(offer).getByText("Re-check these prices?");
    const yes = within(offer).getByRole("button", {
      name: "Yes, every quarter",
    });
    const notNow = within(offer).getByRole("button", { name: "Not now" });
    const pair = yes.parentElement!;
    expect(notNow.parentElement).toBe(pair);
    expect(pair.contains(question)).toBe(false);
    expect(pair.className).toMatch(/(^|\s)flex(\s|$)/);
  });

  // On a phone a long yes button and Not now are wider than the card
  // together. The pair stays on one line: the yes button's words wrap
  // inside it, and Not now keeps its width beside it.
  test("a long next step keeps Not now beside its button, whose words wrap instead", async () => {
    const task = finished("t-tools", { found: FOUND, files: [] }, FOUND);
    serveFeeds(homeFeed({ cards: [resultCardFor(task)] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(FOUND);
    const offer = within(card).getByRole("group", {
      name: "Re-check these prices?",
    });
    const yes = within(offer).getByRole("button", {
      name: "Yes, every quarter",
    });
    const notNow = within(offer).getByRole("button", { name: "Not now" });
    const pair = yes.parentElement!;
    expect(pair.className).toMatch(/(^|\s)flex-nowrap(\s|$)/);
    expect(pair.className).not.toMatch(/(^|\s)flex-wrap(\s|$)/);
    expect(yes.className).toMatch(/(^|\s)whitespace-normal(\s|$)/);
    expect(notNow.className).toMatch(/(^|\s)shrink-0(\s|$)/);
  });

  test("What I did opens the steps in place", async () => {
    const task = finished("t-tools", { found: FOUND, files: [] }, FOUND);
    serveFeeds(homeFeed({ cards: [resultCardFor(task)] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await readyCard(FOUND);
    const toggle = within(card).getByRole("button", { name: "What I did" });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(
      within(card).queryByText(/^Compared prices at your size/),
    ).toBeNull();

    await user.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    const steps = document.getElementById(
      toggle.getAttribute("aria-controls")!,
    )!;
    expect(card.contains(steps)).toBe(true);
    expect(
      within(steps)
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual([
      "Listed the tools teams of two use, Done",
      "Compared prices at your size, Done",
    ]);

    await user.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(
      within(card).queryByText(/^Compared prices at your size/),
    ).toBeNull();
    // The way to the chat stays, quiet.
    expect(
      within(card).getByRole("button", { name: "Open in chat" }),
    ).toBeDefined();
  });

  test("two results show side by side and each is marked seen once shown", async () => {
    vi.stubGlobal("IntersectionObserver", ShownOnCue);
    const tools = finished("t-tools", { found: FOUND, files: [] }, FOUND);
    const bare = "Every total in this week's numbers adds up.";
    const totals = finished("t-totals", { found: bare, files: [] }, bare, {
      title: "Weekly totals",
      expert: max,
    });
    serveFeeds(
      homeFeed({
        cards: [resultCardFor(tools), resultCardFor(totals)],
        team: [
          member(remy, "new_result", { new_results: 1 }),
          member(max, "new_result", { new_results: 1 }),
        ],
      }),
    );
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const first = await readyCard(FOUND);
    const second = await readyCard(bare);
    // Both are drawn at once; neither is seen until it is on screen.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(seen.urls).toEqual([]);

    await act(async () => scrollIntoView(second));
    await waitFor(() => expect(seen.urls).toHaveLength(1));
    expect(seen.urls[0]).toMatch(/\/api\/tasks\/t-totals\/seen$/);

    await act(async () => scrollIntoView(first));
    await act(async () => scrollIntoView(second));
    await waitFor(() => expect(seen.urls).toHaveLength(2));
    expect(seen.urls[1]).toMatch(/\/api\/tasks\/t-tools\/seen$/);
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(seen.urls).toHaveLength(2);
  });

  test("a result is not marked seen while only a sliver of it shows", async () => {
    vi.stubGlobal("IntersectionObserver", ShownOnCue);
    const task = finished("t-tools", { found: FOUND, files: [] }, FOUND);
    serveFeeds(homeFeed({ cards: [resultCardFor(task)] }));
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(FOUND);
    await act(async () => scrollIntoView(card, 0.1));
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(seen.urls).toEqual([]);

    await act(async () => scrollIntoView(card, 0.5));
    await waitFor(() => expect(seen.urls).toHaveLength(1));
    expect(seen.urls[0]).toMatch(/\/api\/tasks\/t-tools\/seen$/);
  });

  test("a result shows New as a dot and a grey word", async () => {
    const task = finished("t-tools", { found: FOUND, files: [] }, FOUND);
    serveFeeds(homeFeed({ cards: [resultCardFor(task)] }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(FOUND);
    const word = within(card).getByText("New");
    expect(word.className).toMatch(/text-foreground-secondary/);
    const mark = word.parentElement!;
    const dot = mark.querySelector("[data-testid='task-status-dot']");
    expect(dot?.getAttribute("data-tone")).toBe("new");
    expect(dot?.className).toMatch(/size-1\.5/);
    // Never a filled pill around the word.
    expect(mark.className).not.toMatch(/bg-|rounded-pill/);
  });
});

describe("Ready for you: a result seen today", () => {
  // NOW is Friday 3:00 PM, and the tests run in UTC.
  const TODAY_10AM = new Date("2026-12-04T10:00:00Z");
  const YESTERDAY_10PM = new Date("2026-12-03T22:00:00Z");
  const fresh = "Buffer is the best fit for a team of two.";
  const earlier = "Every total in this week's numbers adds up.";
  const lastNight = "The churn digest is in your inbox.";

  /** The feed as the server sends it: the new result first, then those
   *  seen in the last day, newest first. */
  function seenTodayFeed() {
    const newOne = finished("t-new", { found: fresh, files: [] }, fresh);
    const seenToday = finished(
      "t-seen-today",
      { found: earlier, files: [] },
      earlier,
      {
        title: "Weekly totals",
        seen: true,
        finished_at: TODAY_10AM,
        next_step: null,
      },
    );
    const seenYesterday = finished(
      "t-seen-yesterday",
      { found: lastNight, files: [] },
      lastNight,
      {
        title: "Churn digest",
        seen: true,
        finished_at: YESTERDAY_10PM,
        next_step: null,
      },
    );
    return homeFeed({
      cards: [
        resultCardFor(newOne),
        resultCardFor(seenToday),
        resultCardFor(seenYesterday),
      ],
      team: [
        member(remy, "new_result", { new_results: 1 }),
        member(null, "ready"),
      ],
    });
  }

  test("stays under Ready for you after the new one, without New, and only the new one counts", async () => {
    vi.stubGlobal("IntersectionObserver", ShownOnCue);
    serveFeeds(seenTodayFeed());
    const seen = capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const newCard = await readyCard(fresh);
    const ready = screen.getByRole("region", { name: "Ready for you" });
    expect(
      within(ready)
        .getAllByRole("article")
        .map((card) => card.getAttribute("aria-labelledby"))
        .map((id) => document.getElementById(id!)?.textContent),
    ).toEqual([fresh, earlier]);
    expect(
      within(ready).queryByRole("article", { name: lastNight }),
    ).toBeNull();

    const seenCard = within(ready).getByRole("article", { name: earlier });
    expect(within(newCard).getByText("New")).toBeDefined();
    expect(within(seenCard).queryByText("New")).toBeNull();
    expect(within(ready).getByText("1 new")).toBeDefined();
    expect(
      screen.getByRole("heading", { level: 2, name: "One result is ready" }),
    ).toBeDefined();
    const team = screen.getByRole("region", { name: "Your team" });
    expect(
      within(team).getByRole("button", { name: "Remy, New result" }),
    ).toBeDefined();

    await act(async () => scrollIntoView(seenCard));
    await act(async () => scrollIntoView(newCard));
    await waitFor(() => expect(seen.urls).toHaveLength(1));
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(seen.urls).toHaveLength(1);
    expect(seen.urls[0]).toMatch(/\/api\/tasks\/t-new\/seen$/);
  });

  test("with only a seen result, the section shows it with no count", async () => {
    const [, seenToday] = seenTodayFeed().cards ?? [];
    serveFeeds(
      homeFeed({
        cards: [seenToday],
        team: [member(remy, "ready"), member(null, "ready")],
      }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const card = await readyCard(earlier);
    expect(within(card).queryByText("New")).toBeNull();
    const ready = screen.getByRole("region", { name: "Ready for you" });
    expect(within(ready).queryByText(/\bnew\b/)).toBeNull();
    expect(
      screen.queryByRole("heading", { level: 2, name: /ready/ }),
    ).toBeNull();
  });
});
