import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { ScheduledTaskView } from "@/app/api/__generated__/models/scheduledTaskView";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { screen, within } from "@/tests/integrations/test-utils";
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

// NOW is a Friday; the Monday after it, 8:00 AM.
const MONDAY_8AM = new Date("2026-12-07T08:00:00Z");

function working(id: string, overrides: Partial<TaskView> = {}): TaskView {
  return taskView(id, {
    status: "WORKING",
    live_status: "WORKING",
    updated_at: hoursAgo(0.1),
    ...overrides,
  });
}

function finished(id: string, title: string, summary: string) {
  return askCard(
    "result",
    taskView(id, {
      title,
      expert: frankie,
      status: "DONE",
      live_status: "DONE",
      finished_at: hoursAgo(1),
      result: { summary, files: [] },
    }),
    summary,
  );
}

function scheduled(
  id: string,
  overrides: Partial<ScheduledTaskView> = {},
): ScheduledTaskView {
  return {
    ...taskView(id, {
      title: "Reddit voice-of-customer brief",
      expert: remy,
      status: "SCHEDULED",
      live_status: "SCHEDULED",
      next_run_at: MONDAY_8AM,
    }),
    weeks_in_a_row: 0,
    ...overrides,
  };
}

const funnel = working("t-funnel", {
  title: "Trial-to-paid funnel",
  standing: "Read last month's signups",
  steps_done: 1,
  steps_total: 5,
});
const pricing = working("t-pricing", {
  title: "Competitor pricing watch",
  expert: frankie,
  updated_at: hoursAgo(0.5),
});

const busy = homeFeed({
  cards: [
    approvalsCard(taskView("t-emails", { title: "Quote follow-ups" }), [
      emailPart("e1", "priya@example.com"),
    ]),
    finished(
      "t-buffer",
      "Social scheduling tools",
      "Buffer fits a team of two.",
    ),
    finished("t-reddit", "Reddit brief", "Reliability beat features."),
  ],
  in_motion: [funnel, pricing],
  scheduled: [
    scheduled("t-brief", { weeks_in_a_row: 3 }),
    scheduled("t-digest", { title: "Churn digest", expert: max }),
  ],
  team: [
    member(max, "needs_you", { needs_you: 1, working: 1, scheduled: 1 }),
    member(frankie, "new_result", { new_results: 2, working: 1 }),
    member(remy, "scheduled", { scheduled: 1, next_run_at: MONDAY_8AM }),
    member(null, "ready"),
  ],
});

function sectionHeadings() {
  return screen
    .getAllByRole("heading", { level: 3 })
    .map((heading) => heading.textContent);
}

function section(name: string) {
  return screen.getByRole("region", { name });
}

describe("Home in sections", () => {
  test("Home shows Needs you, Ready for you, In motion and Every week in that order, then Your team", async () => {
    serveFeeds(busy);
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send this email?" });
    expect(sectionHeadings()).toEqual([
      "Needs you",
      "Ready for you",
      "In motion",
      "Every week",
      "Your team",
    ]);
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "One decision is waiting",
      }),
    ).toBeDefined();
    const needs = section("Needs you");
    expect(within(needs).getAllByRole("article")).toHaveLength(1);
    expect(within(needs).getByText("1")).toBeDefined();
    const ready = section("Ready for you");
    expect(within(ready).getByText("2 new")).toBeDefined();
    expect(
      within(ready).getByRole("heading", {
        level: 4,
        name: "Buffer fits a team of two.",
      }),
    ).toBeDefined();
    expect(
      within(ready).getByRole("heading", {
        level: 4,
        name: "Reliability beat features.",
      }),
    ).toBeDefined();
    expect(within(section("In motion")).getByText("2 tasks")).toBeDefined();
    expect(
      within(section("Every week")).getByText("2 tasks run on their own"),
    ).toBeDefined();
  });

  test("a section with nothing in it is left out", async () => {
    serveFeeds(
      homeFeed({
        scheduled: [scheduled("t-brief")],
        team: [member(remy, "scheduled", { scheduled: 1 })],
      }),
    );
    renderTasksFeed();

    await screen.findByRole("region", { name: "Every week" });
    expect(sectionHeadings()).toEqual(["Every week", "Your team"]);
    expect(screen.queryByRole("region", { name: "Needs you" })).toBeNull();
    expect(screen.queryByRole("region", { name: "In motion" })).toBeNull();
  });
});

describe("In motion", () => {
  test("a working task shows under In motion from the first read, with the steps done as its card counts them", async () => {
    serveFeeds(
      homeFeed({
        in_motion: [funnel],
        team: [member(max, "working", { working: 1 })],
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const motion = await screen.findByRole("region", { name: "In motion" });
    expect(within(motion).getByText("1 task")).toBeDefined();
    expect(within(motion).getByText("Trial-to-paid funnel")).toBeDefined();
    expect(
      within(motion).getByText("Max is on “Read last month's signups”."),
    ).toBeDefined();
    // The same count the chat's card and chip give the task: steps done.
    expect(within(motion).getByText("1 of 5 done")).toBeDefined();
    expect(within(motion).queryByText(/^Step \d/)).toBeNull();
    const meter = within(motion).getByRole("progressbar", {
      name: "Trial-to-paid funnel",
    });
    expect(meter.getAttribute("aria-valuenow")).toBe("1");
    expect(meter.getAttribute("aria-valuemax")).toBe("5");
    expect(meter.getAttribute("aria-valuetext")).toBe("1 of 5 done");
    expect(
      screen.getByRole("heading", { level: 2, name: "One task is in motion" }),
    ).toBeDefined();

    await user.click(
      within(motion).getByRole("button", { name: /^Trial-to-paid funnel/ }),
    );
    expect(push).toHaveBeenCalledWith(
      "/home?sessionId=chat-t-funnel#task-t-funnel",
      { scroll: false },
    );
  });

  test("a task in motion opens its chat in the chat's own team", async () => {
    serveFeeds(
      homeFeed({
        in_motion: [
          taskView("t-funnel", {
            title: "Trial-to-paid funnel",
            status: "WORKING",
            live_status: "WORKING",
            organization_id: "org-acme",
            team_id: "team-ops",
          }),
        ],
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const motion = await screen.findByRole("region", { name: "In motion" });
    await user.click(
      within(motion).getByRole("button", { name: /^Trial-to-paid funnel/ }),
    );
    expect(push).toHaveBeenCalledWith(
      "/home?sessionId=chat-t-funnel&organizationId=org-acme&teamId=team-ops#task-t-funnel",
      { scroll: false },
    );
  });

  test("the meter's fill does not slide for someone who asked for reduced motion", async () => {
    serveFeeds(
      homeFeed({
        in_motion: [funnel],
        team: [member(max, "working", { working: 1 })],
      }),
    );
    renderTasksFeed();

    const motion = await screen.findByRole("region", { name: "In motion" });
    const meter = within(motion).getByRole("progressbar", {
      name: "Trial-to-paid funnel",
    });
    expect(meter.className).toContain("[&>div]:motion-reduce:transition-none");
  });

  // Container queries do not run in jsdom: this reads the classes that
  // decide what a phone shows.
  test("on a narrow Home the meter sits under the words at full width and the title holds to two lines", async () => {
    serveFeeds(
      homeFeed({
        in_motion: [funnel],
        team: [member(max, "working", { working: 1 })],
      }),
    );
    renderTasksFeed();

    const motion = await screen.findByRole("region", { name: "In motion" });
    const title = within(motion).getByText("Trial-to-paid funnel");
    expect(title.className).toMatch(/(^|\s)line-clamp-2(\s|$)/);
    expect(title.className).toContain("@min-[580px]:line-clamp-none");
    const meter = within(motion).getByRole("progressbar", {
      name: "Trial-to-paid funnel",
    });
    const end = meter.parentElement!;
    expect(end.className).toMatch(/(^|\s)w-full(\s|$)/);
    expect(end.className).toContain("@min-[580px]:w-28");
    const cell = meter.closest("[class*='col-start-2']");
    expect(cell, "the meter sits in the words' column").not.toBeNull();
    expect(within(motion).getByRole("listitem").contains(cell)).toBe(true);
  });

  test("a task with no steps shows no progress", async () => {
    serveFeeds(
      homeFeed({
        in_motion: [pricing],
        team: [member(frankie, "working", { working: 1 })],
      }),
    );
    renderTasksFeed();

    const motion = await screen.findByRole("region", { name: "In motion" });
    expect(within(motion).getByText("Competitor pricing watch")).toBeDefined();
    expect(within(motion).getByText("Frankie is working on it.")).toBeDefined();
    expect(within(motion).queryByRole("progressbar")).toBeNull();
    expect(within(motion).queryByText(/^Step \d/)).toBeNull();
  });
});

describe("Every week", () => {
  test("Every week shows the next run in grey and Delivered 3 weeks in a row only when counted", async () => {
    serveFeeds(
      homeFeed({
        scheduled: [scheduled("t-brief", { weeks_in_a_row: 3 })],
        team: [member(remy, "scheduled", { scheduled: 1 })],
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const week = await screen.findByRole("region", { name: "Every week" });
    expect(within(week).getByText("1 task runs on its own")).toBeDefined();
    expect(
      within(week).getByText("Reddit voice-of-customer brief"),
    ).toBeDefined();
    expect(
      within(week).getByText(
        "Remy. Runs on its own. Delivered 3 weeks in a row.",
      ),
    ).toBeDefined();
    const next = within(week).getByText("Mon, 8:00 AM");
    expect(next.className).toContain("text-foreground-secondary");
    // Every week lists them, so no link opens the same list.
    expect(screen.queryByRole("button", { name: /always-on/ })).toBeNull();

    await user.click(
      within(week).getByRole("button", {
        name: /^Reddit voice-of-customer brief/,
      }),
    );
    expect(push).toHaveBeenCalledWith(
      "/home?sessionId=chat-t-brief#task-t-brief",
      { scroll: false },
    );
  });

  test("a repeat that runs later today ends its row with Today", async () => {
    // NOW is Friday 3:00 PM UTC.
    serveFeeds(
      homeFeed({
        scheduled: [
          scheduled("t-brief", {
            next_run_at: new Date("2026-12-04T17:00:00Z"),
          }),
        ],
        team: [member(remy, "scheduled", { scheduled: 1 })],
      }),
    );
    renderTasksFeed();

    const week = await screen.findByRole("region", { name: "Every week" });
    expect(within(week).getByText(/^Today, 5:00\sPM$/)).toBeDefined();
    expect(within(week).queryByText(/^Fri, /)).toBeNull();
  });

  test("a scheduled task with a count under 2 shows no count", async () => {
    serveFeeds(
      homeFeed({
        scheduled: [
          scheduled("t-brief", {
            weeks_in_a_row: 1,
            standing: "Sends the brief on Mondays",
          }),
          scheduled("t-digest", { title: "Churn digest", expert: max }),
        ],
        team: [
          member(remy, "scheduled", { scheduled: 1 }),
          member(max, "scheduled", { scheduled: 1 }),
        ],
      }),
    );
    renderTasksFeed();

    const week = await screen.findByRole("region", { name: "Every week" });
    expect(
      within(week).getByText("Remy. Sends the brief on Mondays."),
    ).toBeDefined();
    expect(within(week).getByText("Max. Runs on its own.")).toBeDefined();
    expect(within(week).queryByText(/in a row/)).toBeNull();
  });
});
