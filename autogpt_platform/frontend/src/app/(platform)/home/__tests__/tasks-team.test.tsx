import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { TaskExpert } from "@/app/api/__generated__/models/taskExpert";
import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import { fakeSuggestions, renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  approvalsCard,
  askCard,
  emailPart,
  frankie,
  homeFeed,
  hoursAgo,
  idea,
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

const jules: TaskExpert = {
  id: "expert-jules",
  name: "Jules",
  role: "Social Media",
  avatar_url: null,
};
const TOMORROW_9AM = new Date("2026-12-05T09:00:00Z");

beforeEach(() => {
  push.mockClear();
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
});

function teamRow() {
  return screen.getByRole("region", { name: "Your team" });
}

function memberNames() {
  return within(teamRow())
    .getAllByRole("button")
    .map((button) => button.getAttribute("aria-label")?.replace(/\s/g, " "));
}

const outreach = taskView("t-out", { title: "Outreach" });
const digest = taskView("t-digest", {
  title: "Order digest",
  expert: remy,
  status: "DONE",
  live_status: "DONE",
});
const posts = taskView("t-posts", {
  title: "Holiday posts",
  expert: jules,
  status: "SCHEDULED",
  live_status: "SCHEDULED",
  standing: "Posts every weekday at 9",
  next_run_at: TOMORROW_9AM,
});

const morning = homeFeed({
  cards: [
    approvalsCard(outreach, [emailPart("o1", "lena@example.com")]),
    askCard("result", digest, "Yesterday's orders are in your digest."),
  ],
  team: [
    member(max, "needs_you", { needs_you: 1 }),
    member(frankie, "working", { working: 1 }),
    member(remy, "new_result", { new_results: 1 }),
    member(jules, "scheduled", { scheduled: 1, next_run_at: TOMORROW_9AM }),
    member(null, "ready"),
  ],
  scheduled: [posts],
});

describe("Your team", () => {
  test("shows one state under each Expert and Otto, as many as the cards", async () => {
    serveFeeds(morning);
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send this email?" });
    expect(
      within(teamRow()).getByText(
        "1 needs you, 1 with a new result, 1 working",
      ),
    ).toBeDefined();
    expect(memberNames()).toEqual([
      "Max, Needs you",
      "Remy, New result",
      "Frankie, Working",
      "Jules, Sat, 9:00 AM",
      "Otto, Ready",
    ]);
  });

  test("a scheduled teammate says the day and time of the next run, and Today on the day, never Next", async () => {
    // NOW is Friday 3:00 PM UTC: Wednesday is five days on, 5:00 PM today.
    const wednesday8AM = new Date("2026-12-09T08:00:00Z");
    const today5PM = new Date("2026-12-04T17:00:00Z");
    serveFeeds(
      homeFeed({
        team: [
          member(remy, "scheduled", {
            scheduled: 1,
            next_run_at: wednesday8AM,
          }),
          member(jules, "scheduled", { scheduled: 1, next_run_at: today5PM }),
          member(null, "ready"),
        ],
      }),
    );
    renderTasksFeed();

    await screen.findByRole("region", { name: "Your team" });
    expect(memberNames()).toContain("Remy, Wed, 8:00 AM");
    expect(memberNames()).toContain("Jules, Today, 5:00 PM");
    expect(memberNames().filter((name) => /, Next /.test(name ?? ""))).toEqual(
      [],
    );
  });

  test("a working teammate's dot is the action role, size-2 on the face, and pulses; a new result's is info", async () => {
    serveFeeds(morning);
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send this email?" });
    function dotOf(name: string) {
      const cell = within(teamRow()).getByRole("button", {
        name: new RegExp(`^${name}, `),
      });
      return within(cell).getByTestId("task-status-dot");
    }
    const working = dotOf("Frankie");
    expect(working.className).toContain("bg-action");
    expect(working.className).toContain("size-2");
    expect(working.className).toContain("ring-surface");
    expect(working.className).toContain("motion-safe:animate-pulse");
    const fresh = dotOf("Remy");
    expect(fresh.className).toContain("bg-info");
    expect(fresh.className).not.toContain("animate-pulse");
    expect(dotOf("Max").className).toContain("bg-warning");
    expect(working.getAttribute("aria-hidden")).toBe("true");
  });

  test("the add tile hires an Expert from the hiring list", async () => {
    serveFeeds(morning);
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send this email?" });
    const hire = within(teamRow()).getByRole("link", {
      name: "Hire an Expert Opens the hiring list",
    });
    expect(hire.getAttribute("href")).toBe(MARKETPLACE_EXPERTS_HREF);
    expect(within(teamRow()).queryByText("Add an Expert")).toBeNull();
  });

  test("a working teammate says what they are doing, in at most two lines", async () => {
    serveFeeds(
      homeFeed({
        team: [
          member(frankie, "working", { working: 2, line: "Found 9 of 15" }),
          member(remy, "working", { working: 2 }),
          member(null, "ready"),
        ],
      }),
    );
    renderTasksFeed();

    const row = await screen.findByRole("region", { name: "Your team" });
    const frankieCell = within(row).getByRole("button", {
      name: "Frankie, Found 9 of 15",
    });
    expect(within(frankieCell).getByText("Found 9 of 15").className).toContain(
      "line-clamp-2",
    );
    expect(memberNames()).toContain("Remy, Working on 2 tasks");
  });

  test.each([
    ["with a line", { line: "Found 9 of 15" }, "Found 9 of 15"],
    ["with none", {}, "Working on a task"],
  ])(
    "a working teammate's sheet says so, %s, and never that they are free",
    async (_, fields, said) => {
      serveFeeds(
        homeFeed({
          team: [
            member(frankie, "working", { working: 1, ...fields }),
            member(null, "ready"),
          ],
        }),
      );
      renderTasksFeed();

      const row = await screen.findByRole("region", { name: "Your team" });
      await userEvent.click(
        within(row).getByRole("button", { name: /^Frankie, / }),
      );

      const sheet = await screen.findByRole("dialog");
      expect(within(sheet).getByText("Working now")).toBeDefined();
      expect(within(sheet).getByText(said)).toBeDefined();
      expect(within(sheet).queryByText(/is free/)).toBeNull();
    },
  );

  test("moves an Expert on as soon as their card is answered", async () => {
    serveFeeds(morning);
    capturePosts(/\/api\/review\/action$/, 200, {
      approved_count: 1,
      rejected_count: 0,
      failed_count: 0,
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(await screen.findByRole("button", { name: "Send it" }));

    await waitFor(() => expect(memberNames()[0]).toBe("Remy, New result"));
    expect(memberNames()).toContain("Max, Ready");
  });

  test("picking an Expert opens their tasks, and Message asks the composer", async () => {
    serveFeeds(morning);
    const user = userEvent.setup();
    const { onMessageExpert } = renderTasksFeed();

    await screen.findByRole("region", { name: "Your team" });
    await user.click(
      within(teamRow()).getByRole("button", { name: /^Jules, / }),
    );
    const sheet = await screen.findByRole("dialog", { name: /Jules/ });
    expect(within(sheet).getByText("Holiday posts")).toBeDefined();
    expect(within(sheet).getByText("Posts every weekday at 9")).toBeDefined();

    await user.click(
      within(sheet).getByRole("button", { name: "Message Jules" }),
    );
    await waitFor(() =>
      expect(onMessageExpert).toHaveBeenCalledWith("expert-jules"),
    );
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  test("closing a sheet gives focus back to what opened it", async () => {
    serveFeeds(morning);
    const user = userEvent.setup();
    renderTasksFeed();

    await screen.findByRole("region", { name: "Your team" });
    const jules = within(teamRow()).getByRole("button", {
      name: /^Jules, /,
    });
    jules.focus();
    await user.keyboard("{Enter}");
    await screen.findByRole("dialog", { name: /Jules/ });
    await user.keyboard("{Escape}");

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(jules));
  });

  test("hints at more teammates when the row runs past a phone's edge", async () => {
    const width = vi
      .spyOn(HTMLElement.prototype, "scrollWidth", "get")
      .mockReturnValue(800);
    const client = vi
      .spyOn(HTMLElement.prototype, "clientWidth", "get")
      .mockReturnValue(358);
    try {
      serveFeeds(morning);
      renderTasksFeed();

      await screen.findByRole("region", { name: "Your team" });
      expect(await within(teamRow()).findByTestId("team-more")).toBeDefined();
    } finally {
      width.mockRestore();
      client.mockRestore();
    }
  });
});

describe("A quiet day", () => {
  const ideas = [
    idea("s-posts", "Schedule the three holiday sale posts", jules),
    idea("s-news", "Draft your December newsletter", remy),
    idea("s-orders", "Send a digest of yesterday's orders", frankie),
  ];
  const quiet = homeFeed({
    idea: ideas[0],
    other_ideas: ideas.slice(1),
    finished_this_week: 1,
    finished: [
      taskView("t-done", {
        title: "Berlin agencies",
        status: "DONE",
        live_status: "DONE",
        finished_at: hoursAgo(20),
        result: { summary: "20 agencies, each with a contact" },
      }),
    ],
  });

  test("offers one idea, asked by its Expert, with another one click away", async () => {
    serveFeeds(quiet);
    const user = userEvent.setup();
    renderTasksFeed();

    expect(
      await screen.findByText(
        "Nothing needs you and nothing is new. One idea while it's quiet.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("heading", {
        name: "Want me to schedule the three holiday sale posts?",
      }),
    ).toBeDefined();

    await user.click(screen.getByRole("button", { name: "Another idea" }));
    expect(
      screen.getByRole("heading", {
        name: "Want me to draft your December newsletter?",
      }),
    ).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Another idea" }));
    await user.click(screen.getByRole("button", { name: "Another idea" }));
    expect(
      screen.getByRole("heading", {
        name: "Want me to schedule the three holiday sale posts?",
      }),
    ).toBeDefined();
  });

  test("Yes, start sends the idea's task the way the suggestions do", async () => {
    serveFeeds(quiet);
    const suggestions = fakeSuggestions();
    const user = userEvent.setup();
    renderTasksFeed(suggestions);

    await user.click(await screen.findByRole("button", { name: "Yes, start" }));

    expect(suggestions.sendTask).toHaveBeenCalledWith(
      expect.objectContaining({
        id: "s-posts",
        prompt: ideas[0].prompt,
        expert_id: "expert-jules",
      }),
    );
  });

  test("keeps finished work one click away", async () => {
    serveFeeds(quiet);
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "1 task finished this week" }),
    );
    const sheet = await screen.findByRole("dialog", {
      name: "Finished this week",
    });
    expect(
      within(sheet).getByText("20 agencies, each with a contact"),
    ).toBeDefined();
    expect(within(sheet).getByText("Yesterday")).toBeDefined();
    await user.click(within(sheet).getByRole("button", { name: /Berlin/ }));
    expect(push).toHaveBeenCalledWith(
      "/home?sessionId=chat-t-done#task-t-done",
      { scroll: false },
    );
  });

  test("closing finished work gives focus back to its link", async () => {
    serveFeeds(quiet);
    const user = userEvent.setup();
    renderTasksFeed();

    const link = await screen.findByRole("button", {
      name: "1 task finished this week",
    });
    link.focus();
    await user.keyboard("{Enter}");
    await screen.findByRole("dialog", { name: "Finished this week" });
    await user.keyboard("{Escape}");

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(link));
  });
});

describe("When nothing needs you", () => {
  test("with only repeating tasks, says nothing needs you and lists them under Every week", async () => {
    serveFeeds(
      homeFeed({
        scheduled: [posts],
        team: [
          member(jules, "scheduled", {
            scheduled: 1,
            next_run_at: TOMORROW_9AM,
          }),
          member(null, "ready"),
        ],
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", {
        level: 2,
        name: "Nothing needs you",
      }),
    ).toBeDefined();
    expect(screen.getByText("One task runs on its own.")).toBeDefined();
    const week = screen.getByRole("region", { name: "Every week" });
    expect(within(week).getByText("Holiday posts")).toBeDefined();
    expect(within(week).getByText(/^Sat, 9:00\sAM$/)).toBeDefined();
    // The teammate's sheet still lists it as always on.
    await user.click(
      within(teamRow()).getByRole("button", { name: /^Jules, / }),
    );
    const sheet = await screen.findByRole("dialog");
    expect(within(sheet).getByText("Holiday posts")).toBeDefined();
  });

  test("with every task finished, says what the team finished", async () => {
    serveFeeds(homeFeed({ finished_this_week: 6 }));
    renderTasksFeed();

    expect(
      await screen.findByText(
        "Nothing needs you. Your team finished 6 tasks this week.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "6 tasks finished this week" }),
    ).toBeDefined();
  });
});
