import userEvent from "@testing-library/user-event";
import { getPostV2ProcessReviewActionMockHandler200 } from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { server } from "@/mocks/mock-server";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { act, screen, within } from "@/tests/integrations/test-utils";
import { renderTasksFeed } from "./renderTasksFeed";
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

function teamRow() {
  return screen.findByRole("region", { name: "Your team" });
}

const invoices = taskView("t-inv", {
  title: "Export last year's invoices",
  expert: frankie,
});
const books = taskView("t-books", {
  title: "Close the November books",
  expert: frankie,
});

describe("Home while someone works", () => {
  test("lists the work in motion, and offers no idea until the work is done", async () => {
    serveFeeds(
      homeFeed({
        team: [
          member(max, "working", { working: 1, line: "Found 9 of 15" }),
          member(null, "ready"),
        ],
        in_motion: [
          taskView("t-studios", {
            title: "Find 20 design studios",
            status: "WORKING",
            live_status: "WORKING",
            standing: "Found 9 of 15",
          }),
        ],
        idea: idea("idea-1", "Find 20 design studios", max),
      }),
    );
    renderTasksFeed();

    const motion = await screen.findByRole("region", { name: "In motion" });
    expect(
      within(motion).getByText("Max is on “Found 9 of 15”."),
    ).toBeDefined();
    expect(
      screen.getByRole("heading", { level: 2, name: "One task is in motion" }),
    ).toBeDefined();
    expect(screen.queryByText("Want me to find 20 design studios?")).toBeNull();
  });

  test("a teammate with a new result and a working task reads as a new result", async () => {
    const done = taskView("t-done", { status: "DONE", live_status: "DONE" });
    serveFeeds(
      homeFeed({
        cards: [askCard("result", done, "I finished “Quote follow-ups”.")],
        team: [
          member(max, "new_result", { new_results: 1, working: 1 }),
          member(null, "ready"),
        ],
      }),
    );
    renderTasksFeed();

    expect(
      await within(await teamRow()).findByRole("button", {
        name: "Max, New result",
      }),
    ).toBeDefined();
  });

  test("the teammate sheet lists each working task by its title, then what it is doing", async () => {
    serveFeeds(
      homeFeed({
        team: [
          member(max, "working", {
            working: 2,
            line: "Found 9 of 15",
            working_tasks: [
              {
                id: "w1",
                title: "Find 20 design studios",
                session_id: "c1",
                line: "Found 9 of 15",
              },
              {
                id: "w2",
                title: "Write this week's report",
                session_id: "c2",
                line: null,
              },
            ],
          }),
          member(null, "ready"),
        ],
        summary: { needs_you: 0, new_results: 0, working: 2 },
        finished: [
          taskView("t-fin", {
            title: "Plan the offsite",
            status: "DONE",
            live_status: "DONE",
            finished_at: hoursAgo(20),
            result: { summary: "Booked the venue", files: [] },
          }),
        ],
        finished_this_week: 1,
      }),
    );
    renderTasksFeed();
    const user = userEvent.setup();

    await user.click(
      await within(await teamRow()).findByRole("button", { name: /^Max, / }),
    );

    const sheet = await screen.findByRole("dialog", { name: "Max" });
    expect(within(sheet).getByText("Find 20 design studios")).toBeDefined();
    expect(within(sheet).getByText("Found 9 of 15")).toBeDefined();
    expect(within(sheet).getByText("Write this week's report")).toBeDefined();
    expect(within(sheet).getByText("Finished this week")).toBeDefined();
    expect(within(sheet).getByText("Plan the offsite")).toBeDefined();
  });

  test("each task in a teammate's sheet opens its chat at the task", async () => {
    serveFeeds(
      homeFeed({
        team: [
          member(max, "working", {
            working: 1,
            scheduled: 1,
            working_tasks: [
              {
                id: "w1",
                title: "Find 20 design studios",
                session_id: "c-studios",
                line: "Found 9 of 15",
              },
            ],
          }),
          member(null, "ready"),
        ],
        summary: { needs_you: 0, new_results: 0, working: 1 },
        scheduled: [
          taskView("t-rep", {
            title: "Quote request follow-ups",
            status: "SCHEDULED",
            live_status: "SCHEDULED",
          }),
        ],
        finished: [
          taskView("t-fin", {
            title: "Plan the offsite",
            status: "DONE",
            live_status: "DONE",
            finished_at: hoursAgo(20),
          }),
        ],
        finished_this_week: 1,
      }),
    );
    renderTasksFeed();
    const user = userEvent.setup();

    await user.click(
      await within(await teamRow()).findByRole("button", { name: /^Max, / }),
    );
    const sheet = await screen.findByRole("dialog", { name: "Max" });

    for (const [title, href] of [
      ["Find 20 design studios", "/home?sessionId=c-studios#task-w1"],
      ["Quote request follow-ups", "/home?sessionId=chat-t-rep#task-t-rep"],
      ["Plan the offsite", "/home?sessionId=chat-t-fin#task-t-fin"],
    ]) {
      await user.click(
        within(sheet).getByRole("button", { name: new RegExp(title) }),
      );
      expect(push).toHaveBeenLastCalledWith(href, { scroll: false });
    }
  });

  test("a sheet row is named by its task, and a mixed list says whose it is", async () => {
    serveFeeds(
      homeFeed({
        team: [
          member(max, "working", {
            working: 1,
            working_tasks: [
              {
                id: "w1",
                title: "Find 20 design studios",
                session_id: "c-studios",
                line: "Found 9 of 15",
              },
            ],
          }),
          member(null, "ready"),
        ],
        summary: { needs_you: 0, new_results: 0, working: 1 },
        finished: [
          taskView("t-fin", {
            title: "Plan the offsite",
            status: "DONE",
            live_status: "DONE",
            finished_at: hoursAgo(20),
          }),
        ],
        finished_this_week: 1,
      }),
    );
    renderTasksFeed();
    const user = userEvent.setup();

    await user.click(
      await within(await teamRow()).findByRole("button", { name: /^Max, / }),
    );
    const sheet = await screen.findByRole("dialog", { name: "Max" });
    // In Max's own sheet the face is decoration: the row starts with the task.
    expect(
      within(sheet).getByRole("button", { name: /^Find 20 design studios/ }),
    ).toBeDefined();
    expect(
      within(sheet).queryByRole("button", { name: /AI Expert/ }),
    ).toBeNull();
    await user.keyboard("{Escape}");

    await user.click(
      await screen.findByRole("button", { name: /finished this week/ }),
    );
    const list = await screen.findByRole("dialog", {
      name: "Finished this week",
    });
    expect(
      within(list).getByRole("button", { name: /^Plan the offsite, .*, Max$/ }),
    ).toBeDefined();
  });

  test("the finished lists hold only what finished this week", async () => {
    serveFeeds(
      homeFeed({
        team: [member(max, "ready"), member(null, "ready")],
        finished: [
          taskView("t-new", {
            title: "Plan the offsite",
            status: "DONE",
            live_status: "DONE",
            finished_at: hoursAgo(20),
          }),
          taskView("t-old", {
            title: "Book the spring retreat",
            status: "DONE",
            live_status: "DONE",
            finished_at: hoursAgo(240),
          }),
        ],
        finished_this_week: 1,
      }),
    );
    renderTasksFeed();
    const user = userEvent.setup();

    await user.click(
      await within(await teamRow()).findByRole("button", { name: /^Max, / }),
    );
    const sheet = await screen.findByRole("dialog", { name: "Max" });
    expect(within(sheet).getByText("Plan the offsite")).toBeDefined();
    expect(within(sheet).queryByText("Book the spring retreat")).toBeNull();
    await user.keyboard("{Escape}");

    await user.click(
      await screen.findByRole("button", { name: /finished this week/ }),
    );
    const list = await screen.findByRole("dialog", {
      name: "Finished this week",
    });
    expect(within(list).getByText("Plan the offsite")).toBeDefined();
    expect(within(list).queryByText("Book the spring retreat")).toBeNull();
  });
});

describe("Names and labels on Home", () => {
  test("an Expert's byline shows the title the rest of the product shows", async () => {
    const task = taskView("t-q", {
      expert: { ...max, role: "finance", job_title: "Financial Analyst" },
    });
    serveFeeds(
      homeFeed({
        cards: [askCard("question", task, "Which supplier should I use?")],
      }),
    );
    renderTasksFeed();

    expect(await screen.findByText("Financial Analyst")).toBeDefined();
  });

  test("a step is tagged by whose card and what kind, and named by its task", async () => {
    serveFeeds(
      homeFeed({
        cards: [
          askCard("setup", invoices, "Can you connect the account I need?"),
          askCard("question", books, "Which month should I close first?"),
        ],
      }),
    );
    renderTasksFeed();

    const steps = await screen.findByRole("group", { name: "Cards" });
    expect(
      within(steps).getByRole("button", {
        name: "Frankie's sign-in: Export last year's invoices, card 1 of 2",
      }),
    ).toBeDefined();
    expect(within(steps).getByText("Frankie's question")).toBeDefined();
  });

  test("two cards of one kind from one Expert get chips that read differently", async () => {
    const reminders = taskView("t-rem", {
      title: "Reminders for unpaid invoices",
      expert: frankie,
    });
    serveFeeds(
      homeFeed({
        cards: [
          askCard("setup", invoices, "Can you connect the account I need?"),
          askCard("setup", reminders, "Can you connect the account I need?"),
          askCard("question", books, "Which month should I close first?"),
        ],
      }),
    );
    renderTasksFeed();

    const steps = await screen.findByRole("group", { name: "Cards" });
    expect(within(steps).getByText("Frankie's sign-in")).toBeDefined();
    expect(within(steps).getByText("Frankie's 2nd sign-in")).toBeDefined();
    expect(
      within(steps).getByRole("button", {
        name: "Frankie's 2nd sign-in: Reminders for unpaid invoices, card 2 of 3",
      }),
    ).toBeDefined();
  });

  test("a chip names a long-named Expert by their first name", async () => {
    const long = {
      ...max,
      id: "expert-long",
      name: "Maximiliana Alexandrova-Featherstonehaugh",
    };
    serveFeeds(
      homeFeed({
        cards: [
          askCard(
            "question",
            taskView("t-l1", { title: "Pick a venue", expert: long }),
            "Which venue should I book?",
          ),
          askCard("setup", invoices, "Can you connect the account I need?"),
        ],
      }),
    );
    renderTasksFeed();

    const steps = await screen.findByRole("group", { name: "Cards" });
    expect(within(steps).getByText("Maximiliana's question")).toBeDefined();
  });

  test("a generic ask names the task it is for, and its button is described by it", async () => {
    serveFeeds(
      homeFeed({
        cards: [
          askCard("setup", invoices, "Can you connect the account I need?"),
        ],
      }),
    );
    renderTasksFeed();

    const article = await screen.findByRole("article", {
      name: "Can you connect the account I need?",
    });
    // A calm pill under the byline, never a row of the fact table.
    const pill = within(article).getByText("For").parentElement;
    expect(pill?.textContent).toBe("ForExport last year's invoices");
    expect(within(article).getAllByText("For")).toHaveLength(1);
    const button = within(article).getByRole("button", {
      name: "Connect it in the chat",
    });
    const describedBy = button.getAttribute("aria-describedby") ?? "";
    expect(document.getElementById(describedBy)?.textContent).toBe(
      "Export last year's invoices",
    );
  });

  test("the list of every card is named and says what it holds", async () => {
    const cards = Array.from({ length: 6 }, (_, index) =>
      approvalsCard(
        taskView(`t-${index}`, { title: `Follow up with lead ${index + 1}` }),
        [emailPart(`p-${index}`, `lead${index}@example.com`)],
        { id: `approvals-t-${index}-g1` },
      ),
    );
    serveFeeds(homeFeed({ cards }));
    renderTasksFeed();
    const user = userEvent.setup();

    await user.click(
      await screen.findByRole("button", { name: "3 more cards. See all" }),
    );

    const list = await screen.findByRole("dialog", { name: "6 need you" });
    expect(
      within(list).getByRole("button", {
        name: "Follow up with lead 6, card 6 of 6",
      }),
    ).toBeDefined();
  });

  test("the list of every card holds the asks; results sit under Ready for you", async () => {
    const asks = Array.from({ length: 4 }, (_, index) =>
      askCard(
        "question",
        taskView(`t-q${index}`, { title: `Pick a supplier ${index + 1}` }),
        "Which supplier should I use?",
      ),
    );
    const done = taskView("t-done", {
      title: "Blog post ideas for December",
      status: "DONE",
      live_status: "DONE",
    });
    serveFeeds(
      homeFeed({
        cards: [...asks, askCard("result", done, "I finished the ideas.")],
      }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();
    const user = userEvent.setup();

    expect(
      await screen.findByRole("heading", {
        level: 2,
        name: "Four decisions are waiting",
      }),
    ).toBeDefined();
    expect(screen.getByText("One result is ready.")).toBeDefined();
    await user.click(
      await screen.findByRole("button", { name: "1 more card. See all" }),
    );

    expect(
      await screen.findByRole("dialog", { name: "4 need you" }),
    ).toBeDefined();
    expect(
      within(screen.getByRole("region", { name: "Ready for you" })).getByRole(
        "article",
        { name: "I finished the ideas." },
      ),
    ).toBeDefined();
  });

  test("new results only have no steps: each sits under Ready for you", async () => {
    const results = Array.from({ length: 3 }, (_, index) =>
      askCard(
        "result",
        taskView(`t-r${index}`, {
          title: `Write post ${index + 1}`,
          status: "DONE",
          live_status: "DONE",
        }),
        `I finished post ${index + 1}.`,
      ),
    );
    serveFeeds(homeFeed({ cards: results }));
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    const ready = await screen.findByRole("region", { name: "Ready for you" });
    expect(within(ready).getAllByRole("article")).toHaveLength(3);
    expect(within(ready).getByText("3 new")).toBeDefined();
    expect(screen.queryByRole("group", { name: "Cards" })).toBeNull();
    expect(screen.queryByRole("button", { name: /See all cards/ })).toBeNull();
    expect(screen.queryByRole("region", { name: "Needs you" })).toBeNull();
  });
});

describe("An answer given offline", () => {
  test("says it goes once the person is back online", async () => {
    const task = taskView("t-one");
    serveFeeds(
      homeFeed({
        cards: [approvalsCard(task, [emailPart("p1", "ana@example.com")])],
      }),
    );
    // The answer stays in flight until the test lets it go: the line shows
    // only while it is, and a quick reply would take it away before it is read.
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    server.use(
      getPostV2ProcessReviewActionMockHandler200(async () => {
        await held;
        return { approved_count: 1, rejected_count: 0, failed_count: 0 };
      }),
    );
    renderTasksFeed();
    const user = userEvent.setup();
    const online = vi.spyOn(navigator, "onLine", "get").mockReturnValue(false);
    act(() => {
      window.dispatchEvent(new Event("offline"));
    });

    try {
      await user.click(
        await screen.findByRole("button", { name: /^Send it$|^Approve it$/ }),
      );

      // Read out where the buttons are: the pressed one is busy and focus has
      // left it, and the page's offline toast came and went earlier.
      const said = await screen.findByText(
        "You're offline. Your answer goes when you're back online.",
      );
      expect(said.closest('[aria-live="polite"]')).not.toBeNull();
    } finally {
      release();
      online.mockRestore();
    }
  });
});
