import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
import { ShownOnCue, forgetWatches, scrollIntoView } from "./onScreen";
import { renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  approvalsCard,
  askCard,
  emailPart,
  frankie,
  homeFeed,
  max,
  member,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { capturePosts, serveFeeds } from "./taskFeed";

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
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  forgetWatches();
});

const emails = taskView("t-emails", { title: "Quote follow-ups" });
const refund = taskView("t-refund", {
  title: "Refund for Brightline",
  expert: null,
});
const books = taskView("t-books", {
  title: "Connect the books",
  expert: frankie,
});

const cards = [
  approvalsCard(emails, [emailPart("e1", "priya@example.com")], { holds: 2 }),
  askCard("question", refund, "Should the refund go back to the card?"),
  askCard("setup", books, "Can you connect the account I need?"),
];

function busy(tasksGroup: "on" | "flag") {
  return homeFeed({
    cards,
    tasks_group: tasksGroup,
    team: [
      member(max, "needs_you", { needs_you: 1 }),
      member(frankie, "needs_you", { needs_you: 1 }),
      member(null, "needs_you", { needs_you: 1 }),
    ],
  });
}

function single(id: string, expert: typeof max, title: string) {
  const task = taskView(id, { expert, title });
  return approvalsCard(task, [emailPart(`${id}-1`, `${id}@example.com`)], {
    id: `approvals-${id}-g1`,
    ask: `OK to send the ${title.toLowerCase()}?`,
  });
}

function sent(event: string) {
  return capture.mock.calls
    .filter(([name]) => name === event)
    .map(([, properties]) => properties as Record<string, unknown>);
}

function stepTo(name: string | RegExp) {
  const steps = screen.getByRole("group", { name: "Cards" });
  return userEvent.click(within(steps).getByRole("button", { name }));
}

describe("Home's task card events", () => {
  test("a card coming to the front is reported once a visit, with its place", async () => {
    serveFeeds(busy("on"));
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send this email?" });
    await waitFor(() => expect(sent("home_task_card_shown")).toHaveLength(1));
    expect(sent("home_task_card_shown")[0]).toEqual({
      task_id: "t-emails",
      card_kind: "approvals",
      position: 0,
      cards_total: 3,
      holds: 2,
      skipped: false,
      expert_id: max.id,
      owner: "expert",
      tasks_group: "on",
      "$feature/expert-tasks-test": "on",
    });

    await stepTo(/Refund for Brightline, card 2 of 3$/);
    await screen.findByRole("article", {
      name: "Should the refund go back to the card?",
    });
    await stepTo(/Quote follow-ups, card 1 of 3$/);
    await screen.findByRole("article", { name: "OK to send this email?" });

    const shown = sent("home_task_card_shown");
    expect(shown.map((event) => event.task_id)).toEqual([
      "t-emails",
      "t-refund",
    ]);
    expect(shown[1]).toMatchObject({
      card_kind: "question",
      position: 1,
      expert_id: null,
      owner: "otto",
    });
  });

  test("Skip for now is reported with the card's place, and saved", async () => {
    serveFeeds(busy("flag"));
    const posts = capturePosts(/\/api\/tasks\/[^/]+\/skip$/);
    const user = userEvent.setup();
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send this email?" });
    await user.click(screen.getByRole("button", { name: "Skip for now" }));

    await waitFor(() => expect(posts.urls).toHaveLength(1));
    expect(sent("home_task_card_skipped")).toEqual([
      {
        task_id: "t-emails",
        card_kind: "approvals",
        position: 0,
        cards_total: 3,
        holds: 2,
        expert_id: max.id,
        owner: "expert",
        tasks_group: "flag",
      },
    ]);
  });

  test("a card's place counts only the cards still open", async () => {
    serveFeeds(
      homeFeed({
        cards: [
          single("t-a", max, "Intro email"),
          single("t-b", frankie, "Refund note"),
          single("t-c", frankie, "Invoice reminder"),
        ],
        tasks_group: "flag",
        team: [
          member(max, "needs_you", { needs_you: 1 }),
          member(frankie, "needs_you", { needs_you: 2 }),
        ],
      }),
    );
    capturePosts(/\/api\/review\/action$/, 200, {
      approved_count: 1,
      rejected_count: 0,
      failed_count: 0,
    });
    capturePosts(/\/api\/tasks\/[^/]+\/skip$/);
    const user = userEvent.setup();
    renderTasksFeed();

    await screen.findByRole("heading", { name: "OK to send the intro email?" });
    await user.click(screen.getAllByRole("button", { name: /^Send/ })[0]);
    await screen.findByRole("heading", { name: "OK to send the refund note?" });
    await waitFor(() => expect(sent("home_task_card_shown")).toHaveLength(2));
    await user.click(screen.getByRole("button", { name: "Skip for now" }));

    expect(sent("home_task_card_shown")[1]).toMatchObject({
      task_id: "t-b",
      position: 0,
      cards_total: 2,
    });
    expect(sent("home_task_card_skipped")).toEqual([
      expect.objectContaining({ task_id: "t-b", position: 0, cards_total: 2 }),
    ]);
  });

  test("each result is reported shown once it is on screen, with its place", async () => {
    vi.stubGlobal("IntersectionObserver", ShownOnCue);
    const finished = (id: string, title: string) =>
      taskView(id, {
        title,
        status: "DONE",
        live_status: "DONE",
        result: { summary: `${title} is ready.` },
      });
    serveFeeds(
      homeFeed({
        cards: [
          cards[1],
          askCard(
            "result",
            finished("t-r1", "Weekly totals"),
            "Weekly totals is ready.",
          ),
          askCard(
            "result",
            finished("t-r2", "Berlin agencies"),
            "Berlin agencies is ready.",
          ),
        ],
        tasks_group: "on",
        team: [member(max, "new_result", { new_results: 2 })],
      }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    renderTasksFeed();

    await screen.findByRole("article", {
      name: "Should the refund go back to the card?",
    });
    const second = await screen.findByRole("article", {
      name: "Berlin agencies is ready.",
    });
    await waitFor(() => expect(sent("home_task_card_shown")).toHaveLength(1));
    expect(sent("home_task_card_shown")[0]).toMatchObject({
      task_id: "t-refund",
    });

    await act(async () => scrollIntoView(second));
    await act(async () => scrollIntoView(second));
    await waitFor(() => expect(sent("home_task_card_shown")).toHaveLength(2));
    expect(sent("home_task_card_shown")[1]).toMatchObject({
      task_id: "t-r2",
      card_kind: "result",
      position: 2,
      cards_total: 3,
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(sent("home_task_card_shown").map((event) => event.task_id)).toEqual([
      "t-refund",
      "t-r2",
    ]);
  });

  test("with no tasks group, no card event is sent", async () => {
    serveFeeds(homeFeed({ ...busy("flag"), tasks_group: null }));
    capturePosts(/\/api\/tasks\/[^/]+\/skip$/);
    const user = userEvent.setup();
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send this email?" });
    await user.click(screen.getByRole("button", { name: "Skip for now" }));
    await screen.findByRole("article", {
      name: "Should the refund go back to the card?",
    });

    const cardEvents = capture.mock.calls.filter(([name]) =>
      String(name).startsWith("home_task_card_"),
    );
    expect(cardEvents).toEqual([]);
  });

  test("no card event carries what the card says", async () => {
    serveFeeds(busy("on"));
    const user = userEvent.setup();
    renderTasksFeed();

    await screen.findByRole("article", { name: "OK to send this email?" });
    await user.click(screen.getByRole("button", { name: "Skip for now" }));
    await waitFor(() => expect(sent("home_task_card_skipped")).toHaveLength(1));

    const words = JSON.stringify(capture.mock.calls);
    for (const said of [
      "Quote follow-ups",
      "priya@example.com",
      "Refund for Brightline",
      "OK to send",
      "Max",
    ]) {
      expect(words).not.toContain(said);
    }
  });
});

describe("A next step taken up on Home", () => {
  const agencies = taskView("t-agencies", {
    title: "Berlin design agencies",
    status: "DONE",
    live_status: "DONE",
    result: { summary: "I found 20 design agencies in Berlin." },
    next_step: {
      ask: "Want me to look for new ones every Monday?",
      button: "Yes, every Monday",
      title: "New Berlin agencies",
      prompt: "Look for new design agencies in Berlin.",
      cron: "0 9 * * 1",
      state: "offered",
    },
  });

  test("says it was answered on Home", async () => {
    serveFeeds(
      homeFeed({
        cards: [
          askCard("result", agencies, "I found 20 design agencies in Berlin."),
        ],
      }),
    );
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    const answers = capturePosts(/\/api\/tasks\/[^/]+\/next-step$/, 200, {
      task: agencies,
      routine_id: "routine-1",
      turn_started: false,
    } as never);
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Yes, every Monday" }),
    );

    await waitFor(() =>
      expect(answers.bodies).toEqual([{ accept: true, surface: "home" }]),
    );
  });
});
