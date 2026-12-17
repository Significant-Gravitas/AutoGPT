import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import {
  NOW,
  homeFeed,
  idea,
  max,
  member,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import {
  receipt,
  studiosIdea,
  trialEmptyWeekFeed,
  trialWeekFeed,
  trialWeekWithCardFeed,
} from "../components/HomeTasksFeed/__fixtures__/feedReceipt";
import { facts, receiptCard, rows } from "./receiptQueries";
import { fakeSuggestions, renderTasksFeed } from "./renderTasksFeed";
import { serveFeeds } from "./taskFeed";

const push = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push, replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  push.mockClear();
  window.localStorage.clear();
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
});

describe("the trial-end receipt, a week with work", () => {
  test("leads Home with Otto's receipt, counted by the server", async () => {
    serveFeeds(trialWeekWithCardFeed);
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", { name: "Your trial ends tomorrow" }),
    ).toBeDefined();
    // The card waiting behind the receipt is named, so it isn't missed.
    expect(
      screen.getByText(
        "Before the card is charged, here is what the week added up to. 1 thing needs you after this.",
      ),
    ).toBeDefined();
    const card = await receiptCard("Your first week with the team");
    expect(within(card).getByText("Otto")).toBeDefined();
    expect(
      within(card).getByText(
        "Trial ends tomorrow. Pro at $19 a month starts then",
      ),
    ).toBeDefined();
    expect(facts(card)).toEqual([
      ["Tasks finished", "5"],
      ["Now running on a schedule", "2"],
    ]);
    // Only what the records count truthfully.
    expect(within(card).queryByText(/decisions/i)).toBeNull();
    expect(within(card).queryByText(/apps connected/i)).toBeNull();
    // The receipt leads: the waiting card and its steps wait behind it.
    expect(screen.getAllByRole("article")).toHaveLength(1);
    expect(screen.queryByRole("group", { name: "Cards" })).toBeNull();
  });

  test("lists the week in order with its days, and what runs from now on", async () => {
    serveFeeds(trialWeekFeed);
    renderTasksFeed();

    const card = await receiptCard("Your first week with the team");
    const done = within(card).getByRole("region", {
      name: "What the team finished",
    });
    expect(rows(done)).toEqual([
      "20 design studios nearby20 studios, each with a named contactMon",
      "First email to the 20 studiosSent to 20, 4 repliedTue",
      "Export of last year's invoicesOne spreadsheet in FilesWed",
      "December newsletterSent to everyone on the listThu",
      "Thank-you note to new customersSent to 3 peopleFri",
    ]);
    const repeats = within(card).getByRole("region", {
      name: "Runs on its own from now on",
    });
    // Each with how often it runs, as the prototype has it.
    expect(rows(repeats)).toEqual([
      "Daily digest of new ordersEvery weekday at 9:00 AM",
      "Friday newsletter resultsEvery Friday at 10:00 AM",
    ]);
  });

  test("each row opens its task's card in the chat", async () => {
    serveFeeds(trialWeekFeed);
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await receiptCard("Your first week with the team");
    await user.click(
      within(card).getByRole("button", { name: /December newsletter/ }),
    );
    expect(push).toHaveBeenLastCalledWith("/home?sessionId=chat-f4#task-f4", {
      scroll: false,
    });
    await user.click(
      within(card).getByRole("button", { name: /Daily digest of new orders/ }),
    );
    expect(push).toHaveBeenLastCalledWith("/home?sessionId=chat-a1#task-a1", {
      scroll: false,
    });
  });

  test("Change plan or cancel goes where the plan and the cancel flow live", async () => {
    serveFeeds(trialWeekFeed);
    renderTasksFeed();

    const card = await receiptCard("Your first week with the team");
    expect(
      within(card)
        .getByRole("link", { name: "Change plan or cancel" })
        .getAttribute("href"),
    ).toBe("/settings/billing");
  });

  test("Keep my team, from the keyboard: Home carries on, says so, and remembers", async () => {
    serveFeeds(trialWeekWithCardFeed);
    const user = userEvent.setup();
    const { unmount } = renderTasksFeed();

    const card = await receiptCard("Your first week with the team");
    const keep = within(card).getByRole("button", { name: "Keep my team" });
    keep.focus();
    await user.keyboard("{Enter}");

    expect(
      await screen.findByRole("article", { name: "OK to send this email?" }),
    ).toBeDefined();
    expect(screen.queryByText("Your first week with the team")).toBeNull();
    // Something waited behind the receipt: never "nothing else to do".
    expect(screen.getByRole("status").textContent).toBe(
      "Your plan starts tomorrow.",
    );
    const heading = screen.getByRole("heading", {
      name: "One decision is waiting",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));

    unmount();
    renderTasksFeed();
    expect(
      await screen.findByRole("article", { name: "OK to send this email?" }),
    ).toBeDefined();
    expect(screen.queryByText("Your first week with the team")).toBeNull();
  });

  test("a trial that ends later today says today", async () => {
    serveFeeds(
      homeFeed({
        ...trialWeekFeed,
        receipt: receipt({ ends_at: new Date("2026-12-04T21:30:00Z") }),
      }),
    );
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", { name: "Your trial ends today" }),
    ).toBeDefined();
    const card = await receiptCard("Your first week with the team");
    expect(
      within(card).getByText(
        "Trial ends today at 9:30 PM. Pro at $19 a month starts then",
      ),
    ).toBeDefined();
  });
});

describe("the trial-end receipt, a week with nothing done", () => {
  test("says so in one line, offers one starter task, and a way to cancel", async () => {
    serveFeeds(trialEmptyWeekFeed);
    const suggestions = fakeSuggestions();
    const user = userEvent.setup();
    renderTasksFeed(suggestions);

    expect(
      await screen.findByRole("heading", { name: "Your trial ends tomorrow" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Nothing finished during your trial. One task now would show you what the team is for.",
      ),
    ).toBeDefined();
    const card = await receiptCard("The team hasn't had a real task yet");
    expect(
      within(card).getByText(
        "One task shows you what the team is for. If it isn't for you, you can cancel and keep access until the trial ends.",
      ),
    ).toBeDefined();
    expect(within(card).queryAllByRole("term")).toEqual([]);
    expect(
      within(card)
        .getByRole("link", { name: "Change plan or cancel" })
        .getAttribute("href"),
    ).toBe("/settings/billing");

    await user.click(
      within(card).getByRole("button", { name: "Give Max this task" }),
    );
    expect(suggestions.sendTask).toHaveBeenCalledWith(
      expect.objectContaining({
        id: studiosIdea.suggested_task_id,
        title: studiosIdea.title,
        expert_id: max.id,
      }),
    );
  });

  test("a trial whose task waits on the person says who waits, and lets the waiting card through for this visit", async () => {
    serveFeeds(
      homeFeed({
        ...trialWeekWithCardFeed,
        finished_this_week: 0,
        finished: [],
        scheduled: [],
        receipt: receipt({
          finished: 0,
          scheduled: 0,
          started: 1,
          finished_tasks: [],
          scheduled_tasks: [],
          starter: idea("idea-other", "Plan the January newsletter", null),
        }),
      }),
    );
    const user = userEvent.setup();
    const { unmount } = renderTasksFeed();

    expect(
      await screen.findByText("Max needs you before a task can finish."),
    ).toBeDefined();
    const card = await receiptCard(
      "The team hasn't finished a task during your trial",
    );
    // What waits is the thing to do: no second task is offered.
    expect(
      within(card).queryByRole("button", { name: "Give Otto this task" }),
    ).toBeNull();
    await user.click(
      within(card).getByRole("button", { name: "Show what needs you" }),
    );
    expect(
      await screen.findByRole("article", { name: "OK to send this email?" }),
    ).toBeDefined();

    // Showing what waits keeps nothing: the receipt and its way to cancel
    // lead Home again on the next visit.
    unmount();
    renderTasksFeed();
    expect(
      await receiptCard("The team hasn't finished a task during your trial"),
    ).toBeDefined();
  });

  test("a long-named Expert is named by first name, so the button still says what happens", async () => {
    const maximiliana = {
      ...max,
      id: "expert-maximiliana",
      name: "Maximiliana Alexandrova-Featherstonehaugh",
    };
    const starter = idea("idea-long", "Find 20 design studios", maximiliana);
    serveFeeds(
      homeFeed({
        ...trialEmptyWeekFeed,
        team: [member(null, "ready"), member(maximiliana, "ready")],
        idea: starter,
        receipt: receipt({
          finished: 0,
          scheduled: 0,
          started: 0,
          has_had_task: false,
          finished_tasks: [],
          scheduled_tasks: [],
          starter,
        }),
      }),
    );
    renderTasksFeed();

    const card = await receiptCard("The team hasn't had a real task yet");
    const button = within(card).getByRole("button", {
      name: "Give Maximiliana this task, Maximiliana Alexandrova-Featherstonehaugh",
    });
    expect(button.textContent).toBe("Give Maximiliana this task");
  });

  test("with no starter to offer, Otto takes the message", async () => {
    serveFeeds(
      homeFeed({
        ...trialEmptyWeekFeed,
        idea: null,
        receipt: receipt({
          finished: 0,
          scheduled: 0,
          started: 0,
          has_had_task: false,
          finished_tasks: [],
          scheduled_tasks: [],
          starter: null,
        }),
      }),
    );
    const user = userEvent.setup();
    const { onMessageExpert } = renderTasksFeed();

    const card = await receiptCard("The team hasn't had a real task yet");
    await user.click(
      within(card).getByRole("button", { name: "Tell Otto what to work on" }),
    );
    expect(onMessageExpert).toHaveBeenCalledWith(null);
  });
});

test("without a receipt, Home is the tasks Home as before", async () => {
  serveFeeds(homeFeed({ ...trialWeekWithCardFeed, receipt: null }));
  renderTasksFeed();

  expect(
    await screen.findByRole("article", { name: "OK to send this email?" }),
  ).toBeDefined();
  expect(screen.queryByText(/Your trial ends/)).toBeNull();
});
