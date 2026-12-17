import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { HomeIdea } from "@/app/api/__generated__/models/homeIdea";
import type { TaskExpert } from "@/app/api/__generated__/models/taskExpert";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import { fakeSuggestions, renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  homeFeed,
  idea,
  remy,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { serveFeeds } from "./taskFeed";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
});

const quinn: TaskExpert = {
  id: "expert-quinn",
  name: "Quinn",
  role: "Data Analyst",
  avatar_url: null,
};

const DIGEST_ASK =
  "Want a churn and trial-to-paid digest every Monday, in Slack?";
const GETS = [
  { label: "Trial to paid", detail: "up or down, and by how much" },
  { label: "Churn", detail: "who left, and the reason they gave" },
  { label: "What moved", detail: "the one change behind the number" },
  { label: "Worth a look", detail: "one thing to try this week" },
];

/** An idea the plan job worded with tasks on: its own ask and what the
 *  customer will get. */
const digest: HomeIdea = {
  ...idea(
    "s-digest",
    "Every Monday, a churn and trial-to-paid digest in Slack",
    quinn,
  ),
  ask: DIGEST_ASK,
  why: "Because the numbers take your Monday morning.",
  gets: GETS,
};

/** An idea stored before the plan job worded ideas: the server's fallback
 *  ask, and nothing on what the customer will get. */
const feedback: HomeIdea = {
  ...idea("s-feedback", "Gather customer feedback into a weekly brief", remy),
  why: "Feedback piles up faster than anyone reads it.",
};

const WHAT_YOU_GET = "What you'll get after the first run.";

function firstVisit(...ideas: HomeIdea[]) {
  serveFeeds(homeFeed({ idea: ideas[0], other_ideas: ideas.slice(1) }));
}

async function starterCard(ask: string) {
  return screen.findByRole("article", { name: ask });
}

/** The width caps on the card and every element between it and Home's
 *  column (the tasks region's one child, which sets Home's own width): any
 *  of them keeps the card from Home's width. */
function widthCaps(card: HTMLElement) {
  const region = screen.getByRole("region", { name: "Your tasks" });
  const column = region.firstElementChild;
  const caps: string[] = [];
  for (
    let node: HTMLElement | null = card;
    node && node !== column && node !== region;
    node = node.parentElement
  ) {
    caps.push(
      ...Array.from(node.classList).filter((name) => name.includes("max-w")),
    );
  }
  return caps;
}

/** The buttons drawn as the primary variant (the dark `action` fill). The
 *  Button atom exposes no variant attribute, so this reads its class. */
function primaryButtons(scope: HTMLElement) {
  return within(scope)
    .getAllByRole("button")
    .filter((button) => button.classList.contains("bg-action"));
}

describe("The first visit's starter card", () => {
  test("the starter card fills Home's width and shows what you'll get from the stored plan", async () => {
    firstVisit(digest, feedback);
    renderTasksFeed();

    const card = await starterCard(DIGEST_ASK);
    expect(widthCaps(card)).toEqual([]);

    const pane = within(card).getByRole("heading", { name: WHAT_YOU_GET });
    expect(pane.tagName).toBe("H4");
    const terms = within(card).getAllByRole("term");
    const definitions = within(card).getAllByRole("definition");
    expect(terms.map((term) => term.textContent)).toEqual(
      GETS.map((get) => get.label),
    );
    expect(definitions.map((definition) => definition.textContent)).toEqual(
      GETS.map((get) => get.detail),
    );
    // No sample values: the plan says what will be there, never what.
    expect(within(card).queryByText(/sample/i)).toBeNull();
    expect(card.textContent).not.toMatch(/\d/);
  });

  test("a starter stored before shows no what-you'll-get pane and no sample", async () => {
    firstVisit(feedback, digest);
    renderTasksFeed();

    const card = await starterCard(feedback.ask);
    expect(within(card).queryByText(WHAT_YOU_GET)).toBeNull();
    expect(within(card).queryByRole("term")).toBeNull();
    expect(within(card).queryByText(/sample/i)).toBeNull();
    expect(card.querySelector("[data-slot='card-work']")).toBeNull();
    // The left side fills the card, and the card fills Home's width.
    expect(widthCaps(card)).toEqual([]);
  });

  test("Show me another moves to the next starter and focuses its heading", async () => {
    firstVisit(digest, feedback);
    const suggestions = fakeSuggestions();
    const user = userEvent.setup();
    renderTasksFeed(suggestions);

    await starterCard(DIGEST_ASK);
    await user.click(screen.getByRole("button", { name: "Show me another" }));

    const next = await screen.findByRole("heading", { name: feedback.ask });
    await waitFor(() => expect(document.activeElement).toBe(next));
    expect(screen.queryByRole("article", { name: DIGEST_ASK })).toBeNull();
    // The one it moved from heads the list under it.
    const others = screen.getByRole("heading", { name: "Or start with" });
    expect(others).toBeDefined();
    expect(
      screen.getByRole("button", { name: new RegExp(digest.title) }),
    ).toBeDefined();

    await user.click(screen.getByRole("button", { name: "Yes, start" }));
    expect(suggestions.sendTask).toHaveBeenCalledWith(
      expect.objectContaining({ id: "s-feedback", prompt: feedback.prompt }),
    );

    // Past the last starter it comes round to the first.
    await user.click(screen.getByRole("button", { name: "Show me another" }));
    const first = await screen.findByRole("heading", { name: DIGEST_ASK });
    await waitFor(() => expect(document.activeElement).toBe(first));
  });

  test("the ask reads as stored, with no Want me to prefix", async () => {
    firstVisit(digest, feedback);
    renderTasksFeed();

    const card = await starterCard(DIGEST_ASK);
    const heading = within(card).getByRole("heading", { level: 3 });
    expect(heading.textContent).toBe(DIGEST_ASK);
    expect(card.textContent).not.toContain("Want me to");
  });

  test("the reason reads after Because, and a reason that is its own sentence stands alone", async () => {
    firstVisit(digest, feedback);
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await starterCard(DIGEST_ASK);
    const reason = card.querySelector("[data-slot='because']");
    expect(reason?.textContent).toBe(
      "Becausethe numbers take your Monday morning",
    );
    expect(within(card).queryByText("Start here")).toBeNull();

    await user.click(screen.getByRole("button", { name: "Show me another" }));
    const next = await starterCard(feedback.ask);
    expect(next.querySelector("[data-slot='because']")).toBeNull();
    expect(
      within(next).getByText("Feedback piles up faster than anyone reads it."),
    ).toBeDefined();
  });

  test("Yes, start is the only primary button", async () => {
    firstVisit(digest, feedback);
    renderTasksFeed();

    await starterCard(DIGEST_ASK);
    const home = screen.getByRole("region", { name: "Your tasks" });
    expect(primaryButtons(home).map((button) => button.textContent)).toEqual([
      "Yes, start",
    ]);
    const another = screen.getByRole("button", { name: "Show me another" });
    expect(another.classList.contains("bg-action")).toBe(false);
  });

  test("with one starter there is no other to show", async () => {
    firstVisit(digest);
    renderTasksFeed();

    await starterCard(DIGEST_ASK);
    expect(
      screen.queryByRole("button", { name: "Show me another" }),
    ).toBeNull();
    expect(screen.queryByRole("heading", { name: "Or start with" })).toBeNull();
  });
});
