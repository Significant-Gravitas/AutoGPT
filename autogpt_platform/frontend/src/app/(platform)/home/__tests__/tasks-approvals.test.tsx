import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import type { ApprovalPart } from "@/app/api/__generated__/models/approvalPart";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { referenceCard } from "@/app/(platform)/copilot/components/ApprovalQueue/__tests__/fixtures";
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

const PEOPLE = [
  "priya",
  "tom",
  "aiko",
  "marcus",
  "sofia",
  "jonas",
  "hannah",
  "omar",
  "clara",
  "ben",
].map((name) => `${name}@example.com`);

const followUps = taskView("t-follow", { title: "Quote follow-ups" });
const tenEmails = approvalsCard(
  followUps,
  PEOPLE.map((to, index) => emailPart(`f${index}`, to)),
);

function single(id: string, expert = max, title = "Intro email") {
  const task = taskView(id, { expert, title });
  return approvalsCard(task, [emailPart(`${id}-1`, `${id}@example.com`)], {
    id: `approvals-${id}-g1`,
    ask: `OK to send the ${title.toLowerCase()}?`,
  });
}

const lotsWaiting = homeFeed({
  cards: [
    tenEmails,
    single("t-intro"),
    single("t-refund", frankie, "Refund note"),
    single("t-invoice", frankie, "Invoice reminder"),
    single("t-news", remy, "Newsletter"),
  ],
  team: [
    member(max, "needs_you", { needs_you: 2 }),
    member(frankie, "needs_you", { needs_you: 2 }),
    member(remy, "needs_you", { needs_you: 1 }),
    member(null, "ready"),
  ],
});

function reviewPosts(status = 200) {
  return capturePosts(/\/api\/review\/action$/, status, {
    approved_count: 0,
    rejected_count: 0,
    failed_count: 0,
  });
}

function needsYou() {
  return screen.getByRole("region", { name: "Needs you" });
}

describe("Several approvals from one task, one card", () => {
  test("14 approvals from 5 tasks show as 5 cards; the team row counts them", async () => {
    serveFeeds(lotsWaiting);
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", {
        name: "Five decisions are waiting",
      }),
    ).toBeDefined();
    expect(within(needsYou()).getAllByRole("article")).toHaveLength(1);
    const team = screen.getByRole("region", { name: "Your team" });
    expect(
      within(team).getByRole("button", { name: "Max, Needs you, 2 things" }),
    ).toBeDefined();
    expect(
      within(team).getByRole("button", {
        name: "Frankie, Needs you, 2 things",
      }),
    ).toBeDefined();
    const list = screen.getByRole("list", { name: "10 emails to send" });
    expect(within(list).getAllByRole("checkbox")).toHaveLength(3);
    expect(screen.getByRole("button", { name: "Show 7 more" })).toBeDefined();
  });

  test("unticked parts are declined, the rest approved, in one request", async () => {
    serveFeeds(lotsWaiting);
    const posts = reviewPosts();
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await screen.findByRole("article", {
      name: "OK to send these 10 emails?",
    });
    expect(
      within(card).getByRole("button", { name: "Send all 10" }),
    ).toBeDefined();
    await user.click(
      within(card).getByRole("checkbox", { name: "Include tom@example.com" }),
    );
    within(card)
      .getByRole("checkbox", { name: "Include aiko@example.com" })
      .focus();
    await user.keyboard(" ");
    await user.click(
      within(card).getByRole("button", { name: "Send 8 of 10" }),
    );

    await waitFor(() => expect(posts.bodies).toHaveLength(1));
    const body = posts.bodies[0] as {
      reviews: { node_exec_id: string; approved: boolean }[];
      surface: string;
    };
    expect(body.surface).toBe("home");
    expect(body.reviews).toHaveLength(10);
    expect(body.reviews.filter((review) => !review.approved)).toEqual([
      { node_exec_id: tenEmails.approvals![1].review_id, approved: false },
      { node_exec_id: tenEmails.approvals![2].review_id, approved: false },
    ]);
    expect(
      await screen.findByText(/^8 approved\. \w+ is on it\.$/),
    ).toBeDefined();
    const next = await screen.findByRole("heading", {
      name: "OK to send the intro email?",
    });
    await waitFor(() => expect(document.activeElement).toBe(next));
    expect(screen.getByRole("status", { name: "" }).textContent).toContain(
      "8 approved.",
    );
  });

  test("Don't send any declines every part", async () => {
    serveFeeds(lotsWaiting);
    const posts = reviewPosts();
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Don't send any" }),
    );

    await waitFor(() => expect(posts.bodies).toHaveLength(1));
    const body = posts.bodies[0] as { reviews: { approved: boolean }[] };
    expect(body.reviews.every((review) => !review.approved)).toBe(true);
    expect(
      await screen.findByText(
        /^None approved\. \w+ is carrying on without them\.$/,
      ),
    ).toBeDefined();
  });

  test("a part opens in place to show what it sends", async () => {
    serveFeeds(lotsWaiting);
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Show 7 more" }),
    );
    const omar = screen.getByRole("button", { name: "omar@example.com" });
    await user.click(omar);

    expect(omar.getAttribute("aria-expanded")).toBe("true");
    const row = omar.closest("li")!;
    expect(
      within(row).getByText(
        "To: omar@example.com · Subject: Your framing quote",
      ),
    ).toBeDefined();
    expect(
      within(row).getByText("The price holds until Friday."),
    ).toBeDefined();
  });

  test("an answer given elsewhere first says so and moves on", async () => {
    serveFeeds(
      lotsWaiting,
      homeFeed({ ...lotsWaiting, cards: lotsWaiting.cards!.slice(1) }),
    );
    reviewPosts(409);
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Send all 10" }),
    );

    expect(await screen.findByText("Answered elsewhere")).toBeDefined();
    expect(
      await screen.findByRole("heading", {
        name: "OK to send the intro email?",
      }),
    ).toBeDefined();
  });

  test("when some parts were answered elsewhere, the rest stay to answer", async () => {
    const nine = { ...tenEmails, approvals: tenEmails.approvals!.slice(1) };
    serveFeeds(
      lotsWaiting,
      homeFeed({
        ...lotsWaiting,
        cards: [nine, ...lotsWaiting.cards!.slice(1)],
      }),
    );
    reviewPosts(404);
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Send all 10" }),
    );

    expect(
      await screen.findByText(
        "Some of these were answered elsewhere. The rest are here to answer.",
      ),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Send all 9" }),
    ).toBeDefined();
  });

  test("a failed request keeps the card and says so", async () => {
    serveFeeds(lotsWaiting);
    reviewPosts(500);
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Send all 10" }),
    );

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe("Your answer didn't go through. Try again.");
    expect(
      screen.getByRole("article", { name: "OK to send these 10 emails?" }),
    ).toBeDefined();
    expect(
      (screen.getByRole("button", { name: "Send all 10" }) as HTMLButtonElement)
        .disabled,
    ).toBe(false);
  });
});

// Three parts of one task, as the server's gate words them
// (reference_cards_test.py).
const PART_TITLES = [
  "Find the right person at each studio",
  "Draft a short intro to each of them",
  "Check what each studio shipped this year",
];

function subWorkPart(review: PendingHumanReviewModel): ApprovalPart {
  const { headline } = review.payload as {
    headline: { ask: string; object: string };
  };
  return {
    review_id: review.node_exec_id,
    tool_call_id: `call-${review.node_exec_id}`,
    tool: "run_sub_session",
    headline: `${headline.ask} “${headline.object}”`,
    review,
    created_at: hoursAgo(1),
  };
}

const studioParts = approvalsCard(
  taskView("t-studios", { title: "Studio outreach" }),
  ["people", "intros", "recent work"].map((story) =>
    subWorkPart(referenceCard(`Part of the task: ${story}`)),
  ),
  { ask: "OK to start these 3 parts of the task?" },
);

describe("Parts of one task, one card", () => {
  test("each part is a row named by its own title, never numbered", async () => {
    serveFeeds(
      homeFeed({ cards: [studioParts], team: [member(max, "needs_you")] }),
    );
    renderTasksFeed();

    const card = await screen.findByRole("article", {
      name: "OK to start these 3 parts of the task?",
    });
    const list = within(card).getByRole("list", { name: "3 parts to start" });
    expect(
      within(list)
        .getAllByRole("checkbox")
        .map((tick) => tick.getAttribute("aria-label")),
    ).toEqual(PART_TITLES.map((title) => `Include ${title}`));
    expect(
      within(card).getByRole("button", { name: "Start all 3" }),
    ).toBeDefined();
    expect(card.textContent).not.toMatch(/\(\d\)/);
    expect(card.textContent).not.toMatch(/subtask/i);
  });
});

describe("What a part of the task shows on Home", () => {
  const SUMMARIES = {
    people:
      "Finds the head of partnerships at each of the three studios, from their own sites and public profiles.",
    intros:
      "Writes a three-sentence intro to each person found, naming one recent project of their studio. Nothing is sent.",
  };

  async function studioCard() {
    serveFeeds(
      homeFeed({ cards: [studioParts], team: [member(max, "needs_you")] }),
    );
    renderTasksFeed();
    return screen.findByRole("article", {
      name: "OK to start these 3 parts of the task?",
    });
  }

  test("no fact, row or preview shows the wait or the prompt", async () => {
    const card = await studioCard();

    expect(card.textContent).not.toMatch(/Waits up to|4 minutes 40 seconds/);
    expect(card.textContent).not.toMatch(/block:|run_capability|Brightwave/);
  });

  test("a part opens to its summary; a part with none has nothing to open", async () => {
    const card = await studioCard();

    expect(within(card).getByText(SUMMARIES.people)).toBeDefined();
    const intros = within(card).getByRole("button", {
      name: "Draft a short intro to each of them",
    });
    await userEvent.click(intros);
    expect(
      await within(intros.closest("li")!).findByText(SUMMARIES.intros),
    ).toBeDefined();
    expect(within(card).queryByText(SUMMARIES.people)).toBeNull();
    const shipped = within(card)
      .getByRole("checkbox", {
        name: "Include Check what each studio shipped this year",
      })
      .closest("li")!;
    expect(within(shipped).queryByRole("button")).toBeNull();
    expect(
      within(card).getByRole("checkbox", {
        name: "Include Check what each studio shipped this year",
      }),
    ).toBeDefined();
  });
});

describe("Every decision card says which task it is for", () => {
  function describedBy(button: HTMLElement) {
    return (button.getAttribute("aria-describedby") ?? "")
      .split(" ")
      .map((id) => document.getElementById(id)?.textContent);
  }

  function isAbove(upper: HTMLElement, lower: HTMLElement) {
    return Boolean(
      upper.compareDocumentPosition(lower) & Node.DOCUMENT_POSITION_FOLLOWING,
    );
  }

  test("an approvals card shows For and the task's title above the ask, and its approve button is described by it", async () => {
    serveFeeds(homeFeed({ cards: [tenEmails] }));
    renderTasksFeed();

    const article = await screen.findByRole("article", {
      name: "OK to send these 10 emails?",
    });
    const label = within(article).getByText("For");
    const title = within(article).getByText("Quote follow-ups");
    const ask = within(article).getByRole("heading", {
      name: "OK to send these 10 emails?",
    });
    expect(isAbove(label, title) && isAbove(title, ask)).toBe(true);
    expect(within(article).getAllByText("For")).toHaveLength(1);
    const approve = within(article).getByRole("button", {
      name: "Send all 10",
    });
    expect(describedBy(approve)).toContain("Quote follow-ups");
  });

  test("a question with choices shows it too", async () => {
    const task = taskView("t-head", { title: "December newsletter" });
    serveFeeds(
      homeFeed({
        cards: [
          askCard("question", task, "Which headline should it go out with?", {
            options: ["Order deadlines", "Three things to do"],
            allow_multiple: false,
          }),
        ],
      }),
    );
    renderTasksFeed();

    const article = await screen.findByRole("article", {
      name: "Which headline should it go out with?",
    });
    const title = within(article).getByText("December newsletter");
    expect(within(article).getByText("For")).toBeDefined();
    expect(
      isAbove(
        title,
        within(article).getByRole("heading", {
          name: "Which headline should it go out with?",
        }),
      ),
    ).toBe(true);
  });
});
