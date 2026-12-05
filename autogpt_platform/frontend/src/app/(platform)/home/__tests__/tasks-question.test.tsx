import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import { renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  askCard,
  homeFeed,
  hoursAgo,
  remy,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { capturePosts, serveFeeds } from "./taskFeed";
import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";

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

const newsletter = taskView("t-news", {
  title: "December newsletter",
  expert: remy,
  steps: [
    { name: "Wrote the draft", state: "done" },
    { name: "Pick a headline", state: "doing" },
  ],
});
const ASK = "Which headline should the December newsletter go out with?";
const HEADLINES = [
  "Your December order deadlines, in one place",
  "Three things to do before the holidays",
];
const asked = hoursAgo(3);

function questionCard(overrides = {}) {
  return askCard("question", newsletter, ASK, {
    options: HEADLINES,
    allow_multiple: false,
    created_at: asked,
    ...overrides,
  });
}

function card() {
  return screen.findByRole("article", { name: ASK });
}

describe("A question with choices on Home", () => {
  test("picking one sends it to the chat, says so and moves on", async () => {
    const reads = serveFeeds(homeFeed({ cards: [questionCard()] }), homeFeed());
    const posts = capturePosts(/\/api\/tasks\/[^/]+\/answer$/, 200, newsletter);
    const user = userEvent.setup();
    renderTasksFeed();

    const shown = await card();
    expect(
      within(shown).queryByRole("button", { name: "Answer in the chat" }),
    ).toBeNull();
    await user.click(within(shown).getByRole("button", { name: HEADLINES[1] }));

    expect(
      await screen.findByText(`Remy has your answer: “${HEADLINES[1]}”.`),
    ).toBeDefined();
    expect(posts.urls[0]).toMatch(/\/api\/tasks\/t-news\/answer$/);
    expect(posts.bodies).toEqual([
      { option: HEADLINES[1], asked_at: asked.toISOString() },
    ]);
    const heading = await screen.findByRole("heading", {
      name: "You're clear",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));
    await waitFor(() => expect(reads.length).toBeGreaterThan(1));
  });

  test.each([
    ["several picks", { allow_multiple: true }],
    ["no choices", { options: [] }],
  ])("one with %s is answered in the chat", async (_, overrides) => {
    serveFeeds(homeFeed({ cards: [questionCard(overrides)] }));
    renderTasksFeed();

    const shown = await card();
    expect(
      within(shown).getByRole("button", { name: "Answer in the chat" }),
    ).toBeDefined();
    expect(
      within(shown).queryByRole("button", { name: HEADLINES[0] }),
    ).toBeNull();
  });

  test("a question answered in the chat first says Answered elsewhere", async () => {
    serveFeeds(homeFeed({ cards: [questionCard()] }), homeFeed());
    capturePosts(/\/api\/tasks\/[^/]+\/answer$/, 409, {
      detail: "This question was already answered.",
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      within(await card()).getByRole("button", { name: HEADLINES[0] }),
    );

    expect(await screen.findByText("Answered elsewhere")).toBeDefined();
  });

  const USAGE_LIMIT =
    "You've reached a usage limit. Open the chat to see when it resets.";
  const TURN_CAP =
    "You've reached the limit of 3 active tasks (running + queued). Please wait for one of your current tasks to finish before starting a new one.";

  test.each([
    [
      "a spent allowance",
      429,
      {
        kind: "usage_limit",
        message: "Usage limit reached",
        authProvider: "platform",
        resetsAt: null,
        retryable: false,
      },
      USAGE_LIMIT,
    ],
    ["too many tasks running at once", 429, TURN_CAP, TURN_CAP],
    ["no plan", 402, "Payment required", "Choose a plan to keep going."],
  ])(
    "a pick that can't go for %s stays on the card and says why",
    async (reason, status, detail, said) => {
      serveFeeds(homeFeed({ cards: [questionCard()] }));
      capturePosts(/\/api\/tasks\/[^/]+\/answer$/, status, { detail });
      const user = userEvent.setup();
      renderTasksFeed();

      await user.click(
        within(await card()).getByRole("button", { name: HEADLINES[0] }),
      );

      expect(await screen.findByText(said)).toBeDefined();
      if (reason !== "a spent allowance") {
        expect(screen.queryByText(USAGE_LIMIT)).toBeNull();
      }
      expect(await card()).toBeDefined();
    },
  );

  test("shows what the pick decides on, as the Expert wrote it", async () => {
    const draft =
      "Order by **December 16** for delivery before the holidays.\n\nWe are closed December 24 to January 1.";
    serveFeeds(homeFeed({ cards: [questionCard({ context: draft })] }));
    renderTasksFeed();

    const shown = await card();
    expect(
      within(shown).getAllByRole("heading", { name: "What Remy wrote" }).length,
    ).toBeGreaterThan(0);
    // Markdown reads as text, not as marks.
    expect(within(shown).getAllByText("December 16").length).toBeGreaterThan(0);
    expect(within(shown).queryByText(/\*\*/)).toBeNull();
    expect(
      within(shown).getAllByText("We are closed December 24 to January 1.")
        .length,
    ).toBeGreaterThan(0);
    expect(
      within(shown).getByRole("button", { name: HEADLINES[0] }),
    ).toBeDefined();
  });

  test("a failed pick gives focus back to the choice pressed", async () => {
    serveFeeds(homeFeed({ cards: [questionCard()] }));
    let release = () => {};
    const held = new Promise<void>((resolve) => (release = resolve));
    server.use(
      http.post(/\/api\/tasks\/[^/]+\/answer$/, async () => {
        await held;
        return HttpResponse.json({ detail: "boom" }, { status: 500 });
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const choice = within(await card()).getByRole("button", {
      name: HEADLINES[0],
    });
    choice.focus();
    await user.keyboard("{Enter}");
    // The pressed choice is busy, and a busy button can't hold focus: a
    // browser drops it to the page.
    await waitFor(() => expect(choice.getAttribute("aria-busy")).toBe("true"));
    choice.blur();
    release();

    expect(
      await screen.findByText("Your answer didn't go through. Try again."),
    ).toBeDefined();
    await waitFor(() => expect(document.activeElement).toBe(choice));
  });

  test("a long choice wraps inside its button", async () => {
    const link =
      "https://brightline-studio.example/holiday-sale-2026/order-deadlines";
    serveFeeds(
      homeFeed({ cards: [questionCard({ options: [link, HEADLINES[0]] })] }),
    );
    renderTasksFeed();

    const label = within(await card()).getByText(link);
    expect(label.className).toContain("min-w-0");
    expect(label.className).toContain("break-words");
  });
});
