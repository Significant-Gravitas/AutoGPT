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

  test("a pick that can't go now stays on the card and says why", async () => {
    serveFeeds(homeFeed({ cards: [questionCard()] }));
    capturePosts(/\/api\/tasks\/[^/]+\/answer$/, 429, {
      detail: "Usage limit reached",
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      within(await card()).getByRole("button", { name: HEADLINES[0] }),
    );

    expect(
      await screen.findByText(
        "You've reached a usage limit. Open the chat to see when it resets.",
      ),
    ).toBeDefined();
    expect(await card()).toBeDefined();
  });
});
