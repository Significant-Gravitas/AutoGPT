import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import { renderTasksFeed } from "./renderTasksFeed";
import {
  NOW,
  approvalsCard,
  emailPart,
  frankie,
  homeFeed,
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

describe("Several approvals from one task, one card", () => {
  test("14 approvals from 5 tasks show as 5 cards; the team row counts them", async () => {
    serveFeeds(lotsWaiting);
    renderTasksFeed();

    expect(
      await screen.findByRole("heading", { name: "5 things need you" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "14 approvals in 5 cards. Nothing is blocked, so the oldest is first.",
      ),
    ).toBeDefined();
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
    expect(within(list).getAllByRole("checkbox")).toHaveLength(10);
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

  test("picking a part shows what it sends", async () => {
    serveFeeds(lotsWaiting);
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", {
        name: "Read the one for omar@example.com",
      }),
    );
    expect(
      screen.getByText("To: omar@example.com · Subject: Your framing quote"),
    ).toBeDefined();
    expect(screen.getByText("The price holds until Friday.")).toBeDefined();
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
