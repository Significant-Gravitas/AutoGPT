import { focusManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { server } from "@/mocks/mock-server";
import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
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
  focusManager.setFocused(undefined);
});

const follow = taskView("t-follow", { title: "Quote follow-ups" });
const three = approvalsCard(follow, [
  emailPart("a1", "a@example.com"),
  emailPart("a2", "b@example.com"),
  emailPart("a3", "c@example.com"),
]);
const intro = approvalsCard(
  taskView("t-intro", { title: "Intro" }),
  [emailPart("i1", "i@example.com")],
  { id: "approvals-t-intro-g1", ask: "OK to send the intro email?" },
);
const withBoth = homeFeed({
  cards: [three, intro],
  team: [member(max, "needs_you", { needs_you: 2 }), member(null, "ready")],
});
const answeredInChat = homeFeed({
  cards: [intro],
  team: [member(max, "needs_you", { needs_you: 1 }), member(null, "ready")],
});

async function refocus() {
  await act(async () => {
    focusManager.setFocused(false);
    focusManager.setFocused(true);
  });
}

function liveText() {
  return screen.getByRole("status", { name: "" }).textContent ?? "";
}

describe("An answer that meets one given elsewhere", () => {
  test("the backend's 400 for parts already answered the other way reads the feed again and says so", async () => {
    const feeds = serveFeeds(withBoth, answeredInChat);
    capturePosts(/\/api\/review\/action$/, 400, {
      detail:
        "Review a1 was already processed with status APPROVED, cannot change to REJECTED",
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Don't send any" }),
    );

    expect(await screen.findByText("Answered elsewhere")).toBeDefined();
    expect(feeds.length).toBeGreaterThanOrEqual(2);
    expect(
      await screen.findByRole("heading", {
        name: "OK to send the intro email?",
      }),
    ).toBeDefined();
    expect(screen.queryByRole("alert", { name: "" })?.textContent ?? "").toBe(
      "",
    );
  });

  test("a feed read that lands while the answer is on its way never says Answered elsewhere", async () => {
    serveFeeds(withBoth, answeredInChat);
    server.use(
      http.post(/\/api\/review\/action$/, async () => {
        await delay(300);
        return HttpResponse.json({
          approved_count: 3,
          rejected_count: 0,
          failed_count: 0,
        });
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(await screen.findByRole("button", { name: "Send all 3" }));
    await refocus();
    const said = new Set<string>();
    await waitFor(() => {
      said.add(liveText());
      expect(liveText()).toContain("3 emails approved. Max is on it.");
    });
    expect([...said].some((text) => text.includes("Answered elsewhere"))).toBe(
      false,
    );
    expect(
      await screen.findByRole("heading", {
        name: "OK to send the intro email?",
      }),
    ).toBeDefined();
  });

  test("stepping away from a card while its answer is on its way and back never sends it twice", async () => {
    const refund = taskView("t-refund", { title: "Refund", expert: frankie });
    serveFeeds(
      homeFeed({
        cards: [
          three,
          askCard("question", refund, "Should the refund go back to the card?"),
        ],
      }),
    );
    const bodies: unknown[] = [];
    server.use(
      http.post(/\/api\/review\/action$/, async ({ request }) => {
        bodies.push(await request.json());
        await delay(2_000);
        return HttpResponse.json({
          approved_count: 3,
          rejected_count: 0,
          failed_count: 0,
        });
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(await screen.findByRole("button", { name: "Send all 3" }));
    const steps = screen.getByRole("group", { name: "Cards" });
    await user.click(
      within(steps).getByRole("button", { name: /card 2 of 2$/ }),
    );
    await screen.findByRole("article", {
      name: "Should the refund go back to the card?",
    });
    await user.click(
      within(steps).getByRole("button", { name: /card 1 of 2$/ }),
    );
    const back = await screen.findByRole("article", {
      name: "OK to send these 3 emails?",
    });
    expect(back.getAttribute("aria-busy")).toBe("true");
    const send = within(back).getByRole("button", { name: /Send all 3/ });
    expect((send as HTMLButtonElement).disabled).toBe(true);

    expect(
      await screen.findByText("3 emails approved. Max is on it.", undefined, {
        timeout: 4_000,
      }),
    ).toBeDefined();
    expect(bodies).toHaveLength(1);
  });

  test("an answer that lands after the person moved on leaves them where they are", async () => {
    const refund = taskView("t-refund", { title: "Refund", expert: frankie });
    serveFeeds(
      homeFeed({
        cards: [
          three,
          askCard("question", refund, "Should the refund go back to the card?"),
          intro,
        ],
      }),
    );
    server.use(
      http.post(/\/api\/review\/action$/, async () => {
        await delay(1_500);
        return HttpResponse.json({
          approved_count: 3,
          rejected_count: 0,
          failed_count: 0,
        });
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(await screen.findByRole("button", { name: "Send all 3" }));
    await user.click(
      within(screen.getByRole("group", { name: "Cards" })).getByRole("button", {
        name: /card 3 of 3$/,
      }),
    );
    await screen.findByRole("article", { name: "OK to send the intro email?" });
    expect(
      await screen.findByText("3 emails approved. Max is on it.", undefined, {
        timeout: 3_000,
      }),
    ).toBeDefined();
    const inFront = within(
      screen.getByRole("group", { name: "Cards" }),
    ).getByRole("button", { current: "step" });
    expect(inFront.getAttribute("aria-label")).toMatch(
      /: Intro, card \d+ of \d+$/,
    );
  });
});

describe("While an answer is on its way, and after it fails", () => {
  test("the other button and the ticks wait, and a failure gives focus back to the button", async () => {
    serveFeeds(withBoth);
    server.use(
      http.post(/\/api\/review\/action$/, async () => {
        await delay(300);
        return HttpResponse.json({ detail: "boom" }, { status: 500 });
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const card = await screen.findByRole("article", {
      name: "OK to send these 3 emails?",
    });
    await user.click(
      within(card).getByRole("checkbox", { name: "Include b@example.com" }),
    );
    within(card).getByRole("button", { name: "Send 2 of 3" }).focus();
    await user.keyboard("{Enter}");

    await waitFor(() => expect(card.getAttribute("aria-busy")).toBe("true"));
    // A browser drops focus to the page when the pressed button turns busy.
    (document.activeElement as HTMLElement | null)?.blur();
    expect(
      (
        within(card).getByRole("button", {
          name: "Don't send any",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);
    expect(
      (
        within(card).getByRole("checkbox", {
          name: "Include a@example.com",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);

    const alert = await screen.findByText(
      "Your answer didn't go through. Try again.",
    );
    expect(alert).toBeDefined();
    const again = within(card).getByRole("button", { name: "Send 2 of 3" });
    await waitFor(() => expect(document.activeElement).toBe(again));
  });

  test("answering the only card puts focus on the section heading", async () => {
    serveFeeds(
      homeFeed({
        cards: [approvalsCard(follow, [emailPart("e1", "a@example.com")])],
      }),
      homeFeed(),
    );
    capturePosts(/\/api\/review\/action$/, 200, {
      approved_count: 1,
      rejected_count: 0,
      failed_count: 0,
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(await screen.findByRole("button", { name: "Send it" }));
    const heading = await screen.findByRole("heading", {
      name: "You're clear",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });
});

describe("A finished task's next step that can't start", () => {
  const agencies = taskView("t-agencies", {
    title: "Berlin design agencies",
    status: "DONE",
    live_status: "DONE",
    finished_at: hoursAgo(1),
    result: { summary: "I found 20 agencies.", files: [] },
    next_step: {
      ask: "Want me to look for new ones every Monday?",
      button: "Yes, every Monday",
      title: "New Berlin agencies",
      prompt: "Look for new design agencies in Berlin.",
      cron: "0 9 * * 1",
      state: "offered",
    },
  });
  const result = askCard("result", agencies, "I found 20 agencies.");

  test("says so and keeps the card when its Expert left the team", async () => {
    serveFeeds(homeFeed({ cards: [result] }), homeFeed());
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    capturePosts(/\/api\/tasks\/[^/]+\/next-step$/, 409, {
      detail: "That Expert is no longer on the team.",
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Yes, every Monday" }),
    );

    expect(
      await screen.findByText(
        "Max is no longer on your team, so this can't start. Open the chat to carry on.",
      ),
    ).toBeDefined();
    expect(screen.queryByText("Answered elsewhere")).toBeNull();
    expect(
      screen.getByRole("article", { name: "I found 20 agencies." }),
    ).toBeDefined();
  });

  test("says Answered elsewhere only when the step was already answered", async () => {
    serveFeeds(homeFeed({ cards: [result] }), homeFeed());
    capturePosts(/\/api\/tasks\/[^/]+\/seen$/);
    capturePosts(/\/api\/tasks\/[^/]+\/next-step$/, 409, {
      detail: "This step was already answered.",
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(await screen.findByRole("button", { name: "Not now" }));

    expect(await screen.findByText("Answered elsewhere")).toBeDefined();
  });
});

describe("Trying a stuck step again", () => {
  test("a chat already working counts as on its way", async () => {
    const stuck = taskView("t-stuck", {
      status: "STUCK",
      live_status: "STUCK",
      expert: remy,
      title: "December newsletter",
      steps: [{ name: "Upload to Mailchimp", state: "failed" }],
    });
    serveFeeds(
      homeFeed({
        cards: [askCard("stuck", stuck, "I got stuck. Can you take a look?")],
      }),
    );
    capturePosts(/\/api\/chat\/sessions\/[^/]+\/continue$/, 409, {
      detail: "turn_in_progress",
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Try that step again" }),
    );

    expect(
      await screen.findByText("Remy is already working on it."),
    ).toBeDefined();
    expect(
      await screen.findByRole("heading", { name: "You're clear" }),
    ).toBeDefined();
  });
  test("too many chats running says so in the server's words, and the card stays", async () => {
    const cap =
      "You have 5 tasks already running. Please wait for one of them to finish before starting a new one.";
    const stuck = taskView("t-stuck", {
      status: "STUCK",
      live_status: "STUCK",
      expert: remy,
      title: "December newsletter",
      steps: [{ name: "Upload to Mailchimp", state: "failed" }],
    });
    serveFeeds(
      homeFeed({
        cards: [askCard("stuck", stuck, "I got stuck. Can you take a look?")],
      }),
    );
    const posts = capturePosts(/\/api\/chat\/sessions\/[^/]+\/continue$/, 429, {
      detail: cap,
    });
    const user = userEvent.setup();
    renderTasksFeed();

    await user.click(
      await screen.findByRole("button", { name: "Try that step again" }),
    );

    expect(await screen.findByText(cap)).toBeDefined();
    // Home has no composer: the server picks the model.
    expect(posts.bodies).toEqual([{ reason: "try_again" }]);
    expect(
      screen.getByRole("button", { name: "Try that step again" }),
    ).toBeDefined();
  });
});
