import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { render, screen, within } from "@/tests/integrations/test-utils";
import { folder } from "../../copilot/components/ApprovalQueue/__tests__/fixtures";
import { NeedsYou } from "../components/NeedsYou/NeedsYou";
import { renderTasksFeed } from "./renderTasksFeed";
import {
  attentionItems,
  attentionUnderCardFeed,
} from "../components/HomeTasksFeed/__fixtures__/feedEdges";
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
import { homeHeldItem, makeDashboard } from "./heldItems";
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

/** The buttons drawn as the primary variant (the dark `action` fill). The
 *  Button atom exposes no variant attribute, so this reads its class. */
function primaryButtons(scope: HTMLElement) {
  return within(scope)
    .getAllByRole("button")
    .filter((button) => button.classList.contains("bg-action"));
}

function finished(id: string, expert = remy, ask = "Want this every Monday?") {
  return taskView(id, {
    title: `Report ${id}`,
    expert,
    status: "DONE",
    live_status: "DONE",
    finished_at: hoursAgo(1),
    steps: [{ name: "Wrote the report", state: "done" }],
    result: { summary: `Report ${id} is ready.`, files: [] },
    next_step: {
      ask,
      button: "Yes, Mondays at 8:00 AM",
      title: `Report ${id} every Monday`,
      prompt: "Write the report again.",
      cron: "0 8 * * 1",
      state: "offered",
    },
  });
}

const tenEmails = approvalsCard(
  taskView("t-follow", { title: "Quote follow-ups" }),
  ["priya", "tom", "aiko", "omar"].map((name, index) =>
    emailPart(`f${index}`, `${name}@example.com`),
  ),
);
const refund = approvalsCard(
  taskView("t-refund", { title: "Refund note", expert: frankie }),
  [emailPart("r1", "dana@example.com")],
  { id: "approvals-t-refund-g1", ask: "OK to send the refund note?" },
);

const busyHome = homeFeed({
  cards: [
    tenEmails,
    refund,
    askCard("result", finished("a"), "Report a is ready."),
    askCard("result", finished("b"), "Report b is ready."),
  ],
  in_motion: [
    taskView("t-moving", {
      title: "Competitor pricing watch",
      status: "WORKING",
      live_status: "WORKING",
    }),
  ],
  team: [
    member(max, "needs_you", { needs_you: 1 }),
    member(frankie, "needs_you", { needs_you: 1 }),
    member(remy, "new_result", { new_results: 2 }),
    member(null, "ready"),
  ],
});

describe("One primary button per screen", () => {
  test("Home has one primary button, on the decision", async () => {
    serveFeeds(busyHome);
    renderTasksFeed();

    await screen.findAllByRole("button", { name: "Yes, Mondays at 8:00 AM" });
    const primaries = primaryButtons(document.body);
    expect(primaries.map((button) => button.textContent)).toEqual([
      "Send all 4",
    ]);
  });

  test("a result's next step is a secondary button with a quiet Not now", async () => {
    serveFeeds(busyHome);
    renderTasksFeed();

    const ready = await screen.findByRole("region", { name: "Ready for you" });
    const [accept] = within(ready).getAllByRole("button", {
      name: "Yes, Mondays at 8:00 AM",
    });
    expect(accept.classList.contains("bg-action")).toBe(false);
    expect(accept.classList.contains("bg-surface")).toBe(true);
    const [notNow] = within(ready).getAllByRole("button", { name: "Not now" });
    expect(notNow.classList.contains("bg-surface")).toBe(false);
  });

  test("an Expert's sheet that holds a decision keeps its one primary button on it", async () => {
    serveFeeds(busyHome);
    const user = userEvent.setup();
    renderTasksFeed();

    const team = await screen.findByRole("region", { name: "Your team" });
    await user.click(
      within(team).getByRole("button", { name: /^Max, Needs you/ }),
    );
    const sheet = await screen.findByRole("dialog", { name: /Max/ });

    expect(primaryButtons(sheet).map((button) => button.textContent)).toEqual([
      "Send all 4",
    ]);
    expect(
      within(sheet)
        .getByRole("button", { name: "Message Max" })
        .classList.contains("bg-surface"),
    ).toBe(true);
  });

  test("an Expert's sheet with two asks has one primary button, on the first ask", async () => {
    const invoice = approvalsCard(
      taskView("t-invoice", { title: "Invoice reminder" }),
      [emailPart("i1", "lee@example.com", "Your invoice")],
      { id: "approvals-t-invoice-g1", ask: "OK to send the invoice reminder?" },
    );
    serveFeeds(
      homeFeed({
        cards: [tenEmails, invoice],
        team: [member(max, "needs_you", { needs_you: 2 })],
      }),
    );
    const user = userEvent.setup();
    renderTasksFeed();

    const team = await screen.findByRole("region", { name: "Your team" });
    await user.click(
      within(team).getByRole("button", { name: /^Max, Needs you/ }),
    );
    const sheet = await screen.findByRole("dialog", { name: /Max/ });
    const [first, second] = within(sheet).getAllByRole("region");

    expect(primaryButtons(sheet).map((button) => button.textContent)).toEqual([
      "Send all 4",
    ]);
    expect(primaryButtons(first).map((button) => button.textContent)).toEqual([
      "Send all 4",
    ]);
    expect(
      within(second)
        .getByRole("button", { name: "Send it" })
        .classList.contains("bg-surface"),
    ).toBe(true);
    expect(
      within(sheet)
        .getByRole("button", { name: "Message Max" })
        .classList.contains("bg-surface"),
    ).toBe(true);
  });

  test("an Expert's sheet with no decision keeps Message as its primary button", async () => {
    serveFeeds(busyHome);
    const user = userEvent.setup();
    renderTasksFeed();

    const team = await screen.findByRole("region", { name: "Your team" });
    await user.click(within(team).getByRole("button", { name: /^Remy, / }));
    const sheet = await screen.findByRole("dialog", { name: /Remy/ });

    expect(primaryButtons(sheet).map((button) => button.textContent)).toEqual([
      "Message Remy",
    ]);
  });

  test("a workflow approval row under the decision card has a secondary approve tick", async () => {
    serveFeeds(attentionUnderCardFeed);
    renderTasksFeed();

    const approve = await screen.findByRole("button", {
      name: "Approve: Approve the invoice run",
    });
    expect(primaryButtons(document.body).map(primaryName)).toEqual([
      "Answer in the chat",
    ]);
    expect(approve.classList.contains("bg-surface")).toBe(true);
  });

  test("a held call's approve tick under the decision card is secondary", async () => {
    const held = homeHeldItem(folder("f1", "Q3 reports"));
    serveFeeds({ ...attentionUnderCardFeed, attention: [held] });
    renderTasksFeed();

    const approve = await screen.findByRole("button", {
      name: `Approve: ${held.title}`,
    });
    expect(primaryButtons(document.body).map(primaryName)).toEqual([
      "Answer in the chat",
    ]);
    expect(approve.classList.contains("bg-surface")).toBe(true);
  });

  test("Home with tasks off keeps the rows' dark approve tick", () => {
    const held = homeHeldItem(folder("f1", "Q3 reports"));
    render(<NeedsYou dashboard={makeDashboard([...attentionItems, held])} />);

    expect(primaryButtons(document.body).map(primaryName)).toEqual([
      "Approve: Approve the invoice run",
      `Approve: ${held.title}`,
    ]);
  });
});

/** An icon button's name is its label; a text button's, its text. */
function primaryName(button: HTMLElement) {
  return button.getAttribute("aria-label") ?? button.textContent;
}
