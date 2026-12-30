import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import {
  NOW,
  askCard,
  homeFeed,
  idea,
  max,
  member,
  remy,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import {
  receipt,
  trialEmptyWeekFeed,
} from "../components/HomeTasksFeed/__fixtures__/feedReceipt";
import { trialFirstTaskWaitingFeed } from "../components/HomeTasksFeed/__fixtures__/feedReceiptStates";
import { receiptCard } from "./receiptQueries";
import { renderTasksFeed } from "./renderTasksFeed";
import { serveFeeds } from "./taskFeed";

// A trial with nothing finished, whose tasks wait on the person: the card
// names who waits and points there, never at a second task.

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

beforeEach(() => {
  window.localStorage.clear();
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
});

const NOT_DURING = "The team hasn't finished a task during your trial";
const NOTHING_FINISHED =
  "Nothing finished during your trial. One task now would show you what the team is for.";

test("the first task waiting on an approval: the card names who waits, offers no second task, and lets Home carry on", async () => {
  serveFeeds(trialFirstTaskWaitingFeed);
  const user = userEvent.setup();
  renderTasksFeed();

  expect(
    await screen.findByText("Max needs you before a task can finish."),
  ).toBeDefined();
  expect(screen.queryByText(NOTHING_FINISHED)).toBeNull();
  const card = await receiptCard(NOT_DURING);
  expect(
    within(card).getByText(
      "If the team isn't for you, you can cancel and keep access until the trial ends.",
    ),
  ).toBeDefined();
  expect(within(card).queryByRole("button", { name: /this task/ })).toBeNull();
  expect(within(card).queryByText("Plan the January newsletter")).toBeNull();
  expect(
    within(card).getByRole("button", { name: "Show what needs you" }),
  ).toBeDefined();
  expect(
    within(card).getByRole("link", { name: "Change plan or cancel" }),
  ).toBeDefined();

  await user.click(within(card).getByRole("button", { name: "Keep my team" }));
  expect(
    await screen.findByRole("article", { name: "OK to send this email?" }),
  ).toBeDefined();
  expect(screen.getByRole("status").textContent).toBe(
    "Your plan starts tomorrow.",
  );
  const heading = screen.getByRole("heading", {
    name: "One decision is waiting",
  });
  await waitFor(() => expect(document.activeElement).toBe(heading));
});

test("several things waiting on more than one Expert: the line names them all and counts what waits", async () => {
  serveFeeds(
    homeFeed({
      ...trialEmptyWeekFeed,
      idea: null,
      cards: [
        askCard(
          "stuck",
          taskView("t-stuck", { expert: max, title: "Find 20 design studios" }),
          "I couldn't reach the studio directory",
        ),
        askCard(
          "question",
          taskView("t-ask", { expert: remy, title: "Plan the newsletter" }),
          "Which list should it go to?",
        ),
      ],
      team: [
        member(null, "ready"),
        member(max, "needs_you", { needs_you: 1 }),
        member(remy, "needs_you", { needs_you: 1 }),
      ],
      summary: { needs_you: 2, new_results: 0, working: 0 },
      receipt: receipt({
        finished: 0,
        scheduled: 0,
        started: 2,
        finished_tasks: [],
        scheduled_tasks: [],
        starter: idea("idea-next", "Plan the January newsletter", remy),
      }),
    }),
  );
  renderTasksFeed();

  expect(
    await screen.findByText(
      "Max and Remy need you on 2 things before the work can finish.",
    ),
  ).toBeDefined();
  const card = await receiptCard(NOT_DURING);
  expect(within(card).queryByRole("button", { name: /this task/ })).toBeNull();
  expect(
    within(card).getByRole("button", { name: "Keep my team" }),
  ).toBeDefined();
});
