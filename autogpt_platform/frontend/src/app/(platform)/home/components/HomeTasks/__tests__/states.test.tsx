import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { newResults } from "../__fixtures__/edges";
import { busyDay, firstVisit, quietDay } from "../__fixtures__/moments";
import type { HomeTasksView } from "../types";
import { renderHomeTasks } from "./renderHomeTasks";

describe("Loading, failing and the first visit", () => {
  test("shows a skeleton while loading, and says so to a screen reader", () => {
    renderHomeTasks(null, "loading");

    const status = screen.getByRole("status", { name: "Loading your tasks" });
    expect(status.textContent).toBe("Loading your tasks");
  });

  test("a failed load says so in one line and offers to try again", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(null, "error");

    const alert = screen.getByRole("alert");
    expect(alert.textContent).toContain("Couldn't load your tasks.");
    expect(screen.queryByText("Report Error")).toBeNull();
    expect(screen.queryByText("Something went wrong")).toBeNull();

    await user.click(within(alert).getByRole("button", { name: "Try again" }));
    expect(callbacks.onRetry).toHaveBeenCalledTimes(1);
  });

  test("the first visit starts with one starter and lists the others", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(firstVisit);

    expect(
      screen.getByRole("heading", { name: "Your team is ready" }),
    ).toBeDefined();
    expect(screen.getByText("Start here")).toBeDefined();
    expect(screen.getByText("What Max will do")).toBeDefined();
    expect(
      screen.getByText("Nothing is sent to anyone. You get a list."),
    ).toBeDefined();
    expect(screen.getByText("Usually ready in about 10 minutes")).toBeDefined();

    await user.click(
      screen.getByRole("button", { name: /Draft your December newsletter/ }),
    );
    expect(
      screen.getByRole("heading", {
        name: "Want me to draft your December newsletter?",
      }),
    ).toBeDefined();

    await user.click(screen.getByRole("button", { name: "Yes, start" }));
    expect(callbacks.onAcceptStarter).toHaveBeenCalledWith(
      firstVisit.starter?.starters[1],
    );
  });
});

/** Every heading in order, as heading navigation reads it. */
function outline(view: HomeTasksView) {
  renderHomeTasks(view);
  return screen
    .getAllByRole("heading")
    .map((heading) => `${heading.tagName} ${heading.textContent}`);
}

describe("Home's headings", () => {
  test("the page is h2, each section h3, a card h4 and its work pane h5", () => {
    expect(outline(busyDay)).toEqual([
      "H2 Three decisions are waiting",
      "H3 Needs you",
      "H4 Can you connect QuickBooks?",
      "H5 Frankie's to-do list for this task",
      "H3 Every week",
      "H3 Your team",
    ]);
  });

  test("new results nest the same way, all at once under Ready for you", () => {
    expect(outline(newResults)).toEqual([
      "H2 Two results are ready",
      "H3 Ready for you",
      ...newResults.cards.flatMap((card) => [
        `H4 ${card.ask}`,
        ...(card.work?.kind === "steps" ? [`H5 ${card.work.title}`] : []),
      ]),
      "H3 Your team",
    ]);
  });

  test("a quiet day's idea sits under the page heading, before the team", () => {
    expect(outline(quietDay)).toEqual([
      "H2 You're clear",
      "H3 Want me to schedule the three holiday sale posts?",
      "H3 Your team",
    ]);
  });

  test("the first visit's starter and the other starters sit under the page heading", () => {
    expect(outline(firstVisit)).toEqual([
      "H2 Your team is ready",
      "H3 Want me to find 20 design agencies in Berlin that could order from you?",
      "H4 What Max will do",
      "H3 Or start with",
      "H3 Your team",
    ]);
  });
});
