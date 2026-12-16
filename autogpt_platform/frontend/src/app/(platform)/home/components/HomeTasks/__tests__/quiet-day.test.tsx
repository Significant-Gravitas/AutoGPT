import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import {
  emptyHome,
  longWords,
  newResults,
  scheduledOnly,
} from "../__fixtures__/edges";
import { IDEAS, quietDay } from "../__fixtures__/moments";
import { emptyView, frankie, max, otto } from "../__fixtures__/people";
import { renderHomeTasks } from "./renderHomeTasks";

describe("A quiet day", () => {
  test("asks one idea in the Expert's own words", () => {
    renderHomeTasks(quietDay);

    expect(screen.getByRole("heading", { name: "You're clear" })).toBeDefined();
    expect(
      screen.getByText(
        "Nothing needs you and nothing is new. One idea while it's quiet.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("heading", {
        name: "Want me to schedule the three holiday sale posts?",
      }),
    ).toBeDefined();
    expect(
      screen.getByText("The drafts are saved and nothing is scheduled"),
    ).toBeDefined();
  });

  test("the idea's two buttons are as wide as their words, as on every other card", () => {
    renderHomeTasks(quietDay);

    for (const name of ["Yes, start", "Another idea"]) {
      const button = screen.getByRole("button", { name });
      expect(button.className).not.toMatch(
        /(^|\s)(flex-auto|flex-1|grow|w-full)(\s|$)/,
      );
    }
  });

  test("Yes, start hands over the idea", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(quietDay);

    await user.click(screen.getByRole("button", { name: "Yes, start" }));

    expect(callbacks.onStartIdea).toHaveBeenCalledWith(IDEAS[0]);
  });

  test("Another idea asks for the next one", async () => {
    const user = userEvent.setup();
    const { callbacks, rerender } = renderHomeTasks(quietDay);

    await user.click(screen.getByRole("button", { name: "Another idea" }));
    expect(callbacks.onAnotherIdea).toHaveBeenCalledTimes(1);

    const { HomeTasks } = await import("../HomeTasks");
    rerender(
      <HomeTasks view={{ ...quietDay, idea: IDEAS[1] }} {...callbacks} />,
    );
    expect(
      await screen.findByRole("heading", {
        name: "Want me to follow up with last week's quote requests?",
      }),
    ).toBeDefined();
  });

  test("with no idea and nothing waiting, says so", () => {
    renderHomeTasks(emptyHome);

    expect(screen.getByRole("heading", { name: "You're clear" })).toBeDefined();
    expect(
      screen.getByText(
        "Nothing needs you. Give the team a task whenever you're ready.",
      ),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: /finished this week/ }),
    ).toBeNull();
  });

  test("never says You're clear while the team works, even with no row to show", () => {
    renderHomeTasks(
      emptyView({
        team: [
          { expert: max, state: "working", line: "Writing email 3 of 8" },
          { expert: frankie, state: "working" },
          { expert: otto, state: "ready" },
        ],
      }),
    );

    expect(
      screen.getByRole("heading", { name: "Two tasks are in motion" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Nothing needs you yet. It'll show here when something does.",
      ),
    ).toBeDefined();
    expect(screen.queryByText("You're clear")).toBeNull();
  });

  test("only scheduled tasks: nothing needs you, Every week lists them, and the team row shows the next run", () => {
    renderHomeTasks(scheduledOnly);

    expect(
      screen.getByRole("heading", { name: "Nothing needs you" }),
    ).toBeDefined();
    expect(
      within(screen.getByRole("region", { name: "Every week" })).getByText(
        "Daily digest of new orders",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Frankie, Sat, 9:00 AM" }),
    ).toBeDefined();
  });

  test("new results come before any idea, all at once", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks({ ...newResults, idea: IDEAS[0] });

    expect(
      screen.getByRole("heading", { name: "Two results are ready" }),
    ).toBeDefined();
    expect(screen.getByText("Nothing needs you.")).toBeDefined();
    expect(screen.queryByRole("heading", { name: IDEAS[0].ask })).toBeNull();
    await user.click(
      screen.getByRole("button", { name: "Open december-blog-ideas.md" }),
    );
    expect(callbacks.onOpenFile).toHaveBeenCalledWith("r1", "f1");

    await user.click(screen.getByRole("button", { name: "Yes, write it" }));
    expect(callbacks.onNextStep).toHaveBeenCalledWith("r1", true);
    expect(
      await screen.findByRole("heading", { name: "One result is ready" }),
    ).toBeDefined();
    expect(
      screen.getByRole("heading", { name: newResults.cards[1].ask }),
    ).toBeDefined();
    expect(
      screen.queryByRole("heading", { name: newResults.cards[0].ask }),
    ).toBeNull();
  });

  test("finished work is one click away", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(longWords);

    await user.click(
      screen.getByRole("button", { name: "2 tasks finished this week" }),
    );

    expect(callbacks.onOpenFinished).toHaveBeenCalled();
    expect(
      await screen.findByRole("dialog", { name: "Finished this week" }),
    ).toBeDefined();
  });
});
