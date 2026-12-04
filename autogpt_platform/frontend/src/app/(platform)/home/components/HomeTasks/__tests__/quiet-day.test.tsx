import { screen } from "@/tests/integrations/test-utils";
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

  test("names who is working while nothing needs you", () => {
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
      screen.getByText(
        "Max and Frankie are working. You'll get a message when something needs you.",
      ),
    ).toBeDefined();
  });

  test("only scheduled tasks still reads as clear, with the next run", () => {
    renderHomeTasks(scheduledOnly);

    expect(screen.getByRole("heading", { name: "You're clear" })).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Frankie: Next tomorrow 9:00 AM" }),
    ).toBeDefined();
  });

  test("new results come before any idea", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks({ ...newResults, idea: IDEAS[0] });

    expect(
      screen.getByText(
        "Nothing needs you. 2 new results are ready when you want them.",
      ),
    ).toBeDefined();
    await user.click(
      screen.getByRole("button", { name: "Open december-blog-ideas.md" }),
    );
    expect(callbacks.onOpenFile).toHaveBeenCalledWith("r1", "f1");

    await user.click(screen.getByRole("button", { name: "Yes, write it" }));
    expect(callbacks.onNextStep).toHaveBeenCalledWith("r1", true);
    expect(
      await screen.findByRole("heading", { name: "Quote request follow-ups" }),
    ).toBeDefined();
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
