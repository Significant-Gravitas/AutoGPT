import { screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { firstVisit } from "../__fixtures__/moments";
import { renderHomeTasks } from "./renderHomeTasks";

describe("Loading, failing and the first visit", () => {
  test("shows a skeleton while loading", () => {
    renderHomeTasks(null, "loading");

    expect(
      screen.getByRole("status", { name: "Loading your tasks" }),
    ).toBeDefined();
  });

  test("a failed load offers to try again", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(null, "error");

    expect(screen.getByText(/Your tasks could not be loaded/)).toBeDefined();
    await user.click(screen.getByRole("button", { name: /try again/i }));
    expect(callbacks.onRetry).toHaveBeenCalled();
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

    await user.click(screen.getByRole("button", { name: "Start" }));
    expect(callbacks.onAcceptStarter).toHaveBeenCalledWith(
      firstVisit.starter?.starters[1],
    );
  });
});
