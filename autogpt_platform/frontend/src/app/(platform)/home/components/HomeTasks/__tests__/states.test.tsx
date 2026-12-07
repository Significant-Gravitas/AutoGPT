import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { firstVisit } from "../__fixtures__/moments";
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

    await user.click(screen.getByRole("button", { name: "Start" }));
    expect(callbacks.onAcceptStarter).toHaveBeenCalledWith(
      firstVisit.starter?.starters[1],
    );
  });
});
