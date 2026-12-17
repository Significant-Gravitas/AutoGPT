import userEvent from "@testing-library/user-event";
import { screen } from "@/tests/integrations/test-utils";
import { describe, expect, test } from "vitest";
import { linkedInPost, quickBooks } from "../__fixtures__/cards";
import { longTask, newResults } from "../__fixtures__/edges";
import { emptyView, frankie, jules, needsYou } from "../__fixtures__/people";
import type { HomeTaskCardView } from "../types";
import { renderHomeTasks } from "./renderHomeTasks";

/** What a screen reader hears for one step: its name and its state. */
function spoken(name: string) {
  return screen.getByText(name).textContent;
}

describe("The steps beside a card", () => {
  test("a card that waits on the person says the step waits on them", () => {
    renderHomeTasks(
      emptyView({ cards: [linkedInPost], team: [needsYou(jules)] }),
    );

    expect(spoken("Waiting for your OK on the first one")).toBe(
      "Waiting for your OK on the first one, Waiting on you",
    );
    expect(spoken("Wrote three drafts")).toBe("Wrote three drafts, Done");
    expect(spoken("Post it tomorrow at 9:00 AM")).toBe(
      "Post it tomorrow at 9:00 AM, To do",
    );
  });

  test("a sign-in card keeps the step that failed", () => {
    renderHomeTasks(
      emptyView({ cards: [quickBooks], team: [needsYou(frankie)] }),
    );

    expect(spoken("Could not open QuickBooks: not connected")).toBe(
      "Could not open QuickBooks: not connected, Failed",
    );
    expect(spoken("Export the invoices")).toBe("Export the invoices, To do");
  });

  test("a stuck card says where it failed, not that it waits", () => {
    renderHomeTasks(longTask);

    expect(spoken("Update the price on row 297")).toBe(
      "Update the price on row 297, Failed",
    );
    expect(spoken("Update the price on row 298")).toBe(
      "Update the price on row 298, To do",
    );
    expect(screen.queryByText(/Waiting on you/)).toBeNull();
  });

  test("a result's finished task never says it waits on the person", async () => {
    const [result] = newResults.cards;
    const card: HomeTaskCardView = {
      ...result,
      work: {
        kind: "steps",
        title: "What Maria did",
        steps: [
          { name: "Ranked 10 ideas", state: "done" },
          { name: "Saved the list", state: "doing" },
        ],
      },
    };
    renderHomeTasks({ ...newResults, cards: [card] });
    await userEvent.click(screen.getByRole("button", { name: "What I did" }));

    expect(spoken("Saved the list")).toBe("Saved the list, In progress");
  });

  test("the step in progress is a still dark dot, never the brand colour", async () => {
    const [result] = newResults.cards;
    const card: HomeTaskCardView = {
      ...result,
      work: {
        kind: "steps",
        title: "What Maria did",
        steps: [
          { name: "Ranked 10 ideas", state: "done" },
          { name: "Saved the list", state: "doing" },
        ],
      },
    };
    renderHomeTasks({ ...newResults, cards: [card] });
    await userEvent.click(screen.getByRole("button", { name: "What I did" }));

    const row = screen.getByText("Saved the list").closest("li")!;
    const mark = row.querySelector("[data-testid='task-status-dot']");
    expect(mark?.getAttribute("data-tone")).toBe("working");
    expect(mark?.className).not.toMatch(/animate-pulse/);
    expect(row.innerHTML).not.toMatch(/brand|accent/);
  });

  test("a card that waits on the person marks the step with the warning dot", () => {
    renderHomeTasks(
      emptyView({ cards: [linkedInPost], team: [needsYou(jules)] }),
    );

    const row = screen
      .getByText("Waiting for your OK on the first one")
      .closest("li")!;
    const mark = row.querySelector("[data-testid='task-status-dot']");
    expect(mark?.getAttribute("data-tone")).toBe("needs_you");
    expect(mark?.className).toContain("size-1.5");
    expect(row.querySelector("svg")).toBeNull();
  });
});
