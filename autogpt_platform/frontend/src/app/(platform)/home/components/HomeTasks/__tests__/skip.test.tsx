import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { answeredElsewhere } from "../__fixtures__/edges";
import { busyDay, nextMorning } from "../__fixtures__/moments";
import { renderHomeTasks } from "./renderHomeTasks";

describe("Skip for now", () => {
  test("calls back, sends the card to the back and marks it", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(busyDay);

    await user.click(screen.getByRole("button", { name: "Skip for now" }));

    expect(callbacks.onSkip).toHaveBeenCalledWith("n3", {
      position: 0,
      total: 3,
    });
    expect(
      await screen.findByRole("heading", {
        name: "OK to refund Brightline Studio $240?",
      }),
    ).toBeDefined();
    expect(
      screen.getByText("Moved to the back. It still needs you."),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "QuickBooks, card 3 of 3" }),
    ).toBeDefined();

    await user.click(
      screen.getByRole("button", { name: "QuickBooks, card 3 of 3" }),
    );
    const card = await screen.findByRole("article", {
      name: "Can you connect QuickBooks?",
    });
    expect(within(card).getByText("Skipped")).toBeDefined();
  });

  test("the line under the heading says where they went once every card is skipped", async () => {
    const user = userEvent.setup();
    renderHomeTasks(busyDay);
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "Three decisions are waiting",
      }),
    ).toBeDefined();
    expect(screen.getByText("Nothing else needs you.")).toBeDefined();

    // One skipped while others wait: the line still sums up the page.
    await user.click(screen.getByRole("button", { name: "Skip for now" }));
    expect(
      await screen.findByRole("heading", {
        name: "OK to refund Brightline Studio $240?",
      }),
    ).toBeDefined();
    expect(screen.getByText("Nothing else needs you.")).toBeDefined();

    await user.click(screen.getByRole("button", { name: "Skip for now" }));
    expect(
      await screen.findByRole("heading", {
        name: "Which headline should the December newsletter go out with?",
      }),
    ).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Skip for now" }));

    expect(
      await screen.findByText(
        "You skipped them for now. They wait at the back.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("heading", { name: "Three decisions are waiting" }),
    ).toBeDefined();
  });

  test("is not offered when only one card waits", () => {
    renderHomeTasks(nextMorning);

    expect(screen.getByRole("button", { name: "Open in chat" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
  });

  test("a card answered elsewhere counts as done and is not shown", () => {
    renderHomeTasks(answeredElsewhere);

    expect(
      screen.getByRole("heading", { name: "Two decisions are waiting" }),
    ).toBeDefined();
    expect(screen.getByText("1 done")).toBeDefined();
    expect(
      screen.queryByRole("heading", { name: "Can you connect QuickBooks?" }),
    ).toBeNull();
  });
});

describe("Other answers on a card", () => {
  test("a custom action calls back with its id and keeps the card", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(busyDay);

    await user.click(
      screen.getByRole("button", { name: "Connect QuickBooks" }),
    );

    expect(callbacks.onCardAction).toHaveBeenCalledWith("n3", "connect");
    expect(
      screen.getByRole("heading", { name: "Can you connect QuickBooks?" }),
    ).toBeDefined();
  });

  test("open in chat hands over the card", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(nextMorning);

    await user.click(screen.getByRole("button", { name: "Edit first" }));

    expect(callbacks.onOpenInChat).toHaveBeenCalledWith(nextMorning.cards[0]);
  });

  test("a question is answered by picking a choice", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks({
      ...busyDay,
      cards: [busyDay.cards[2]],
    });

    await user.click(
      screen.getByRole("button", {
        name: "Three things to do before the holidays",
      }),
    );

    expect(callbacks.onAnswerQuestion).toHaveBeenCalledWith("n2", "h2");
    // Its repeats run on their own, so nothing needs the person now.
    expect(
      await screen.findByRole("heading", { name: "Nothing needs you" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Needs you" })).toBeNull();
  });
});
