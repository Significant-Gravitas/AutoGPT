import { screen, waitFor, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, test, vi } from "vitest";
import { fiftyCards } from "../__fixtures__/edges";
import { busyDay, lotsWaiting } from "../__fixtures__/moments";
import { renderHomeTasks } from "./renderHomeTasks";

const originalScrollIntoView = Element.prototype.scrollIntoView;

afterEach(() => {
  Element.prototype.scrollIntoView = originalScrollIntoView;
});

function stepper() {
  return screen.getByRole("group", { name: "Cards" });
}

/** The card's question sits under the section heading. */
function cardHeading() {
  return screen.getByRole("heading", { level: 4, name: /\?$/ });
}

function focusedName() {
  return document.activeElement?.getAttribute("aria-label");
}

describe("The card stepper", () => {
  test("shows three steps and the rest behind +N", () => {
    renderHomeTasks(lotsWaiting);

    const steps = within(stepper()).getAllByRole("button");
    expect(
      steps.map((step) => step.getAttribute("aria-label") ?? step.textContent),
    ).toEqual([
      "10 emails, card 1 of 5",
      "Refund, card 2 of 5",
      "Headline, card 3 of 5",
      "2 more cards. See all",
    ]);
    expect(
      screen
        .getByRole("button", { name: "10 emails, card 1 of 5" })
        .getAttribute("aria-current"),
    ).toBe("step");
  });

  test("shows every step when there are three", () => {
    renderHomeTasks(busyDay);

    expect(within(stepper()).getAllByRole("button")).toHaveLength(3);
    expect(
      screen.queryByRole("button", { name: /more cards?\. See all/ }),
    ).toBeNull();
  });

  test("+N opens the full list, and picking a card shows it", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(
      screen.getByRole("button", { name: "2 more cards. See all" }),
    );
    const list = await screen.findByRole("dialog");
    expect(within(list).getAllByRole("button")).toHaveLength(5);

    await user.click(
      within(list).getByRole("button", { name: "Blog post, card 5 of 5" }),
    );

    expect(
      await screen.findByRole("heading", {
        name: "OK to publish the December gift guide on your blog?",
      }),
    ).toBeDefined();
    expect(
      screen
        .getByRole("button", { name: "Blog post, card 5 of 5" })
        .getAttribute("aria-current"),
    ).toBe("step");
  });

  test("moves between steps with the arrow keys", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    screen.getByRole("button", { name: "10 emails, card 1 of 5" }).focus();
    await user.keyboard("{ArrowRight}");
    expect(document.activeElement?.getAttribute("aria-label")).toBe(
      "Refund, card 2 of 5",
    );
    await user.keyboard("{Enter}");

    expect(
      await screen.findByRole("heading", {
        name: "OK to refund Brightline Studio $240?",
      }),
    ).toBeDefined();
    await user.keyboard("{End}");
    expect(document.activeElement?.textContent).toBe("+2");
  });

  test("an answered card counts as done and the next one comes in", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(screen.getByRole("button", { name: "Send all 10" }));

    expect(
      await screen.findByRole("heading", {
        level: 2,
        name: "Four decisions are waiting",
      }),
    ).toBeDefined();
    expect(within(stepper()).getByText("1 done")).toBeDefined();
    expect(
      await screen.findByRole("heading", {
        name: "OK to refund Brightline Studio $240?",
      }),
    ).toBeDefined();
    expect(cardHeading().textContent).toBe(
      "OK to refund Brightline Studio $240?",
    );
  });

  test("the list of every card moves with the arrow keys, Home and End", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);
    await user.click(
      screen.getByRole("button", { name: "2 more cards. See all" }),
    );
    const list = await screen.findByRole("dialog", { name: "5 need you" });
    await waitFor(() => expect(focusedName()).toBe("10 emails, card 1 of 5"));

    await user.keyboard("{ArrowDown}{ArrowDown}");
    expect(focusedName()).toBe("Headline, card 3 of 5");
    await user.keyboard("{ArrowUp}");
    expect(focusedName()).toBe("Refund, card 2 of 5");
    await user.keyboard("{End}");
    expect(focusedName()).toBe("Blog post, card 5 of 5");
    await user.keyboard("{Home}");
    expect(focusedName()).toBe("10 emails, card 1 of 5");

    // The steps' own keys stay with the steps: left and right do not take
    // focus out of the list.
    await user.keyboard("{ArrowRight}");
    expect(focusedName()).toBe("10 emails, card 1 of 5");
    expect(list.contains(document.activeElement)).toBe(true);
  });

  test("Tab round the list of every card brings the focused row into view", async () => {
    // Focus wraps from the last row to the first without scrolling the list,
    // which would leave the focused row, and its ring, out of sight.
    const reveal = vi.fn();
    Element.prototype.scrollIntoView = reveal;
    const user = userEvent.setup();
    renderHomeTasks(fiftyCards);
    await user.click(
      screen.getByRole("button", { name: "47 more cards. See all" }),
    );
    const rows = within(await screen.findByRole("dialog")).getAllByRole(
      "button",
    );
    const first = rows[0];
    const last = rows[rows.length - 1];

    last.focus();
    reveal.mockClear();
    await user.tab();
    expect(document.activeElement).toBe(first);
    expect(reveal.mock.contexts).toEqual([first]);
    expect(reveal).toHaveBeenLastCalledWith({ block: "nearest" });

    reveal.mockClear();
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(last);
    expect(reveal.mock.contexts).toEqual([last]);
  });

  test("50 cards keep three steps and put 47 in the list", () => {
    renderHomeTasks(fiftyCards);

    expect(
      screen.getByRole("button", { name: "47 more cards. See all" }),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "1 of 50. See all cards" }),
    ).toBeDefined();
  });
});

describe("Focus after an answer", () => {
  test("lands on the next card's question", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(screen.getByRole("button", { name: "Don't send any" }));

    const next = await screen.findByRole("heading", {
      name: "OK to refund Brightline Studio $240?",
    });
    await waitFor(() => expect(document.activeElement).toBe(next));
  });
});
