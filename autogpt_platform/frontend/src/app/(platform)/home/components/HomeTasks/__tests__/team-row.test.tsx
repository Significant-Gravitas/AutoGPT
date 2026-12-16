import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";
import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, test, vi } from "vitest";
import { longWords } from "../__fixtures__/edges";
import {
  busyDay,
  firstVisit,
  lotsWaiting,
  nextMorning,
  quietDay,
} from "../__fixtures__/moments";
import type { HomeTasksView } from "../types";
import { renderHomeTasks } from "./renderHomeTasks";

const originalScrollIntoView = Element.prototype.scrollIntoView;

afterEach(() => {
  Element.prototype.scrollIntoView = originalScrollIntoView;
});

function teamRow() {
  return screen.getByRole("region", { name: "Your team" });
}

function memberNames() {
  return within(teamRow())
    .getAllByRole("button")
    .map((button) => button.getAttribute("aria-label"));
}

describe("Your team", () => {
  test.each<[string, HomeTasksView, string]>([
    ["busy day", busyDay, "2 need you, 3 with a new result"],
    ["lots waiting", lotsWaiting, "5 need you, 1 with a new result"],
    ["next morning", nextMorning, "1 needs you"],
    ["quiet day", quietDay, "4 ready for work, 2 on a schedule"],
    ["first visit", firstVisit, "4 ready for work"],
    ["one working", longWords, "2 need you, 1 working"],
  ])("sums up the %s", (_, view, summary) => {
    renderHomeTasks(view);

    expect(within(teamRow()).getByText(summary)).toBeDefined();
  });

  test("says when everyone is on a schedule", () => {
    renderHomeTasks({
      ...quietDay,
      team: quietDay.team.map((member) => ({
        ...member,
        state: "scheduled" as const,
      })),
    });

    expect(within(teamRow()).getByText("6 on a schedule")).toBeDefined();
    expect(within(teamRow()).queryByText(/ready for work/)).toBeNull();
  });

  test("puts who needs you first, with one state line each", () => {
    renderHomeTasks(busyDay);

    expect(memberNames()).toEqual([
      "Frankie, Needs you, 2 things",
      "Remy, Needs you",
      "Otto, New result",
      "Max, New result",
      "Maria, New result",
      "Jules, Ready",
    ]);
    const dots = within(teamRow()).getAllByTestId("task-status-dot");
    expect(dots.map((dot) => dot.getAttribute("data-tone"))).toEqual([
      "needs_you",
      "needs_you",
      "new",
      "new",
      "new",
    ]);
  });

  test("shows the next run of a scheduled teammate as the day and time, with no Next", () => {
    renderHomeTasks(quietDay);

    expect(memberNames()).toContain("Frankie, Sat, 9:00 AM");
    expect(memberNames()).toContain("Remy, Fri, 10:00 AM");
    expect(memberNames().filter((name) => / Next /.test(name ?? ""))).toEqual(
      [],
    );
    expect(within(teamRow()).queryByText("Hire an Expert")).toBeNull();
  });

  test("offers to hire an Expert when there is room", () => {
    renderHomeTasks(firstVisit);

    const add = within(teamRow()).getByRole("link", { name: /Hire an Expert/ });
    expect(add.getAttribute("href")).toBe(MARKETPLACE_EXPERTS_HREF);
  });

  test("a teammate reached by Tab is brought whole into view", async () => {
    // Below 580 px the row scrolls sideways; a cell just past its edge would
    // take focus with its ring hidden under the fade.
    const reveal = vi.fn();
    Element.prototype.scrollIntoView = reveal;
    const user = userEvent.setup();
    renderHomeTasks(firstVisit);
    const [first] = within(teamRow()).getAllByRole("button");
    first.focus();

    await user.tab();
    await user.tab();
    await user.tab();
    await user.tab();

    const add = within(teamRow()).getByRole("link", { name: /Hire an Expert/ });
    expect(document.activeElement).toBe(add);
    const revealed = reveal.mock.contexts;
    expect(revealed).toEqual([
      ...within(teamRow()).getAllByRole("button"),
      add,
    ]);
    for (const [options] of reveal.mock.calls) {
      expect(options).toEqual({ block: "nearest", inline: "nearest" });
    }
  });

  test("picking a teammate opens their tasks", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(busyDay);

    await user.click(
      within(teamRow()).getByRole("button", {
        name: "Frankie, Needs you, 2 things",
      }),
    );

    const sheet = await screen.findByRole("dialog", { name: /Frankie/ });
    expect(callbacks.onOpenExpert).toHaveBeenCalledWith("frankie");
    expect(
      within(sheet).getByRole("heading", {
        name: "Can you connect QuickBooks?",
      }),
    ).toBeDefined();
    expect(
      within(sheet).getByRole("heading", {
        name: "OK to refund Brightline Studio $240?",
      }),
    ).toBeDefined();
    expect(
      within(sheet).getByText("Reminders for unpaid invoices"),
    ).toBeDefined();

    await user.click(
      within(sheet).getByRole("button", { name: "Message Frankie" }),
    );
    expect(callbacks.onMessageExpert).toHaveBeenCalledWith("frankie");
  });

  test("answering from a teammate's sheet answers the card", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(busyDay);

    await user.click(
      within(teamRow()).getByRole("button", {
        name: "Frankie, Needs you, 2 things",
      }),
    );
    const sheet = await screen.findByRole("dialog", { name: /Frankie/ });
    await user.click(
      within(sheet).getByRole("button", { name: "Refund $240" }),
    );

    expect(callbacks.onAnswerApprovals).toHaveBeenCalledWith(
      "n1",
      ["n1-r1"],
      [],
    );
    expect(
      within(sheet).queryByRole("heading", {
        name: "OK to refund Brightline Studio $240?",
      }),
    ).toBeNull();
  });
});
