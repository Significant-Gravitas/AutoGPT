import { screen, within } from "@/tests/integrations/test-utils";
import { describe, expect, test } from "vitest";
import { tenEmails } from "../__fixtures__/cards";
import { newResults } from "../__fixtures__/edges";
import { emptyView, max, needsYou } from "../__fixtures__/people";
import type { HomeTaskCardView } from "../types";
import { renderHomeTasks } from "./renderHomeTasks";

function renderCard(card: HomeTaskCardView) {
  renderHomeTasks(emptyView({ cards: [card], team: [needsYou(max)] }));
  return screen.getByRole("article", { name: card.ask });
}

function follows(earlier: Element, later: Element) {
  return Boolean(
    earlier.compareDocumentPosition(later) & Node.DOCUMENT_POSITION_FOLLOWING,
  );
}

describe("The decision card's left side", () => {
  test("the why-now sentence is plain secondary text under the ask, with no amber pill", () => {
    const card = renderCard({
      ...tenEmails,
      whyNow: "Nothing sends until you say so.",
    });

    const ask = within(card).getByRole("heading", { name: tenEmails.ask });
    const line = within(card).getByText("Nothing sends until you say so.");
    expect(line.tagName).toBe("P");
    expect(line.className).toMatch(/\btext-foreground-secondary\b/);
    expect(ask.nextElementSibling).toBe(line);
    expect(card.querySelector("[class*='warning']")).toBeNull();
    expect(line.querySelector("svg")).toBeNull();
  });

  test("the card's note follows the why-now sentence, before the buttons", () => {
    const card = renderCard({
      ...tenEmails,
      whyNow: "Nothing sends until you say so.",
      note: "They go from your own email address.",
    });

    const why = within(card).getByText("Nothing sends until you say so.");
    const note = within(card).getByText("They go from your own email address.");
    const send = within(card).getByRole("button", { name: "Send all 10" });
    expect(follows(why, note) && follows(note, send)).toBe(true);
  });

  test("what the answers came to so far is one plain line, not a table", () => {
    const card = renderCard({
      ...tenEmails,
      facts: undefined,
      progress: "3 sent, 1 not sent",
    });

    const line = within(card).getByText("So far: 3 sent, 1 not sent");
    expect(line.tagName).toBe("P");
    expect(card.querySelector("dl")).toBeNull();
  });

  test("Open in chat and Skip for now sit at the left under the buttons", () => {
    const card = renderCard(tenEmails);

    const open = within(card).getByRole("button", { name: "Open in chat" });
    const send = within(card).getByRole("button", { name: "Send all 10" });
    expect(follows(send, open)).toBe(true);
    expect(open.parentElement?.className).not.toMatch(/justify-center/);
  });
});

describe("The decision card on a narrow Home", () => {
  // Container queries do not run in jsdom: these read the classes that
  // decide what a phone shows.
  test("on a narrow Home the parts show under the buttons", () => {
    const card = renderCard(tenEmails);

    const work = card.querySelector("[data-slot='card-work']");
    expect(work).not.toBeNull();
    expect(work!.className.split(/\s+/)).not.toContain("hidden");
    const send = within(card).getByRole("button", { name: "Send all 10" });
    expect(follows(send, work!)).toBe(true);
    expect(
      within(work as HTMLElement).getByRole("list", {
        name: "The 10 emails Max wrote",
      }),
    ).toBeDefined();
  });
});

// An Expert's opening question: no steps and no choices, so nothing for a
// right side to show.
const openingQuestion: HomeTaskCardView = {
  id: "q-opening",
  kind: "question",
  label: "Question",
  expert: max,
  ask: "Which product outcome should I start with?",
  actions: [{ kind: "open_chat", label: "Answer in the chat" }],
  work: null,
};

describe("A card with no right side", () => {
  // Container queries do not run in jsdom: these read the classes that
  // decide how wide the card is on a wide Home.
  test("takes one column of the grid Ready for you uses, as a lone result does", () => {
    const [result] = newResults.cards;
    renderHomeTasks(
      emptyView({ cards: [openingQuestion, result], team: [needsYou(max)] }),
    );

    const ask = screen.getByRole("article", { name: openingQuestion.ask });
    expect(ask.querySelector("[data-slot='card-work']")).toBeNull();
    const cell = ask.closest("[data-slot='card-cell']");
    expect(cell, "the card sits in a cell of a grid").not.toBeNull();
    expect(cell!.className).not.toMatch(/col-span-2/);
    const grid = cell!.parentElement!;
    expect(grid.className).toMatch(/@min-\[780px\]:grid-cols-2/);

    const ready = screen.getByRole("region", { name: "Ready for you" });
    const resultCard = within(ready).getByRole("article", { name: result.ask });
    const resultGrid = resultCard.closest("[class*='grid-cols-2']");
    expect(resultGrid).not.toBeNull();
    expect(grid.className).toBe(resultGrid!.className);
  });

  test("a card with a right side still spans both columns", () => {
    renderHomeTasks(emptyView({ cards: [tenEmails], team: [needsYou(max)] }));

    const card = screen.getByRole("article", { name: tenEmails.ask });
    const cell = card.closest("[data-slot='card-cell']");
    expect(cell, "the card sits in a cell of a grid").not.toBeNull();
    expect(cell!.className).toMatch(/@min-\[780px\]:col-span-2/);
  });
});
