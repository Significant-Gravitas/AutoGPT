import { screen, within } from "@/tests/integrations/test-utils";
import { describe, expect, test } from "vitest";
import { tenEmails } from "../__fixtures__/cards";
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
