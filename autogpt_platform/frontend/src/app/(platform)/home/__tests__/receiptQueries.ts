import { screen, within } from "@/tests/integrations/test-utils";

// What the receipt's tests read off the page.

export function receiptCard(name: string) {
  return screen.findByRole("article", { name });
}

/** A list's rows as read aloud. A no-break space keeps "9:00 AM" on one
 *  line; read it as a space. */
export function rows(region: HTMLElement) {
  return within(region)
    .getAllByRole("button")
    .map((row) => row.textContent?.replace(/ /g, " "));
}

export function facts(card: HTMLElement) {
  return within(card)
    .getAllByRole("term")
    .map((term) => [term.textContent, term.nextElementSibling?.textContent]);
}

/** A sheet's task rows, without its close button. */
export function sheetRows(sheet: HTMLElement) {
  return rows(sheet).filter((text) => text !== "Close");
}
