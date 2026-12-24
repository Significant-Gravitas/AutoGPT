import type { BrowserContext } from "@playwright/test";
import { Key } from "../../services/storage/local-storage";

/**
 * Marks today's out-of-credits prompt shown, in every page `context` opens.
 * `DailyTopUpAutoOpener` opens it over the page once a day, on the first
 * page that finds the active balance empty: a team organization's, for one.
 */
export async function markTopUpPromptSeen(context: BrowserContext) {
  await context.addInitScript((key) => {
    try {
      window.localStorage.setItem(key, new Date().toDateString());
    } catch {
      // Opaque origins (about:blank, data:) have no storage.
    }
  }, Key.TOP_UP_MODAL_LAST_SHOWN);
}
