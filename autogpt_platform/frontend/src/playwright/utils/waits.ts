import { errors, expect, type Locator } from "@playwright/test";

// Playwright's isVisible() and isHidden() answer at once and ignore their
// `timeout`, so they can't wait for something that shows a moment late.
// These can.

/**
 * Whether `locator` shows within `timeout` ms, for something optional that
 * can arrive a moment late, such as a toast after a save. Only running out
 * of time counts as "no"; any other error is thrown.
 */
export async function showsWithin(locator: Locator, timeout: number) {
  return reachesWithin(locator, "visible", timeout);
}

/**
 * Whether `locator` hides within `timeout` ms, for something an action should
 * clear once it settles, such as an error card after Try Again. Only running
 * out of time counts as "no"; any other error is thrown.
 */
export async function hidesWithin(locator: Locator, timeout: number) {
  return reachesWithin(locator, "hidden", timeout);
}

async function reachesWithin(
  locator: Locator,
  state: "visible" | "hidden",
  timeout: number,
) {
  try {
    await locator.waitFor({ state, timeout });
    return true;
  } catch (error) {
    if (error instanceof errors.TimeoutError) return false;
    throw error;
  }
}

// A click on a page still hydrating can be lost: the trigger has no handler
// yet, or the hydration the press sets off moves it before the release.
export async function clickUntilOpen(trigger: Locator, dialog: Locator) {
  await expect(async () => {
    if (!(await dialog.isVisible())) await trigger.click({ timeout: 2_000 });
    await expect(dialog).toBeVisible({ timeout: 2_000 });
  }).toPass({ timeout: 20_000 });
}

/**
 * Waits until one of `outcomes` holds and returns its name, for an action
 * that can end in more than one state: a dialog that asks for more, or the
 * run it would otherwise start. Each check must answer at once (isVisible(),
 * the URL), so one poll reads them all and nothing is left waiting once this
 * returns. When two hold together, the one listed first wins.
 */
export async function waitForFirst<Name extends string>(
  outcomes: Record<Name, () => boolean | Promise<boolean>>,
  { timeout, message }: { timeout: number; message: string },
): Promise<Name> {
  const names = Object.keys(outcomes) as Name[];
  const seen: { first?: Name } = {};
  await expect
    .poll(
      async () => {
        for (const name of names) {
          if (await outcomes[name]()) {
            seen.first = name;
            return true;
          }
        }
        return false;
      },
      { message, timeout, intervals: [100, 250] },
    )
    .toBe(true);
  if (!seen.first) throw new Error(message);
  return seen.first;
}
