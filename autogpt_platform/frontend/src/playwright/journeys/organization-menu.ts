import { expect, type Locator, type Page } from "@playwright/test";
import type { Org } from "./organizations";

// The account menu, where the open place is the card at the top and the others
// are listed under it.

// One try at opening a menu waits this long at each step, all of them within
// OPEN_WITHIN_MS. The organization list may wait for someone's first page to
// settle, so it gets longer.
const TRY_MS = 2_000;
const OPEN_WITHIN_MS = 15_000;
const ORG_LIST_WITHIN_MS = 30_000;
// After a switch the app is built anew, then Home's scripts load: a busy CI
// machine can need longer for both than the usual wait.
export const HOME_WITHIN_MS = 30_000;

const ACTIVE = '[data-org-id][aria-current="true"]';

export async function openAccountMenu(page: Page) {
  const accountMenu = page.getByTestId("account-menu-popover");
  await openWith(profileButton(page), accountMenu);
  return accountMenu;
}

/** The account menu, once it says where the person is. */
export async function openOrgMenu(page: Page) {
  const menu = page.getByTestId("account-menu-popover");
  // On someone's first page the app renders its pages again once it knows
  // their organization, closing any menu opened before then. The one that is
  // open is marked only after that, so each try opens again whatever has
  // closed and waits for the mark.
  await expect(async () => {
    await openOnce(profileButton(page));
    await expect(menu.locator(ACTIVE)).toBeVisible({ timeout: TRY_MS });
  }).toPass({ timeout: ORG_LIST_WITHIN_MS });
  return menu;
}

// A click that lands before the sidebar has hydrated does nothing, so the
// trigger is clicked until it says its menu is open. Asking the trigger, not
// the menu, never clicks shut a menu that is still opening.
export async function openWith(trigger: Locator, menu: Locator) {
  await expect(() => openOnce(trigger)).toPass({ timeout: OPEN_WITHIN_MS });
  await expect(menu).toBeVisible();
}

// One try: a click unless the trigger says its menu is open, then a short
// wait for it to say so. Each step is bounded, so a trigger the app renders
// away fails the try rather than holding it.
async function openOnce(trigger: Locator) {
  const expanded = await trigger.getAttribute("aria-expanded", {
    timeout: TRY_MS,
  });
  if (expanded !== "true") await trigger.click({ timeout: TRY_MS });
  await expect(trigger).toHaveAttribute("aria-expanded", "true", {
    timeout: TRY_MS,
  });
}

function profileButton(page: Page) {
  return page.getByRole("button", { name: "Open profile menu" });
}

/** On a phone the menu lists no other place: this chip on the page says where
 * the person is, and opens a sheet with the others. */
export function placeChip(page: Page) {
  return page.getByTestId("place-chip");
}

/** The sheet the chip opens, titled `place`: the open organization's name, or
 * "Personal". */
export async function openPlaceSheet(page: Page, place: string) {
  const sheet = page.getByRole("dialog", { name: place, exact: true });
  await openWith(placeChip(page), sheet);
  return sheet;
}

/** Switches to `org` from the open sheet. Home opens there, and the chip then
 * reads `place`. */
export async function switchFromPlaceSheet(
  page: Page,
  sheet: Locator,
  org: Org,
  place: string,
) {
  await orgRow(sheet, org).click();
  await expect(page, `switching to ${place} should open Home`).toHaveURL(
    /\/home(\?|$)/,
    { timeout: HOME_WITHIN_MS },
  );
  await expect(sheet).toBeHidden();
  await expect(
    placeChip(page),
    `on Home the chip should say that ${place} is open`,
  ).toContainText(place);
}

/** The organization in the menu: the open one's card, or its row in the list.
 * By its id: a person's own goes by their name there. */
export function orgRow(menu: Locator, org: Org) {
  return menu.locator(`[data-org-id="${org.id}"]`);
}

/** The names of the organizations the menu marks as the active one. */
export async function markedActive(menu: Locator, orgs: Org[]) {
  const active = menu.page().locator(ACTIVE);
  const marked: string[] = [];
  for (const org of orgs) {
    if ((await orgRow(menu, org).and(active).count()) > 0) {
      marked.push(org.name);
    }
  }
  return marked;
}

export async function expectMarkedActive(
  menu: Locator,
  orgs: Org[],
  active: Org,
) {
  await expect
    .poll(() => markedActive(menu, orgs), {
      message: `the menu should mark ${active.name} as the active organization`,
    })
    .toEqual([active.name]);
}

/** Switches to `org` in the open list, as a person does. The app closes the
 * list, drops what it held for the organization it leaves and opens Home in
 * the new one (useOrganizationNavigation). Home opens on any switch, so the
 * list is opened again there to see `org` marked as the active one; the menus
 * are then closed. */
export async function switchOrganization(page: Page, menu: Locator, org: Org) {
  await orgRow(menu, org).click();
  await expect(
    page,
    `switching to ${org.name} should open Home in it`,
  ).toHaveURL(/\/home(\?|$)/, { timeout: HOME_WITHIN_MS });
  await closeMenus(page);
  await expectMarkedActive(await openOrgMenu(page), [org], org);
  await closeMenus(page);
}

export async function closeMenus(page: Page) {
  const menu = page.getByTestId("account-menu-popover");
  if (await menu.isVisible()) await page.keyboard.press("Escape");
  await expect(menu).toBeHidden();
}
