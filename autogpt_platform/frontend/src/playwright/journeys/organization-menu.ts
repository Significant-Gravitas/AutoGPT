import { expect, type Locator, type Page } from "@playwright/test";
import type { Org } from "./organizations";

// The account menu's organization list, opened as a person opens it: the
// profile button, then their name at the top of the menu.

// One try at opening a menu waits this long at each step, all of them within
// OPEN_WITHIN_MS. The organization list may wait for someone's first page to
// settle, so it gets longer.
const TRY_MS = 2_000;
const OPEN_WITHIN_MS = 15_000;
const ORG_LIST_WITHIN_MS = 30_000;

export async function openAccountMenu(page: Page) {
  const accountMenu = page.getByTestId("account-menu-popover");
  await openWith(profileButton(page), accountMenu);
  return accountMenu;
}

export async function openOrgMenu(page: Page) {
  const trigger = page
    .getByTestId("account-menu-popover")
    .getByTestId("account-menu-org-trigger");
  const orgMenu = page.getByTestId("account-menu-org-popover");
  const heading = orgMenu.getByText("Organizations", { exact: true });
  // On someone's first page the app renders its pages again once it knows
  // their organization, closing any menu opened before then. The list shows
  // its heading only after that, so each try opens again whatever has closed
  // and waits for the heading.
  await expect(async () => {
    await openOnce(profileButton(page));
    await openOnce(trigger);
    await expect(heading).toBeVisible({ timeout: TRY_MS });
  }).toPass({ timeout: ORG_LIST_WITHIN_MS });
  return orgMenu;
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

export function orgRow(menu: Locator, org: Org) {
  return menu
    .getByRole("button")
    .filter({ has: menu.page().getByText(org.name, { exact: true }) });
}

/** The names of the organizations the menu marks as the active one. */
export async function markedActive(menu: Locator, orgs: Org[]) {
  const active = menu.page().locator('[aria-current="true"]');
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
  ).toHaveURL(/\/home(\?|$)/);
  await closeMenus(page);
  await expectMarkedActive(await openOrgMenu(page), [org], org);
  await closeMenus(page);
}

/** Closes the organization list, then the account menu: Escape closes the
 * innermost one first. */
export async function closeMenus(page: Page) {
  for (const testID of ["account-menu-org-popover", "account-menu-popover"]) {
    const menu = page.getByTestId(testID);
    if (await menu.isVisible()) await page.keyboard.press("Escape");
    await expect(menu).toBeHidden();
  }
}
