import { expect, type Locator, type Page } from "@playwright/test";
import type { Org } from "./organizations";

// The account menu's organization list, opened as a person opens it: the
// profile button, then their name at the top of the menu.

export async function openAccountMenu(page: Page) {
  const accountMenu = page.getByTestId("account-menu-popover");
  await openWith(
    page.getByRole("button", { name: "Open profile menu" }),
    accountMenu,
  );
  return accountMenu;
}

export async function openOrgMenu(page: Page) {
  const accountMenu = await openAccountMenu(page);
  const orgMenu = page.getByTestId("account-menu-org-popover");
  await openWith(accountMenu.getByTestId("account-menu-org-trigger"), orgMenu);
  await expect(
    orgMenu.getByText("Organizations", { exact: true }),
  ).toBeVisible();
  return orgMenu;
}

// A click that lands before the sidebar has hydrated does nothing, so the
// trigger is clicked until it says its menu is open. Asking the trigger, not
// the menu, never clicks shut a menu that is still opening.
export async function openWith(trigger: Locator, menu: Locator) {
  await expect(async () => {
    if ((await trigger.getAttribute("aria-expanded")) !== "true") {
      await trigger.click();
    }
    await expect(trigger).toHaveAttribute("aria-expanded", "true", {
      timeout: 2_000,
    });
  }).toPass({ timeout: 15_000 });
  await expect(menu).toBeVisible();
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
 * the new one (useOrganizationNavigation); the menus are then closed. */
export async function switchOrganization(page: Page, menu: Locator, org: Org) {
  await orgRow(menu, org).click();
  await expect(
    page,
    `switching to ${org.name} should open Home in it`,
  ).toHaveURL(/\/home(\?|$)/);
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
