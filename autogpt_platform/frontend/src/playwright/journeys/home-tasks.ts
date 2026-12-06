import {
  expect,
  type Locator,
  type Page,
  type Request,
} from "@playwright/test";

// Home with tasks on (home/components/HomeTasks): one card at a time under
// the message box, grouped approvals with a tick each, and the team row.

/** Opens Home and returns its tasks region once the feed has drawn. */
export async function openTasksHome(page: Page) {
  await page.goto("/home");
  const region = yourTasks(page);
  await expect(region, "Home should show Your tasks").toBeVisible({
    timeout: 30_000,
  });
  await expect(
    region.getByRole("status", { name: "Loading your tasks" }),
    "Home's tasks should finish loading",
  ).toHaveCount(0, { timeout: 30_000 });
  return region;
}

export function yourTasks(page: Page) {
  return page.getByRole("region", { name: "Your tasks", exact: true });
}

/** The card's tick for one approval of a group: "Include Client 3". */
export function includeToggle(scope: Locator, title: string) {
  return scope.getByRole("checkbox", { name: `Include ${title}`, exact: true });
}

/** Every tick of a group of approvals on the card. */
export function includeToggles(scope: Locator) {
  return scope.getByRole("checkbox", { name: /^Include / });
}

/** The card's main button for approvals, which says what it will do:
 *  "Create it", "Create all 10", "Create 8 of 10". */
export function approveButton(scope: Locator) {
  return scope.getByRole("button", { name: /^\S+ (it|all \d+|\d+ of \d+)$/ });
}

/** The request a card's answer sends: one review/action for every part. */
export function isReviewAction(request: Request) {
  return (
    request.method() === "POST" &&
    new URL(request.url()).pathname === "/api/proxy/api/review/action"
  );
}

export interface ReviewAction {
  reviews: { node_exec_id: string; approved: boolean }[];
  surface?: string;
}

/** What a review/action request answered, as sent. */
export function reviewActionBody(request: Request) {
  return request.postDataJSON() as ReviewAction;
}

/** A teammate's dot in Home's team row, named "<name>: <what they do>". */
export function teamMember(page: Page, name: string) {
  return yourTasks(page).getByRole("button", {
    name: new RegExp(`^${escapeRegExp(name)}: `),
  });
}

/** The line a teammate's dot shows after their name: "Next Mon, 9:00",
 *  "Needs you", "Working"..., or null while Home shows no dot for them. It
 *  reads once and never waits long, so `expect.poll` can call it again. */
export async function teamMemberLine(page: Page, name: string) {
  const member = teamMember(page, name);
  if ((await member.count()) === 0) return null;
  // The row can redraw between the count and the read: that reads as null.
  const label = await member
    .first()
    .getAttribute("aria-label", { timeout: 1_000 })
    .catch(() => null);
  return label?.slice(`${name}: `.length) ?? null;
}

function escapeRegExp(text: string) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
