import {
  expect,
  type Locator,
  type Page,
  type Request,
  type Route,
} from "@playwright/test";

// Home with tasks on (home/components/HomeTasks): a heading that sums up the
// page, then the sections Needs you (one decision at a time), Ready for you,
// In motion and Every week, grouped approvals with a tick each, and the team.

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

/** One of Home's sections by its heading: "Needs you", "Ready for you",
 *  "In motion", "Every week" or "Your team". */
export function homeSection(page: Page, name: string) {
  return yourTasks(page).getByRole("region", { name, exact: true });
}

/** The heading that sums up Home: "One decision is waiting". */
export function homeHeading(page: Page) {
  return yourTasks(page).getByRole("heading", { level: 2 }).first();
}

/** The first visit's starter card, named by its ask. */
export function starterCard(page: Page, ask: string) {
  return yourTasks(page).getByRole("article", { name: ask, exact: true });
}

/** Checks the card spans Home's column (the tasks region's one child, which
 *  sets Home's width), give or take a pixel of rounding. */
export async function expectHomeWide(card: Locator, page: Page) {
  const column = yourTasks(page).locator("> div").first();
  const [cardBox, columnBox] = await Promise.all([
    card.boundingBox(),
    column.boundingBox(),
  ]);
  expect(cardBox, "the card should be on the page").not.toBeNull();
  expect(columnBox, "Home's column should be on the page").not.toBeNull();
  expect(
    Math.abs(cardBox!.width - columnBox!.width),
    `the card (${cardBox!.width}px) should span Home (${columnBox!.width}px)`,
  ).toBeLessThan(2);
}

/** Checks the card takes one of the two columns Home's card grids have from
 *  780 px of Home's width (two cards to a row, 14 px apart), as a lone
 *  result does: a card with nothing on its right is never stretched across
 *  Home with an empty half. Give or take a pixel of rounding each side. */
export async function expectHalfHome(card: Locator, page: Page) {
  const column = yourTasks(page).locator("> div").first();
  const [cardBox, columnBox] = await Promise.all([
    card.boundingBox(),
    column.boundingBox(),
  ]);
  expect(cardBox, "the card should be on the page").not.toBeNull();
  expect(columnBox, "Home's column should be on the page").not.toBeNull();
  expect(
    columnBox!.width,
    "Home should be wide enough for two cards to a row",
  ).toBeGreaterThanOrEqual(780);
  const half = (columnBox!.width - 14) / 2;
  expect(
    Math.abs(cardBox!.width - half),
    `the card (${cardBox!.width}px) should take half of Home (${half}px)`,
  ).toBeLessThan(2);
}

/** Checks In motion lists one task, with its steps' meter out of `total`
 *  ("1 of 3 done", as the chat's card counts it), `done` of them done when
 *  given, and that the heading counts it, never "You're clear". */
export async function expectOneTaskInMotion(
  page: Page,
  total: number,
  done?: number,
) {
  const motion = homeSection(page, "In motion");
  await expect(
    motion.getByRole("listitem"),
    "In motion should list the task",
  ).toHaveCount(1);
  const meter = motion.getByRole("progressbar");
  await expect(meter, "the row's meter counts its steps").toHaveAttribute(
    "aria-valuemax",
    String(total),
  );
  const count = new RegExp(`^${done ?? `[0-${total}]`} of ${total} done$`);
  await expect(meter).toHaveAttribute("aria-valuetext", count);
  await expect(motion.getByText(count)).toBeVisible();
  await expect(
    homeHeading(page),
    "the heading counts the task in motion, never You're clear",
  ).toHaveText("One task is in motion");
}

const HOME_FEED = "**/api/proxy/api/tasks/home";

/** Holds the page's reads of Home's feed until `release()`. `started`
 *  settles once the page asks for one. The test's own reads (`homeFeed`)
 *  go around the page and are not held. */
export async function holdHomeFeed(page: Page) {
  let open = () => {};
  const gate = new Promise<void>((resolve) => {
    open = resolve;
  });
  async function hold(route: Route) {
    await gate;
    // The page may have moved on, and dropped the request, meanwhile.
    await route.continue().catch(() => undefined);
  }
  const started = page.waitForRequest(
    (request) =>
      new URL(request.url()).pathname === "/api/proxy/api/tasks/home",
    { timeout: 30_000 },
  );
  void started.catch(() => undefined);
  await page.route(HOME_FEED, hold);
  return {
    started,
    async release() {
      open();
      await page.unroute(HOME_FEED, hold);
    },
  };
}

/** Holds the page's "seen" posts for one task until `release()`: a result
 *  that page shows stays new a while, for Home in another tab to show. The
 *  post is only late, never dropped or answered by the test. */
export async function holdSeen(page: Page, taskID: string) {
  const path = `**/api/proxy/api/tasks/${taskID}/seen`;
  let open = () => {};
  const gate = new Promise<void>((resolve) => {
    open = resolve;
  });
  async function hold(route: Route) {
    await gate;
    await route.continue().catch(() => undefined);
  }
  await page.route(path, hold);
  return {
    async release() {
      open();
      await page.unroute(path, hold);
    },
  };
}

/** A result card under Ready for you, by the words it leads with. */
export function readyResult(page: Page, lead: string) {
  return homeSection(page, "Ready for you").getByRole("article", {
    name: lead,
    exact: true,
  });
}

/** Records each read of Home's feed the page makes from now on, with when
 *  it landed, into `reads`. */
export function recordHomeReads<Feed>(
  page: Page,
  reads: { at: number; feed: Feed }[],
) {
  page.on("response", async (response) => {
    if (new URL(response.url()).pathname !== "/api/proxy/api/tasks/home") {
      return;
    }
    if (response.request().method() !== "GET" || !response.ok()) return;
    const at = Date.now();
    const feed = (await response.json().catch(() => null)) as Feed | null;
    if (feed) reads.push({ at, feed });
  });
}

/** The card's tick for one approval of a group: "Include Client 3". A
 *  group shows its first three parts; call `showEveryPart` first for the
 *  rest. */
export function includeToggle(scope: Locator, title: string) {
  return scope.getByRole("checkbox", { name: `Include ${title}`, exact: true });
}

/** Every tick of a group of approvals on the card, of the parts shown. */
export function includeToggles(scope: Locator) {
  return scope.getByRole("checkbox", { name: /^Include / });
}

/** Presses "Show N more" under a group's first three parts, when there are
 *  more, so every part's row and tick is on the card. */
export async function showEveryPart(scope: Locator) {
  const more = scope.getByRole("button", { name: /^Show \d+ more$/ });
  if ((await more.count()) === 0) return;
  await more.click();
  await expect(more, "every part should show").toHaveCount(0);
}

/** One part's row of a group, by the part's title. */
export function partRow(scope: Locator, title: string) {
  // A `has` locator is read inside each row, so it starts from the page.
  return scope.getByRole("listitem").filter({
    has: scope.page().getByRole("checkbox", {
      name: `Include ${title}`,
      exact: true,
    }),
  });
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

/** A teammate's dot in Home's team row, named "<name>, <what they do>". */
export function teamMember(page: Page, name: string) {
  return yourTasks(page).getByRole("button", {
    name: new RegExp(`^${escapeRegExp(name)}, `),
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
  return label?.slice(`${name}, `.length) ?? null;
}

function escapeRegExp(text: string) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
