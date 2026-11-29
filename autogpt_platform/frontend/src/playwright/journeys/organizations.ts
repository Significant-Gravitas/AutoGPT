import {
  expect,
  type Browser,
  type BrowserContext,
  type Locator,
  type Page,
  type Request,
  type Response,
} from "@playwright/test";
import { markChangelogSeen } from "../utils/changelog";
import { backendURL } from "./backend";
import { serveHostedFlags } from "./fixtures";
import { type ExpectedResponse, watchForUnexpectedErrors } from "./guard";
import {
  authHeaders,
  type JourneyUser,
  provisionNewJourneyUser,
} from "./journey-user";
import { echoGraph, type Workflow } from "./library-organization";
import { JOURNEY_USER_AGENT } from "./user-agent";

// The organizations journey's steps. Organizations, invitations and members
// are set up through the API, since the app has no page for any of them yet;
// switching and everything the person then sees go through the app.

export interface Org {
  id: string;
  name: string;
  slug: string;
  is_personal: boolean;
}

export interface Person {
  page: Page;
  user: JourneyUser;
}

// ── Organizations, through the API ─────────────────────────────────────

/** The organizations the signed-in user is in: what the account menu lists. */
export async function listOrgs(page: Page) {
  const response = await page.request.get("/api/proxy/api/orgs");
  expect(response.ok(), `listing organizations: ${response.status()}`).toBe(
    true,
  );
  return (await response.json()) as Org[];
}

export async function personalOrg(page: Page) {
  const personal = (await listOrgs(page)).filter((org) => org.is_personal);
  const [only] = personal;
  if (!only || personal.length !== 1) {
    throw new Error(
      `a new user should have one personal organization, has ${JSON.stringify(personal)}`,
    );
  }
  return only;
}

/** A team organization the user owns, made through the API: the account
 * menu's "Create organization" does nothing yet. */
export async function createTeamOrg(page: Page, stamp: string) {
  const response = await page.request.post("/api/proxy/api/orgs", {
    data: { name: `Journey org ${stamp}`, slug: `journey-org-${stamp}` },
  });
  expect(
    response.ok(),
    `creating an organization: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  return (await response.json()) as Org;
}

/**
 * The API as the app would call it with `org` active. The app names no
 * organization on its requests yet, and its proxy would drop one if it did,
 * so this calls the backend itself, with the session's own token.
 */
export async function inOrg(page: Page, org: Org) {
  // Its own client address, as sign-up gets: the mint is rate-limited per
  // address, and on a local stack every request comes from one.
  const minted = await page.request.get("/api/auth/token", {
    headers: authHeaders(),
  });
  expect(minted.ok(), `minting the session's token: ${minted.status()}`).toBe(
    true,
  );
  const { token } = (await minted.json()) as { token: string };
  const headers = { Authorization: `Bearer ${token}`, "X-Org-Id": org.id };
  const url = (path: string) => `${backendURL()}/api${path}`;
  return {
    org,
    get: (path: string) => page.request.get(url(path), { headers }),
    post: (path: string, data?: unknown) =>
      page.request.post(url(path), { headers, data }),
    delete: (path: string) => page.request.delete(url(path), { headers }),
  };
}

export type OrgAPI = Awaited<ReturnType<typeof inOrg>>;

/** A workflow made in the organization, as saving one there would make it:
 * outside any team, so every member of the organization may open it. */
export async function createWorkflowIn(
  api: OrgAPI,
  name: string,
): Promise<Workflow> {
  const response = await api.post("/graphs", {
    source: "upload",
    graph: echoGraph(name),
  });
  expect(
    response.ok(),
    `creating ${name} in ${api.org.name}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  const graph = (await response.json()) as { id: string; version: number };
  const entry = await api.get(`/library/agents/by-graph/${graph.id}`);
  expect(entry.ok(), `reading ${name}'s Library entry: ${entry.status()}`).toBe(
    true,
  );
  return {
    name,
    graphID: graph.id,
    graphVersion: graph.version,
    libraryAgentID: ((await entry.json()) as { id: string }).id,
  };
}

/** Invites `member` and accepts as them, as an emailed invitation would be:
 * the app has no page to send or accept one. */
export async function addMember(owner: OrgAPI, member: Person) {
  const invited = await owner.post(`/orgs/${owner.org.id}/invitations`, {
    email: member.user.email,
  });
  expect(
    invited.ok(),
    `inviting ${member.user.email}: ${invited.status()} ${await invited.text()}`,
  ).toBe(true);
  const { token } = (await invited.json()) as { token: string };
  const accepted = await member.page.request.post(
    `/api/proxy/api/invitations/${token}/accept`,
  );
  expect(
    accepted.ok(),
    `accepting the invitation: ${accepted.status()} ${await accepted.text()}`,
  ).toBe(true);
}

export async function removeMember(owner: OrgAPI, member: Person) {
  if (!member.user.id) throw new Error("the member's sign-up returned no id");
  const removed = await owner.delete(
    `/orgs/${owner.org.id}/members/${member.user.id}`,
  );
  expect(
    removed.status(),
    `removing ${member.user.email}: ${await removed.text()}`,
  ).toBe(204);
}

// ── The account menu's organizations ───────────────────────────────────

/** Opens the organization list the way a person does: the profile button,
 * then their name at the top of the menu. */
export async function openOrgMenu(page: Page) {
  const accountMenu = page.getByTestId("account-menu-popover");
  const orgMenu = page.getByTestId("account-menu-org-popover");
  // A click that lands before the sidebar has hydrated does nothing.
  await expect(async () => {
    if (!(await accountMenu.isVisible())) {
      await page.getByRole("button", { name: "Open profile menu" }).click();
    }
    await expect(accountMenu).toBeVisible({ timeout: 2_000 });
  }).toPass({ timeout: 15_000 });
  await expect(async () => {
    if (!(await orgMenu.isVisible())) {
      await accountMenu.getByTestId("account-menu-org-trigger").click();
    }
    await expect(orgMenu).toBeVisible({ timeout: 2_000 });
  }).toPass({ timeout: 15_000 });
  await expect(
    orgMenu.getByText("Organizations", { exact: true }),
  ).toBeVisible();
  return orgMenu;
}

export function orgRow(menu: Locator, org: Org) {
  return menu
    .getByRole("button")
    .filter({ has: menu.page().getByText(org.name, { exact: true }) });
}

/** The names of the organizations the menu ticks as active. */
export async function tickedOrgs(menu: Locator, orgs: Org[]) {
  const ticked: string[] = [];
  for (const org of orgs) {
    if ((await orgRow(menu, org).locator('[data-slot="icon"]').count()) > 0) {
      ticked.push(org.name);
    }
  }
  return ticked;
}

export async function expectTicked(menu: Locator, orgs: Org[], active: Org) {
  await expect
    .poll(() => tickedOrgs(menu, orgs), {
      message: `the menu should tick ${active.name} as the active organization`,
    })
    .toEqual([active.name]);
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

// ── What the page sends and shows ──────────────────────────────────────

/** The Library page's read of its list of workflows. */
export function isLibraryListRead(request: Request) {
  return (
    request.method() === "GET" &&
    new URL(request.url()).pathname === "/api/proxy/api/library/agents"
  );
}

/** The builder's read of the workflow it opens. */
export function isWorkflowRead(workflow: Workflow) {
  return (response: Response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname ===
      `/api/proxy/api/graphs/${workflow.graphID}`;
}

/** The workflow page's read of its Library entry. */
export function isLibraryEntryRead(workflow: Workflow) {
  return (response: Response) =>
    response.request().method() === "GET" &&
    new URL(response.url()).pathname ===
      `/api/proxy/api/library/agents/${workflow.libraryAgentID}`;
}

/** The organization a request names, or "none". */
export function orgNamedBy(request: Request) {
  return request.headers()["x-org-id"] ?? "none";
}

interface Shown {
  /** The organization the app had active (what it keeps in local storage). */
  org: string | null;
  /** The Library entries of the cards on the page. */
  cards: string[];
}

/**
 * Records, each time either changes, which organization the app has active
 * and which Library cards the page shows: from the first paint when added as
 * an init script, or from now when evaluated in a page. Read with
 * `shownCards`.
 */
export function watchShownCards() {
  const host = window as unknown as { __orgJourneyShown?: Shown[] };
  if (host.__orgJourneyShown) return;
  const shown: Shown[] = [];
  host.__orgJourneyShown = shown;
  let last: string | null = null;
  function activeOrg() {
    try {
      return window.localStorage.getItem("active-org-id");
    } catch {
      return null;
    }
  }
  function record() {
    const entry = {
      org: activeOrg(),
      cards: Array.from(
        document.querySelectorAll('[data-testid="library-agent-card"]'),
        (card) => card.getAttribute("data-agent-id") ?? "",
      ).sort(),
    };
    const key = JSON.stringify(entry);
    if (key === last) return;
    last = key;
    shown.push(entry);
  }
  new MutationObserver(record).observe(document, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["data-agent-id"],
  });
  record();
}

export async function shownCards(page: Page) {
  return page.evaluate(
    () =>
      (window as unknown as { __orgJourneyShown?: Shown[] })
        .__orgJourneyShown ?? [],
  );
}

/** How often the page showed `workflow` while `org` was the active one. */
export function timesShownIn(timeline: Shown[], org: Org, workflow: Workflow) {
  return timeline.filter(
    (entry) =>
      entry.org === org.id && entry.cards.includes(workflow.libraryAgentID),
  ).length;
}

/**
 * What went wrong as the Library changed over from `stale` to `fresh` once
 * `org` became the active organization. The list may still hold `stale` in
 * the render that makes the switch, but it must clear before `fresh` comes,
 * never show the two together, and never bring `stale` back.
 */
export function staleShowings(
  timeline: Shown[],
  org: Org,
  stale: Workflow,
  fresh: Workflow,
) {
  const problems: string[] = [];
  let cleared = false;
  let seenStale = false;
  for (const { org: active, cards } of timeline) {
    if (active !== org.id) continue;
    const showsStale = cards.includes(stale.libraryAgentID);
    const showsFresh = cards.includes(fresh.libraryAgentID);
    if (showsStale && showsFresh) {
      problems.push(`${stale.name} beside ${fresh.name}`);
    } else if (showsStale && cleared) {
      problems.push(`${stale.name} back after the list had cleared`);
    } else if (showsFresh && seenStale && !cleared) {
      problems.push(`${stale.name} kept on show until ${fresh.name} came`);
    }
    if (showsStale) seenStale = true;
    if (!showsStale) cleared = true;
  }
  return problems;
}

/**
 * Marks today's out-of-credits prompt shown, in every page `context` opens.
 * Once a new team organization really is the active one, its empty balance
 * opens that prompt over the page on the day's first load
 * (`DailyTopUpAutoOpener`).
 */
export async function skipDailyTopUpPrompt(context: BrowserContext) {
  await context.addInitScript(() => {
    try {
      // Key.TOP_UP_MODAL_LAST_SHOWN in services/storage/local-storage.ts.
      window.localStorage.setItem(
        "top-up-modal-last-shown",
        new Date().toDateString(),
      );
    } catch {
      // Opaque origins (about:blank, data:) have no storage.
    }
  });
}

// ── Another person ─────────────────────────────────────────────────────

/**
 * A brand-new user, signed in, in a browser of their own that gets what the
 * journey's own context gets: its user agent and flags, the changelog marked
 * seen, and a guard whose findings fail the journey.
 */
export async function asAnotherPerson(
  browser: Browser,
  options: {
    baseURL: string | undefined;
    flagOverrides: Record<string, unknown>;
    expectedResponses: ExpectedResponse[];
  },
  body: (person: Person) => Promise<void>,
) {
  const context = await browser.newContext({
    baseURL: options.baseURL,
    bypassCSP: true,
    userAgent: JOURNEY_USER_AGENT,
  });
  const guard = watchForUnexpectedErrors(context, options.expectedResponses);
  try {
    await markChangelogSeen(context);
    await serveHostedFlags(context, options.flagOverrides);
    await skipDailyTopUpPrompt(context);
    const page = await context.newPage();
    await body({ page, user: await provisionNewJourneyUser(page) });
    const problems = await guard.collect();
    expect(
      problems,
      `the other person hit ${problems.length} unexpected error(s):\n\n` +
        problems.join("\n\n"),
    ).toEqual([]);
  } finally {
    await context.close();
  }
}
