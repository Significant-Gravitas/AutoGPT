import { expect, type Page, type Request, type Route } from "@playwright/test";
import { backendURL } from "./backend";
import type { Person } from "./fixtures";
import { authHeaders, type JourneyUser } from "./journey-user";
import { echoGraph, type Workflow } from "./library-organization";

// Organizations, their members and their workflows, set up through the API:
// the app has no page for any of them yet. Switching, and what each person
// then sees, go through the app: organization-menu.ts and library-watch.ts.
//
// Organizations are off for everyone the hosted stack serves, as in
// production. An admin turns them on for one account with a grant, as for a
// customer (grantOrgAccess); the browser gets them from the journey's
// SHOW_ORG_SETTINGS flag override, since a Playwright build serves its own
// flag values rather than the backend's answer for the account. A team
// organization is then of use only once an admin has set its plan
// (setTeamPlan), as sales does for the customer who bought it.

/** Turns organizations on for `user`, as an admin does for a customer: the
 * admin API's grant, which also drops the account's cached answer, so the
 * backend allows them at once. `admin` is a signed-in platform admin.
 * Answers whether the grant is new: an existing account
 * (PLAYWRIGHT_JOURNEY_EMAIL) may hold one of its own, which the backend
 * keeps as it is and the test must not take back. */
export async function grantOrgAccess(admin: Page, user: JourneyUser) {
  if (!user.id) throw new Error(`no user id for ${user.email} to grant`);
  const url = `/api/proxy/api/admin/org-access/users/${user.id}`;
  const before = await admin.request.get(url);
  expect(
    before.ok(),
    `reading ${user.email}'s organization access: ${before.status()} ${await before.text()}`,
  ).toBe(true);
  const { grant } = (await before.json()) as { grant: unknown };
  const response = await admin.request.put(url, {
    data: { note: "Organizations journey" },
  });
  expect(
    response.ok(),
    `turning organizations on for ${user.email}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  const status = (await response.json()) as { has_access: boolean };
  expect(status.has_access, `organizations for ${user.email}`).toBe(true);
  return grant === null;
}

/** Takes the grant back. Returns what went wrong, or null: a test's clean-up
 * notes a failure rather than failing on it. */
export async function revokeOrgAccess(admin: Page, user: JourneyUser) {
  if (!user.id) return null;
  try {
    const response = await admin.request.delete(
      `/api/proxy/api/admin/org-access/users/${user.id}`,
    );
    if (response.ok()) return null;
    return `taking organizations back from ${user.email} answered ${response.status()}`;
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    return `taking organizations back from ${user.email} failed: ${reason.split("\n")[0]}`;
  }
}

/** Gives a team organization an active plan, as an admin does once sales has
 * invoiced its buyer (docs/engineering/organizations-rollout.md). Without
 * one, its members are refused paid features in it, saving a workflow
 * included (402), and its owner holds its only seat, so nobody can be
 * invited. `seats` counts the owner. `admin` is a signed-in platform admin. */
export async function setTeamPlan(admin: Page, org: Org, seats: number) {
  const response = await admin.request.put(
    `/api/proxy/api/admin/org-plans/orgs/${org.id}`,
    {
      data: {
        tier: "BUSINESS",
        seats,
        status: "active",
        note: "Organizations journey",
      },
    },
  );
  expect(
    response.ok(),
    `setting ${org.name}'s plan: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  const { plan } = (await response.json()) as {
    plan: { in_effect: boolean } | null;
  };
  expect(plan?.in_effect, `${org.name}'s plan should be in effect`).toBe(true);
}

/** Moves a team organization's plan end date, as an admin does when sales
 * says it has ended (a date in the past: the organization turns read-only)
 * or has been renewed (a date ahead: everything works again at once).
 * Answers whether the plan is in effect afterwards. */
export async function setTeamPlanEnd(
  admin: Page,
  org: Org,
  seats: number,
  endsAt: Date,
) {
  const response = await admin.request.put(
    `/api/proxy/api/admin/org-plans/orgs/${org.id}`,
    {
      data: {
        tier: "BUSINESS",
        seats,
        status: "active",
        ends_at: endsAt.toISOString(),
        note: "Organizations journey",
      },
    },
  );
  expect(
    response.ok(),
    `ending ${org.name}'s plan on ${endsAt.toISOString()}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  const { plan } = (await response.json()) as {
    plan: { in_effect: boolean } | null;
  };
  return plan?.in_effect === true;
}

/** Adds credits to a team organization's wallet, as an admin does with
 * what an invoice bought: a team organization starts with none, and its runs
 * spend them. */
export async function addTeamCredits(admin: Page, org: Org, amount: number) {
  const response = await admin.request.post(
    `/api/proxy/api/admin/org-plans/orgs/${org.id}/credits`,
    { data: { amount, reference: `Organizations journey ${org.id}` } },
  );
  expect(
    response.ok(),
    `adding credits to ${org.name}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
}

/** Whether the backend has organizations on for the signed-in user, as its
 * flags answer says: through an admin's grant, or for every account on the
 * stack. The browser of a Playwright build doesn't read that answer. */
export async function orgsOnForAccount(page: Page) {
  const response = await page.request.get("/api/proxy/api/feature-flags");
  expect(
    response.ok(),
    `reading the account's flags: ${response.status()}`,
  ).toBe(true);
  const { flags } = (await response.json()) as {
    flags: Record<string, unknown>;
  };
  return flags.SHOW_ORG_SETTINGS === true;
}

/** What the API says to the signed-in user asking it to create a team
 * organization: refused while organizations are off for them. */
export async function askToCreateOrg(page: Page, stamp: string) {
  return page.request.post("/api/proxy/api/orgs", {
    data: { name: `Journey org ${stamp}`, slug: `journey-org-${stamp}` },
  });
}

export interface Org {
  id: string;
  name: string;
  slug: string;
  is_personal: boolean;
}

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

/** A team organization the user owns, made through the API: the journey's
 * set-up, not what it checks. The user needs organizations granted
 * (grantOrgAccess), and the organization a plan before it is used
 * (setTeamPlan). `deleteTeamOrg` deletes it. */
export async function createTeamOrg(page: Page, stamp: string) {
  // Where the backend is, before anything is made: without it, a remote
  // stack's organization couldn't be used or deleted, only left behind.
  backendURL();
  const response = await askToCreateOrg(page, stamp);
  expect(
    response.ok(),
    `creating an organization: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  return (await response.json()) as Org;
}

/** Deletes a team organization the user owns. Returns what went wrong, or
 * null: a test's clean-up notes a failure rather than failing on it. */
export async function deleteTeamOrg(page: Page, org: Org) {
  try {
    const deleted = await (await inOrg(page, org)).delete(`/orgs/${org.id}`);
    if (deleted.status() === 204) return null;
    return `deleting ${org.name} answered ${deleted.status()}`;
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    return `deleting ${org.name} failed: ${reason.split("\n")[0]}`;
  }
}

/**
 * The backend, called as a request the app makes with `org` active should
 * reach it: with the session's own token and `X-Org-Id`, and `X-Team-Id` when
 * it acts in one of the organization's teams (`teamID`). Until #17533 is
 * fixed no request the app sends names an organization, so this calls the
 * backend directly.
 */
export async function inOrg(page: Page, org: Org, teamID?: string) {
  // Its own client address, as sign-up gets: the mint is rate-limited per
  // address, and on a local stack every request comes from one.
  const minted = await page.request.get("/api/auth/token", {
    headers: authHeaders(),
  });
  expect(minted.ok(), `minting the session's token: ${minted.status()}`).toBe(
    true,
  );
  const { token } = (await minted.json()) as { token: string };
  const headers: Record<string, string> = {
    Authorization: `Bearer ${token}`,
    "X-Org-Id": org.id,
  };
  if (teamID) headers["X-Team-Id"] = teamID;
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

/** Invites `email` to the organization as its owner, through the API.
 * Answers the invitation's token, which its email links to. */
export async function invite(owner: OrgAPI, email: string) {
  const invited = await owner.post(`/orgs/${owner.org.id}/invitations`, {
    email,
  });
  expect(
    invited.ok(),
    `inviting ${email}: ${invited.status()} ${await invited.text()}`,
  ).toBe(true);
  return ((await invited.json()) as { token: string }).token;
}

/** Sends the invitation that waits for `email` again, as its owner does, which
 * gives it a new link and ends the old one. */
export async function sendInvitationAgain(owner: OrgAPI, email: string) {
  const path = `/orgs/${owner.org.id}/invitations`;
  const listed = await owner.get(path);
  expect(listed.ok(), `listing invitations: ${listed.status()}`).toBe(true);
  const waiting = (await listed.json()) as { id: string; email: string }[];
  const invitation = waiting.find((each) => each.email === email);
  expect(invitation, `the invitation for ${email} should wait`).toBeDefined();
  const sent = await owner.post(`${path}/${invitation?.id}/resend`);
  expect(
    sent.ok(),
    `sending the invitation again: ${sent.status()} ${await sent.text()}`,
  ).toBe(true);
}

/** Invites `member` and accepts as them, through the API. */
export async function addMember(owner: OrgAPI, member: Person) {
  const token = await invite(owner, member.user.email);
  const accepted = await member.page.request.post(
    `/api/proxy/api/invitations/${token}/accept`,
  );
  expect(
    accepted.ok(),
    `accepting the invitation: ${accepted.status()} ${await accepted.text()}`,
  ).toBe(true);
}

// How long no request to the organization has been out before its page counts
// as settled. The reads a switch releases come from whichever page is mounted
// when the organization's teams load (the Library, or Home once it has taken
// over), so there's no one response to wait for; this window catches the
// reads that start just after the teams arrive.
const ORG_REQUESTS_QUIET_MS = 750;

/**
 * Tracks a page's requests scoped to one organization (its X-Org-Id), so a
 * test can let them finish before it changes that organization under the
 * page. Removing a member suspends their membership first, so a request of
 * theirs still being answered then is refused, as it should be; the test has
 * to wait for its own requests, not the other way round.
 */
export function trackOrgRequests(page: Page, org: Org) {
  let inFlight = 0;
  let lastChange = Date.now();

  function isScoped(request: Request) {
    return (
      request.url().includes("/api/") &&
      request.headers()["x-org-id"] === org.id
    );
  }
  function started(request: Request) {
    if (!isScoped(request)) return;
    inFlight += 1;
    lastChange = Date.now();
  }
  function finished(request: Request) {
    if (!isScoped(request)) return;
    inFlight -= 1;
    lastChange = Date.now();
  }
  page.on("request", started);
  page.on("requestfinished", finished);
  page.on("requestfailed", finished);

  return {
    /** Waits until none of the page's requests to the organization is out,
     * then stops tracking them. */
    async settled() {
      try {
        await expect
          .poll(
            () =>
              inFlight === 0 && Date.now() - lastChange > ORG_REQUESTS_QUIET_MS,
            {
              message: `the page's requests to ${org.name} should settle`,
              timeout: 30_000,
            },
          )
          .toBe(true);
      } finally {
        page.off("request", started);
        page.off("requestfinished", finished);
        page.off("requestfailed", finished);
      }
    },
  };
}

/** Marks the refusals `refuseAsRemoved` answers, so the guard still fails a
 * real one. */
export const REFUSED_AS_REMOVED_MARK = {
  name: "x-journey-injected",
  value: "removed-member",
};
const REFUSED_AS_REMOVED = "**/api/**";

/**
 * Answers each request `page` sends naming `org` (its X-Org-Id), from now on,
 * as the backend answers someone it is removing from `org`: 403 "User is not
 * an active member of this organization" (`get_request_context`), marked with
 * REFUSED_AS_REMOVED_MARK. The backend refuses them anyway once a removal
 * starts, so a page left open in `org` is refused at its next request; how
 * soon that comes depends on how long the removal takes, so the journey
 * answers it instead, whatever the timing. It also notes when the page, once
 * refused, first sends a request naming `backTo`: where the app went back to.
 */
export async function refuseAsRemoved(page: Page, org: Org, backTo: Org) {
  const refusedAt: number[] = [];
  let wentBackAt = 0;
  async function refuse(route: Route) {
    if (route.request().headers()["x-org-id"] !== org.id) {
      return route.fallback();
    }
    refusedAt.push(Date.now());
    await route.fulfill({
      status: 403,
      contentType: "application/json",
      headers: {
        [REFUSED_AS_REMOVED_MARK.name]: REFUSED_AS_REMOVED_MARK.value,
      },
      body: JSON.stringify({
        detail: "User is not an active member of this organization",
      }),
    });
  }
  function noteWentBack(request: Request) {
    const namesBackTo = request.headers()["x-org-id"] === backTo.id;
    if (!wentBackAt && namesBackTo && refusedAt.length > 0) {
      wentBackAt = Date.now();
    }
  }
  await page.route(REFUSED_AS_REMOVED, refuse);
  page.on("request", noteWentBack);
  return {
    /** How many requests naming `org` were refused after `since` (ms). */
    refusedAfter: (since = 0) => refusedAt.filter((at) => at > since).length,
    /** When the page went back to `backTo` after a refusal; 0 until then. */
    wentBackAt: () => wentBackAt,
    async stop() {
      page.off("request", noteWentBack);
      await page.unroute(REFUSED_AS_REMOVED, refuse);
    },
  };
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
