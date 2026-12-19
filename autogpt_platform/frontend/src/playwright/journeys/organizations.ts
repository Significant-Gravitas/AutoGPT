import { expect, type APIResponse, type Page } from "@playwright/test";
import { backendURL } from "./backend";
import type { Person } from "./fixtures";
import { withJourneyDatabase } from "./journey-database";
import { authHeaders, type JourneyUser } from "./journey-user";
import { echoGraph, type Workflow } from "./library-organization";

// Organizations, their members and their workflows, set up through the API
// (a team organization itself in the database): the app has no page for any
// of them yet. Switching, and what each person then sees, go through the app:
// organization-menu.ts and library-watch.ts.
//
// Organizations are off for everyone the hosted stack serves, as in
// production. An admin turns them on for one account with a grant, as for a
// customer (grantOrgAccess), which also switches on the team organizations
// the account owns, so the people it invites get them too.

const JOURNEY_NOTE = { note: "Organizations journey" };

/** What an admin sees of an account's organizations: its own grant, if any,
 * and the switch of each team organization it owns. */
export interface OrgAccessState {
  grant: unknown;
  owned_organizations: { org_id: string; enabled: boolean }[];
}

export async function orgAccessOf(admin: Page, user: JourneyUser) {
  const response = await admin.request.get(accessURL(user));
  expect(
    response.ok(),
    `reading ${user.email}'s organization access: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  return (await response.json()) as OrgAccessState;
}

/** Turns organizations on for `user`, as an admin does for a customer: the
 * admin API's grant, which also switches on the team organizations `user`
 * owns now and drops the account's cached answer, so the backend allows
 * them at once. `admin` is a signed-in platform admin. */
export async function grantOrgAccess(admin: Page, user: JourneyUser) {
  const response = await admin.request.put(accessURL(user), {
    data: JOURNEY_NOTE,
  });
  expect(
    response.ok(),
    `turning organizations on for ${user.email}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  const status = (await response.json()) as { has_access: boolean };
  expect(status.has_access, `organizations for ${user.email}`).toBe(true);
}

/** Puts `user`'s organizations back as `before` found them, for an existing
 * account (PLAYWRIGHT_JOURNEY_EMAIL) as much as a new one: the grant is
 * taken back only if it had none, and each team organization it owned then
 * is switched as it was, since a grant and taking one back switch them all.
 * Each step is tried whatever the one before answered: a revoke that fails
 * after switching the organizations off still has them switched back.
 * Returns what went wrong, or null: a test's clean-up notes a failure rather
 * than failing on it. */
export async function restoreOrgAccess(
  admin: Page,
  user: JourneyUser,
  before: OrgAccessState,
) {
  const problems: string[] = [];
  if (before.grant === null) {
    const problem = await problemOf(
      `taking organizations back from ${user.email}`,
      () => admin.request.delete(accessURL(user)),
    );
    if (problem) problems.push(problem);
  }
  let now: OrgAccessState;
  try {
    now = await orgAccessOf(admin, user);
  } catch (error) {
    problems.push(`reading ${user.email}'s organizations: ${firstLine(error)}`);
    return problems.join("; ");
  }
  for (const org of before.owned_organizations) {
    const current = now.owned_organizations.find(
      (owned) => owned.org_id === org.org_id,
    );
    if (!current || current.enabled === org.enabled) continue;
    const url = `/api/proxy/api/internal/admin/org-access/orgs/${org.org_id}`;
    const problem = await problemOf(
      `switching organization ${org.org_id} back`,
      () =>
        org.enabled
          ? admin.request.put(url, { data: JOURNEY_NOTE })
          : admin.request.delete(url),
    );
    if (problem) problems.push(problem);
  }
  return problems.length ? problems.join("; ") : null;
}

async function problemOf(what: string, send: () => Promise<APIResponse>) {
  try {
    const response = await send();
    return response.ok() ? null : `${what} answered ${response.status()}`;
  } catch (error) {
    return `${what} failed: ${firstLine(error)}`;
  }
}

function firstLine(error: unknown) {
  return (error instanceof Error ? error.message : String(error)).split(
    "\n",
  )[0];
}

function accessURL(user: JourneyUser) {
  if (!user.id) throw new Error(`no user id for ${user.email}`);
  return `/api/proxy/api/internal/admin/org-access/users/${user.id}`;
}

export interface Org {
  id: string;
  name: string;
  slug: string;
  is_personal: boolean;
}

/** The organizations the signed-in user is in: what the account menu lists. */
export async function listOrgs(page: Page) {
  const response = await page.request.get("/api/proxy/api/internal/orgs");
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

/**
 * Why this run can't make a team organization, or undefined when it can.
 * Making one writes the stack's database (see createTeamOrg), which needs
 * PLAYWRIGHT_JOURNEY_DATABASE_URL or DATABASE_URL; a preview has neither.
 */
export function teamOrgUnavailable(): string | undefined {
  if (process.env.PLAYWRIGHT_JOURNEY_DATABASE_URL ?? process.env.DATABASE_URL) {
    return undefined;
  }
  return (
    "making a team organization writes the stack's database: set " +
    "PLAYWRIGHT_JOURNEY_DATABASE_URL (or DATABASE_URL) to the stack's"
  );
}

/** A team organization the user owns. The hosted stack refuses to create one
 * unless organizations are on for the account (`orgs/rollout.py`), so it is
 * made the way an operator would, in the stack's database: the rows
 * `create_org` in `orgs/db.py` writes. Until an admin's grant switches it on
 * (grantOrgAccess), neither its owner nor anyone in it can use it.
 * `deleteTeamOrg` deletes it through the API, which stays open either way. */
export async function createTeamOrg(page: Page, stamp: string) {
  // Where the backend is, before anything is made: without it, a remote
  // stack's organization couldn't be used or deleted, only left behind.
  backendURL();
  const personal = await personalOrg(page);
  const name = `Journey org ${stamp}`;
  const slug = `journey-org-${stamp}`;
  const org = await withJourneyDatabase("making a team organization", (db) =>
    db.query<Org>(TEAM_ORG_INSERT, [personal.id, name, slug]),
  );
  expect(
    org.rows,
    `making a team organization for the owner of ${personal.id}`,
  ).toHaveLength(1);
  return org.rows[0];
}

// $1 the owner's personal organization, $2 the name, $3 the slug. One
// statement, so it lands whole or not at all. Every value create_org sets is
// written here too, defaults included, so a changed default can't make the
// two differ.
const TEAM_ORG_INSERT = `
WITH owner AS (
  SELECT "userId" FROM platform."OrgMember"
  WHERE "orgId" = $1 AND "isOwner" AND status = 'ACTIVE'
), org AS (
  INSERT INTO platform."Organization"
    (id, name, slug, "isPersonal", settings, "bootstrapUserId", "updatedAt")
  SELECT gen_random_uuid()::text, $2, $3, false, '{}'::jsonb, "userId", now()
  FROM owner
  RETURNING id, name, slug, "isPersonal", "bootstrapUserId" AS owner
), member AS (
  INSERT INTO platform."OrgMember"
    (id, "orgId", "userId", "isOwner", "isAdmin", status, "updatedAt")
  SELECT gen_random_uuid()::text, id, owner, true, true, 'ACTIVE'::platform."OrgMemberStatus", now()
  FROM org
), team AS (
  INSERT INTO platform."Team"
    (id, name, "orgId", "isDefault", "joinPolicy", "createdByUserId",
     "updatedAt")
  SELECT gen_random_uuid()::text, 'Default', id, true, 'OPEN'::platform."TeamJoinPolicy", owner, now()
  FROM org
  RETURNING id, "createdByUserId" AS owner
), team_member AS (
  INSERT INTO platform."TeamMember"
    (id, "teamId", "userId", "isAdmin", status, "updatedAt")
  SELECT gen_random_uuid()::text, id, owner, true, 'ACTIVE'::platform."OrgMemberStatus", now()
  FROM team
), profile AS (
  INSERT INTO platform."OrganizationProfile"
    ("organizationId", username, "displayName", "updatedAt")
  SELECT id, slug, name, now() FROM org
), seat AS (
  INSERT INTO platform."OrganizationSeatAssignment"
    (id, "organizationId", "userId", "seatType", status, "assignedByUserId",
     "updatedAt")
  SELECT gen_random_uuid()::text, id, owner, 'FREE'::platform."SeatType",
    'ACTIVE'::platform."SeatStatus", owner, now()
  FROM org
), balance AS (
  INSERT INTO platform."OrgBalance" ("orgId", balance, "updatedAt")
  SELECT id, 0, now() FROM org
)
SELECT id, name, slug, "isPersonal" AS is_personal FROM org`;

/** What the API says to the signed-in user asking it to create a team
 * organization: refused while organizations are off for them. */
export async function askToCreateOrg(page: Page, stamp: string) {
  return page.request.post("/api/proxy/api/internal/orgs", {
    data: { name: `Journey org ${stamp}`, slug: `journey-org-${stamp}` },
  });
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
 * reach it: with the session's own token and `X-Org-Id`. Until #17533 is
 * fixed no request the app sends names an organization, so this calls the
 * backend directly.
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
  const url = (path: string) => `${backendURL()}/api/internal${path}`;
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
    `/api/proxy/api/internal/invitations/${token}/accept`,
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
