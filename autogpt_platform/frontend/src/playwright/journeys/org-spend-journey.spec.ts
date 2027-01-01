import type { Browser, Locator, Page } from "@playwright/test";
import {
  adminGrantUnavailable,
  grantAdminRole,
  revokeAdminRole,
} from "./admin-role";
import { CAPTURED_EMAIL_DOMAIN, requireCapturedEmail } from "./fake-postmark";
import {
  asAnotherPerson,
  expect,
  test as journeyTest,
  type Person,
} from "./fixtures";
import type { ExpectedResponse } from "./guard";
import type { JourneyUser } from "./journey-user";
import { echoGraph, openLibrary, uniqueStamp } from "./library-organization";
import { openOrgMenu, switchOrganization } from "./organization-menu";
import {
  createTeamOrg,
  deleteTeamOrg,
  grantOrgAccess,
  inOrg,
  revokeOrgAccess,
  setTeamPlan,
  type Org,
  type OrgAPI,
} from "./organizations";
import { proveAddress } from "./verified-address";

// A company's spend, as each of its people sees it. The owner makes a team
// organization with two teams, Alpha and Beta, and invites four people: a
// member of each team, Alpha's admin and an admin of the organization. The
// two members and Alpha's admin each run a workflow in their team, which the
// organization's credits pay for. Then each of the four opens their
// Billing page, and sees exactly their slice: a member their own
// charges, Alpha's admin all of Alpha's, by person, and none of Beta's, and
// the organization's admin every team's and person's.
//
// Organizations are off on the hosted stack, as in production: an admin
// turns them on per person with a grant, and sets the organization's plan
// and adds its credits, as for a customer (organizations.ts).

const ORGANIZATIONS_ON = { SHOW_ORG_SETTINGS: true };
const noAdmin = adminGrantUnavailable();
// Charges come from the stack's fee per step run; without one, a run costs
// nothing and leaves nothing to see (README, "Costs").
const COST_PER_NODE = Number(process.env.PLAYWRIGHT_JOURNEY_COST_PER_NODE ?? 0);
const ROLES = ["orgAdmin", "teamAdmin", "alphaMember", "betaMember"] as const;
type Role = (typeof ROLES)[number];
// Five people, an admin, three runs and eight pages, on a slow runner.
const JOURNEY_TIMEOUT_MS = 480_000;
// Only the owner and billing managers read the organization's balance; the
// others' billing page asks, is refused by design, and says who manages it.
const BALANCE_REFUSED: ExpectedResponse = {
  status: 403,
  method: "GET",
  url: /\/api\/proxy\/api\/credits(\?.*)?$/,
};

interface Company {
  /** A team organization the journey user owns, with a plan for everyone
   * and credits; deleted, as the people's browsers close, when the test ends. */
  create(stamp: string): Promise<Org>;
}

const test = journeyTest.extend<{
  admin: Person;
  orgAccess: { grant(user: JourneyUser): Promise<void> };
  company: Company;
  people: Record<Role, Person>;
}>({
  admin: async ({ browser, baseURL, flagOverrides }, provide) => {
    await asAnotherPerson(
      browser,
      { baseURL, flagOverrides, who: "the admin" },
      async (person) => {
        try {
          await grantAdminRole(person.page, person.user);
          await provide(person);
        } finally {
          await revokeAdminRole(person.user);
        }
      },
    );
  },
  orgAccess: async ({ admin }, provide) => {
    const granted: JourneyUser[] = [];
    await provide({
      async grant(user) {
        if (await grantOrgAccess(admin.page, user)) granted.push(user);
      },
    });
    for (const user of granted) {
      const problem = await revokeOrgAccess(admin.page, user);
      if (problem) {
        journeyTest
          .info()
          .annotations.push({ type: "cleanup", description: problem });
      }
    }
  },
  company: async ({ page, journeyUser, admin, orgAccess }, provide) => {
    await orgAccess.grant(journeyUser);
    const made: Org[] = [];
    await provide({
      async create(stamp) {
        const org = await createTeamOrg(page, stamp);
        made.push(org);
        await setTeamPlan(admin.page, org, 1 + ROLES.length);
        await addCredits(admin.page, org, stamp);
        return org;
      },
    });
    if (made.length) await page.goto("about:blank").catch(() => undefined);
    for (const org of made) {
      const problem = await deleteTeamOrg(page, org);
      if (problem) {
        journeyTest
          .info()
          .annotations.push({ type: "cleanup", description: problem });
      }
    }
  },
  // Set up after the company, so their browsers close before it goes.
  people: async (
    {
      browser,
      baseURL,
      flagOverrides,
      expectedResponses,
      orgAccess,
      company: _company,
    },
    provide,
  ) => {
    await withPeople(
      browser,
      {
        baseURL,
        flagOverrides,
        expectedResponses: [...expectedResponses, BALANCE_REFUSED],
        // The organization's admin proves their address by its emailed
        // link, which the journey reads.
        emailDomain: CAPTURED_EMAIL_DOMAIN,
      },
      [...ROLES],
      async (people) => {
        for (const role of ROLES) await orgAccess.grant(people[role].user);
        await provide(people);
      },
    );
  },
});

test.describe("organization spend journey", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.skip(
    COST_PER_NODE === 0,
    "the stack charges nothing per step, so runs leave no charges to see",
  );
  test.describe.configure({ timeout: JOURNEY_TIMEOUT_MS });
  test.use({ flagOverrides: ORGANIZATIONS_ON });
  test.beforeEach(async () => {
    await requireCapturedEmail();
  });

  test("two members in two teams, a team's admin and the organization's admin each see exactly their slice of its spend", async ({
    page,
    journeyUser: _owner,
    company,
    people,
  }) => {
    const stamp = uniqueStamp();
    const org = await company.create(stamp);
    const owner = await inOrg(page, org);
    const alpha = await createTeam(owner, `Alpha ${stamp}`);
    const beta = await createTeam(owner, `Beta ${stamp}`);
    await join(owner, people.orgAdmin, { is_admin: true });
    await join(owner, people.teamAdmin, { team_ids: [] });
    await makeTeamAdmin(owner, alpha, people.teamAdmin);
    await join(owner, people.alphaMember, { team_ids: [alpha.id] });
    await join(owner, people.betaMember, { team_ids: [beta.id] });
    const alphaFlow = await workflowIn(
      page,
      org,
      alpha,
      `Alpha digest ${stamp}`,
    );
    const betaFlow = await workflowIn(page, org, beta, `Beta digest ${stamp}`);

    await runIn(people.alphaMember, org, alpha, alphaFlow);
    await runIn(people.teamAdmin, org, alpha, alphaFlow);
    await runIn(people.betaMember, org, beta, betaFlow);
    const name = await displayNames(owner, people);

    await expectSlice(people.alphaMember, org, {
      spendCard: "What your work used",
      spentBy: [alpha.name],
      heading: "Your charges",
      charges: [alpha.name],
    });
    await expectSlice(people.betaMember, org, {
      spendCard: "What your work used",
      spentBy: [beta.name],
      heading: "Your charges",
      charges: [beta.name],
    });
    await expectSlice(people.teamAdmin, org, {
      spendCard: `Where ${alpha.name}'s credits went`,
      spentBy: [`${name.teamAdmin} (you)`, name.alphaMember],
      heading: `${alpha.name}'s charges`,
      charges: [`${name.teamAdmin} (you)`, name.alphaMember],
    });
    await expectSlice(people.orgAdmin, org, {
      spendCard: "Where the credits went",
      spentBy: [alpha.name, beta.name],
      opened: [
        { team: alpha.name, people: [name.alphaMember, name.teamAdmin] },
        { team: beta.name, people: [name.betaMember] },
      ],
      heading: "Latest charges",
      charges: [
        `${name.alphaMember} · ${alpha.name}`,
        `${name.teamAdmin} · ${alpha.name}`,
        `${name.betaMember} · ${beta.name}`,
      ],
    });
  });
});

// ── Set-up and reading only this journey does ──────────────────────────

interface Team {
  id: string;
  name: string;
}

interface Slice {
  /** The card of their Billing page that says where credits went, and the
   * teams or people it lists. */
  spendCard: string;
  spentBy: string[];
  /** The teams that open, and the people in each. */
  opened?: { team: string; people: string[] }[];
  /** The heading of their charges. */
  heading: string;
  /** Whose work each charge on their Billing page was, and its team; the
   * team alone on a member's, whose charges are all their own, and the person
   * alone in one team's. */
  charges: string[];
}

/** Opens the person's Billing in the organization and checks that its spend
 * and its charges hold exactly their slice. */
async function expectSlice(person: Person, org: Org, slice: Slice) {
  const { page } = person;
  await openLibrary(page);
  await switchOrganization(page, await openOrgMenu(page), org);

  // Spend's old address, which opens Billing.
  await page.goto("/settings/organization?tab=billing");
  await page.waitForURL("**/settings/billing");
  const spend = page.getByRole("region", { name: slice.spendCard });
  await expect(spend).toBeVisible();
  // Every day so far, so that a run over the end of a month reads the same.
  await spend.getByRole("button", { name: /^[A-Z][a-z]{2} \d{1,2}/ }).click();
  await page
    .getByRole("menuitemradio", { name: `Since ${org.name} started` })
    .click();
  await expect
    .poll(() => names(spend), {
      message: `${person.user.email}'s spend should list exactly what they see`,
    })
    .toEqual([...slice.spentBy].sort());
  for (const { team, people } of slice.opened ?? []) {
    // Its tile may put the name's first letter in front.
    await spend
      .getByRole("button", { name: new RegExp(`^.?${escapeRegExp(team)}`) })
      .click();
    const panel = page.getByRole("dialog");
    await expect
      .poll(() => names(panel), {
        message: `${team} should open to exactly its people`,
      })
      .toEqual([...people].sort());
    await panel.getByRole("button", { name: "Close" }).click();
    await expect(panel).toBeHidden();
  }

  const history = page.getByRole("region", { name: slice.heading });
  // Asked again for the days just picked. A card that isn't there yet isn't
  // busy either.
  await expect(history).toBeVisible();
  await expect(history).not.toHaveAttribute("aria-busy");
  await showAll(history);
  await expect
    .poll(
      async () => {
        return (
          (await history.getByTestId("charged-to").allTextContents())
            // The credits an admin added are on it too, given by nobody the
            // organization knows.
            .filter((line) => line !== "" && line !== "AutoGPT")
            .sort()
        );
      },
      {
        message: `${person.user.email}'s history should hold exactly their charges`,
      },
    )
    .toEqual([...slice.charges].sort());
}

/** Opens the whole list, of which five show first. Each click is over once it
 * brought rows or took the button away. */
async function showAll(history: Locator) {
  const more = history.getByRole("button", { name: "Show more" });
  const rows = history.getByTestId("charged-to");
  while (await more.isVisible()) {
    const shown = await rows.count();
    await more.click();
    await expect
      .poll(
        async () => (await rows.count()) > shown || !(await more.isVisible()),
        { message: "Show more should bring older charges" },
      )
      .toBe(true);
  }
}

function escapeRegExp(text: string) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

async function names(card: Locator) {
  return (await card.getByTestId("spend-name").allTextContents()).sort();
}

/** Credits for the organization's wallet, as an admin adds what an invoice
 * bought. */
async function addCredits(admin: Page, org: Org, stamp: string) {
  const response = await admin.request.post(
    `/api/proxy/api/admin/org-plans/orgs/${org.id}/credits`,
    { data: { amount: 1_000, reference: `spend-journey-${stamp}` } },
  );
  expect(
    response.ok(),
    `adding credits to ${org.name}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
}

async function createTeam(owner: OrgAPI, name: string): Promise<Team> {
  const response = await owner.post(`/orgs/${owner.org.id}/workspaces`, {
    name,
  });
  expect(
    response.ok(),
    `creating ${name}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  return { id: ((await response.json()) as { id: string }).id, name };
}

/** Invites `person` as the owner, with the role and teams given, and accepts
 * as them, as from the invitation's email. Only an account that has proved
 * its address takes an invitation that makes it an admin, so such an invitee
 * proves theirs first. */
async function join(
  owner: OrgAPI,
  person: Person,
  role: { is_admin?: boolean; team_ids?: string[] },
) {
  if (role.is_admin) await proveAddress(person.page, person.user);
  const invited = await owner.post(`/orgs/${owner.org.id}/invitations`, {
    email: person.user.email,
    ...role,
  });
  expect(
    invited.ok(),
    `inviting ${person.user.email}: ${invited.status()} ${await invited.text()}`,
  ).toBe(true);
  const { token } = (await invited.json()) as { token: string };
  const accepted = await person.page.request.post(
    `/api/proxy/api/invitations/${token}/accept`,
  );
  expect(
    accepted.ok(),
    `${person.user.email} accepting: ${accepted.status()} ${await accepted.text()}`,
  ).toBe(true);
}

async function makeTeamAdmin(owner: OrgAPI, team: Team, person: Person) {
  const response = await owner.post(
    `/orgs/${owner.org.id}/workspaces/${team.id}/members`,
    { user_id: person.user.id, is_admin: true },
  );
  expect(
    response.ok(),
    `making ${person.user.email} ${team.name}'s admin: ${response.status()} ${await response.text()}`,
  ).toBe(true);
}

/** A workflow the owner makes in `team`, which every member of it may run. */
async function workflowIn(page: Page, org: Org, team: Team, name: string) {
  const inTeam = await inOrg(page, org, team.id);
  const response = await inTeam.post("/graphs", {
    source: "upload",
    graph: echoGraph(name),
  });
  expect(
    response.ok(),
    `creating ${name}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  return (await response.json()) as { id: string; version: number };
}

/** Runs the workflow as `person` in `team` and waits for it to finish, so its
 * charges are booked. */
async function runIn(
  person: Person,
  org: Org,
  team: Team,
  workflow: { id: string; version: number },
) {
  const inTeam = await inOrg(person.page, org, team.id);
  const started = await inTeam.post(
    `/graphs/${workflow.id}/execute/${workflow.version}`,
    { inputs: { note: person.user.email }, credentials_inputs: {} },
  );
  expect(
    started.ok(),
    `${person.user.email} running in ${team.name}: ${started.status()} ${await started.text()}`,
  ).toBe(true);
  const { id } = (await started.json()) as { id: string };
  await expect
    .poll(
      async () => {
        const run = await inTeam.get(`/graphs/${workflow.id}/executions/${id}`);
        return ((await run.json()) as { status: string }).status;
      },
      { message: `${person.user.email}'s run should end`, timeout: 60_000 },
    )
    .toBe("COMPLETED");
}

/** The name each person goes by in the organization: their name, else their
 * email, as its member list and its spend name them. */
async function displayNames(owner: OrgAPI, people: Record<Role, Person>) {
  const response = await owner.get(`/orgs/${owner.org.id}/members`);
  expect(response.ok(), `listing members: ${response.status()}`).toBe(true);
  const members = (await response.json()) as {
    user_id: string;
    email: string;
    name: string | null;
  }[];
  const names = {} as Record<Role, string>;
  for (const role of ROLES) {
    const member = members.find((m) => m.user_id === people[role].user.id);
    if (!member) throw new Error(`${people[role].user.email} isn't a member`);
    names[role] = member.name || member.email;
  }
  return names;
}

/** Each role's own person, each in a browser of their own, all open at once. */
async function withPeople(
  browser: Browser,
  options: Omit<Parameters<typeof asAnotherPerson>[1], "who">,
  roles: Role[],
  body: (people: Record<Role, Person>) => Promise<void>,
  found: Partial<Record<Role, Person>> = {},
): Promise<void> {
  const [role, ...rest] = roles;
  if (!role) return body(found as Record<Role, Person>);
  await asAnotherPerson(browser, { ...options, who: `the ${role}` }, (person) =>
    withPeople(browser, options, rest, body, { ...found, [role]: person }),
  );
}
