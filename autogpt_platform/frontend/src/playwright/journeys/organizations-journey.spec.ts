import type { Page } from "@playwright/test";
import { grantAdminRole, revokeAdminRole } from "./admin-role";
import {
  asAnotherPerson,
  expect,
  test as journeyTest,
  type Person,
} from "./fixtures";
import type { ExpectedResponse } from "./guard";
import type { JourneyUser } from "./journey-user";
import { pinKnownFailure } from "./known-failure";
import {
  createWorkflows,
  expectListed,
  openLibrary,
  uniqueStamp,
  type Workflow,
} from "./library-organization";
import {
  completedLists,
  isLibraryEntryRead,
  isLibraryListRead,
  isWorkflowRead,
  recordListReads,
  waitForLibraryList,
} from "./library-reads";
import {
  seenActive,
  shownCards,
  staleShowings,
  timesShownIn,
  watchCardsFromFirstPaint,
  watchCardsNow,
} from "./library-watch";
import {
  closeMenus,
  expectMarkedActive,
  openOrgMenu,
  orgRow,
} from "./organization-menu";
import {
  addMember,
  askToCreateOrg,
  createTeamOrg,
  createWorkflowIn,
  deleteTeamOrg,
  grantOrgAccess,
  inOrg,
  listOrgs,
  orgAccessOf,
  personalOrg,
  removeMember,
  restoreOrgAccess,
  teamOrgUnavailable,
  type Org,
  type OrgAccessState,
} from "./organizations";

// The tests that need a team organization make it in the stack's database
// (making one through the app is off), and an admin's grant turns it on, which
// takes an admin made there too; on a run that can't reach it, such as a
// preview, they skip and the rest still run.
const noTeamOrgs = teamOrgUnavailable();
// Up to three people, one of them an admin, before the journey's own steps.
const PEOPLE_TIMEOUT_MS = 180_000;
const NOT_ENABLED =
  "Organization collaboration is not enabled for this account";

// A person in two organizations: the personal one every user has, and a team
// one they made. The app lists both in the account menu and lets them switch.
// What each organization holds is made through the API; switching, and what
// the person then sees, go through the app.
//
// Organizations are off on the hosted stack, as in production, so the journey
// turns them on for the team organization's owner the way an admin does for a
// customer: a grant through the admin API (organizations.ts). The grant
// switches on the organization the owner has made, and the people it invites
// get organizations from it. Without a grant they stay off, which the
// "organizations are off" tests check as a brand-new account: an existing one
// (PLAYWRIGHT_JOURNEY_EMAIL) may hold a grant of its own.

const SWITCH_CHANGES_NOTHING = {
  issue: "https://github.com/Significant-Gravitas/AutoGPT/issues/17533",
  bug: "#17533: switching organization changes nothing the app shows",
};
const ENTRY_IGNORES_ORG = {
  issue: "https://github.com/Significant-Gravitas/AutoGPT/issues/17534",
  bug: "#17534: a workflow's Library page opens from another organization",
};
const CREATE_ORG_DOES_NOTHING = {
  issue: "https://github.com/Significant-Gravitas/AutoGPT/issues/17535",
  bug: "#17535: Create organization does nothing",
};

// The builder's reads of a workflow the active organization doesn't hold:
// refused by design, which the builder says, then leaves for the Library.
// One entry each: Playwright reads a list of two as a fixture's
// [value, options] pair.
const REFUSED_WORKFLOW: ExpectedResponse = {
  status: 404,
  method: "GET",
  url: /\/api\/proxy\/api\/internal\/(graphs|library\/agents\/by-graph)\/[0-9a-f-]{36}(\?.*)?$/,
};
// ...and the workflow page's read of its Library entry too.
const REFUSED_WORKFLOW_OR_ENTRY: ExpectedResponse = {
  ...REFUSED_WORKFLOW,
  url: /\/api\/proxy\/api\/internal\/(graphs|library\/agents|library\/agents\/by-graph)\/[0-9a-f-]{36}(\?.*)?$/,
};

interface TeamOrgs {
  /** A team organization the journey user owns, deleted when the test ends. */
  create(stamp: string): Promise<Org>;
}

interface OrgAccess {
  /** Turns organizations on for `user`, and for the team organizations it
   * owns now, until the test ends. Then its own grant and each of those
   * organizations' switches go back to what they were. */
  grant(user: JourneyUser): Promise<void>;
}

const test = journeyTest.extend<{
  admin: Person;
  orgAccess: OrgAccess;
  teamOrgs: TeamOrgs;
  newcomer: Person;
  offTeamOrgs: TeamOrgs;
  member: Person;
}>({
  // A platform admin, who turns organizations on for the others, in a browser
  // of their own.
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
    // Each account as it was before this test first granted it anything,
    // read before the grant is sent, so one that lands but answers badly is
    // still put back.
    const before = new Map<JourneyUser, OrgAccessState>();
    await provide({
      async grant(user) {
        if (!before.has(user)) {
          before.set(user, await orgAccessOf(admin.page, user));
        }
        await grantOrgAccess(admin.page, user);
      },
    });
    // Noted, not failed, like the organizations' own clean-up.
    for (const [user, state] of before) {
      const problem = await restoreOrgAccess(admin.page, user, state);
      if (problem) {
        journeyTest
          .info()
          .annotations.push({ type: "cleanup", description: problem });
      }
    }
  },
  // Each one switched on: the owner's grant comes after it is made, so it
  // reaches the organization, and the people it invites get organizations.
  teamOrgs: async ({ page, journeyUser, orgAccess }, provide) => {
    await withTeamOrgs(page, provide, async (org) => {
      await orgAccess.grant(journeyUser);
      return org;
    });
  },
  // A brand-new account in a browser of its own, never the existing one
  // PLAYWRIGHT_JOURNEY_EMAIL names: organizations are off for it.
  newcomer: async ({ browser, baseURL, flagOverrides }, provide) => {
    await asAnotherPerson(
      browser,
      { baseURL, flagOverrides, who: "the newcomer" },
      provide,
    );
  },
  // With no grant: organizations stay off for the owner, the newcomer, and
  // for its team organization.
  offTeamOrgs: async ({ newcomer }, provide) => {
    await withTeamOrgs(newcomer.page, provide, async (org) => org);
  },
  // Someone the journey's user invites to their team organization, in a
  // browser of their own.
  member: async (
    { browser, baseURL, flagOverrides, expectedResponses },
    provide,
  ) => {
    await asAnotherPerson(
      browser,
      { baseURL, flagOverrides, who: "the member", expectedResponses },
      provide,
    );
  },
});

test.describe("organizations journey: switching", () => {
  test.skip(Boolean(noTeamOrgs), noTeamOrgs);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });

  test(
    "a person in two organizations sees only the active one's workflows in the Library, and the first one's again on switching back",
    {
      annotation: { type: "issue", description: SWITCH_CHANGES_NOTHING.issue },
    },
    async ({ page, journeyUser: _user, teamOrgs }) => {
      const { personal, team, mine, teams } = await twoOrganizations(
        page,
        teamOrgs,
      );
      const both = [mine, teams];
      await openLibrary(page);
      await expectListed(
        page,
        both,
        [mine],
        "the personal organization's Library should list only its own workflow",
      );

      const menu = await openOrgMenu(page);
      await expect(orgRow(menu, personal)).toContainText("Personal");
      await expectMarkedActive(menu, [personal, team], personal);
      const reread = page.waitForResponse((response) =>
        isLibraryListRead(response.request()),
      );
      await orgRow(menu, team).click();
      await expectMarkedActive(menu, [personal, team], team);
      expect(
        (await reread).ok(),
        "the Library should read its list again after the switch",
      ).toBe(true);
      await closeMenus(page);

      const pinned = pinKnownFailure(
        SWITCH_CHANGES_NOTHING.bug,
        "the team organization's Library should list only its own workflow",
      );
      await expectListed(page, both, [teams], pinned);

      await page.reload();
      await expectListed(
        page,
        both,
        [teams],
        "after a reload, the team organization should still be the active one",
      );
      const again = await openOrgMenu(page);
      await expectMarkedActive(again, [personal, team], team);
      await orgRow(again, personal).click();
      await expectMarkedActive(again, [personal, team], personal);
      await closeMenus(page);
      await expectListed(
        page,
        both,
        [mine],
        "switching back should bring back the personal organization's workflow, and only it",
      );
    },
  );

  test(
    "while the team organization is active the personal one's workflows never show, not for a moment after the switch nor while a reload paints, and every list the Library gets is the team organization's",
    {
      annotation: { type: "issue", description: SWITCH_CHANGES_NOTHING.issue },
    },
    async ({ page, journeyUser: _user, teamOrgs }) => {
      const { personal, team, mine, teams } = await twoOrganizations(
        page,
        teamOrgs,
      );
      const both = [mine, teams];
      await openLibrary(page);
      await expectListed(
        page,
        both,
        [mine],
        "the personal organization's Library should list its workflow",
      );
      await watchCardsNow(page);

      const menu = await openOrgMenu(page);
      // Every read of the list from the click on, and what it came to. The
      // switch resets the app's cache twice, so the second reset cancels the
      // first read, before or after its answer starts.
      const reads = recordListReads(page);
      const answered = page.waitForResponse(
        (response) => isLibraryListRead(response.request()) && response.ok(),
      );
      await orgRow(menu, team).click();
      await answered;
      await expectMarkedActive(menu, [personal, team], team);
      await closeMenus(page);
      const switched = completedLists(
        await reads.settled(),
        "after the switch",
      );

      const pinned = pinKnownFailure(
        SWITCH_CHANGES_NOTHING.bug,
        "every list the Library got after the switch should be the team organization's",
      );
      expect(
        switched.map((ids) => whose(ids, mine, teams)),
        pinned,
      ).toEqual(switched.map(() => TEAMS_LIST));

      await expectListed(
        page,
        both,
        [teams],
        "the team organization's Library should list only its own workflow",
      );
      const afterSwitch = await shownCards(page);
      expect(
        seenActive(afterSwitch, team),
        "the watch should have seen the team organization active",
      ).toBe(true);
      expect(
        staleShowings(afterSwitch, team, mine, teams),
        "the Library should clear the personal organization's workflow before the team's shows, and not bring it back",
      ).toEqual([]);

      // A reload: the page reads the active organization afresh, and its
      // first paint may come from the server.
      await watchCardsFromFirstPaint(page);
      const beforeReload = reads.count();
      await page.reload();
      await expectListed(
        page,
        both,
        [teams],
        "after a reload, the team organization's Library should list only its workflow",
      );
      const afterReload = await shownCards(page);
      expect(
        seenActive(afterReload, team),
        "the watch should have seen the team organization active after the reload",
      ).toBe(true);
      expect(
        timesShownIn(afterReload, team, mine),
        "the personal organization's workflow should never show while the reload paints",
      ).toBe(0);
      const reloaded = completedLists(
        await reads.settled(beforeReload),
        "after the reload",
      );
      expect(
        reloaded.map((ids) => whose(ids, mine, teams)),
        "every list the Library got after the reload should be the team organization's",
      ).toEqual(reloaded.map(() => TEAMS_LIST));
    },
  );
});

test.describe("organizations journey: members", () => {
  test.skip(Boolean(noTeamOrgs), noTeamOrgs);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({ expectedResponses: [REFUSED_WORKFLOW] });

  test(
    "a member who accepts an invitation finds the organization in their menu, and opens its shared workflow while it is active",
    {
      annotation: { type: "issue", description: SWITCH_CHANGES_NOTHING.issue },
    },
    async ({ page, journeyUser: _owner, teamOrgs, member }) => {
      const { team, shared } = await sharedWorkflow(page, teamOrgs, member);
      const theirs = await personalOrg(member.page);

      await openLibrary(member.page);
      const menu = await openOrgMenu(member.page);
      await expectMarkedActive(menu, [theirs, team], theirs);
      await orgRow(menu, team).click();
      await expectMarkedActive(menu, [theirs, team], team);
      await closeMenus(member.page);

      const read = member.page.waitForResponse(isWorkflowRead(shared));
      await member.page.goto(`/build?flowID=${shared.graphID}`);
      const opened = await read;
      const pinned = pinKnownFailure(
        SWITCH_CHANGES_NOTHING.bug,
        "the member should be able to open the organization's shared workflow",
      );
      expect(opened.status(), pinned).toBe(200);

      const { nodes } = (await opened.json()) as { nodes: { id: string }[] };
      for (const node of nodes) {
        await expect(
          member.page.locator(`[data-id="custom-node-${node.id}"]`),
          "the builder should show the shared workflow's steps",
        ).toBeVisible({ timeout: 20_000 });
      }
      await expect(member.page).toHaveURL(/\/build\?/);
    },
  );

  test("a member removed from the organization loses it: the API refuses them its workflow, it leaves their menu, their app goes back to their personal organization, and the workflow's link is refused cleanly", async ({
    page,
    journeyUser: _owner,
    teamOrgs,
    member,
  }) => {
    const { team, owner, shared } = await sharedWorkflow(
      page,
      teamOrgs,
      member,
    );
    const theirs = await personalOrg(member.page);
    // Their own access, asked of the backend: the app can't reach the
    // workflow even before the removal (#17533).
    const asMember = await inOrg(member.page, team);
    expect(
      (await asMember.get(`/graphs/${shared.graphID}`)).status(),
      "a member should be able to read the organization's shared workflow",
    ).toBe(200);

    await openLibrary(member.page);
    const menu = await openOrgMenu(member.page);
    await orgRow(menu, team).click();
    await expectMarkedActive(menu, [theirs, team], team);
    await closeMenus(member.page);

    await removeMember(owner, member);
    expect(
      (await asMember.get(`/graphs/${shared.graphID}`)).status(),
      "the backend should refuse the removed member the organization's workflow",
    ).toBe(403);
    await openLibrary(member.page);
    const after = await openOrgMenu(member.page);
    // The list has loaded once it shows their own organization.
    await expect(orgRow(after, theirs)).toBeVisible();
    await expect(
      orgRow(after, team),
      "the organization should leave the removed member's menu",
    ).toHaveCount(0);
    await expectMarkedActive(after, [theirs, team], theirs);
    await closeMenus(member.page);

    await member.page.goto(`/build?flowID=${shared.graphID}`);
    await expect(
      member.page.getByText("Workflow not found", { exact: true }),
      "the builder should say the workflow can't be found",
    ).toBeVisible();
    await expect(member.page).toHaveURL(/\/library(\?|$)/);
    await waitForLibraryList(member.page);
    await expect(member.page.getByText(shared.name)).toHaveCount(0);
  });
});

test.describe("organizations journey: links", () => {
  test.skip(Boolean(noTeamOrgs), noTeamOrgs);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({ expectedResponses: [REFUSED_WORKFLOW_OR_ENTRY] });

  test(
    "with the personal organization active, links to the team organization's workflow are refused cleanly, in the builder and on its Library page",
    { annotation: { type: "issue", description: ENTRY_IGNORES_ORG.issue } },
    async ({ page, journeyUser: _user, teamOrgs }) => {
      const stamp = uniqueStamp();
      const team = await teamOrgs.create(stamp);
      const teams = await createWorkflowIn(
        await inOrg(page, team),
        `Org journey ${stamp} Team`,
      );

      await page.goto(`/build?flowID=${teams.graphID}`);
      await expect(
        page.getByText("Workflow not found", { exact: true }),
        "the builder should say the workflow can't be found",
      ).toBeVisible();
      await expect(page).toHaveURL(/\/library(\?|$)/);
      await waitForLibraryList(page);
      await expect(page.getByText(teams.name)).toHaveCount(0);

      const read = page.waitForResponse(isLibraryEntryRead(teams));
      await page.goto(`/library/agents/${teams.libraryAgentID}`);
      await read;
      const shown = page.getByText(teams.name, { exact: true });
      const refused = page.locator('[data-slot="error-card"]');
      await expect(shown.or(refused).first()).toBeVisible();
      const pinned = pinKnownFailure(
        ENTRY_IGNORES_ORG.bug,
        "the team organization's workflow page should be refused while the personal one is active",
      );
      await expect(shown, pinned).toHaveCount(0, { timeout: 5_000 });
      await expect(refused).toBeVisible();
    },
  );
});

test.describe("organizations journey: making one while organizations are off", () => {
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });

  test("the account menu offers no Create organization, and the API refuses to make one", async ({
    newcomer,
  }) => {
    const { page } = newcomer;
    const before = await listOrgs(page);
    const personal = await personalOrg(page);
    // The page asks for its flags as it loads. The button's absence is checked
    // once they have been served, not against the default shown before.
    const flagsServed = page.waitForResponse(
      (response) =>
        response.url().includes("/api/internal/feature-flags") && response.ok(),
    );
    await openLibrary(page);
    await flagsServed;
    const menu = await openOrgMenu(page);
    await expect(orgRow(menu, personal)).toBeVisible();
    await expect(
      menu.getByRole("button", { name: "Create organization" }),
    ).toHaveCount(0);
    await closeMenus(page);

    const refused = await askToCreateOrg(page, uniqueStamp());
    expect(refused.status(), await refused.text()).toBe(403);
    expect(await listOrgs(page)).toEqual(before);
  });
});

test.describe("organizations journey: a team organization while organizations are off", () => {
  test.skip(Boolean(noTeamOrgs), noTeamOrgs);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });

  test("a team organization they belong to stays out of their menu, and the API refuses requests that name it", async ({
    newcomer,
    offTeamOrgs,
  }) => {
    const { page } = newcomer;
    const personal = await personalOrg(page);
    const before = await listOrgs(page);
    const team = await offTeamOrgs.create(uniqueStamp());

    expect(
      await listOrgs(page),
      "the team organization should stay out of the list",
    ).toEqual(before);
    // The button's absence is checked once the page's flags have been served,
    // not against the default shown before.
    const flagsServed = page.waitForResponse(
      (response) =>
        response.url().includes("/api/internal/feature-flags") && response.ok(),
    );
    await openLibrary(page);
    await flagsServed;
    const menu = await openOrgMenu(page);
    await expect(orgRow(menu, personal)).toBeVisible();
    await expect(orgRow(menu, team)).toHaveCount(0);
    await expect(
      menu.getByRole("button", { name: "Create organization" }),
    ).toHaveCount(0);
    await closeMenus(page);

    const inTeam = await inOrg(page, team);
    for (const path of [`/orgs/${team.id}/members`, "/library/agents"]) {
      const refused = await inTeam.get(path);
      expect(refused.status(), `${path}: ${await refused.text()}`).toBe(403);
      expect(((await refused.json()) as { detail: string }).detail).toBe(
        NOT_ENABLED,
      );
    }
    const created = await askToCreateOrg(page, uniqueStamp());
    expect(created.status(), await created.text()).toBe(403);
  });
});

test.describe("organizations journey: making one", () => {
  // The menu's button, as it shows once organizations are on.
  test.use({ flagOverrides: { SHOW_ORG_SETTINGS: true } });

  test(
    "Create organization in the account menu opens a dialog to make one",
    {
      annotation: { type: "issue", description: CREATE_ORG_DOES_NOTHING.issue },
    },
    async ({ page, journeyUser: _user }) => {
      await openLibrary(page);
      const menu = await openOrgMenu(page);
      await menu.getByRole("button", { name: "Create organization" }).click();
      const pinned = pinKnownFailure(
        CREATE_ORG_DOES_NOTHING.bug,
        "Create organization should open a dialog to make one",
      );
      await expect(
        page.getByRole("dialog", { name: "Create organization", exact: true }),
        pinned,
      ).toBeVisible();
    },
  );
});

// ── Set-up and reading only this journey does ──────────────────────────

const TEAMS_LIST = "the team organization's";

/** Provides `create`, which makes a team organization the journey user owns
 * and passes it through `ready`; deletes them all when the test ends. */
async function withTeamOrgs(
  page: Page,
  provide: (teamOrgs: TeamOrgs) => Promise<void>,
  ready: (org: Org) => Promise<Org>,
) {
  const made: Org[] = [];
  await provide({
    async create(stamp) {
      const org = await createTeamOrg(page, stamp);
      made.push(org);
      return ready(org);
    },
  });
  // Noted, not failed: a second error would make CI reject a test that is
  // pinned to a known bug.
  for (const org of made) {
    const problem = await deleteTeamOrg(page, org);
    if (problem) {
      journeyTest
        .info()
        .annotations.push({ type: "cleanup", description: problem });
    }
  }
}

/** Whose workflows a list the Library got holds. */
function whose(ids: string[], personal: Workflow, team: Workflow) {
  if (ids.includes(personal.libraryAgentID)) {
    return "the personal organization's";
  }
  if (ids.includes(team.libraryAgentID)) return TEAMS_LIST;
  return "neither organization's";
}

/** The journey user's personal organization and a team one they own, with a
 * workflow made in each. */
async function twoOrganizations(page: Page, teamOrgs: TeamOrgs) {
  const stamp = uniqueStamp();
  const personal = await personalOrg(page);
  const team = await teamOrgs.create(stamp);
  const [mine] = await createWorkflows(page, stamp, ["Personal"]);
  const teams = await createWorkflowIn(
    await inOrg(page, team),
    `Org journey ${stamp} Team`,
  );
  return { personal, team, mine, teams };
}

/** A team organization the journey user owns, holding a workflow every
 * member may open, and `member` in it. */
async function sharedWorkflow(page: Page, teamOrgs: TeamOrgs, member: Person) {
  const stamp = uniqueStamp();
  const team = await teamOrgs.create(stamp);
  const owner = await inOrg(page, team);
  const shared = await createWorkflowIn(owner, `Org journey ${stamp} Shared`);
  await addMember(owner, member);
  return { team, owner, shared };
}
