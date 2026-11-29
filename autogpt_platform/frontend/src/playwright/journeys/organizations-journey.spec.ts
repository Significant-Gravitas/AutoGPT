import type { Page, Request } from "@playwright/test";
import { expect, test as journeyTest } from "./fixtures";
import type { ExpectedResponse } from "./guard";
import { pinKnownFailure } from "./known-failure";
import {
  createWorkflows,
  expectListed,
  openLibrary,
  uniqueStamp,
} from "./library-organization";
import {
  addMember,
  asAnotherPerson,
  closeMenus,
  createTeamOrg,
  createWorkflowIn,
  expectTicked,
  inOrg,
  isLibraryEntryRead,
  isLibraryListRead,
  isWorkflowRead,
  openOrgMenu,
  orgNamedBy,
  orgRow,
  personalOrg,
  removeMember,
  shownCards,
  skipDailyTopUpPrompt,
  staleShowings,
  timesShownIn,
  watchShownCards,
  type Person,
} from "./organizations";

// A person in two organizations: the personal one every user has, and a team
// one they made. The app lists both in the account menu and lets them switch.
// What each organization holds is made through the API; switching, and what
// the person then sees, go through the app.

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
  url: /\/api\/proxy\/api\/(graphs|library\/agents\/by-graph)\/[0-9a-f-]{36}(\?.*)?$/,
};
// ...and the workflow page's read of its Library entry too.
const REFUSED_WORKFLOW_OR_ENTRY: ExpectedResponse = {
  ...REFUSED_WORKFLOW,
  url: /\/api\/proxy\/api\/(graphs|library\/agents|library\/agents\/by-graph)\/[0-9a-f-]{36}(\?.*)?$/,
};

const test = journeyTest.extend<{ member: Person }>({
  // Someone the journey's user invites to their team organization, in a
  // browser of their own.
  member: async (
    { browser, baseURL, flagOverrides, expectedResponses },
    provide,
  ) => {
    await asAnotherPerson(
      browser,
      { baseURL, flagOverrides, expectedResponses },
      provide,
    );
  },
});

test.beforeEach(async ({ context }) => {
  await skipDailyTopUpPrompt(context);
});

test.describe("organizations journey: switching", () => {
  test(
    "a person in two organizations sees only the active one's workflows in the Library, and the first one's again on switching back",
    {
      annotation: { type: "issue", description: SWITCH_CHANGES_NOTHING.issue },
    },
    async ({ page, journeyUser: _user }) => {
      const { personal, team, mine, teams } = await twoOrganizations(page);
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
      await expectTicked(menu, [personal, team], personal);
      const reread = page.waitForResponse((response) =>
        isLibraryListRead(response.request()),
      );
      await orgRow(menu, team).click();
      await expectTicked(menu, [personal, team], team);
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
      await expectTicked(again, [personal, team], team);
      await orgRow(again, personal).click();
      await expectTicked(again, [personal, team], personal);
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
    "while the team organization is active the personal one's workflows never show, not for a moment after the switch nor while a reload paints, and the Library's reads name the team organization",
    {
      annotation: { type: "issue", description: SWITCH_CHANGES_NOTHING.issue },
    },
    async ({ page, journeyUser: _user }) => {
      const { personal, team, mine, teams } = await twoOrganizations(page);
      const both = [mine, teams];
      await openLibrary(page);
      await expectListed(
        page,
        both,
        [mine],
        "the personal organization's Library should list its workflow",
      );
      await page.evaluate(watchShownCards);

      const menu = await openOrgMenu(page);
      // Every read of the list from the click on. The switch resets the
      // app's cache twice, so the first read may be cut off by a second.
      const reads: Request[] = [];
      page.on("request", (request) => {
        if (isLibraryListRead(request)) reads.push(request);
      });
      const answered = page.waitForResponse(
        (response) => isLibraryListRead(response.request()) && response.ok(),
      );
      await orgRow(menu, team).click();
      await answered;
      await expectTicked(menu, [personal, team], team);
      await closeMenus(page);

      const pinned = pinKnownFailure(
        SWITCH_CHANGES_NOTHING.bug,
        "every read of the Library after the switch should name the team organization",
      );
      expect(reads.map(orgNamedBy), pinned).toEqual(reads.map(() => team.id));

      await expectListed(
        page,
        both,
        [teams],
        "the team organization's Library should list only its own workflow",
      );
      expect(
        staleShowings(await shownCards(page), team, mine, teams),
        "the Library should clear the personal organization's workflow before the team's shows, and not bring it back",
      ).toEqual([]);

      // A reload: the page reads the active organization afresh, and its
      // first paint may come from the server.
      await page.addInitScript(watchShownCards);
      await page.reload();
      await expectListed(
        page,
        both,
        [teams],
        "after a reload, the team organization's Library should list only its workflow",
      );
      expect(
        timesShownIn(await shownCards(page), team, mine),
        "the personal organization's workflow should never show while the reload paints",
      ).toBe(0);
      expect(
        reads.map(orgNamedBy),
        "every read of the Library, the reload's too, should name the team organization",
      ).toEqual(reads.map(() => team.id));
    },
  );
});

test.describe("organizations journey: members", () => {
  test.use({ expectedResponses: [REFUSED_WORKFLOW] });

  test(
    "a member who accepts an invitation finds the organization in their menu, and opens its shared workflow while it is active",
    {
      annotation: { type: "issue", description: SWITCH_CHANGES_NOTHING.issue },
    },
    async ({ page, journeyUser: _owner, member }) => {
      const { team, shared } = await sharedWorkflow(page, member);
      const theirs = await personalOrg(member.page);

      await openLibrary(member.page);
      const menu = await openOrgMenu(member.page);
      await expectTicked(menu, [theirs, team], theirs);
      await orgRow(menu, team).click();
      await expectTicked(menu, [theirs, team], team);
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

  test("a member removed from the organization loses it: it leaves their menu, their app goes back to their personal organization, and the organization's workflow link is refused cleanly", async ({
    page,
    journeyUser: _owner,
    member,
  }) => {
    const { team, owner, shared } = await sharedWorkflow(page, member);
    const theirs = await personalOrg(member.page);

    await openLibrary(member.page);
    const menu = await openOrgMenu(member.page);
    await orgRow(menu, team).click();
    await expectTicked(menu, [theirs, team], team);
    await closeMenus(member.page);

    await removeMember(owner, member);
    await openLibrary(member.page);
    const after = await openOrgMenu(member.page);
    // The list has loaded once it shows their own organization.
    await expect(orgRow(after, theirs)).toBeVisible();
    await expect(
      orgRow(after, team),
      "the organization should leave the removed member's menu",
    ).toHaveCount(0);
    await expectTicked(after, [theirs, team], theirs);
    await closeMenus(member.page);

    await member.page.goto(`/build?flowID=${shared.graphID}`);
    await expect(
      member.page.getByText("Workflow not found", { exact: true }),
      "the builder should say the workflow can't be found",
    ).toBeVisible();
    await expect(member.page).toHaveURL(/\/library(\?|$)/);
    await expect(member.page.getByText(shared.name)).toHaveCount(0);
  });
});

test.describe("organizations journey: links", () => {
  test.use({ expectedResponses: [REFUSED_WORKFLOW_OR_ENTRY] });

  test(
    "with the personal organization active, links to the team organization's workflow are refused cleanly, in the builder and on its Library page",
    { annotation: { type: "issue", description: ENTRY_IGNORES_ORG.issue } },
    async ({ page, journeyUser: _user }) => {
      const stamp = uniqueStamp();
      const team = await createTeamOrg(page, stamp);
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

test.describe("organizations journey: making one", () => {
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
        page.getByRole("dialog", { name: /organization/i }),
        pinned,
      ).toBeVisible({ timeout: 5_000 });
    },
  );
});

// ── Set-up only this journey does ──────────────────────────────────────

/** The journey user's personal organization and a team one they own, with a
 * workflow made in each. */
async function twoOrganizations(page: Page) {
  const stamp = uniqueStamp();
  const personal = await personalOrg(page);
  const team = await createTeamOrg(page, stamp);
  const [mine] = await createWorkflows(page, stamp, ["Personal"]);
  const teams = await createWorkflowIn(
    await inOrg(page, team),
    `Org journey ${stamp} Team`,
  );
  return { personal, team, mine, teams };
}

/** A team organization the journey user owns, holding a workflow every
 * member may open, and `member` in it. */
async function sharedWorkflow(page: Page, member: Person) {
  const stamp = uniqueStamp();
  const team = await createTeamOrg(page, stamp);
  const owner = await inOrg(page, team);
  const shared = await createWorkflowIn(owner, `Org journey ${stamp} Shared`);
  await addMember(owner, member);
  return { team, owner, shared };
}
