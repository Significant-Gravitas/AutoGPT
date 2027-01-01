import type { Page, Response } from "@playwright/test";
import { Key } from "../../services/storage/local-storage";
import { waitForAgentPageLoad } from "../pages/library.page";
import {
  adminGrantUnavailable,
  grantAdminRole,
  revokeAdminRole,
} from "./admin-role";
import {
  asAnotherPerson,
  expect,
  inAnotherBrowser,
  test as journeyTest,
  type Person,
} from "./fixtures";
import { requireCapturedEmail } from "./fake-postmark";
import type { ExpectedResponse } from "./guard";
import {
  acceptTheInvitation,
  signUpFromTheInvitation,
  signUpThroughTheApp,
  walkThroughOnboarding,
} from "./invitee-onboarding";
import {
  authHeaders,
  newJourneyUser,
  provisionNewJourneyUser,
  signIn,
  type JourneyUser,
} from "./journey-user";
import {
  createWorkflows,
  echoGraph,
  expectListed,
  openLibrary,
  openLibraryInApp,
  openLibraryList,
  reloadLibraryList,
  uniqueStamp,
  workflowCard,
  type Workflow,
} from "./library-organization";
import {
  completedLists,
  isLibraryEntryRead,
  isWorkflowRead,
  loadWithList,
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
  HOME_WITHIN_MS,
  openAccountMenu,
  openOrgMenu,
  openPlaceSheet,
  orgRow,
  placeChip,
  switchFromPlaceSheet,
  switchOrganization,
} from "./organization-menu";
import {
  addMember,
  addTeamCredits,
  askToCreateOrg,
  createTeamOrg,
  createWorkflowIn,
  deleteTeamOrg,
  grantOrgAccess,
  inOrg,
  invite,
  listOrgs,
  orgsOnForAccount,
  personalOrg,
  REFUSED_AS_REMOVED_MARK,
  refuseAsRemoved,
  removeMember,
  revokeOrgAccess,
  sendInvitationAgain,
  setTeamPlan,
  setTeamPlanEnd,
  trackOrgRequests,
  type Org,
  type OrgAPI,
} from "./organizations";
import { PHONE_VIEWPORT } from "./phone-layout";
import { proveAddress } from "./verified-address";

// A person in two organizations: the personal one every user has, and a team
// one they made. The app lists both in the account menu and lets them switch;
// a switch opens Home in the organization chosen. What each organization
// holds is made through the API; switching, and what the person then sees,
// go through the app.
//
// Organizations are off on the hosted stack, as in production, so the
// journey turns them on per person the way an admin does for a customer: a
// grant through the admin API (organizations.ts), and the flag the browser
// reads. Without a grant they stay off, which the last test checks. Each
// team organization then gets the plan an admin sets for the customer who
// bought it.

// The browser's half of turning organizations on: a Playwright build reads
// its flags from the journey, not from the backend's answer for the account.
// The backend's half is the grant, so `hosted-flags.json` must never set
// SHOW_ORG_SETTINGS: any value forced there, false included, decides for
// every account and switches the grants off (README, "Hosted vs self-hosted
// configuration").
const ORGANIZATIONS_ON = { SHOW_ORG_SETTINGS: true };
// Granting takes an admin, which takes the stack's database.
const noAdmin = adminGrantUnavailable();
// Up to three people, one of them an admin, before the journey's own steps.
const PEOPLE_TIMEOUT_MS = 180_000;
// The same, then a sign-up and the whole of onboarding through the app.
const NEW_EMPLOYEE_TIMEOUT_MS = 300_000;
// A team organization's seats: its owner, and the one member the members
// journeys invite.
const TEAM_SEATS = 2;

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
// A plain member's wallet in a team organization: only its owner and billing
// managers may read the balance. The member's app asks, is refused by design,
// and says who manages the credits instead (billing/credits/routes.py). The
// guard can't tell which organization a read was made in, so this allows the
// 403 for the member's whole session, their personal organization included.
const PLAIN_MEMBERS_WALLET: ExpectedResponse = {
  status: 403,
  method: "GET",
  url: /\/api\/proxy\/api\/credits(\?.*)?$/,
};
// What the member's open app asks in an organization they are being removed
// from, which the journey refuses itself (refuseAsRemoved). Only those, by
// their mark: a refusal from the backend still fails the journey.
const REFUSED_AS_REMOVED: ExpectedResponse = {
  status: 403,
  url: /\/api\//,
  header: REFUSED_AS_REMOVED_MARK,
};
// The line on the page of a workflow while it can't run.
const WORKFLOW_READ_ONLY =
  /'s plan ended on .+\. It's read-only for now, and everything is saved\./;
// What Home's message box says then, under a card that gives the reason.
const PLAN_ENDED_IN_CHAT_INPUT =
  "New chats start again when the plan is renewed";
const DAY_MS = 24 * 60 * 60 * 1000;

interface TeamOrgs {
  /** A team organization the journey user owns, with an active plan,
   * deleted when the test ends. */
  create(stamp: string): Promise<Org>;
}

interface OrgAccess {
  /** Turns organizations on for `user` until the test ends, unless the
   * account already had them. */
  grant(user: JourneyUser): Promise<void>;
}

const test = journeyTest.extend<{
  admin: Person;
  orgAccess: OrgAccess;
  teamOrgs: TeamOrgs;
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
    const granted: JourneyUser[] = [];
    await provide({
      async grant(user) {
        // Only a grant this test made is taken back.
        if (await grantOrgAccess(admin.page, user)) granted.push(user);
      },
    });
    // Noted, not failed, like the organizations' own clean-up.
    for (const user of granted) {
      const problem = await revokeOrgAccess(admin.page, user);
      if (problem) {
        journeyTest
          .info()
          .annotations.push({ type: "cleanup", description: problem });
      }
    }
  },
  teamOrgs: async ({ page, journeyUser, admin, orgAccess }, provide) => {
    // Whoever makes a team organization has organizations on.
    await orgAccess.grant(journeyUser);
    const made: Org[] = [];
    await provide({
      async create(stamp) {
        const org = await createTeamOrg(page, stamp);
        made.push(org);
        // Sales-led, as for a customer: the buyer makes the organization,
        // then an admin sets the plan they bought.
        await setTeamPlan(admin.page, org, TEAM_SEATS);
        return org;
      },
    });
    // No page of the app stays open while its organizations go: one left
    // open in a team organization keeps asking for it, and each ask after
    // the delete is refused. A closed page has nothing to stop.
    if (made.length) await page.goto("about:blank").catch(() => undefined);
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
  },
  // Someone the journey's user invites to their team organization, in a
  // browser of their own.
  member: async (
    { browser, baseURL, flagOverrides, expectedResponses, orgAccess },
    provide,
  ) => {
    await asAnotherPerson(
      browser,
      {
        baseURL,
        flagOverrides,
        who: "the member",
        expectedResponses: [
          ...expectedResponses,
          PLAIN_MEMBERS_WALLET,
          REFUSED_AS_REMOVED,
        ],
      },
      async (person) => {
        // Granted, not left to the invitation. An invitation passes access
        // on, but only while they are in the organization, and their
        // browser's flag is the journey's (on) throughout: once removed,
        // their backend would turn organizations off under it.
        await orgAccess.grant(person.user);
        await provide(person);
      },
    );
  },
});

test.describe("organizations journey: switching", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({ flagOverrides: ORGANIZATIONS_ON });

  test("a person in two organizations sees only the active one's workflows in the Library, and the first one's again on switching back", async ({
    page,
    journeyUser: _user,
    teamOrgs,
  }) => {
    const { personal, team, mine, teams } = await twoOrganizations(
      page,
      teamOrgs,
    );
    const both = [mine, teams];
    await openLibraryList(page, personal);
    await expectListed(
      page,
      both,
      [mine],
      "the personal organization's Library should list only its own workflow",
    );

    const menu = await openOrgMenu(page);
    await expect(orgRow(menu, personal)).toContainText("Personal");
    await expectMarkedActive(menu, [personal, team], personal);
    await switchOrganization(page, menu, team);

    await openLibraryList(page, team);
    await expectListed(
      page,
      both,
      [teams],
      "the team organization's Library should list only its own workflow",
    );

    await reloadLibraryList(page, team);
    await expectListed(
      page,
      both,
      [teams],
      "after a reload, the team organization should still be the active one",
    );
    const again = await openOrgMenu(page);
    await expectMarkedActive(again, [personal, team], team);
    await switchOrganization(page, again, personal);
    await openLibraryList(page, personal);
    await expectListed(
      page,
      both,
      [mine],
      "switching back should bring back the personal organization's workflow, and only it",
    );
  });

  test("a switch still opens Home when the page it leaves writes to its URL first, which cancels the navigation", async ({
    page,
    journeyUser: _user,
    teamOrgs,
  }) => {
    const { team } = await twoOrganizations(page, teamOrgs);
    // Home can't open until the write has been made, as on a slow connection.
    const releaseHome = await holdHome(page);
    await openLibrary(page);
    const menu = await openOrgMenu(page);
    await orgRow(menu, team).click();
    await expect
      .poll(() =>
        page.evaluate((key) => localStorage.getItem(key), Key.ACTIVE_ORG),
      )
      .toBe(team.id);
    await page.evaluate(() => {
      window.history.replaceState(null, "", window.location.href);
    });
    releaseHome();

    await expect(page).toHaveURL(/\/home(\?|$)/, { timeout: HOME_WITHIN_MS });
    await expectMarkedActive(await openOrgMenu(page), [team], team);
  });

  test("while the team organization is active the personal one's workflows never show, not for a moment after the switch nor while a reload paints, and every list the Library gets is the team organization's", async ({
    page,
    journeyUser: _user,
    teamOrgs,
  }) => {
    const { personal, team, mine, teams } = await twoOrganizations(
      page,
      teamOrgs,
    );
    const both = [mine, teams];
    await openLibraryList(page, personal);
    await expectListed(
      page,
      both,
      [mine],
      "the personal organization's Library should list its workflow",
    );
    await watchCardsNow(page);
    // And every page the tab loads from here on, from its first paint, which
    // may come from the server.
    await watchCardsFromFirstPaint(page);

    const menu = await openOrgMenu(page);
    // Every read of the list from the click on, and what it came to. The
    // switch resets the app's cache and leaves for Home, either of which can
    // cancel a read before or after its answer starts.
    const reads = recordListReads(page);
    await switchOrganization(page, menu, team);
    const leaving = await shownCards(page);
    expect(
      seenActive(leaving, team),
      "the watch should have seen the team organization active",
    ).toBe(true);
    expect(
      staleShowings(leaving, team, mine, teams),
      "the personal organization's workflow should go as the switch leaves the Library, and not come back",
    ).toEqual([]);

    // Back to the Library from inside the app, as a person goes: the page
    // keeps what the app has cached, so a list the switch failed to drop
    // would show here.
    await openLibraryInApp(page);
    await expectListed(
      page,
      both,
      [teams],
      "the team organization's Library should list only its own workflow",
    );
    // What the watch recorded since the switch left the Library.
    const inTeam = (await shownCards(page)).slice(leaving.length);
    expect(
      seenActive(inTeam, team),
      "the watch should have seen the team organization active in its Library",
    ).toBe(true);
    expect(
      timesShownIn(inTeam, team, mine),
      "the personal organization's workflow should never show while the team organization's Library paints",
    ).toBe(0);
    const switched = completedLists(await reads.settled(), "after the switch");
    expect(
      switched.map((ids) => whose(ids, mine, teams)),
      "every list the Library got after the switch should be the team organization's",
    ).toEqual(switched.map(() => TEAMS_LIST));

    // A reload: the page reads the active organization afresh, and its
    // first paint may come from the server.
    const beforeReload = reads.count();
    await reloadLibraryList(page, team);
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
  });
});

test.describe("organizations journey: members", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({
    expectedResponses: [REFUSED_WORKFLOW],
    flagOverrides: ORGANIZATIONS_ON,
  });

  test("a member who accepts an invitation finds the organization in their menu, and opens its shared workflow while it is active", async ({
    page,
    journeyUser: _owner,
    teamOrgs,
    member,
  }) => {
    const { team, shared } = await sharedWorkflow(page, teamOrgs, member);
    const theirs = await personalOrg(member.page);

    await openLibrary(member.page);
    const menu = await openOrgMenu(member.page);
    await expectMarkedActive(menu, [theirs, team], theirs);
    await switchOrganization(member.page, menu, team);

    const read = member.page.waitForResponse(isWorkflowRead(shared));
    await member.page.goto(`/build?flowID=${shared.graphID}`);
    const opened = await read;
    expect(
      opened.status(),
      "the member should be able to open the organization's shared workflow",
    ).toBe(200);

    const { nodes } = (await opened.json()) as { nodes: { id: string }[] };
    for (const node of nodes) {
      await expect(
        member.page.locator(`[data-id="custom-node-${node.id}"]`),
        "the builder should show the shared workflow's steps",
      ).toBeVisible({ timeout: 20_000 });
    }
    await expect(member.page).toHaveURL(/\/build\?/);
  });

  test("a member removed from the organization while their app has it open loses it: the API refuses them its workflow, their open app goes back to their personal organization by itself and drops it from the menu, a reload stays there, and the workflow's link is refused cleanly", async ({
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
    // Their own access, asked of the backend, before and after the removal.
    const asMember = await inOrg(member.page, team);
    expect(
      (await asMember.get(`/graphs/${shared.graphID}`)).status(),
      "a member should be able to read the organization's shared workflow",
    ).toBe(200);

    await openLibrary(member.page);
    const teamRequests = trackOrgRequests(member.page, team);
    const menu = await openOrgMenu(member.page);
    await switchOrganization(member.page, menu, team);
    // The page the switch leaves loads its lists in the organization too.
    // Removing them suspends the membership first, so a request still being
    // answered then is refused; let theirs finish before the owner acts.
    await teamRequests.settled();

    // From the moment the removal starts, the backend refuses whatever their
    // open app asks in the organization. The journey answers those asks
    // itself, as the backend does, so the app meets the refusal at its next
    // one (the chat lists ask every ten seconds) however long the removal
    // takes.
    const refusals = await refuseAsRemoved(member.page, team, theirs);
    try {
      await removeMember(owner, member);
      expect(
        (await asMember.get(`/graphs/${shared.graphID}`)).status(),
        "the backend should refuse the removed member the organization's workflow",
      ).toBe(403);

      // Refused, the open app goes back to their personal organization by
      // itself, with no reload: its requests go out there from then on.
      await expect
        .poll(() => refusals.wentBackAt() > 0, {
          message:
            "once refused, the open app should go back to their personal organization by itself",
          timeout: 45_000,
        })
        .toBe(true);
      const inApp = await openOrgMenu(member.page);
      await expect(orgRow(inApp, theirs)).toBeVisible();
      await expect(
        orgRow(inApp, team),
        "the organization should leave the open app's menu",
      ).toHaveCount(0);
      await expectMarkedActive(inApp, [theirs, team], theirs);
      await closeMenus(member.page);

      // A reload stays there.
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

      expect(
        refusals.refusedAfter(refusals.wentBackAt()),
        "once back in their personal organization, the app should ask nothing more in the one they lost",
      ).toBe(0);
    } finally {
      await refusals.stop();
    }
  });
});

test.describe("organizations journey: links", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({
    expectedResponses: [REFUSED_WORKFLOW_OR_ENTRY],
    flagOverrides: ORGANIZATIONS_ON,
  });

  test("with the personal organization active, links to the team organization's workflow are refused cleanly, in the builder and on its Library page", async ({
    page,
    journeyUser: _user,
    teamOrgs,
  }) => {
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
    await expect(
      shown,
      "the team organization's workflow page should be refused while the personal one is active",
    ).toHaveCount(0, { timeout: 5_000 });
    await expect(refused).toBeVisible();
  });
});

test.describe("organizations journey: a plan that ends", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({ flagOverrides: ORGANIZATIONS_ON });

  test("once staff end its plan, a member still opens the organization's workflow, but Home's card and the workflow's page say why nothing new starts, Otto's chat input is off, and the server refuses the run; once staff extend the plan, the member runs it", async ({
    page,
    journeyUser: _owner,
    teamOrgs,
    admin,
    member,
  }) => {
    const stamp = uniqueStamp();
    const team = await teamOrgs.create(stamp);
    const owner = await inOrg(page, team);
    const workflow = await createWorkflowIn(owner, `Plan end ${stamp}`);
    await addMember(owner, member);

    const ended = await setTeamPlanEnd(
      admin.page,
      team,
      TEAM_SEATS,
      new Date(Date.now() - DAY_MS),
    );
    expect(ended, "a plan whose end date has passed is not in effect").toBe(
      false,
    );

    await openLibrary(member.page);
    await switchOrganization(member.page, await openOrgMenu(member.page), team);
    const chatInput = member.page.getByRole("textbox", {
      name: "Chat message input",
    });
    // Polled: the input is also off for a moment while the workspace loads,
    // before it knows the plan has ended.
    await expect
      .poll(
        () =>
          chatInput.evaluate(
            (input) =>
              input.getAttribute("placeholder") ??
              input.getAttribute("data-placeholder"),
          ),
        { message: "Otto's chat input should say when it works again" },
      )
      .toBe(PLAN_ENDED_IN_CHAT_INPUT);
    await expect(chatInput).toBeDisabled();
    const card = member.page.getByRole("region", {
      name: `${team.name}'s plan ended`,
    });
    await expect(
      card.getByText(`${team.name} is read-only for now.`),
      "a card on Home should say why",
    ).toBeVisible();
    await expect(
      card.getByRole("button", { name: /^Ask .+ to renew$/ }),
      "a member can ask the owner to renew",
    ).toBeVisible();

    // Opened from the Library, as a person does: the app keeps the
    // organization it has open, so the page asks for the workflow in it.
    await openLibraryInApp(member.page);
    const offSetUp = await openWorkflowPage(member.page, workflow);
    await expect(
      member.page.getByText(WORKFLOW_READ_ONLY),
      "the workflow's page should say why it can't run",
    ).toBeVisible();
    await expect(offSetUp).toBeDisabled();
    // The button takes no pointer itself; the frame around it has the reason.
    await offSetUp.locator("..").hover();
    await expect(member.page.getByRole("tooltip")).toHaveText(
      `Read-only until ${team.name}'s plan is renewed`,
    );
    const refused = await (
      await inOrg(member.page, team)
    ).post(`/graphs/${workflow.graphID}/execute/${workflow.graphVersion}`, {
      inputs: { note: "Read-only" },
      credentials_inputs: {},
    });
    expect(refused.status(), "the server should refuse the run too").toBe(402);
    expect(
      ((await refused.json()) as { detail: string }).detail,
      "the refusal should say the plan has ended",
    ).toContain("This organization's plan has ended");

    const renewed = await setTeamPlanEnd(
      admin.page,
      team,
      TEAM_SEATS,
      new Date(Date.now() + 30 * DAY_MS),
    );
    expect(renewed, "an extended plan is in effect again").toBe(true);
    // A team organization starts with an empty wallet; staff add the credits
    // the renewal bought, as for a customer.
    await addTeamCredits(admin.page, team, 1000);

    await openLibrary(member.page);
    const dialog = await openRunDialog(member.page, workflow);
    await dialog.getByTestId("agent-input-note").fill("Renewed");
    await expect(member.page.getByText(WORKFLOW_READ_ONLY)).toHaveCount(0);
    const started = member.page.waitForResponse(isRunStart(workflow.graphID));
    await dialog
      .getByRole("button", { name: "Start Task", exact: true })
      .click();
    expect(
      (await started).status(),
      "the member's run should start once the plan is renewed",
    ).toBe(200);
  });
});

test.describe("organizations journey: switching on a phone", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({ flagOverrides: ORGANIZATIONS_ON, viewport: PHONE_VIEWPORT });

  test("the chip on the page says where the person is, and its sheet switches to an organization and back to their own place", async ({
    page,
    journeyUser: _user,
    teamOrgs,
  }) => {
    const { personal, team, mine, teams } = await twoOrganizations(
      page,
      teamOrgs,
    );
    const both = [mine, teams];
    await openLibraryOnAPhone(page, "Personal", personal);
    await expectListed(
      page,
      both,
      [mine],
      "the person's own Library should list only their own workflow",
    );

    const own = await openPlaceSheet(page, "Personal");
    await expect(orgRow(own, team)).toBeVisible();
    await expect(
      orgRow(own, personal),
      "the sheet should list the other places, not the open one",
    ).toHaveCount(0);
    await switchFromPlaceSheet(page, own, team, team.name);
    await openLibraryOnAPhone(page, team.name, team);
    await expectListed(
      page,
      both,
      [teams],
      "the organization's Library should list only its own workflow",
    );

    const theirs = await openPlaceSheet(page, team.name);
    await expect(orgRow(theirs, personal)).toBeVisible();
    await expect(orgRow(theirs, team)).toHaveCount(0);
    await switchFromPlaceSheet(page, theirs, personal, "Personal");
    await openLibraryOnAPhone(page, "Personal", personal);
    await expectListed(
      page,
      both,
      [mine],
      "switching back should bring back the person's own workflow, and only it",
    );
  });
});

test.describe("organizations journey: making one", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({ flagOverrides: ORGANIZATIONS_ON });

  test("the last row of the account menu opens the dialog that starts an organization, or asks for a team plan where one is needed", async ({
    page,
    journeyUser,
    orgAccess,
  }) => {
    await orgAccess.grant(journeyUser);
    await openLibrary(page);
    const menu = await openOrgMenu(page);
    const row = menu.getByTestId("start-organization-row");
    // Where payments are on, an organization starts with a team plan, and
    // nobody has set one up for this person.
    const isPlanNeeded = await paymentsOn(page);
    await expect(row).toContainText(
      isPlanNeeded ? "Ask for a team plan" : "Create organization",
      { timeout: 15_000 },
    );
    await row.click({ timeout: 15_000 });
    await expect(
      page.getByRole("dialog", {
        name: isPlanNeeded
          ? "No team plan is set up for you yet"
          : "Create organization",
        exact: true,
      }),
      "the row should open the dialog it speaks of",
    ).toBeVisible({ timeout: 15_000 });
  });
});

test.describe("organizations journey: an invitation sent again", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.describe.configure({ timeout: PEOPLE_TIMEOUT_MS });
  test.use({
    // The old link's own answer, which the page then explains.
    expectedResponses: [
      {
        status: 404,
        method: "GET",
        url: /\/api\/proxy\/api\/invitations\/[0-9a-f-]{36}\/details$/,
      },
    ],
    flagOverrides: ORGANIZATIONS_ON,
  });

  test("someone who opens the link of an invitation that was sent again joins from there, and closing the welcome opens Home", async ({
    page,
    journeyUser: _owner,
    teamOrgs,
    member,
  }) => {
    await requireCapturedEmail();
    const team = await teamOrgs.create(uniqueStamp());
    const owner = await inOrg(page, team);
    // Only an account that proved its address is told what waits for it.
    await proveAddress(member.page, member.user);
    const oldToken = await invite(owner, member.user.email);
    await sendInvitationAgain(owner, member.user.email);

    await member.page.goto(`/org/invite/${oldToken}`);
    await expect(
      member.page.getByRole("heading", {
        name: "This link doesn't work, but an invitation is waiting",
      }),
    ).toBeVisible({ timeout: 30_000 });
    await member.page
      .getByRole("button", { name: `Join ${team.name}`, exact: true })
      .click({ timeout: 15_000 });
    const sheet = member.page.getByRole("dialog");
    await expect(
      sheet.getByRole("heading", { name: `Join ${team.name}?` }),
    ).toBeVisible();
    // The button leaves out a name that is too long for it.
    await sheet
      .getByRole("button", { name: /^Join\b/ })
      .click({ timeout: 15_000 });
    await expect(sheet.getByRole("button", { name: /^Open\b/ })).toBeVisible({
      timeout: 30_000,
    });
    await sheet
      .getByRole("button", { name: "Close" })
      .click({ timeout: 15_000 });

    await expect(member.page).toHaveURL(/\/home(\?|$)/, { timeout: 30_000 });
  });
});

test.describe("organizations journey: a new employee's onboarding", () => {
  test.skip(Boolean(noAdmin), noAdmin);
  test.describe.configure({ timeout: NEW_EMPLOYEE_TIMEOUT_MS });
  test.use({ flagOverrides: ORGANIZATIONS_ON });

  test("someone new invited to a company on a team plan signs up from the invitation, accepts it, and goes through onboarding to Home in the company's organization without ever being asked to pay, and the team onboarding hires them joins the company's organization", async ({
    page,
    browser,
    baseURL,
    flagOverrides,
    expectedResponses,
    journeyUser: _owner,
    teamOrgs,
  }) => {
    test.skip(
      !(await paymentsOn(page)),
      "the stack takes no payments, so onboarding asks nobody to pay",
    );
    const team = await teamOrgs.create(uniqueStamp());
    const employee = newJourneyUser();
    const token = await invite(await inOrg(page, team), employee.email);

    await inAnotherBrowser(
      browser,
      {
        baseURL,
        flagOverrides,
        who: "the new employee",
        expectedResponses: [...expectedResponses, PLAIN_MEMBERS_WALLET],
        extraHTTPHeaders: authHeaders(),
      },
      async (theirs) => {
        await signUpFromTheInvitation(theirs, token, employee);
        await acceptTheInvitation(theirs, team);
        const homeScopes = recordHomeScopes(theirs);
        const hires = recordPlanHires(theirs);

        const shown = await walkThroughOnboarding(theirs);

        expect(
          shown,
          "onboarding should never ask the new employee to pay",
        ).not.toContain("plan");
        expect(shown).toEqual(expect.arrayContaining(["team", "role"]));
        await expect(theirs).toHaveURL(/\/home(\?|$)/);
        await expect
          .poll(() => [...homeScopes], {
            message: "Home should load in the company's organization",
          })
          .toContain(team.id);

        // Onboarding hired their team in the company's organization, under
        // its plan: the hire was let through, and the experts are the
        // company's, not their personal organization's.
        expect(
          await lastPlanHire(hires),
          "the company's plan should let onboarding's hire through",
        ).toBe(200);
        const personal = await personalOrg(theirs);
        const inCompany = await inOrg(theirs, team);
        const planned = await planTeam(inCompany);
        expect(
          planned.length,
          "onboarding's plan should have a team",
        ).toBeGreaterThan(0);
        expect(
          await expertNames(inCompany),
          "the team onboarding hired should be in the company's organization",
        ).toEqual(planned);
        expect(
          await expertNames(await inOrg(theirs, personal)),
          "none of it should land in their personal organization",
        ).toEqual([]);
        await expect(
          theirs.getByText(/^Couldn't hire/),
          "Home should say nothing about a failed hire",
        ).toHaveCount(0);
        await expect(
          theirs.getByRole("dialog", { name: "Choose your plan" }),
          "Home should show no paywall",
        ).toHaveCount(0);

        // The company's plan covers them in its organization only: they have
        // no plan of their own, and their personal organization still asks
        // for one.
        const status = await theirs.request.get(
          "/api/proxy/api/credits/subscription",
        );
        expect(await status.json()).toMatchObject({ tier: "NO_TIER" });
        const cover = await theirs.request.get("/api/proxy/api/orgs/default");
        expect(await cover.json()).toMatchObject({ covering_org_id: team.id });
        const saved = await (
          await inOrg(theirs, personal)
        ).post("/graphs", {
          source: "upload",
          graph: echoGraph(`Org journey ${uniqueStamp()} Personal`),
        });
        expect(
          saved.status(),
          "saving a workflow in their personal organization should ask for a plan of their own",
        ).toBe(402);
        // Checked last, so it covers what Home asked for meanwhile too. The
        // calls above are the test's own, not the page's.
        expect(
          [...homeScopes],
          "Home's requests should all be in the company's organization",
        ).toEqual([team.id]);
      },
    );
  });

  test("someone a company's plan covers, opening onboarding on a browser that already has their personal organization saved, is never asked to pay; the team onboarding hires for them is hired in the company's organization; and Home opens there with no plan dialog", async ({
    page,
    browser,
    baseURL,
    flagOverrides,
    expectedResponses,
    journeyUser: _owner,
    teamOrgs,
    orgAccess,
  }) => {
    test.skip(
      !(await paymentsOn(page)),
      "the stack takes no payments, so onboarding asks nobody to pay",
    );
    const team = await teamOrgs.create(uniqueStamp());
    const owner = await inOrg(page, team);
    const employee = newJourneyUser();

    await inAnotherBrowser(
      browser,
      {
        baseURL,
        flagOverrides,
        who: "the new employee",
        expectedResponses: [...expectedResponses, PLAIN_MEMBERS_WALLET],
        extraHTTPHeaders: authHeaders(),
      },
      async (theirs) => {
        // They sign up on this browser, which saves their personal
        // organization as the one open...
        await signUpThroughTheApp(theirs, employee);
        const personal = await personalOrg(theirs);
        await expect
          .poll(() => savedOrg(theirs), {
            message:
              "the browser should have their personal organization saved",
          })
          .toBe(personal.id);
        // ...then join the company without accepting here: through the API,
        // as on another device.
        const joined = { ...employee, id: await signedInID(theirs) };
        await orgAccess.grant(joined);
        await addMember(owner, { page: theirs, user: joined });
        const homeScopes = recordHomeScopes(theirs);
        const hires = recordPlanHires(theirs);
        const companyRequests = trackOrgRequests(theirs, team);

        await theirs.goto("/onboarding");
        const shown = await walkThroughOnboarding(theirs);

        expect(
          shown,
          "onboarding should never ask someone the company pays for to pay",
        ).not.toContain("plan");
        expect(shown).toEqual(expect.arrayContaining(["team", "role"]));
        await expect(theirs).toHaveURL(/\/home(\?|$)/);
        expect(
          await lastPlanHire(hires),
          "the company's plan should let onboarding's hire through",
        ).toBe(200);
        const inCompany = await inOrg(theirs, team);
        const planned = await planTeam(inCompany);
        expect(
          planned.length,
          "onboarding's plan should have a team",
        ).toBeGreaterThan(0);
        expect(
          await expertNames(inCompany),
          "the team onboarding hired should be in the company's organization",
        ).toEqual(planned);
        expect(
          await expertNames(await inOrg(theirs, personal)),
          "none of it should land in their personal organization",
        ).toEqual([]);
        // Home's reads in the company's organization have been answered, the
        // paywall's plan read among them, so a plan dialog would be up by now.
        await companyRequests.settled();
        await expect(
          theirs.getByRole("dialog", { name: "Choose your plan" }),
          "Home should show no plan dialog",
        ).toHaveCount(0);
        expect(
          [...homeScopes],
          "Home's requests should all be in the company's organization",
        ).toEqual([team.id]);
      },
    );
  });

  test("a member a company's plan covers opens in the company's organization on a browser with nothing saved, not in their personal one", async ({
    page,
    browser,
    baseURL,
    flagOverrides,
    expectedResponses,
    journeyUser: _owner,
    teamOrgs,
  }) => {
    const team = await teamOrgs.create(uniqueStamp());
    const owner = await inOrg(page, team);
    const asTheMember = {
      baseURL,
      flagOverrides,
      expectedResponses: [...expectedResponses, PLAIN_MEMBERS_WALLET],
    };
    let member: JourneyUser | undefined;
    // They join at work, with no plan of their own...
    await inAnotherBrowser(
      browser,
      { ...asTheMember, who: "the member" },
      async (theirs) => {
        member = await provisionNewJourneyUser(theirs, { grantTier: false });
        await addMember(owner, { page: theirs, user: member });
      },
    );
    if (!member) throw new Error("the member's sign-up returned nobody");
    const joined = member;

    // ...then open the app on another browser, which has nothing saved.
    await inAnotherBrowser(
      browser,
      { ...asTheMember, who: "the member, on another browser" },
      async (fresh) => {
        await signIn(fresh, joined);
        const homeScopes = recordHomeScopes(fresh);
        await fresh.goto("/home");

        const theirs = await personalOrg(fresh);
        const menu = await openOrgMenu(fresh);
        await expectMarkedActive(menu, [theirs, team], team);
        await closeMenus(fresh);
        await expect(
          fresh.getByRole("dialog", { name: "Choose your plan" }),
          "the first page should show no paywall",
        ).toHaveCount(0);
        expect(
          [...homeScopes],
          "Home's requests should all be in the company's organization",
        ).toEqual([team.id]);
      },
    );
  });

  test("someone no company's plan covers still onboards in their personal organization, and is asked for a plan of their own", async ({
    page,
    browser,
    baseURL,
    flagOverrides,
    expectedResponses,
  }) => {
    test.skip(
      !(await paymentsOn(page)),
      "the stack takes no payments, so onboarding asks nobody to pay",
    );
    const someone = newJourneyUser();

    await inAnotherBrowser(
      browser,
      {
        baseURL,
        flagOverrides,
        who: "someone new",
        expectedResponses,
        extraHTTPHeaders: authHeaders(),
      },
      async (theirs) => {
        await signUpThroughTheApp(theirs, someone);
        const scopes = recordScopes(theirs);

        const shown = await walkThroughOnboarding(theirs);

        expect(
          shown,
          "onboarding should ask someone no company covers for a plan",
        ).toContain("plan");
        await expect(theirs.getByTestId("plan-panel")).toBeVisible();
        const personal = await personalOrg(theirs);
        expect(
          [...scopes],
          "onboarding should run in their personal organization",
        ).toEqual([personal.id]);
      },
    );
  });
});

test.describe("organizations journey: making one while organizations are off", () => {
  test("someone organizations aren't on for gets no organizations in the account menu, and the API refuses to make one", async ({
    page,
    journeyUser: _user,
  }) => {
    test.skip(
      await orgsOnForAccount(page),
      "organizations are already on for this account (an existing account's grant, or a stack that turns them on for everyone), so the API rightly lets it make one",
    );
    const before = await listOrgs(page);
    await openLibrary(page);
    const menu = await openAccountMenu(page);
    // The menu has loaded once it names the account.
    await expect(menu.getByTestId("account-menu-user-email")).toBeVisible();
    // The menu follows the browser's flag, which here is the journey's (off),
    // so this holds whatever the account's grant; the API below checks that.
    await expect(
      menu
        .locator("[data-org-id]")
        .or(menu.getByTestId("start-organization-row")),
      "the account menu should offer no organizations while the flag is off",
    ).toHaveCount(0);
    await closeMenus(page);

    const refused = await askToCreateOrg(page, uniqueStamp());
    if (refused.ok()) {
      // Made after all: delete it before failing, so no stack keeps it.
      await deleteTeamOrg(page, (await refused.json()) as Org);
    }
    expect(refused.status(), await refused.text()).toBe(403);
    expect(await listOrgs(page)).toEqual(before);
  });
});

// ── Set-up and reading only this journey does ──────────────────────────

const TEAMS_LIST = "the team organization's";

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
// The workflow's page, opened from its card on the Library page the person
// is on, settled. A workflow that has never run shows "Setup your task", which
// is returned.
async function openWorkflowPage(page: Page, workflow: Workflow) {
  const card = workflowCard(page, workflow);
  await expect(card).toBeVisible();
  await card.getByTestId("library-agent-card-see-runs-link").click();
  await waitForAgentPageLoad(page);
  const setUp = page.getByRole("button", { name: "Setup your task" });
  await expect(setUp).toBeVisible();
  return setUp;
}

async function openRunDialog(page: Page, workflow: Workflow) {
  await (await openWorkflowPage(page, workflow)).click();
  const dialog = page.getByRole("dialog", { name: "Run Workflow" });
  await expect(dialog).toBeVisible();
  return dialog;
}

function isRunStart(graphID: string) {
  return (response: Response) =>
    response.request().method() === "POST" &&
    new URL(response.url()).pathname.includes(
      `/api/graphs/${graphID}/execute/`,
    );
}

/** Holds the app's requests for Home, prefetches included, until the function
 * it returns is called. */
async function holdHome(page: Page) {
  let release = () => {};
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(/\/home\?(.*&)?_rsc=/, async (route) => {
    await released;
    await route.continue().catch(() => {});
  });
  return release;
}

/** The Library at a phone's width, where the sidebar and its profile button
 * are closed away: the page is ready once the chip says where the person is. */
async function openLibraryOnAPhone(page: Page, place: string, org: Org) {
  await loadWithList(page, () => page.goto("/library"), org);
  await expect(placeChip(page)).toContainText(place);
  await expect(page.getByText("Workflows in", { exact: true })).toBeVisible();
}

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

/** The organization the browser has saved as the one open. */
function savedOrg(page: Page) {
  return page.evaluate(
    (key) => window.localStorage.getItem(key),
    Key.ACTIVE_ORG,
  );
}

/** The signed-in user's id, as their session names them. */
async function signedInID(page: Page) {
  const response = await page.request.get("/api/auth/get-session");
  expect(response.ok(), `reading the session: ${response.status()}`).toBe(true);
  const session = (await response.json()) as { user?: { id?: string } };
  const id = session.user?.id;
  if (!id) throw new Error("the session names no user");
  return id;
}

/** Whether the stack asks for a plan: without one, nobody meets a paywall. */
async function paymentsOn(page: Page) {
  const config = await page.request.get("/api/proxy/api/platform-config");
  expect(config.ok(), `reading the platform config: ${config.status()}`).toBe(
    true,
  );
  return ((await config.json()) as { payment_enabled: boolean })
    .payment_enabled;
}

/** The organizations the page's API requests name while it shows Home. */
function recordHomeScopes(page: Page) {
  return recordScopes(page, () =>
    new URL(page.url()).pathname.startsWith("/home"),
  );
}

/** The organizations the page's API requests name, while `isOn` holds. */
function recordScopes(page: Page, isOn: () => boolean = () => true) {
  const scopes = new Set<string>();
  page.on("request", (request) => {
    if (!isOn()) return;
    if (!request.url().includes("/api/proxy/api/")) return;
    const org = request.headers()["x-org-id"];
    if (org) scopes.add(org);
  });
  return scopes;
}

/** The statuses onboarding's hire of its plan's team is answered with. */
function recordPlanHires(page: Page) {
  const statuses: number[] = [];
  page.on("response", (response) => {
    if (response.request().method() !== "POST") return;
    if (!response.url().includes("/onboarding/brain-dump/plan/hire")) return;
    statuses.push(response.status());
  });
  return statuses;
}

/** The hire's last answer: it asks again only when it got none. It may land
 * after Home opens, since the preparing screen stops waiting for it. */
async function lastPlanHire(statuses: number[]) {
  await expect
    .poll(() => statuses.length, {
      message: "onboarding should hire its plan's team",
      timeout: 30_000,
    })
    .toBeGreaterThan(0);
  return statuses[statuses.length - 1];
}

/** The team onboarding's plan hires, by name, as the plan says. */
async function planTeam(api: OrgAPI) {
  const response = await api.get("/onboarding/brain-dump/plan");
  expect(response.ok(), `reading the plan: ${response.status()}`).toBe(true);
  return ((await response.json()) as { team: { name: string }[] }).team
    .map((expert) => expert.name)
    .sort();
}

/** The person's experts in `api`'s organization, by name. */
async function expertNames(api: OrgAPI) {
  const response = await api.get("/experts");
  expect(
    response.ok(),
    `listing experts in ${api.org.name}: ${response.status()}`,
  ).toBe(true);
  return ((await response.json()) as { name: string }[])
    .map((expert) => expert.name)
    .sort();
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
