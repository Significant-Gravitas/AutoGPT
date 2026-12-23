import { expect, test } from "./fixtures";
import { openLibrary } from "./library-organization";
import { isLibraryListRead } from "./library-reads";

// A team organization and team saved in this browser where organizations were
// on, and which the user may since have left. With them off (the journeys'
// default), the workspace comes from the server and the saved choice must go
// unread: never sent, then deleted.
const SAVED_ORG = "6b4e6d1e-7c1f-4f8e-9a51-0f2a8f7d2c11";
const SAVED_TEAM = "0d3f2a6c-5b8e-4c71-8f20-9e4a7b1c3d55";

test.describe("workspace start-up journey", () => {
  test("with organizations off, a team organization saved in the browser reaches no request, and the Library loads in the personal workspace", async ({
    page,
    journeyUser: _user,
  }) => {
    const sentWithSavedScope: string[] = [];
    const libraryReadOrgs: (string | undefined)[] = [];
    page.on("request", (request) => {
      const headers = request.headers();
      if (
        headers["x-org-id"] === SAVED_ORG ||
        headers["x-team-id"] === SAVED_TEAM
      ) {
        sentWithSavedScope.push(
          `${request.method()} ${new URL(request.url()).pathname}`,
        );
      }
      if (isLibraryListRead(request)) libraryReadOrgs.push(headers["x-org-id"]);
    });
    await page.addInitScript(
      ([org, team]) => {
        window.localStorage.setItem("active-org-id", org);
        window.localStorage.setItem("active-team-id", team);
      },
      [SAVED_ORG, SAVED_TEAM],
    );

    await openLibrary(page);
    await expect
      .poll(() => libraryReadOrgs.length, {
        message: "the Library should read its list once the workspace loads",
      })
      .toBeGreaterThan(0);

    expect(
      sentWithSavedScope,
      "requests that carried the saved team organization or team",
    ).toEqual([]);
    // The list waited for the workspace: it went out in the personal one.
    for (const org of libraryReadOrgs) {
      expect(org, "the organization a Library read went out in").toBeTruthy();
      expect(org).not.toBe(SAVED_ORG);
    }
    expect(
      await page.evaluate(() => ({
        org: window.localStorage.getItem("active-org-id"),
        team: window.localStorage.getItem("active-team-id"),
      })),
      "the saved choice, deleted unread",
    ).toEqual({ org: null, team: null });
  });
});
