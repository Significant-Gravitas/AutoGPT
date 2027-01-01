import { beforeEach, describe, expect, it } from "vitest";

import { watchForRefusal } from "@/services/org-team/lost-organization";
import { useOrgTeamStore } from "@/services/org-team/store";

import { handleRefusedLookup } from "../helpers";

// The backend's refusal of a request naming a team the caller is no longer an
// active member of (`get_request_context`, step 4); the services' own tests
// read it from the backend's source.
const LOST_TEAM = { detail: "User is not an active member of this workspace" };

function refusal(body: unknown) {
  return new Response(JSON.stringify(body), {
    status: 403,
    headers: { "Content-Type": "application/json" },
  });
}

describe("a refused workspace lookup", () => {
  beforeEach(() => {
    window.localStorage.clear();
    useOrgTeamStore.setState({
      activeOrgID: "org-acme",
      activeTeamID: "team-squad",
      teams: [],
      listedTeamIDs: null,
    });
  });

  it("opens the organization's home in place of the team it named, when that team is lost", async () => {
    const accountRefused = await handleRefusedLookup(
      refusal(LOST_TEAM),
      watchForRefusal("org-acme", "team-squad"),
    );

    expect(accountRefused).toBe(false);
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: "org-acme",
      activeTeamID: null,
    });
  });

  it("leaves the open team alone when the lookup named none", async () => {
    await handleRefusedLookup(
      refusal(LOST_TEAM),
      watchForRefusal("org-acme", ""),
    );

    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: "org-acme",
      activeTeamID: "team-squad",
    });
  });
});
