import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchTeams } from "@/providers/org-team/workspace-lookup";

import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "../header-names";
import { withRefusedScopeHandling } from "../lost-organization";
import { useOrgTeamStore } from "../store";

const PERSONAL = {
  id: "org-personal",
  name: "Personal",
  slug: "personal",
  avatarUrl: null,
  isPersonal: true,
  memberCount: 1,
};
const ACME = { ...PERSONAL, id: "org-acme", name: "Acme", isPersonal: false };
const NOT_A_MEMBER = "User is not an active member of this organization";
const NOT_IN_THE_TEAM = "User is not an active member of this workspace";

/** The server refuses what goes out, after `whileOut` has happened. */
function refuse(detail: string, whileOut = () => {}) {
  const answer = vi.fn<typeof fetch>(async () => {
    whileOut();
    return Response.json({ detail }, { status: 403 });
  });
  vi.stubGlobal("fetch", answer);
}

const REQUESTS: [string, () => Promise<unknown>][] = [
  [
    "a request made outside the API client",
    () =>
      withRefusedScopeHandling(fetch)("/api/chat", {
        headers: { [ORG_HEADER_NAME]: ACME.id, [TEAM_HEADER_NAME]: "design" },
      }),
  ],
  ["a lookup of the teams", () => fetchTeams(ACME.id)],
];

beforeEach(() => {
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    activeTeamID: "design",
    orgs: [PERSONAL, ACME],
    personalOrgID: PERSONAL.id,
    teams: [],
    isLoaded: true,
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  useOrgTeamStore.setState({
    activeOrgID: null,
    activeTeamID: null,
    orgs: [],
    personalOrgID: null,
  });
  window.localStorage.clear();
});

describe.each(REQUESTS)("%s in an organization, once refused", (_, send) => {
  it("closes the organization it went out from", async () => {
    refuse(NOT_A_MEMBER);
    await send();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id);
  });

  it("leaves it open for somebody who is back in it by then", async () => {
    useOrgTeamStore.setState({ activeOrgID: PERSONAL.id });
    refuse(NOT_A_MEMBER, () =>
      useOrgTeamStore.getState().setActiveOrg(ACME.id),
    );
    await send();
    const { activeOrgID, orgs } = useOrgTeamStore.getState();
    expect(activeOrgID).toBe(ACME.id);
    expect(orgs).toContainEqual(ACME);
  });
});

it("closes the team a refused request named, not the organization", async () => {
  refuse(NOT_IN_THE_TEAM);
  await REQUESTS[0][1]();
  expect(useOrgTeamStore.getState()).toMatchObject({
    activeOrgID: ACME.id,
    activeTeamID: null,
  });
});
