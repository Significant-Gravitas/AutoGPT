import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useOrgTeamStore } from "@/services/org-team/store";

export const ORG_ID = "org-acme";
export const ORG_NAME = "Acme";

const CREATED = new Date("2026-01-01T00:00:00Z");

function team(
  fields: Partial<TeamResponse> & Pick<TeamResponse, "id" | "name">,
) {
  return {
    slug: null,
    description: null,
    is_default: false,
    join_policy: "OPEN",
    org_id: ORG_ID,
    member_count: 3,
    is_member: false,
    created_at: CREATED,
    is_team_admin: false,
    last_used_at: null,
    workflow_count: null,
    admins: null,
    ...fields,
  } satisfies TeamResponse;
}

export const GENERAL = team({
  id: "team-general",
  name: "General",
  is_default: true,
  member_count: 12,
  is_member: true,
  workflow_count: 4,
});

export const DESIGN = team({
  id: "team-design",
  name: "Design",
  member_count: 9,
  is_member: true,
  workflow_count: 6,
});

export const OPS = team({
  id: "team-ops",
  name: "Ops",
  member_count: 7,
  workflow_count: 3,
});

export const SECRET = team({
  id: "team-secret",
  name: "Secret",
  join_policy: "PRIVATE",
  member_count: 2,
  workflow_count: 1,
});

/** The same teams as an owner or admin reads them: with their admins. */
export function withAdmins(teams: TeamResponse[]) {
  return teams.map((each) => ({
    ...each,
    admins:
      each.id === SECRET.id
        ? [{ user_id: "user-priya", name: "Priya", email: "priya@acme.test" }]
        : [{ user_id: "user-owner", name: null, email: "owner@acme.test" }],
  }));
}

/** A company organization open in the store, as the provider leaves it. */
export function openCompany(isPersonal = false) {
  useOrgTeamStore.setState({
    activeOrgID: ORG_ID,
    activeTeamID: null,
    orgs: [
      {
        id: ORG_ID,
        name: ORG_NAME,
        slug: "acme",
        avatarUrl: null,
        isPersonal,
        memberCount: 12,
      },
    ],
    teams: [],
    isLoaded: true,
  });
}
