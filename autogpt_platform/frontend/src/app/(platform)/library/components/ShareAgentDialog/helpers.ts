import type { SelectOption } from "@/components/atoms/Select/Select";

// The grant's principal is always a team in this UI (org-home / user grants
// aren't offered here).
export const PRINCIPAL_TYPE_TEAM = "TEAM";

// What a shared team can do with the agent. EXECUTE implies VIEW on the
// backend, so the two are offered as a single either/or choice.
export const GrantCapability = {
  View: "VIEW",
  Execute: "EXECUTE",
} as const;

export const capabilityOptions: SelectOption[] = [
  { value: GrantCapability.View, label: "Can view" },
  { value: GrantCapability.Execute, label: "Can run" },
];

export function capabilityLabel(capability: string): string {
  return capability === GrantCapability.Execute ? "Can run" : "Can view";
}

interface OrgTeamScope {
  activeOrgID: string | null;
  orgs: { id: string; isPersonal: boolean }[];
  teams: { orgId: string }[];
}

// Sharing targets a team of a team organization; a personal workspace has no
// one to share with. The store lists the teams the person belongs to, and the
// dialog offers every team they can see.
export function canShareWithATeam(state: OrgTeamScope): boolean {
  const isTeamOrg = state.orgs.some(
    (org) => org.id === state.activeOrgID && !org.isPersonal,
  );
  return (
    isTeamOrg && state.teams.some((team) => team.orgId === state.activeOrgID)
  );
}

export function teamName(
  teams: { id: string; name: string }[],
  teamId: string,
): string {
  return teams.find((team) => team.id === teamId)?.name ?? "A team";
}
