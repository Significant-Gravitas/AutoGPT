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

// A personal workspace has no one to share with, and a team organization
// whose one team holds everyone has no other team.
export function canShareWithATeam(state: OrgTeamScope): boolean {
  const isTeamOrg = state.orgs.some(
    (org) => org.id === state.activeOrgID && !org.isPersonal,
  );
  const teams = state.teams.filter((team) => team.orgId === state.activeOrgID);
  return isTeamOrg && teams.length > 1;
}

export function teamName(
  teams: { id: string; name: string }[],
  teamId: string,
): string {
  return teams.find((team) => team.id === teamId)?.name ?? "A team";
}
