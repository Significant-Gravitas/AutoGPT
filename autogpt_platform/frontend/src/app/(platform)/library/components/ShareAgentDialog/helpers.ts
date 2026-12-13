import { CannotShareReason } from "@/app/api/__generated__/models/cannotShareReason";
import type { GrantListResponse } from "@/app/api/__generated__/models/grantListResponse";
import type { TeamToJoin } from "@/app/api/__generated__/models/teamToJoin";
import { OwnerType } from "@/app/api/__generated__/models/ownerType";
import type { SelectOption } from "@/components/atoms/Select/Select";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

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

interface ActiveOrgScope {
  activeOrgID: string | null;
  orgs: { id: string; isPersonal: boolean }[];
}

interface OrgTeamScope extends ActiveOrgScope {
  teams: { orgId: string }[];
}

export function isTeamOrg(state: ActiveOrgScope): boolean {
  return state.orgs.some(
    (org) => org.id === state.activeOrgID && !org.isPersonal,
  );
}

// Offered in a team organization where the person is in a team; a personal
// workspace has no one to share with. The store lists the teams the person
// belongs to, and the dialog offers every team they can see. Whether they may
// share this workflow is the server's call (see sharingRestriction).
export function canShareWithATeam(state: OrgTeamScope): boolean {
  return (
    isTeamOrg(state) &&
    state.teams.some((team) => team.orgId === state.activeOrgID)
  );
}

// A team's admins can share the team's workflows, and a person their own. An
// organization owner or admin can share any workflow, once they're in the
// team it lives in. The team's wording matches the server's refusal.
export function whoMayShare(ownerType: string | null | undefined): string {
  if (ownerType === OwnerType.TEAM)
    return "Only an admin of the team this workflow belongs to, or an organization owner or admin in that team, can share it.";
  if (ownerType === OwnerType.ORG)
    return "Only an organization owner or admin can share a workflow that belongs to the organization.";
  return "Only this workflow's owner, or an organization owner or admin, can share it.";
}

// A workflow that belongs to a team or the organization has no personal owner,
// so the dialog says who can share it before anyone tries.
export function sharingRestriction(
  ownerType: string | null | undefined,
): string | null {
  return ownerType === OwnerType.TEAM || ownerType === OwnerType.ORG
    ? whoMayShare(ownerType)
    : null;
}

// What the dialog shows beside the list of shares, from the server's answer:
// the form only once the server says they may share.
export type ShareView =
  | { kind: "not-allowed" }
  | { kind: "loading" }
  | { kind: "error" }
  | { kind: "form" }
  | { kind: "join"; team: TeamToJoin }
  | { kind: "cannot"; reason: CannotShareReason | null; hasShares: boolean };

export function shareView(args: {
  isNotAllowed: boolean;
  isError: boolean;
  listing: GrantListResponse | undefined;
}): ShareView {
  if (args.isNotAllowed) return { kind: "not-allowed" };
  if (args.isError) return { kind: "error" };
  if (!args.listing) return { kind: "loading" };
  if (args.listing.may_share) return { kind: "form" };
  if (args.listing.team_to_join)
    return { kind: "join", team: args.listing.team_to_join };
  return {
    kind: "cannot",
    reason: args.listing.cannot_share_reason ?? null,
    hasShares: args.listing.grants.length > 0,
  };
}

// Why the server says they can't share a workflow, and what they can do next.
// The first sentence of each reason is the server's refusal for it (`_message`
// in the backend's `orgs/grant_access.py`); change both together.
export function cannotShareCopy(args: {
  reason: CannotShareReason | null;
  ownerType: string | null | undefined;
  hasShares: boolean;
}): string {
  if (args.reason === CannotShareReason.team_role)
    return "Your role in this workflow's team doesn't cover its workflows, so you can't share it. One of the team's admins can change your role.";
  if (args.reason === CannotShareReason.team_deleted)
    return args.hasShares
      ? "This workflow's team was deleted, so it can't be shared. You can still revoke access for the teams below."
      : "This workflow's team was deleted, so it can't be shared.";
  if (args.reason === CannotShareReason.not_allowed)
    return whoMayShare(args.ownerType);
  return "You can’t share this workflow.";
}

// A refused share can mean their place changed, such as leaving the
// workflow's team; a missing team or workflow, that one was deleted. Either
// way the dialog asks the server again what they may do, and which teams
// there are.
export function shareFailureNeedsRefresh(error: unknown): boolean {
  return (
    error instanceof ApiError && (error.status === 403 || error.status === 404)
  );
}

// The team they picked, while the server still lists it: one deleted since
// (a share that fails with a 404 reloads the list) drops out of the choice,
// so Share can't send it again.
export function listedTeamId(
  teamId: string | null,
  teams: { id: string }[],
): string | null {
  return teams.some((team) => team.id === teamId) ? teamId : null;
}

export function teamName(
  teams: { id: string; name: string }[],
  teamId: string,
): string {
  return teams.find((team) => team.id === teamId)?.name ?? "A team";
}
