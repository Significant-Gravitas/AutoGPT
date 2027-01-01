import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { CannotShareReason } from "@/app/api/__generated__/models/cannotShareReason";
import type { GrantListResponse } from "@/app/api/__generated__/models/grantListResponse";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { TeamToJoin } from "@/app/api/__generated__/models/teamToJoin";
import { OwnerType } from "@/app/api/__generated__/models/ownerType";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { GrantCapability } from "@/services/org-team/grants";
import type { Team } from "@/services/org-team/store";

import { currentVersion } from "./keptVersion";

// The grant's principal is always a team in this UI (org-home / user grants
// aren't offered here).
export const PRINCIPAL_TYPE_TEAM = "TEAM";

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

export function activeOrganizationName(state: {
  activeOrgID: string | null;
  orgs: { id: string; name: string }[];
}) {
  return state.orgs.find((org) => org.id === state.activeOrgID)?.name ?? "";
}

const LONGEST_NAME_IN_SENTENCE = 24;

/** The organization in a sentence: "Acme", or for a long name, "the
 *  organization". */
export function organizationInSentence(name: string) {
  return name && name.length <= LONGEST_NAME_IN_SENTENCE
    ? name
    : "the organization";
}

export function organizationPossessive(name: string) {
  return `${organizationInSentence(name)}'s`;
}

// Offered in a team organization where the person is in a team; a personal
// workspace has no one to share with. The store lists the teams the person
// belongs to, and the dialog offers every team they can see. Whether they may
// share this workflow is the server's call.
export function canShareWithATeam(state: OrgTeamScope): boolean {
  return (
    isTeamOrg(state) &&
    state.teams.some((team) => team.orgId === state.activeOrgID)
  );
}

// A team's admins can share the team's workflows, and a person their own. An
// organization owner or admin can share any workflow, once they're in the
// team it lives in. The team's wording matches the server's refusal. One that
// belongs to the whole organization says that everyone has it instead.
export function whoMayShare(ownerType: string | null | undefined): string {
  if (ownerType === OwnerType.TEAM)
    return "Only an admin of the team this workflow belongs to, or an organization owner or admin in that team, can share it.";
  return "Only this workflow's owner, or an organization owner or admin, can share it.";
}

// What the dialog shows beside the list of shares, from the server's answer:
// the form only once the server says they may share.
export type ShareView =
  /** Whether the server let them read which teams it was shared with before. */
  | { kind: "everyones"; canSeeShares: boolean }
  | { kind: "marketplace" }
  /** The organization has no such workflow, or none any more. */
  | { kind: "gone" }
  | { kind: "not-allowed" }
  | { kind: "loading" }
  | { kind: "error" }
  | { kind: "form" }
  | { kind: "join"; team: TeamToJoin }
  | { kind: "cannot"; reason: CannotShareReason | null; hasShares: boolean };

export function shareView(args: {
  isEveryones: boolean;
  isMarketplaces: boolean;
  isNotFound: boolean;
  isNotAllowed: boolean;
  isLoading: boolean;
  isError: boolean;
  listing: GrantListResponse | undefined;
}): ShareView {
  if (args.isLoading) return { kind: "loading" };
  if (args.isNotFound)
    return { kind: args.isMarketplaces ? "marketplace" : "gone" };
  if (args.isNotAllowed)
    return args.isEveryones
      ? { kind: "everyones", canSeeShares: false }
      : { kind: "not-allowed" };
  if (args.isError || !args.listing) return { kind: "error" };
  // Only after its list: it can have been shared with a team before, and this
  // box is the only place to stop that.
  if (args.isEveryones) return { kind: "everyones", canSeeShares: true };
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
  if (args.reason === CannotShareReason.team_deleted)
    return args.hasShares
      ? "This workflow's team was deleted, so it can't be shared. You can still stop sharing with the teams above."
      : "This workflow's team was deleted, so it can't be shared.";
  if (args.reason === CannotShareReason.not_allowed)
    return whoMayShare(args.ownerType);
  return "You can’t share this workflow.";
}

/** Whether an entry is somebody else's workflow, added from the Marketplace.
 *  Not being theirs to change isn't enough: a team's workflow isn't either.
 *  The list of workflows sends only the version, a workflow's page both. */
export function isFromMarketplace(
  agent: Pick<
    LibraryAgent,
    "can_access_graph" | "marketplace_listing" | "store_listing_version_id"
  >,
) {
  return (
    !agent.can_access_graph &&
    Boolean(agent.marketplace_listing || agent.store_listing_version_id)
  );
}

/** Who can share it again, to someone who may stop a share but not make one,
 *  and so gets no Undo. */
export function whoCanShareAgain(view: ShareView): string | null {
  if (view.kind === "join")
    return `A team admin of ${view.team.name} can share it again.`;
  if (view.kind === "cannot" && view.reason === CannotShareReason.team_deleted)
    return "It can't be shared again.";
  return null;
}

// A refused share can mean their place changed, such as leaving the
// workflow's team; a missing team or workflow, that one was deleted. Either
// way the box asks the server again which teams there are.
export function shareFailureNeedsTeams(error: unknown): boolean {
  return (
    error instanceof ApiError && (error.status === 403 || error.status === 404)
  );
}

export interface WorkflowOwner {
  /** The team it lives in, when the person may know it. */
  teamId: string | null;
  team: Team | null;
  /** Whether that team owns it, rather than a person who keeps it there. */
  isTeams: boolean;
  isYours: boolean;
  /** Who made it, when the workflow's history says. */
  makerId: string | null;
  /** The line under the title: whose it is and who made it. */
  line: string | null;
}

/** Whose workflow this is, from its own history rather than from the library
 *  entry it was opened from, which may sit in another team. */
export function describeOwner(args: {
  versions: GraphModel[];
  teams: Team[];
  teamToJoin: TeamToJoin | null;
  members: OrgMemberResponse[];
  userId: string | null;
}): WorkflowOwner {
  const { versions, teams, teamToJoin, members, userId } = args;
  const current = currentVersion(versions);
  const teamId = current?.team_id ?? teamToJoin?.id ?? null;
  const team = teams.find(({ id }) => id === teamId) ?? null;
  const teamName = team?.name ?? teamToJoin?.name;
  const isTeams = current
    ? current.owner_type === OwnerType.TEAM
    : teamToJoin !== null;
  const isYours =
    current?.owner_type === OwnerType.USER &&
    userId !== null &&
    current.user_id === userId;
  const makerId =
    versions.find(({ version }) => version === 1)?.created_by_user_id ?? null;
  const maker = members.find(({ user_id }) => user_id === makerId)?.name;

  const whose = isYours
    ? "Your own workflow"
    : isTeams && teamName && `${teamName}'s workflow`;
  const line =
    isYours || !maker
      ? whose || null
      : whose
        ? `${whose}, made by ${maker}`
        : `Made by ${maker}`;
  return { teamId, team, isTeams, isYours, makerId, line };
}

/** The teams that can still get it: not those with a row, nor its own. */
export function teamsWithoutIt(args: {
  teams: Team[];
  rows: SharedRow[];
  ownTeamId: string | null;
}) {
  const having = new Set(args.rows.map(({ grant }) => grant.principal_id));
  return args.teams.filter(
    ({ id }) => id !== args.ownTeamId && !having.has(id),
  );
}

/** The team used last first, then by name, with General last. */
export function sortForSharing(teams: Team[]) {
  return [...teams].sort(
    (a, b) =>
      Number(a.isDefault) - Number(b.isDefault) ||
      (b.lastUsedAt ?? 0) - (a.lastUsedAt ?? 0) ||
      a.name.localeCompare(b.name),
  );
}

export interface SharedRow {
  grant: GrantResponse;
  isStopped: boolean;
  /** Since when it has the workflow, as the box first showed it: a share made
   *  again to undo a stop is new to the server. */
  since: Date;
}

/** The teams that have the workflow, oldest first, and in their old places
 *  those that lost it since the box opened. */
export function shareRows(
  grants: GrantResponse[],
  stopped: GrantResponse[],
): SharedRow[] {
  const isOf = (teamId: string) => (grant: GrantResponse) =>
    grant.principal_id === teamId;
  const gone = stopped.filter(
    (grant) => !grants.some(isOf(grant.principal_id)),
  );
  return [...grants, ...gone]
    .map((grant) => ({
      grant,
      isStopped: gone.includes(grant),
      since: new Date(
        (stopped.find(isOf(grant.principal_id)) ?? grant).created_at,
      ),
    }))
    .sort((a, b) => a.since.getTime() - b.since.getTime());
}

const MOST_PILLS = 6;
const PILLS_WHEN_MORE = 3;

/** The teams offered as pills, and how many more the search has. */
export function pickPills(teams: Team[]) {
  if (teams.length <= MOST_PILLS) return { shown: teams, more: 0 };
  const general = teams.filter((team) => team.isDefault);
  const others = teams.filter((team) => !team.isDefault);
  const shown = [...others.slice(0, PILLS_WHEN_MORE), ...general];
  return { shown, more: teams.length - shown.length };
}
