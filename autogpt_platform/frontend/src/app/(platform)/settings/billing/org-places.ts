// The organization's own place, which belongs to no team.
export const COMPANY_WIDE = "Company-wide";
const DELETED_TEAM = "A deleted team";
// One the reader left charges in, and isn't in any more.
const PRIVATE_TEAM = "A private team";
export const FORMER_MEMBER = "Former member";
export const NOBODY = "Not started by a person";

// The server's mark on a team it may leave unnamed. One from before that
// leaves the mark out.
export interface TeamMark {
  team_is_private?: boolean;
}

export function teamName(team: TeamMark & { team_name?: string | null }) {
  return team.team_name || (team.team_is_private ? PRIVATE_TEAM : DELETED_TEAM);
}

export function withYou(name: string | null | undefined, isYou: boolean) {
  if (!isYou) return name || FORMER_MEMBER;
  return name ? `${name} (you)` : "You";
}
