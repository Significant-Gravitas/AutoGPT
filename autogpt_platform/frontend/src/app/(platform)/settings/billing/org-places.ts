// The organization's own place, which belongs to no team.
export const NO_TEAM = "No team";
export const DELETED_TEAM = "A deleted team";
export const FORMER_MEMBER = "Former member";
export const NOBODY = "Not started by a person";

export function withYou(name: string | null | undefined, isYou: boolean) {
  if (!isYou) return name || FORMER_MEMBER;
  return name ? `${name} (you)` : "You";
}
