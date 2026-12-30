import { getTeamInitial } from "@/components/atoms/TeamTile/helpers";

/** An organization's first letter, or two where another of `names`, the ones
 *  it is listed with, starts the same. */
export function getOrgLetters(name: string, names: string[]) {
  const initial = getTeamInitial(name);
  const alike = names.filter((other) => getTeamInitial(other) === initial);
  if (alike.length < 2) return initial;
  const [firstWord, secondWord] = name.trim().split(/\s+/);
  const next = secondWord ? [...secondWord][0] : [...firstWord][1];
  return `${initial}${next?.toUpperCase() ?? ""}`;
}
