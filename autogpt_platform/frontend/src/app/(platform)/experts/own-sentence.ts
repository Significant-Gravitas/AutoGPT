import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import type { Org, Team } from "@/services/org-team/store";

interface Args {
  company: Org;
  /** The teams the person is in; none when they couldn't be read, since
   *  everybody is in General. */
  teams: Team[];
  /** Null when their role couldn't be read. */
  isOwner: boolean | null;
}

const OWN = "Only you can use these.";

/** Who can use a person's own experts, and what deletes them. An expert sits
 *  in the team it was hired or created in, and goes when the person leaves it.
 *  General can't be left, and the owner can't leave the company. */
export function describeOwn({ company, teams, isOwner }: Args) {
  const leavable = teams.filter((team) => !team.isDefault);
  const isKnown = teams.length > 0 && isOwner !== null;

  if (isKnown && leavable.length === 0) {
    return isOwner
      ? OWN
      : `${OWN} They are deleted if you leave ${company.name}.`;
  }
  const team =
    isKnown && leavable.length === 1
      ? nameInSentence(leavable[0].name)
      : "a team";
  const leavingTeam = `Leaving ${team} deletes the ones you hired or created in it.`;
  return isOwner
    ? `${OWN} ${leavingTeam}`
    : `${OWN} ${leavingTeam} Leaving ${company.name} deletes them all.`;
}
