import {
  Chatting01Icon,
  Key01Icon,
  PlayCircleIcon,
  Store01Icon,
  UserStar01Icon,
  WorkflowIcon,
} from "@hugeicons/core-free-icons";

import type { Fate } from "./FateList";

/**
 * Everything that goes, and what the team keeps, when somebody is removed from
 * a team. It can't be undone, so the list names all that the server deletes
 * (`member_removal.py`, `org_segment.py`, and `finalize_team_member_removal`
 * for the API keys). Group chats the person started go
 * too, for everyone in them: they get a line here once customers have them.
 */

const KEPT = "They stay with the team";
const KEYS_STOP = "Anything built on them stops working.";

interface Removal {
  // The team as a sentence names it.
  teamName: string;
  // The person's first name.
  first: string;
}

/** Nobody is told how much of each a teammate has, so nothing is counted. */
export function fatesOfRemoval({ teamName, first }: Removal): Fate[] {
  return [
    {
      icon: Chatting01Icon,
      text: `${first}'s chats and files here`,
      mark: "Deleted",
    },
    {
      icon: PlayCircleIcon,
      text: `${first}'s runs, schedules, triggers and templates here`,
      mark: "Deleted",
    },
    {
      icon: UserStar01Icon,
      text: `${first}'s own experts here`,
      mark: "Deleted",
    },
    {
      icon: Store01Icon,
      text: `Workflows ${first} added from the Marketplace here`,
      mark: "Deleted",
      detail: `${first} can add them again.`,
    },
    {
      icon: Key01Icon,
      text: `API keys ${first} made for ${teamName}`,
      mark: "Deleted",
      detail: KEYS_STOP,
    },
    {
      icon: WorkflowIcon,
      text: `Workflows ${first} made in ${teamName}`,
      mark: "Kept",
      detail: KEPT,
    },
  ];
}
