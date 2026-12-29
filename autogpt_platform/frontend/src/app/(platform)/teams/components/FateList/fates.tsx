import {
  Chatting01Icon,
  Clock01Icon,
  Folder01Icon,
  PlayCircleIcon,
  UserStar01Icon,
  WorkflowIcon,
} from "@hugeicons/core-free-icons";

import type { Fate } from "./FateList";

/**
 * Everything that goes, and what the team keeps, when somebody is removed from
 * a team. It can't be undone, so the list names all that the server deletes
 * (`member_removal.py`, `org_segment.py`). Group chats the person started go
 * too, for everyone in them: they get a line here once customers have them.
 */

const KEPT = "They stay with the team";

interface Removal {
  // The team as a sentence names it.
  teamName: string;
  // The person's first name.
  first: string;
}

/** Nobody is told how much of each a teammate has, so nothing is counted. */
export function fatesOfRemoval({ teamName, first }: Removal): Fate[] {
  return [
    { icon: Chatting01Icon, text: `${first}'s chats here`, mark: "Deleted" },
    { icon: Folder01Icon, text: `${first}'s files here`, mark: "Deleted" },
    {
      icon: Clock01Icon,
      text: `${first}'s schedules, triggers and templates here`,
      mark: "Deleted",
    },
    { icon: PlayCircleIcon, text: `${first}'s runs here`, mark: "Deleted" },
    {
      icon: UserStar01Icon,
      text: `${first}'s own experts here`,
      mark: "Deleted",
    },
    {
      icon: WorkflowIcon,
      text: `Workflows ${first} made in ${teamName}`,
      mark: "Kept",
      detail: KEPT,
    },
  ];
}
