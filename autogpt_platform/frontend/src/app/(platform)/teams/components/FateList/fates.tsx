import {
  Chatting01Icon,
  Clock01Icon,
  Folder01Icon,
  PlayCircleIcon,
  UserStar01Icon,
  WorkflowIcon,
} from "@hugeicons/core-free-icons";

import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";

import type { Fate } from "./FateList";

/**
 * Every line of the two dialogs that say what goes when somebody leaves a team
 * or is removed from it. Both follow one removal on the server
 * (`member_removal.py`), so a line added to one belongs in the other.
 */

const KEPT = "They stay with the team";

/** What was counted of the person's own, or that there is none of it. */
export type CountedFate = Pick<Fate, "text" | "mark">;

interface Leaving {
  // The team as a sentence names it.
  teamName: string;
  chats: CountedFate;
  files: CountedFate;
  experts: CountedFate;
}

export function fatesOfLeaving({
  teamName,
  chats,
  files,
  experts,
}: Leaving): Fate[] {
  return [
    { icon: Chatting01Icon, ...chats },
    {
      icon: Folder01Icon,
      ...files,
      detail: files.mark ? <SeeFilesFirst /> : undefined,
    },
    {
      icon: Clock01Icon,
      text: `Schedules on ${teamName}'s workflows`,
      mark: "Deleted",
    },
    { icon: Clock01Icon, text: "Schedules only you use", mark: "Deleted" },
    { icon: PlayCircleIcon, text: "Your runs here", mark: "Deleted" },
    { icon: UserStar01Icon, ...experts },
    {
      icon: WorkflowIcon,
      text: `Workflows you made in ${teamName}`,
      mark: "Kept",
      detail: KEPT,
    },
  ];
}

interface Removal {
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
      text: `Schedules on ${teamName}'s workflows`,
      mark: "Deleted",
    },
    {
      icon: Clock01Icon,
      text: `Schedules only ${first} uses`,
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

function SeeFilesFirst() {
  return (
    <Link href="/artifacts" variant="secondary" tone="secondary">
      <Text as="span" variant="small" tone="inherit">
        See them first, to keep a copy
      </Text>
    </Link>
  );
}
