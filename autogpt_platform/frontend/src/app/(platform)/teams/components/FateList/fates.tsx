import {
  Chatting01Icon,
  Folder01Icon,
  Key01Icon,
  PlayCircleIcon,
  Store01Icon,
  UserStar01Icon,
  WorkflowIcon,
} from "@hugeicons/core-free-icons";

import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";

import { getTeamFilesHref } from "../../helpers";
import type { Fate } from "./FateList";

/**
 * Everything that goes, and what the team keeps, when somebody leaves a team
 * or is removed from it. Neither can be undone, so both lists name all that
 * the server deletes, which is the same for both (`member_removal.py`,
 * `org_segment.py`, and `finalize_team_member_removal` for the API keys): a
 * line added to one belongs in the other. Group chats the person started are
 * deleted too, for everyone in them: when group chats ship, add a line here.
 */

const KEPT = "They stay with the team";
const KEYS_STOP = "Anything built on them stops working.";

/** What was counted of the person's own, or that there is none of it. */
export type CountedFate = Pick<Fate, "text" | "mark" | "detail">;

export function line(text: string, isAny: boolean): CountedFate {
  return { text, mark: isAny ? "Deleted" : null };
}

const WORK =
  "runs, schedules, triggers, templates, workflow folders and open approvals";

/** What goes with somebody's own experts: `name` when it is one. */
export function withExperts(name?: string) {
  return `With ${name ? `${name}'s` : "their"} routines, memory and skills.`;
}

interface Leaving {
  teamID: string;
  // The team as a sentence names it.
  teamName: string;
  chats: CountedFate;
  files: CountedFate;
  experts: CountedFate;
  // False only when the person is known to have none for this team.
  mayHaveKeys: boolean;
  orgName: string;
  // Workflows there are still the person's own, and nobody else is in the team
  // to take them over. What the team owns stays, whoever leaves.
  losesOwnWorkflows: boolean;
  // The organization's owner, who then gets what others still use. Null when
  // it is the person who leaves, or can't be read.
  heir: string | null;
}

export function fatesOfLeaving({
  teamID,
  teamName,
  chats,
  files,
  experts,
  mayHaveKeys,
  orgName,
  losesOwnWorkflows,
  heir,
}: Leaving): Fate[] {
  return [
    { icon: Chatting01Icon, ...chats },
    {
      icon: Folder01Icon,
      ...files,
      detail: files.mark ? (
        <Link
          href={getTeamFilesHref(teamID)}
          variant="secondary"
          tone="secondary"
        >
          <Text as="span" variant="small" tone="inherit">
            See them first, to keep a copy
          </Text>
        </Link>
      ) : undefined,
    },
    {
      icon: PlayCircleIcon,
      text: `Your ${WORK} here`,
      mark: "Deleted",
    },
    { icon: UserStar01Icon, ...experts },
    {
      icon: Store01Icon,
      text: "Workflows you added from the Marketplace here",
      mark: "Deleted",
      detail: "You can add them again.",
    },
    ...(mayHaveKeys
      ? [
          {
            icon: Key01Icon,
            text: `API keys you made for ${teamName}`,
            mark: "Deleted" as const,
            detail: KEYS_STOP,
          },
        ]
      : []),
    {
      icon: WorkflowIcon,
      text: `Workflows you made in ${teamName}`,
      mark: "Kept",
      detail: KEPT,
    },
    ...(losesOwnWorkflows
      ? [
          {
            icon: WorkflowIcon,
            text: `Workflows in ${teamName} that are yours, not the team's`,
            mark: "Deleted" as const,
            detail: `Nobody else is in the team to keep them. They are deleted with their Marketplace listings.${heir ? ` Any that other people still use go to ${heir}, who owns ${orgName}, with their listings.` : ""}`,
          },
        ]
      : []),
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
    {
      icon: Chatting01Icon,
      text: `${first}'s chats, files and file folders here`,
      mark: "Deleted",
    },
    {
      icon: PlayCircleIcon,
      text: `${first}'s ${WORK} here`,
      mark: "Deleted",
    },
    {
      icon: UserStar01Icon,
      text: `${first}'s own experts here`,
      mark: "Deleted",
      detail: withExperts(),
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
