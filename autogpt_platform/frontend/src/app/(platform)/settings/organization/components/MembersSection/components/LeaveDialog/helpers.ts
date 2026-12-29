import {
  BubbleChatIcon,
  FlowConnectionIcon,
  Link01Icon,
  Mail01Icon,
  PlayCircleIcon,
  UserIcon,
  UserLock01Icon,
} from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

import { flagsToRole } from "../../../../roleAccess";
import { anyOfNames, firstName, sortMembers } from "../../helpers";
import type { Outcome } from "../Outcomes";

const NAMED_ADMINS = 3;

export function whoCanRemove(
  leaver: OrgMemberResponse,
  members: OrgMemberResponse[],
  ownerName: string,
) {
  if (flagsToRole(leaver) !== "member")
    return `Only ${ownerName} can remove you, because you have a role.`;
  const admins = sortMembers(members).filter(
    (member) => member.is_admin && !member.is_owner,
  );
  if (admins.length === 0) return `${ownerName} can remove you.`;
  if (admins.length > NAMED_ADMINS)
    return `${ownerName} or an admin can remove you.`;
  return `${ownerName} or an admin (${anyOfNames(admins.map(firstName))}) can remove you.`;
}

// The same list as when somebody else removes them (`removalOutcomes`), said
// to the person themselves.
export function leavingOutcomes(
  leaver: OrgMemberResponse,
  orgName: string,
): Outcome[] {
  const deleted = { fate: "deleted", badge: "Deleted" } as const;
  const invitations: Outcome = {
    icon: Mail01Icon,
    title: "Invitations you sent that nobody has accepted",
    detail: "Taken back",
    ...deleted,
  };
  return [
    {
      icon: BubbleChatIcon,
      title: `Your chats, files and experts in ${orgName}`,
      ...deleted,
    },
    {
      icon: PlayCircleIcon,
      title: "Your runs, schedules, triggers and templates",
      ...deleted,
    },
    {
      icon: Link01Icon,
      title: `Your own connections and API keys in ${orgName}`,
      detail: "Anything built on the keys stops working.",
      ...deleted,
    },
    ...(leaver.is_admin ? [invitations] : []),
    { icon: UserLock01Icon, title: "Workflows only you can open", ...deleted },
    {
      icon: FlowConnectionIcon,
      title: "Workflows other people use",
      detail: "They go to the owner or a teammate",
      fate: "kept",
      badge: `Stay at ${orgName}`,
    },
    {
      icon: UserIcon,
      title: "Your personal account, and everything in it",
      fate: "kept",
      badge: "Stay yours",
    },
  ];
}
