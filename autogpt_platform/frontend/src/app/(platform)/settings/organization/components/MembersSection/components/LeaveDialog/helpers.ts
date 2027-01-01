import {
  BubbleChatIcon,
  FlowConnectionIcon,
  Link01Icon,
  Mail01Icon,
  PlayCircleIcon,
  UserIcon,
  UserLock01Icon,
} from "@hugeicons/core-free-icons";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import {
  nameOnRecord,
  theOwner,
  theOwnerAtStart,
} from "@/components/contextual/PlanContact/message";

import { flagsToRole } from "../../../../roleAccess";
import { anyOfNames, sentInvitationsLine, sortMembers } from "../../helpers";
import type { Outcome } from "../Outcomes";

const NAMED_ADMINS = 3;
const LONGEST_NAME_SHOWN = 16;

// Where they stay, said without the name when that is too long for a button.
export function stayWords(orgName: string) {
  return orgName.length > LONGEST_NAME_SHOWN
    ? { button: "Stay", badge: "Stay there" }
    : { button: `Stay at ${orgName}`, badge: `Stay at ${orgName}` };
}

export function whoCanRemove(
  leaver: OrgMemberResponse,
  members: OrgMemberResponse[],
  ownerName: string | null,
) {
  if (flagsToRole(leaver) !== "member")
    return `Only ${theOwner(ownerName)} can remove you, because you have a role.`;
  const admins = sortMembers(members).filter(
    (member) => member.is_admin && !member.is_owner,
  );
  const Owner = theOwnerAtStart(ownerName);
  if (admins.length === 0) return `${Owner} can remove you.`;
  const names = admins
    .map((admin) => nameOnRecord(admin.name))
    .filter((name) => name !== null);
  if (names.length === 0 || admins.length > NAMED_ADMINS)
    return `${Owner} or an admin can remove you.`;
  return `${Owner} or an admin (${anyOfNames(names)}) can remove you.`;
}

// The same list as when somebody else removes them (`removalOutcomes`), said
// to the person themselves.
export function leavingOutcomes(
  leaver: OrgMemberResponse,
  orgName: string,
  waiting: InvitationResponse[] | null,
): Outcome[] {
  const deleted = { fate: "deleted", badge: "Deleted" } as const;
  // Invitations that couldn't be read are mentioned only for a role that can
  // send them.
  const mayHaveSent = waiting !== null || leaver.is_admin;
  const sentLine = mayHaveSent
    ? sentInvitationsLine(leaver, "you", waiting)
    : null;
  const invitations: Outcome[] = sentLine
    ? [{ icon: Mail01Icon, title: sentLine, detail: "Taken back", ...deleted }]
    : [];
  return [
    {
      icon: BubbleChatIcon,
      title: `Your chats, files and experts in ${orgName}`,
      detail: "With what Otto remembers of you there.",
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
    ...invitations,
    {
      icon: UserLock01Icon,
      title: "Workflows only you can open",
      detail: "Their Marketplace listings go too.",
      ...deleted,
    },
    {
      icon: FlowConnectionIcon,
      title: "Workflows other people use",
      detail: "They go to the owner or a teammate",
      fate: "kept",
      badge: stayWords(orgName).badge,
    },
    {
      icon: UserIcon,
      title: "Your personal account, and everything in it",
      fate: "kept",
      badge: "Stay yours",
    },
  ];
}
