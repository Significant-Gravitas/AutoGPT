import {
  BubbleChatIcon,
  FlowConnectionIcon,
  Link01Icon,
  Mail01Icon,
  PlayCircleIcon,
  UserLock01Icon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

import { firstName } from "../../helpers";
import type { Outcome } from "../Outcomes";

// What the server deletes and keeps when it removes someone (the backend's
// orgs/member_removal.py and account_erasure/org_segment.py).
export function removalOutcomes(
  member: OrgMemberResponse,
  ownerForReader: string,
): Outcome[] {
  const name = firstName(member);
  const deleted = { fate: "deleted", badge: "Deleted" } as const;
  const invitations: Outcome = {
    icon: Mail01Icon,
    title: `Any invitations ${name} sent that nobody has accepted`,
    detail: "Taken back. Invite those people again if they should still join.",
    ...deleted,
  };
  return [
    { icon: BubbleChatIcon, title: `${name}'s chats and files`, ...deleted },
    {
      icon: PlayCircleIcon,
      title: `${name}'s runs, schedules, triggers and templates`,
      ...deleted,
    },
    { icon: UserMultiple02Icon, title: `${name}'s own experts`, ...deleted },
    {
      icon: Link01Icon,
      title: `${name}'s own connections and API keys`,
      detail: "Anything built on the keys stops working.",
      ...deleted,
    },
    ...(member.is_admin ? [invitations] : []),
    {
      icon: UserLock01Icon,
      title: `Workflows only ${name} can open`,
      detail: "Their Marketplace listings go too.",
      ...deleted,
    },
    {
      icon: FlowConnectionIcon,
      title: "Workflows other people here use",
      detail: `Handed to ${ownerForReader} or a teammate`,
      fate: "kept",
      badge: "Kept",
    },
  ];
}

// An admin's open invitations are taken back too, and each gives a seat back.
// An invitation doesn't say who sent it, so they can't be counted here.
export function seatsFreed(
  member: OrgMemberResponse,
  seats: { taken: number; total: number },
) {
  return member.is_admin
    ? `This frees ${firstName(member)}'s seat, and one more for each invitation taken back.`
    : `This frees a seat: ${seats.taken - 1} of ${seats.total} will be taken.`;
}
