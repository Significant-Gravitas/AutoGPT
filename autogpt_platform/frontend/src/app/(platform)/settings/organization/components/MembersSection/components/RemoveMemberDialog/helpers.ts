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

import { wordsFor } from "../../helpers";
import type { Outcome } from "../Outcomes";

// What the server deletes and keeps when it removes someone (the backend's
// orgs/member_removal.py and account_erasure/org_segment.py).
export function removalOutcomes(
  member: OrgMemberResponse,
  ownerForReader: string,
): Outcome[] {
  const { they, Their } = wordsFor(member);
  const deleted = { fate: "deleted", badge: "Deleted" } as const;
  const invitations: Outcome = {
    icon: Mail01Icon,
    title: `Any invitations ${they} sent that nobody has accepted`,
    detail: "Taken back. Invite those people again if they should still join.",
    ...deleted,
  };
  return [
    { icon: BubbleChatIcon, title: `${Their} chats and files`, ...deleted },
    {
      icon: PlayCircleIcon,
      title: `${Their} runs, schedules, triggers and templates`,
      ...deleted,
    },
    { icon: UserMultiple02Icon, title: `${Their} own experts`, ...deleted },
    {
      icon: Link01Icon,
      title: `${Their} own connections and API keys`,
      detail: "Anything built on the keys stops working.",
      ...deleted,
    },
    ...(member.is_admin ? [invitations] : []),
    {
      icon: UserLock01Icon,
      title: `Workflows only ${they} can open`,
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

// The invitations they sent are taken back too, and each gives a seat back. An
// invitation doesn't say who sent it, so no number of seats is known here.
export function seatsFreed(member: OrgMemberResponse) {
  const seat = `This frees ${wordsFor(member).their} seat`;
  return member.is_admin
    ? `${seat}, and one more for each invitation taken back.`
    : `${seat}.`;
}
