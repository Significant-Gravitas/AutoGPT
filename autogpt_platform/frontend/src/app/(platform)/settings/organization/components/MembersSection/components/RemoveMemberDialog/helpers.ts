import {
  BubbleChatIcon,
  FlowConnectionIcon,
  Link01Icon,
  Mail01Icon,
  PlayCircleIcon,
  UserLock01Icon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

import { sentInvitationsLine, wordsFor } from "../../helpers";
import type { seatCount } from "../../plan";
import type { Outcome } from "../Outcomes";

// What the server deletes and keeps when it removes someone (the backend's
// orgs/member_removal.py and account_erasure/org_segment.py).
export function removalOutcomes(
  member: OrgMemberResponse,
  ownerForReader: string,
  waiting: InvitationResponse[] | null,
): Outcome[] {
  const { they, Their } = wordsFor(member);
  const deleted = { fate: "deleted", badge: "Deleted" } as const;
  const sentLine = sentInvitationsLine(member, they, waiting);
  const invitations: Outcome[] = sentLine
    ? [
        {
          icon: Mail01Icon,
          title: sentLine,
          detail:
            "Taken back. Invite those people again if they should still join.",
          ...deleted,
        },
      ]
    : [];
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
    ...invitations,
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

// A removal also takes back the open invitations they sent, and one to their
// own address (`finalize_org_member_removal` in the backend's orgs/db.py). Each
// held a seat.
export function seatsFreed(
  member: OrgMemberResponse,
  seats: NonNullable<ReturnType<typeof seatCount>>,
  waiting: InvitationResponse[] | null,
) {
  if (!waiting) {
    const seat = `This frees ${wordsFor(member).their} seat`;
    return member.is_admin
      ? `${seat}, and one more for each invitation taken back.`
      : `${seat}.`;
  }
  const takenBack = waiting.filter(
    (invitation) =>
      invitation.invited_by_user_id === member.user_id ||
      invitation.email.toLowerCase() === member.email.toLowerCase(),
  );
  const freed = 1 + takenBack.length;
  const left = Math.max(0, seats.taken - freed);
  return `This frees ${freed === 1 ? "a seat" : `${freed} seats`}: ${left} of ${seats.total} will be taken.`;
}
