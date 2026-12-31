import {
  Alert02Icon,
  Chair01Icon,
  Clock01Icon,
  MailValidation01Icon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";

import {
  daysStillOpen,
  formatOpenUntil,
  INVITATION_DAYS,
} from "@/services/org-team/invitation-words";

import { flagsToRole, getRole } from "../../../../roleAccess";
import {
  atStart,
  endsSoon,
  formatDay,
  isExpired,
  joinNames,
} from "../../helpers";
import { canTakeInvitations, seatCount } from "../../plan";
import type { Fact } from "../Facts";

const DAY = 86_400_000;

// The server keeps when an invitation was made and when it ends; sending it
// again moves the end.
export function sentLine(invitation: InvitationResponse) {
  const made = new Date(invitation.created_at);
  const lastSent = new Date(
    new Date(invitation.expires_at).getTime() - INVITATION_DAYS * DAY,
  );
  if (formatDay(lastSent) !== formatDay(made) && lastSent > made)
    return `Invited ${formatDay(made)}, sent again ${formatDay(lastSent)}`;
  return `Invited ${formatDay(made)} as ${getRole(flagsToRole(invitation)).withArticle}`;
}

function endText(invitation: InvitationResponse) {
  if (isExpired(invitation))
    return `Expired ${formatDay(invitation.expires_at)}, after ${INVITATION_DAYS} days with no answer`;
  const day = formatOpenUntil(invitation.expires_at);
  const days = daysStillOpen(invitation.expires_at);
  if (days <= 0) return `Ends today, ${day}`;
  return days === 1
    ? `Ends tomorrow, ${day}`
    : `${days} days left, until ${day}`;
}

export function isPlanGone(plan: OrgPlanResponse | undefined) {
  return ["ended", "canceled", "none"].includes(plan?.state ?? "");
}

interface FactsArgs {
  invitation: InvitationResponse;
  teamNames: string[];
  plan: OrgPlanResponse | undefined;
  orgName: string;
}

export function invitationFacts({
  invitation,
  teamNames,
  plan,
  orgName,
}: FactsArgs): Fact[] {
  const isOver = isExpired(invitation);
  const seats = seatCount(plan);
  const facts: Fact[] = [];
  if (isPlanGone(plan))
    facts.push({
      icon: Alert02Icon,
      text: `Can't join until ${orgName}'s plan is renewed`,
      isUrgent: true,
    });
  facts.push({
    icon: Clock01Icon,
    text: endText(invitation),
    isUrgent: endsSoon(invitation),
  });
  if (seats)
    facts.push({
      icon: Chair01Icon,
      text: isOver
        ? "Holds no seat now"
        : `Holds 1 of your ${seats.total} seats until then`,
    });
  if (teamNames.length > 0)
    facts.push({
      icon: UserMultiple02Icon,
      text: `${isOver ? "Would join" : "Joins"} ${joinNames(teamNames)}`,
    });
  if (flagsToRole(invitation) !== "member")
    facts.push({
      icon: MailValidation01Icon,
      text: "They must confirm their email address to accept",
    });
  return facts;
}

// Sending an expired invitation again takes a seat, as a new one does. One
// that is still open keeps the seat it holds.
export function canSendAgain(
  invitation: InvitationResponse,
  plan: OrgPlanResponse | undefined,
) {
  return !isExpired(invitation) || canTakeInvitations(plan);
}

interface WhoManagesArgs {
  invitation: InvitationResponse;
  ownerName: string;
  whoInvites: string;
}

// For somebody who may only read it. One that gives a role is the owner's.
export function whoManagesLine({
  invitation,
  ownerName,
  whoInvites,
}: WhoManagesArgs) {
  const orTakeBack = isExpired(invitation) ? "" : " or take it back";
  return flagsToRole(invitation) === "member"
    ? `${atStart(whoInvites)} can send it again${orTakeBack}.`
    : `Only ${ownerName} can send this again${orTakeBack}, because it gives a role.`;
}

export function sendAgainLine(
  invitation: InvitationResponse,
  plan: OrgPlanResponse | undefined,
) {
  const isOver = isExpired(invitation);
  if (isPlanGone(plan))
    return isOver
      ? null
      : "Sending it again emails a new link, but they still can't join until the plan is renewed.";
  const until = formatOpenUntil(new Date(Date.now() + INVITATION_DAYS * DAY));
  const start = `Sending it again emails a new link that works until ${until}`;
  if (!isOver) return `${start}. The link they have now stops working.`;
  const seats = seatCount(plan);
  if (!seats) return `${start}.`;
  if (seats.free === 0) return "No seat is free.";
  return seats.free === 1
    ? `${start}, and takes your last free seat.`
    : `${start}, and takes 1 of your ${seats.free} free seats.`;
}
