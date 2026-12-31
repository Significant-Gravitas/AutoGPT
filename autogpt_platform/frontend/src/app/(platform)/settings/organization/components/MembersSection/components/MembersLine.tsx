import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { formatPlanDay } from "@/services/org-team/plan-status";

import { daysUntil, formatDay } from "../helpers";
import {
  ASK_ABOUT_PLAN_URL,
  ASK_FOR_SEATS_URL,
  isPlanStopped,
  seatCount,
} from "../plan";
import { InlineLink } from "./InlineLink";

interface Props {
  plan: OrgPlanResponse | undefined;
  orgName: string;
  memberCount: number;
  // Whoever a member asks: "Nicholas or an admin".
  whomToAsk: string;
  isPlainMember: boolean;
  canInvite: boolean;
  nextToEnd: InvitationResponse | undefined;
}

// The sentence under the heading: the seats, the plan once it stopped, or for
// a member whom to ask.
export function MembersLine(props: Props) {
  const { plan, orgName, whomToAsk, isPlainMember } = props;
  const toLeave = `To leave ${orgName}, ask ${whomToAsk}.`;

  if (plan && isPlanStopped(plan))
    return (
      <>
        {planStoppedText(plan, orgName)}
        {isPlainMember ? ` ${toLeave}` : null}
      </>
    );
  if (isPlainMember)
    return plan?.state === "none"
      ? `${orgName} has no plan yet. ${toLeave}`
      : `To invite someone or to leave ${orgName}, ask ${whomToAsk}.`;
  if (plan?.state === "none")
    return (
      <>
        {orgName} has no plan yet
        {props.memberCount === 1 ? ", so you hold its only seat" : null}.{" "}
        <InlineLink href={ASK_ABOUT_PLAN_URL}>Email AutoGPT</InlineLink> to set
        one up.
      </>
    );
  return <SeatLine {...props} />;
}

function SeatLine({ plan, canInvite, nextToEnd }: Props) {
  const seats = seatCount(plan);
  if (!seats) return null;
  if (seats.free > 0)
    return `That takes ${seats.taken} of your ${seats.total} seats. ${seats.free} ${seats.free === 1 ? "is" : "are"} free.`;

  const allTaken = `That takes all ${seats.total} of your seats.`;
  const comesBack = nextToEnd
    ? ` One comes back ${whenItEnds(nextToEnd)} if an invitation isn't accepted.`
    : "";
  if (!canInvite)
    return (
      <>
        {allTaken}
        {comesBack}{" "}
        <InlineLink href={ASK_FOR_SEATS_URL}>Ask for more seats</InlineLink>
      </>
    );
  return (
    <>
      {allTaken}
      {comesBack}
      {nextToEnd ? (
        <>
          {" "}
          To invite sooner,{" "}
          <InlineLink href="/settings/organization?tab=invitations">
            take back an invitation
          </InlineLink>{" "}
          or{" "}
        </>
      ) : (
        " To invite someone, "
      )}
      <InlineLink href={ASK_FOR_SEATS_URL}>
        ask AutoGPT for more seats
      </InlineLink>
      .
    </>
  );
}

function planStoppedText(plan: OrgPlanResponse, orgName: string) {
  if (plan.state === "canceled")
    return `${orgName}'s plan was canceled. Nobody can be invited, and the people already invited can't join, until there's a new one.`;
  const endedOn = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";
  return `${orgName}'s plan ended${endedOn}. Nobody can be invited, and the people already invited can't join, until it's renewed.`;
}

function whenItEnds(invitation: InvitationResponse) {
  const days = daysUntil(invitation.expires_at);
  if (days <= 0) return "today";
  return days === 1 ? "tomorrow" : `on ${formatDay(invitation.expires_at)}`;
}
