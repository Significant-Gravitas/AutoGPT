import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import {
  formatPlanDay,
  hasNoPlan,
  hasPlanEnded,
} from "@/services/org-team/plan-status";

import {
  BLANK_LINE,
  firstName,
  nameOnRecord,
  signOff,
  type Message,
} from "./message";

const WHERE = "The button is in Settings, under Billing.";

interface Args {
  plan: OrgPlanResponse;
  orgName: string;
  recipient: OrgMemberResponse;
  sender: OrgMemberResponse | null;
}

// The owner, then the billing managers, then the other admins.
export function whoCanRenew(members: OrgMemberResponse[]) {
  return [
    ...members.filter((member) => member.is_owner),
    ...members.filter(
      (member) => member.is_billing_manager && !member.is_owner,
    ),
    ...members.filter(
      (member) =>
        member.is_admin && !member.is_billing_manager && !member.is_owner,
    ),
  ];
}

// Those of them with an address; without a plan, the owner alone.
export function whoToAsk(plan: OrgPlanResponse, members: OrgMemberResponse[]) {
  const reachable = members.filter((member) => member.email);
  return hasNoPlan(plan)
    ? reachable.filter((member) => member.is_owner)
    : whoCanRenew(reachable);
}

export function displayName(member: OrgMemberResponse) {
  return firstName(member.name) || member.email;
}

function roleOf(member: OrgMemberResponse) {
  if (member.is_owner) return "owner";
  return member.is_billing_manager ? "billing manager" : "admin";
}

// "Ask {whom}", on every button and link.
export function askedAs(member: OrgMemberResponse) {
  return nameOnRecord(member.name) || `the ${roleOf(member)}`;
}

export function recipientLabel(member: OrgMemberResponse) {
  return `${displayName(member)}, ${roleOf(member)}`;
}

export function askTitle(
  plan: OrgPlanResponse,
  orgName: string,
  recipient: OrgMemberResponse,
) {
  return hasPlanEnded(plan)
    ? `Ask ${askedAs(recipient)} to renew`
    : `Ask ${askedAs(recipient)} about ${orgName}'s plan`;
}

export function writeToOwner({
  plan,
  orgName,
  recipient,
  sender,
}: Args): Message {
  const name = firstName(recipient.name);
  const { subject, ask } = askAbout(plan, orgName);
  return {
    to: recipient.email,
    subject,
    paragraphs: [
      name ? `Hi ${name},` : "Hi,",
      ask,
      signOff(firstName(sender?.name)),
    ],
  };
}

function askAbout(plan: OrgPlanResponse, orgName: string) {
  if (hasNoPlan(plan)) {
    const subject = `${orgName} has no plan on AutoGPT right now`;
    return {
      subject,
      ask: `${subject}, so chats and workflows can't start. Could you ask AutoGPT for one? ${WHERE}`,
    };
  }
  if (hasPlanEnded(plan)) {
    const endedOn = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";
    const subject = `${orgName}'s plan on AutoGPT ended${endedOn}`;
    const effect =
      plan.state === "ended"
        ? ", so our workflows and chats are read-only"
        : "";
    return {
      subject,
      ask: `${subject}${effect}. Could you renew it? ${WHERE}`,
    };
  }
  return {
    subject: `A question about ${orgName}'s plan on AutoGPT`,
    ask: BLANK_LINE,
  };
}
