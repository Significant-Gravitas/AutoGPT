import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { formatPlanDay } from "@/services/org-team/plan-status";

import { BLANK_LINE, firstName, signOff, type Message } from "./message";

const WHERE = "The button is in Settings, under Billing.";

interface Args {
  plan: OrgPlanResponse;
  orgName: string;
  recipient: OrgMemberResponse;
  sender: OrgMemberResponse | null;
}

export function hasPlanEnded({ state }: OrgPlanResponse) {
  return state === "ended" || state === "grace";
}

export function hasNoPlan({ state }: OrgPlanResponse) {
  return state === "none" || state === "canceled";
}

// Nothing runs on it any more, not even for a few grace days.
export function hasStopped(plan: OrgPlanResponse) {
  return plan.state === "ended" || hasNoPlan(plan);
}

// The owner first, then the billing managers; without a plan, the owner alone.
export function whoToAsk(plan: OrgPlanResponse, members: OrgMemberResponse[]) {
  const reachable = members.filter((member) => member.email);
  const owner = reachable.filter((member) => member.is_owner);
  if (hasNoPlan(plan)) return owner;
  return [
    ...owner,
    ...reachable.filter(
      (member) => member.is_billing_manager && !member.is_owner,
    ),
  ];
}

export function displayName(member: OrgMemberResponse) {
  return firstName(member.name) || member.email;
}

export function recipientLabel(member: OrgMemberResponse) {
  return `${displayName(member)}, ${member.is_owner ? "owner" : "billing manager"}`;
}

export function askTitle(
  plan: OrgPlanResponse,
  orgName: string,
  recipient: OrgMemberResponse,
) {
  return hasPlanEnded(plan)
    ? `Ask ${displayName(recipient)} to renew`
    : `Ask ${displayName(recipient)} about ${orgName}'s plan`;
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
