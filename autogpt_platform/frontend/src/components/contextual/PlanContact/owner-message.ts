import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import {
  formatPlanDay,
  hasNoPlan,
  hasPlanEnded,
} from "@/services/org-team/plan-status";
import { whoCanRenew } from "@/services/org-team/who-can-renew";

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

// Without a plan, the owner alone.
export function whoToAsk(plan: OrgPlanResponse, members: OrgMemberResponse[]) {
  const reachable = members.filter((member) => member.email);
  return hasNoPlan(plan)
    ? reachable.filter((member) => member.is_owner)
    : whoCanRenew(reachable);
}

export function displayName(member: OrgMemberResponse) {
  return firstName(member.name) || member.email;
}

// "Ask {whom}", on every button and link, and in a sentence beside one.
export function askedAs(member: OrgMemberResponse) {
  return nameOnRecord(member.name) ?? `the ${roleOf(member)}`;
}

/**
 * What each of `people`, everybody who can be chosen, is called: the first name
 * on a pill, the whole name in the menu and on a pill whose first name another
 * has too, and the address beside it where even that is the same.
 */
export function recipientLabels(people: OrgMemberResponse[]) {
  function isShared(
    member: OrgMemberResponse,
    label: (member: OrgMemberResponse) => string,
  ) {
    return people.filter((each) => label(each) === label(member)).length > 1;
  }

  function inMenu(member: OrgMemberResponse) {
    return isShared(member, wholeLabel)
      ? `${member.name?.trim()} (${member.email}), ${roleOf(member)}`
      : wholeLabel(member);
  }

  function onPill(member: OrgMemberResponse) {
    return isShared(member, shortLabel) ? inMenu(member) : shortLabel(member);
  }

  return { onPill, inMenu };
}

function shortLabel(member: OrgMemberResponse) {
  return `${displayName(member)}, ${roleOf(member)}`;
}

function wholeLabel(member: OrgMemberResponse) {
  return `${member.name?.trim() || member.email}, ${roleOf(member)}`;
}

function roleOf(member: OrgMemberResponse) {
  if (member.is_owner) return "owner";
  return member.is_billing_manager ? "billing manager" : "admin";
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
  const name = nameOnRecord(recipient.name);
  const { subject, ask } = askAbout(plan, orgName);
  return {
    to: recipient.email,
    subject,
    paragraphs: [
      name ? `Hi ${name},` : "Hi,",
      ask,
      signOff(nameOnRecord(sender?.name)),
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
