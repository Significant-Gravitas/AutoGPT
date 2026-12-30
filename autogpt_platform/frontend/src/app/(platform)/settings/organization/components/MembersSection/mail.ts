import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { formatPlanDay } from "@/services/org-team/plan-status";

// Everything in the address is encoded, so it can't add a recipient or a text
// to the link, except the @: some mail apps don't decode it.
export function mailAddressHref(email: string) {
  return `mailto:${encodeURIComponent(email).replaceAll("%40", "@")}`;
}

interface Mail {
  to: string;
  subject: string;
  lines: string[];
}

export function mailtoHref({ to, subject, lines }: Mail) {
  const body = encodeURIComponent(lines.join("\r\n\r\n"));
  return `${mailAddressHref(to)}?subject=${encodeURIComponent(subject)}&body=${body}`;
}

interface LeaveMailArgs {
  orgName: string;
  ownerEmail: string;
  ownerName: string;
  senderName: string;
}

// Nobody can leave by themselves: a member asks the owner to remove them.
export function leaveMail({
  orgName,
  ownerEmail,
  ownerName,
  senderName,
}: LeaveMailArgs): Mail {
  return {
    to: ownerEmail,
    subject: `Please remove me from ${orgName}`,
    lines: [
      `Hi ${ownerName}, please remove me from ${orgName} on AutoGPT. I know my chats, files, runs and experts there will be deleted.`,
      `Thanks, ${senderName}`,
    ],
  };
}

interface PlanMailArgs {
  plan: OrgPlanResponse;
  orgName: string;
  ownerEmail: string;
  ownerName: string;
  senderName: string;
}

// What a member asks the owner for once the plan no longer counts.
export function planMailHref({
  plan,
  orgName,
  ownerEmail,
  ownerName,
  senderName,
}: PlanMailArgs) {
  const endedOn = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";
  const hasEnded = plan.state === "ended";
  return mailtoHref({
    to: ownerEmail,
    subject: hasEnded
      ? `${orgName}'s plan on AutoGPT ended${endedOn}`
      : `${orgName} has no plan on AutoGPT right now`,
    lines: [
      `Hi ${ownerName},`,
      hasEnded
        ? `${orgName}'s plan on AutoGPT ended${endedOn}, so our workflows and chats are read-only. Could you renew it? The button is in Settings, under Billing.`
        : `${orgName} has no plan on AutoGPT right now, so chats and workflows can't start. Could you ask AutoGPT for one? The button is in Settings, under Billing.`,
      `Thanks,\r\n${senderName}`,
    ],
  });
}
