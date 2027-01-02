import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { formatPlanDay } from "@/services/org-team/plan-status";
import { nameOnRecord } from "@/components/contextual/PlanContact/message";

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

export function mailText({ subject, lines }: Omit<Mail, "to">) {
  return [subject, ...lines].join("\n\n").replaceAll("\r\n", "\n");
}

interface HandoverMailArgs {
  orgName: string;
  // Null for somebody without a display name.
  newOwner: { email: string; name: string | null };
  senderName: string;
  // Null where payments are off.
  credits: { isSenderBillingManager: boolean; areOthersTold: boolean } | null;
  membersUrl: string;
}

// What an owner tells the person they handed the organization to.
export function handoverMail({
  orgName,
  newOwner,
  senderName,
  credits,
  membersUrl,
}: HandoverMailArgs): Mail {
  const only = [
    "- change people's roles, or remove an admin",
    credits
      ? `- see ${orgName}'s credit balance${credits.areOthersTold ? " (billing managers can too)" : ""}`
      : null,
    `- hand ${orgName} over to someone else`,
  ];
  return {
    to: newOwner.email,
    subject: `You own ${orgName} on AutoGPT now`,
    lines: [
      greeting(nameOnRecord(newOwner.name) ? newOwner.name : null),
      [
        `I've made you the owner of ${orgName} on AutoGPT. From now on you are the only one who can:`,
        ...only.filter((line) => line !== null),
      ].join("\r\n"),
      credits && !credits.isSenderBillingManager
        ? "I'm still here as an admin. If you want me to keep an eye on the credits, make me a billing manager too."
        : "I'm still here as an admin.",
      membersUrl,
      senderName,
    ],
  };
}

// Without a name nobody is greeted by their address.
function greeting(name: string | null) {
  return name ? `Hi ${name},` : "Hi,";
}

interface LeaveMailArgs {
  orgName: string;
  ownerEmail: string;
  // Null where they have none on record.
  ownerName: string | null;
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
      `${greeting(ownerName)} please remove me from ${orgName} on AutoGPT. I know my chats, files, runs and experts there will be deleted.`,
      `Thanks, ${senderName}`,
    ],
  };
}

interface PlanMailArgs {
  plan: OrgPlanResponse;
  orgName: string;
  ownerEmail: string;
  ownerName: string | null;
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
      greeting(ownerName),
      hasEnded
        ? `${orgName}'s plan on AutoGPT ended${endedOn}, so our workflows and chats are read-only. Could you renew it? The button is in Settings, under Billing.`
        : `${orgName} has no plan on AutoGPT right now, so chats and workflows can't start. Could you ask AutoGPT for one? The button is in Settings, under Billing.`,
      `Thanks,\r\n${senderName}`,
    ],
  });
}
