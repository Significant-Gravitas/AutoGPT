import { formatTierLabel } from "@/app/(platform)/copilot/components/usageHelpers";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import {
  formatComingPlanDay,
  formatPlanDay,
} from "@/services/org-team/plan-status";
import { formatCents } from "@/lib/money";

import {
  BLANK_LINE,
  nameOnRecord,
  signOff,
  type AmountSentence,
  type Message,
} from "./message";

const SALES_EMAIL = "sales@agpt.co";

export const EMAIL_NEEDS = ["seats", "time", "credits", "other"] as const;
export type EmailNeed = (typeof EMAIL_NEEDS)[number];
// Only a link opens the one about deleting: it isn't about the plan.
export const LINKED_EMAILS = [...EMAIL_NEEDS, "delete"] as const;
export type LinkedEmail = (typeof LINKED_EMAILS)[number];
// Without a plan there is one thing to ask for.
export type EmailTopic = LinkedEmail | "setup";

const NEED_LABELS: Record<EmailNeed, string> = {
  seats: "More seats",
  time: "More time",
  credits: "More credits",
  other: "Something else",
};

export interface Amounts {
  seats: string;
  credits: string;
  people: string;
}

export interface CreditsLeft {
  balanceCents: number;
  centsPerDay: number | null;
}

interface Args {
  topic: EmailTopic;
  plan: OrgPlanResponse;
  orgName: string;
  sender: OrgMemberResponse | null;
  credits: CreditsLeft | null;
  amounts: Amounts;
}

export function needOptions(canSeeBalance: boolean) {
  return EMAIL_NEEDS.filter((need) => need !== "credits" || canSeeBalance).map(
    (need) => ({ value: need, label: NEED_LABELS[need] }),
  );
}

export function emailTitle(topic: EmailTopic, orgName: string) {
  if (topic === "delete") return `Email AutoGPT to delete ${orgName}`;
  return topic === "time"
    ? `Email AutoGPT to renew ${orgName}'s plan`
    : `Email AutoGPT about ${orgName}'s plan`;
}

interface NoteArgs {
  topic: EmailTopic;
  plan: OrgPlanResponse;
  orgName: string;
  isOnBilling: boolean;
}

export function emailNote(args: NoteArgs) {
  if (args.topic === "delete")
    return "A person at AutoGPT replies by email. Nothing is deleted until they do.";
  if (args.topic === "other") return "Add your question before you send it.";
  return [
    "Nothing is bought here. A person at AutoGPT replies by email and sets it up.",
    whatFollows(args),
  ]
    .filter(Boolean)
    .join(" ");
}

function whatFollows({ topic, plan, orgName, isOnBilling }: NoteArgs) {
  if (isOnBilling) return "This page then shows the new numbers.";
  if (topic === "setup") return `${orgName} then switches on by itself.`;
  // Until a plan has stopped, everything is still on.
  return topic === "time" && plan.state === "ended"
    ? `${orgName} then switches back on by itself.`
    : null;
}

export function writeToAutoGPT(args: Args): Message {
  const { topic, plan, orgName, sender } = args;
  if (topic === "delete")
    return {
      to: SALES_EMAIL,
      subject: `Delete ${orgName} on AutoGPT`,
      paragraphs: [
        `Hi, I own ${orgName} on AutoGPT and would like it deleted, with everything in it.`,
        nameOnRecord(sender?.name),
      ].filter((paragraph) => paragraph !== null),
    };
  return {
    to: SALES_EMAIL,
    subject: `${orgName}: ${subjectOf({ ...args, topic })}`,
    paragraphs: [
      greeting(sender, orgName),
      ...(topic === "setup" ? [] : [planFacts(plan)]),
      askFor({ ...args, topic }),
      signOff(nameOnRecord(sender?.name)),
    ],
  };
}

type PlanArgs = Args & { topic: Exclude<EmailTopic, "delete"> };

function subjectOf({ topic, plan, amounts }: PlanArgs) {
  const ourPlan = `our ${planName(plan)}`;
  switch (topic) {
    case "seats":
      return `${moreSeats(parseCount(amounts.seats))} on ${ourPlan}`;
    case "time":
      return `renewing ${ourPlan}`;
    case "credits":
      return "more credits";
    case "other":
      return `a question about ${ourPlan}`;
    case "setup":
      return "setting up a team plan";
  }
}

function greeting(sender: OrgMemberResponse | null, orgName: string) {
  if (!sender) return "Hi,";
  const name = nameOnRecord(sender.name);
  const role = roleOf(sender, orgName);
  return name
    ? `Hi, I'm ${name}, ${role} on AutoGPT.`
    : `Hi, I'm ${role} on AutoGPT.`;
}

function roleOf(sender: OrgMemberResponse, orgName: string) {
  if (sender.is_owner) return `the owner of ${orgName}`;
  if (sender.is_admin) return `an admin of ${orgName}`;
  return `a billing manager at ${orgName}`;
}

function planName({ tier }: OrgPlanResponse) {
  const label = formatTierLabel(tier);
  return label ? `${label} plan` : "plan";
}

function planFacts(plan: OrgPlanResponse) {
  const name = planName(plan);
  if (plan.state === "ended" || plan.state === "grace")
    return plan.ends_at
      ? `Our ${name} ended on ${formatPlanDay(plan.ends_at)}.`
      : `Our ${name} ended.`;

  const facts = [
    seatsFact(plan),
    plan.ends_at ? `last day ${formatComingPlanDay(plan.ends_at)}` : null,
  ].filter(Boolean);
  const start = plan.tier ? `We're on the ${name}` : "We have a plan";
  return facts.length > 0 ? `${start}: ${facts.join(", ")}.` : `${start}.`;
}

function seatsFact({ seats, seats_in_use: used }: OrgPlanResponse) {
  if (seats == null) return null;
  if (used == null) return `${seats} seats`;
  return `${seats} seats, ${used} ${used > seats ? "in use" : "taken"}`;
}

function askFor(args: PlanArgs): string | AmountSentence {
  switch (args.topic) {
    case "seats":
      return seatsSentence(args);
    case "time":
      return "We'd like to renew it.";
    case "credits":
      return creditsSentence(args);
    case "other":
      return BLANK_LINE;
    case "setup":
      return setupSentence(args);
  }
}

function seatsSentence({ plan, amounts }: Args) {
  const count = parseCount(amounts.seats);
  const inAll =
    count && plan.seats != null ? `, ${plan.seats + count} in all` : "";
  const before = "We'd like";
  const after = `more ${count === 1 ? "seat" : "seats"}${inAll}.`;
  return {
    before,
    after,
    text: [before, count ?? amounts.seats.trim(), after]
      .filter(Boolean)
      .join(" "),
  };
}

function creditsSentence({ credits, amounts }: Args) {
  const dollars = parseDollars(amounts.credits);
  const amount = dollars ? wholeDollars(dollars) : amounts.credits.trim();
  const perDay = credits?.centsPerDay
    ? ` and use about ${roundDollars(credits.centsPerDay)} a day`
    : "";
  const left = credits
    ? `We have ${formatCents(credits.balanceCents)} in credits left${perDay}. `
    : "";
  const before = `${left}We'd like`;
  return {
    before,
    after: "more.",
    text: amount ? `${before} ${amount} more.` : `${before} more credits.`,
  };
}

function setupSentence({ plan, orgName, amounts }: Args) {
  const count = parseCount(amounts.people);
  const people = count ?? amounts.people.trim();
  const why =
    plan.state === "canceled"
      ? `${orgName}'s plan was canceled.`
      : `${orgName} has no plan yet.`;
  const before = `${why} We'd like a team plan for`;
  const after = count === 1 ? "person." : "people.";
  return {
    before,
    after,
    text: people
      ? `${before} ${people} ${after}`
      : `${why} We'd like a team plan.`,
  };
}

function moreSeats(count: number | null) {
  if (!count) return "more seats";
  return count === 1 ? "1 more seat" : `${count} more seats`;
}

function parseCount(text: string) {
  const digits = text.replace(/[,\s]/g, "");
  return /^\d{1,6}$/.test(digits) ? Number(digits) || null : null;
}

// What is typed that is no number is sent as it was typed, as the message on
// screen shows it.
//
// In cents, null where the field holds no amount.
function parseDollars(text: string) {
  const digits = text.replace(/[$,\s]/g, "");
  if (!/^\d{1,9}(\.\d{1,2})?$/.test(digits)) return null;
  return Math.round(Number(digits) * 100) || null;
}

// "$1,000", not "$1,000.00".
function wholeDollars(cents: number) {
  return formatCents(cents).replace(/\.00$/, "");
}

function roundDollars(cents: number) {
  return cents < 100
    ? formatCents(cents)
    : wholeDollars(Math.round(cents / 100) * 100);
}
