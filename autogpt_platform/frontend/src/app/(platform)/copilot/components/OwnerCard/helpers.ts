import { z } from "zod";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { PLAN_LABEL } from "@/services/billing/subscription-plan";
import { formatPlanDay, RENEW_PLAN_URL } from "@/services/org-team/plan-status";

const DAY_MS = 86_400_000;
const NEW_FOR_DAYS = 7;
const FEW_SEATS = 3;

interface Offer {
  plan: OrgPlanResponse;
  seatsTaken: number;
  createdAt: Date | string;
}

/**
 * Whether the owner is offered to invite people: the plan is in effect with a
 * seat to give, and the organization is new or nearly empty. Without payments
 * there is no plan to end and no seat to count.
 */
export function isWorthOffering({ plan, seatsTaken, createdAt }: Offer) {
  if (plan.state !== "active" && plan.state !== "not_required") return false;
  if (seatsFree(plan) === 0) return false;
  const age = Date.now() - new Date(createdAt).getTime();
  return age < NEW_FOR_DAYS * DAY_MS || seatsTaken < FEW_SEATS;
}

/** Null where seats aren't counted. */
export function seatsFree({ seats, seats_in_use }: OrgPlanResponse) {
  if (seats == null || seats_in_use == null) return null;
  return Math.max(0, seats - seats_in_use);
}

/** "Team plan · last day Jun 30, 2027"; null without a plan. */
export function describePlan({ state, tier, ends_at }: OrgPlanResponse) {
  if (state === "not_required" || !tier) return null;
  const name = `${PLAN_LABEL[tier] ?? "Team"} plan`;
  return ends_at ? `${name} · last day ${formatPlanDay(ends_at)}` : name;
}

export function isStillOpen(invitation: InvitationResponse) {
  return new Date(invitation.expires_at).getTime() > Date.now();
}

export type AddressAnswer =
  | { kind: "member" | "no-seat" | "invalid"; words: string }
  | { kind: "invited"; words: string }
  | { kind: "invited-before"; words: string; invitation: InvitationResponse };

interface Address {
  email: string;
  /** Typed to the end: until then a half address isn't called wrong. */
  isFinished: boolean;
  members: OrgMemberResponse[];
  invitations: InvitationResponse[];
  free: number | null;
}

/** What is known about an address before it is invited; null for a new one. */
export function answerFor({
  email,
  isFinished,
  members,
  invitations,
  free,
}: Address): AddressAnswer | null {
  const address = email.trim().toLowerCase();
  if (address === "") return null;
  if (members.some((member) => member.email.toLowerCase() === address)) {
    return { kind: "member", words: "Already a member" };
  }
  const invitation = invitations.find(
    (each) => each.email.toLowerCase() === address,
  );
  if (invitation && isStillOpen(invitation)) {
    return {
      kind: "invited",
      words: `Invited, ${describeTimeLeft(invitation.expires_at)}`,
    };
  }
  if (!isAddress(address)) {
    return isFinished
      ? { kind: "invalid", words: "Not a valid address" }
      : null;
  }
  if (free === 0) return { kind: "no-seat", words: "No seat left" };
  if (!invitation) return null;
  return {
    kind: "invited-before",
    words: "Invited before. Sends a new one",
    invitation,
  };
}

export function isAddress(email: string) {
  return z.string().email().safeParse(email.trim()).success;
}

function describeTimeLeft(expiresAt: Date | string) {
  const days = Math.round(
    (startOfDay(new Date(expiresAt)) - startOfDay(new Date())) / DAY_MS,
  );
  if (days <= 0) return "ends today";
  return days === 1 ? "ends tomorrow" : `${days} days left`;
}

function startOfDay(date: Date) {
  return new Date(
    date.getFullYear(),
    date.getMonth(),
    date.getDate(),
  ).getTime();
}

// A mailbox anyone can open says nothing about where colleagues get theirs.
const PUBLIC_MAILBOXES = new Set([
  "gmail.com",
  "googlemail.com",
  "outlook.com",
  "hotmail.com",
  "live.com",
  "yahoo.com",
  "icloud.com",
  "me.com",
  "proton.me",
  "protonmail.com",
  "aol.com",
]);

export function exampleAddress(ownEmail: string | undefined) {
  const domain = ownEmail?.split("@")[1]?.toLowerCase();
  const isCompany = domain && !PUBLIC_MAILBOXES.has(domain);
  return `teammate@${isCompany ? domain : "example.com"}`;
}

const SEATS_ASKED_FOR = 5;

interface SeatsAsk {
  orgName: string;
  ownerName: string;
  plan: OrgPlanResponse;
}

/** An email to AutoGPT, already written, that asks for more seats. */
export function moreSeatsHref({ orgName, ownerName, plan }: SeatsAsk) {
  const seats = plan.seats ?? 0;
  const lastDay = plan.ends_at
    ? `, last day ${formatPlanDay(plan.ends_at)}`
    : "";
  const planName = PLAN_LABEL[plan.tier ?? ""] ?? "Team";
  const subject = `${orgName}: ${SEATS_ASKED_FOR} more seats on our ${planName} plan`;
  const body = [
    `Hi, I'm ${ownerName}, the owner of ${orgName} on AutoGPT.`,
    `We're on the ${planName} plan: ${seats} seats, ${plan.seats_in_use ?? seats} taken${lastDay}.`,
    `We'd like ${SEATS_ASKED_FOR} more seats, ${seats + SEATS_ASKED_FOR} in all.`,
    `Thanks,\n${ownerName}`,
  ].join("\n\n");
  return `${RENEW_PLAN_URL}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
}
