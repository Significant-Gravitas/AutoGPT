import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import { countDaysSince, formatPastDay } from "../../dates";
import { describeState, needsStaff } from "../CustomerSetups/states";

/** What a save came to, as it was when its answer arrived. */
export interface Saved {
  email: string;
  result: CustomerSetupResult;
  terms: ChangedCustomerSetup;
  savedAt: Date;
}

export function describeWaiting(setup: PendingCustomerSetup) {
  const { email } = setup;
  const what = setup.organization_name ?? "The plan";
  switch (setup.state) {
    case PendingCustomerSetupState.no_account:
      return `Saved. ${what} waits for ${email} to sign up.`;
    case PendingCustomerSetupState.email_not_verified:
      return `Saved. ${what} waits for ${email} to verify their address.`;
    case PendingCustomerSetupState.next_sign_in:
      return `Saved. ${what} starts when ${email} next signs in.`;
    case PendingCustomerSetupState.organization:
      return `Saved. The plan waits for the organization ${email} creates.`;
    default:
      return `Saved, for ${email}. ${describeState(setup).sentence}`;
  }
}

/** As the server says it when such a setup is changed or canceled. */
export const GONE =
  "This setup isn't waiting any more: it was applied or canceled.";

export function describeRow(setup: PendingCustomerSetup) {
  return needsStaff(setup)
    ? "Its row is under Needs you."
    : "Its row stays in the list and turns to Active when they have their plan.";
}

export function describeGiven({ result, terms }: Saved) {
  if (result.credits_skipped) {
    return `It has its plan and seats. No credits were added: ${terms.credit_reference} was already used there.`;
  }
  const given = terms.credits ? "plan, seats and credits" : "plan and seats";
  return result.organization_created
    ? `It was created with its ${given}.`
    : `They had already created it without a plan, so the ${given} went there.`;
}

export function describeWhen(savedAt: Date, staffName: string | null) {
  const time = savedAt.toLocaleTimeString("en-US", {
    hour: "numeric",
    minute: "2-digit",
  });
  const day = countDaysSince(savedAt) === 0 ? "today" : formatPastDay(savedAt);
  return `Saved ${day} at ${time}${staffName ? ` by ${staffName}` : ""}.`;
}

export function getGivenTerms(
  organization: OrgPlanSummary,
  { result, terms }: Saved,
) {
  return {
    tier: organization.plan?.tier ?? null,
    seats: organization.plan?.seats ?? terms.seats,
    endsAt: organization.plan?.ends_at ?? null,
    credits: result.credits_skipped ? null : (terms.credits ?? null),
    invoice: terms.credit_reference ?? null,
  };
}
