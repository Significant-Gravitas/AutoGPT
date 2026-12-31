import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { formatCreditCount } from "../../../../dollars";
import { getPlanName } from "../../../../../users/helpers";
import { formatDollars } from "../../../TeamPlans/helpers";
import { describeEnd, describePlan } from "../../helpers";

/** What the setup gives once it is saved, each line with what it was. */
export function getChangeLines(
  setup: PendingCustomerSetup,
  terms: ChangedCustomerSetup,
) {
  const lastDay = describeEnd(terms.ends_at ?? null);
  const lastDayBefore = describeEnd(setup.ends_at);
  const credits = describeCreditLine(terms.credits, terms.credit_reference);
  const creditsBefore = describeCreditLine(
    setup.credits,
    setup.credit_reference,
  );
  return [
    {
      label: "Plan",
      value: describePlan(terms.tier, terms.seats),
      note: describePlanChange(setup, terms),
    },
    { label: "Last day", value: lastDay, note: was(lastDayBefore, lastDay) },
    { label: "Credits", value: credits, note: was(creditsBefore, credits) },
  ];
}

function describePlanChange(
  setup: PendingCustomerSetup,
  terms: ChangedCustomerSetup,
) {
  const hasOtherTier = setup.tier !== terms.tier;
  const hasOtherSeats = setup.seats !== terms.seats;
  const before = [
    hasOtherTier && setup.tier ? getPlanName(setup.tier) : null,
    hasOtherSeats ? setup.seats.toLocaleString("en-US") : null,
  ].filter(Boolean);
  const left = hasOtherSeats
    ? `That leaves ${(terms.seats - 1).toLocaleString("en-US")} to invite.`
    : null;
  const sentences = [
    before.length ? `It was ${before.join(", ")}.` : null,
    left,
  ];
  return sentences.filter(Boolean).join(" ") || undefined;
}

function describeCreditLine(
  credits: number | null | undefined,
  invoice: string | null | undefined,
) {
  if (!credits) return "None";
  return `${formatDollars(credits)} (${formatCreditCount(credits)}) for ${invoice}`;
}

function was(before: string, after: string) {
  return before === after ? undefined : `It was ${before}.`;
}
