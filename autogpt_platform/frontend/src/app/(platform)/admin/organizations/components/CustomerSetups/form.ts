import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import { companyAboutSchema } from "@/components/contextual/CompanyAboutField/helpers";
import { getLastDay } from "../../dates";
import { parseDollars, toDollars } from "../../dollars";
import {
  getSeatsError,
  parseLastDay,
  toPlanInput,
  toTier,
} from "../TeamPlans/components/SetPlanDialog/helpers";

export interface SetupForm {
  organizationName: string;
  // One of theirs that was chosen, instead of a name for a new one.
  organization: OrganizationOption | null;
  about: string;
  tier: SubscriptionTier | "";
  seats: string;
  // The plan's last day, "YYYY-MM-DD" from the date field.
  lastDay: string;
  hasNoLastDay: boolean;
  // The end the setup was saved with, kept to the second until another day is
  // chosen.
  savedEnd: Date | string | null;
  dollars: string;
  invoice: string;
  note: string;
}

export const EMPTY_FORM: SetupForm = {
  organizationName: "",
  organization: null,
  about: "",
  tier: "",
  seats: "",
  lastDay: "",
  hasNoLastDay: false,
  savedEnd: null,
  dollars: "",
  invoice: "",
  note: "",
};

export function getSetupForm(setup: PendingCustomerSetup): SetupForm {
  return {
    organizationName: setup.organization_id
      ? ""
      : (setup.organization_name ?? ""),
    organization: setup.organization_id
      ? {
          id: setup.organization_id,
          name: setup.organization_name ?? "An organization that is gone",
        }
      : null,
    about: setup.about ?? "",
    tier: toTier(setup.tier ?? ""),
    seats: String(setup.seats),
    lastDay: setup.ends_at ? toDateField(setup.ends_at) : "",
    hasNoLastDay: setup.ends_at === null,
    savedEnd: setup.ends_at,
    dollars: setup.credits === null ? "" : toDollars(setup.credits),
    invoice: setup.credit_reference ?? "",
    note: setup.note ?? "",
  };
}

/** What is wrong in a field, for the sentence under it. */
export function getProblems(form: SetupForm, now = new Date()) {
  return {
    seats: getSeatsError(form),
    lastDay: getLastDayProblem(form, now),
    dollars: getDollarsProblem(form),
    invoice: getInvoiceProblem(form),
    about: companyAboutSchema.safeParse(form.about).error?.issues[0]?.message,
  };
}

function getLastDayProblem(form: SetupForm, now: Date) {
  if (form.hasNoLastDay) return undefined;
  const endsAt = getEnd(form);
  if (!endsAt) return "Choose the last day, or tick No last day.";
  return endsAt <= now ? "The plan's last day has already passed" : undefined;
}

function getDollarsProblem({ dollars, invoice }: SetupForm) {
  if (!dollars.trim()) {
    return invoice.trim()
      ? "Enter the credits this invoice paid for, or clear the invoice."
      : undefined;
  }
  return parseDollars(dollars) === null
    ? "Enter from $0.01 to $1,000,000.00."
    : undefined;
}

function getInvoiceProblem({ dollars, invoice }: SetupForm) {
  return dollars.trim() && !invoice.trim()
    ? "Credits need the invoice they're for."
    : undefined;
}

/** What a save sends, or null while something is missing or wrong. */
export function toSetupTerms(form: SetupForm): ChangedCustomerSetup | null {
  if (Object.values(getProblems(form)).some(Boolean)) return null;
  const plan = toPlanInput({
    tier: form.tier,
    seats: form.seats,
    endDate: "",
    status: OrgPlanInputStatus.active,
    note: form.note,
  });
  if (!plan) return null;
  return {
    tier: plan.tier,
    seats: plan.seats,
    ends_at: form.hasNoLastDay ? null : getEnd(form),
    note: plan.note,
    credits: parseDollars(form.dollars),
    credit_reference: form.invoice.trim() || null,
    organization_name: form.organization
      ? null
      : form.organizationName.trim() || null,
    organization_id: form.organization?.id ?? null,
    confirmed_account_id: null,
    about: form.about.trim() || null,
  };
}

/** When the plan stops, by the day in the form. */
export function getEnd({ lastDay, savedEnd }: SetupForm) {
  return savedEnd && toDateField(savedEnd) === lastDay
    ? new Date(savedEnd)
    : parseLastDay(lastDay);
}

function toDateField(endsAt: Date | string) {
  return getLastDay(endsAt).toISOString().slice(0, 10);
}
