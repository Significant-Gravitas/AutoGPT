import {
  getGetAdminListOrganizationAccessQueryKey,
  getGetAdminListWaitingCustomerSetupsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import type { QueryClient } from "@tanstack/react-query";
import { getPlanName, pluralize } from "../../../users/helpers";
import { toCreditsInput } from "../TeamPlans/components/AddCreditsDialog/helpers";
import { formatLastDay, getLastDay } from "../../dates";
import {
  type PlanForm,
  toPlanInput,
  toTier,
} from "../TeamPlans/components/SetPlanDialog/helpers";
import { formatDollars, refreshTeamOrgs } from "../TeamPlans/helpers";
import { describeState } from "./states";

export const ORGANIZATION_NAME_MAX_LENGTH = 100;

export interface SetupForm {
  tier: SubscriptionTier | "";
  seats: string;
  // The plan's last day, "YYYY-MM-DD" from the date field, or "" for none.
  endDate: string;
  // The end the setup was saved with, kept to the second until another day is
  // chosen.
  savedEnd: Date | string | null;
  credits: string;
  reference: string;
  organizationName: string;
  // One of theirs that was chosen, instead of a name for a new one.
  organization: OrganizationOption | null;
  about: string;
  note: string;
}

export const EMPTY_FORM: SetupForm = {
  tier: "",
  seats: "",
  endDate: "",
  savedEnd: null,
  credits: "",
  reference: "",
  organizationName: "",
  organization: null,
  about: "",
  note: "",
};

export function getSetupForm(setup: PendingCustomerSetup): SetupForm {
  return {
    tier: toTier(setup.tier ?? ""),
    seats: String(setup.seats),
    endDate: setup.ends_at ? toDateField(setup.ends_at) : "",
    savedEnd: setup.ends_at,
    credits: setup.credits === null ? "" : String(setup.credits),
    reference: setup.credit_reference ?? "",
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
    note: setup.note ?? "",
  };
}

export function toPlanForm(form: SetupForm): PlanForm {
  return {
    tier: form.tier,
    seats: form.seats,
    endDate: form.endDate,
    status: OrgPlanInputStatus.active,
    note: form.note,
  };
}

export function getCreditsProblem(form: SetupForm) {
  if (!form.credits.trim() || form.reference.trim()) return undefined;
  return "Credits need the payment reference they're for.";
}

export function getReferenceProblem(form: SetupForm) {
  if (!form.reference.trim() || form.credits.trim()) return undefined;
  return "Enter the credits this payment is for, or clear the reference.";
}

export function toSetupTerms(form: SetupForm): ChangedCustomerSetup | null {
  const plan = toPlanInput(toPlanForm(form));
  if (!plan) return null;
  const hasCredits = !!form.credits.trim() || !!form.reference.trim();
  const credits = toCreditsInput(form.credits, form.reference);
  if (hasCredits && !credits) return null;
  return {
    tier: plan.tier,
    seats: plan.seats,
    ends_at: keepsSavedEnd(form) ? toDate(form.savedEnd) : plan.ends_at,
    note: plan.note,
    credits: credits?.amount ?? null,
    credit_reference: credits?.reference ?? null,
    organization_name: form.organization
      ? null
      : form.organizationName.trim() || null,
    organization_id: form.organization?.id ?? null,
    confirmed_account_id: null,
    about: form.about.trim() || null,
  };
}

function keepsSavedEnd(form: SetupForm) {
  return !!form.savedEnd && toDateField(form.savedEnd) === form.endDate;
}

function toDateField(endsAt: Date | string) {
  return getLastDay(endsAt).toISOString().slice(0, 10);
}

function toDate(value: Date | string | null) {
  return value ? new Date(value) : null;
}

export function describePlan(tier: string | null, seats: number) {
  return `${describeTier(tier)}, ${pluralize(seats, "seat")}`;
}

// A newer server saved a tier that this one doesn't know.
function describeTier(tier: string | null) {
  return tier ? getPlanName(tier) : "Tier not known yet";
}

export function describeEnd(endsAt: Date | string | null) {
  return endsAt ? formatLastDay(endsAt) : "No last day";
}

export function describeCredits(setup: PendingCustomerSetup) {
  if (!setup.credits) return null;
  return `${formatDollars(setup.credits)} for ${setup.credit_reference}`;
}

/** The setup's terms on one line, for the box that heads a dialog. */
export function describeTerms(setup: PendingCustomerSetup) {
  return [
    describeTier(setup.tier),
    pluralize(setup.seats, "seat"),
    setup.ends_at ? `through ${formatLastDay(setup.ends_at)}` : "no last day",
    describeCredits(setup),
  ]
    .filter(Boolean)
    .join(" · ");
}

/** What a save sends to leave the setup as it is; null when this page doesn't
 * know the tier, which has to go with it. */
export function toUnchangedTerms(
  setup: PendingCustomerSetup,
): ChangedCustomerSetup | null {
  if (!setup.tier) return null;
  return {
    tier: setup.tier,
    seats: setup.seats,
    ends_at: setup.ends_at,
    note: setup.note,
    credits: setup.credits,
    credit_reference: setup.credit_reference,
    // Only one of the two: the name beside an id is that organization's.
    organization_name: setup.organization_id ? null : setup.organization_name,
    organization_id: setup.organization_id,
    confirmed_account_id: null,
    about: setup.about,
  };
}

interface Saved {
  email: string;
  hasCredits: boolean;
}

export function describeResult(result: CustomerSetupResult, saved: Saved) {
  const { organization, pending } = result;
  if (organization) {
    return {
      title: `${organization.name} is ready for ${saved.email}`,
      description: describeApplied(result, saved.hasCredits),
    };
  }
  const name = pending?.organization_name;
  return {
    title: `Saved the setup for ${saved.email}${name ? ` (${name})` : ""}`,
    description: pending ? describeState(pending).sentence : undefined,
  };
}

function describeApplied(result: CustomerSetupResult, hasCredits: boolean) {
  if (result.credits_skipped) {
    return "It has its plan and seats. No credits were added: this payment reference was already used there.";
  }
  const given = hasCredits ? "plan, seats and credits" : "plan and seats";
  return result.organization_created
    ? `It was created with its ${given}.`
    : `They had already created it without a plan, so the ${given} went there.`;
}

export function refreshSetups(queryClient: QueryClient) {
  void queryClient.invalidateQueries({
    queryKey: getGetAdminListWaitingCustomerSetupsQueryKey().slice(0, 1),
  });
  void queryClient.invalidateQueries({
    queryKey: getGetAdminListOrganizationAccessQueryKey().slice(0, 1),
  });
  refreshTeamOrgs(queryClient);
}
