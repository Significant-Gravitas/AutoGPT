import {
  getGetAdminListOrganizationAccessQueryKey,
  getGetAdminListWaitingCustomerSetupsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import type { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import type { QueryClient } from "@tanstack/react-query";
import { getPlanName, pluralize } from "../../../users/helpers";
import { formatGrantDate } from "../../helpers";
import { toCreditsInput } from "../TeamPlans/components/AddCreditsDialog/helpers";
import {
  type PlanForm,
  toPlanInput,
  toTier,
} from "../TeamPlans/components/SetPlanDialog/helpers";
import { formatBalance, refreshTeamOrgs } from "../TeamPlans/helpers";

export const ORGANIZATION_NAME_MAX_LENGTH = 100;

export interface SetupForm {
  tier: SubscriptionTier | "";
  seats: string;
  // The plan's last day, "YYYY-MM-DD" from the date field, or "" for none.
  endDate: string;
  credits: string;
  reference: string;
  organizationName: string;
  note: string;
}

export const EMPTY_FORM: SetupForm = {
  tier: "",
  seats: "",
  endDate: "",
  credits: "",
  reference: "",
  organizationName: "",
  note: "",
};

export function getSetupForm(setup: PendingCustomerSetup): SetupForm {
  return {
    tier: toTier(setup.tier ?? ""),
    seats: String(setup.seats),
    endDate: setup.ends_at ? getLastDay(setup.ends_at) : "",
    credits: setup.credits === null ? "" : String(setup.credits),
    reference: setup.credit_reference ?? "",
    organizationName: setup.organization_name ?? "",
    note: setup.note ?? "",
  };
}

// The plan stops at 00:00 UTC the day after its last day.
function getLastDay(endsAt: Date | string) {
  return new Date(new Date(endsAt).getTime() - 1).toISOString().slice(0, 10);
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
    ends_at: plan.ends_at,
    note: plan.note,
    credits: credits?.amount ?? null,
    credit_reference: credits?.reference ?? null,
    organization_name: form.organizationName.trim() || null,
  };
}

interface StateView {
  label: string;
  variant: "info" | "warning";
  detail: string;
}

export function describeState(setup: PendingCustomerSetup): StateView {
  const gets = setup.organization_name
    ? `${setup.organization_name} is set up for them`
    : "they can create their organization, and it starts with this plan";
  switch (setup.state) {
    case PendingCustomerSetupState.no_account:
      return {
        label: "Hasn't signed up",
        variant: "info",
        detail: `When they sign up with this email, ${gets}.`,
      };
    case PendingCustomerSetupState.email_not_verified:
      return {
        label: "Email not verified",
        variant: "warning",
        detail: `They signed up but haven't shown this email is theirs. Once they verify it, or sign in with Google, ${gets}.`,
      };
    case PendingCustomerSetupState.next_sign_in:
      return {
        label: "Applies when they sign in",
        variant: "info",
        detail: `The next time they sign in, ${gets}.`,
      };
    case PendingCustomerSetupState.organization:
      return {
        label: "Waiting for their organization",
        variant: "info",
        detail:
          "Organizations are on for them. The one they create starts with this plan.",
      };
    case PendingCustomerSetupState.account_unavailable:
      return {
        label: "Account closed or banned",
        variant: "warning",
        detail:
          "Nothing is given while it is. Erasing a closed account removes this setup too.",
      };
    case PendingCustomerSetupState.name_taken:
      return {
        label: "Name already in use",
        variant: "warning",
        detail: `They already have an organization called ${setup.organization_name}, which this can't go on. Give another name, or cancel it and use Team plans.`,
      };
    default:
      return {
        label: "Last day passed",
        variant: "warning",
        detail:
          "The plan ended before they took it up, so nothing is given. Change the last day or cancel it.",
      };
  }
}

export function describeTerms(setup: PendingCustomerSetup) {
  return [
    setup.tier ? getPlanName(setup.tier) : "Unknown tier",
    pluralize(setup.seats, "seat"),
    setup.ends_at
      ? `through ${formatGrantDate(`${getLastDay(setup.ends_at)}T12:00:00Z`)}`
      : null,
    setup.credits
      ? `${formatBalance(setup.credits)} for ${setup.credit_reference}`
      : null,
    setup.organization_name ? `named ${setup.organization_name}` : null,
    setup.note,
  ]
    .filter(Boolean)
    .join(" · ");
}

export function describeResult(
  result: CustomerSetupResult,
  email: string,
  hasCredits: boolean,
) {
  const { organization, pending } = result;
  if (organization) {
    return {
      title: `${organization.name} is ready for ${email}`,
      description: describeApplied(result, hasCredits),
    };
  }
  return {
    title: `Saved the setup for ${email}`,
    description: pending ? describeState(pending).detail : undefined,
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

export function describeChoice({ without_plan, named }: SetupChoice) {
  const [first, ...others] = without_plan;
  const theirs = others.length
    ? `${without_plan.join(", ")}, which have no plan`
    : `${first}, which has no plan`;
  const question = named
    ? `Is this for ${others.length ? "one of them" : "that one"}, or for a new organization called ${named}?`
    : "Which one is this for?";
  return `They already created ${theirs}. ${question} Nothing is saved yet.`;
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
