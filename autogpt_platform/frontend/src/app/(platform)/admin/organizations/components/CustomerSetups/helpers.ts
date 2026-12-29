import {
  getGetAdminListOrganizationAccessQueryKey,
  getGetAdminListWaitingCustomerSetupsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ChangedCustomerSetup } from "@/app/api/__generated__/models/changedCustomerSetup";
import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import type { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import type { QueryClient } from "@tanstack/react-query";
import { getPlanName, pluralize } from "../../../users/helpers";
import { toCreditsInput } from "../TeamPlans/components/AddCreditsDialog/helpers";
import { formatGrantDate } from "../../helpers";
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
  // The end the setup was saved with, kept to the second until another day is
  // chosen.
  savedEnd: Date | string | null;
  credits: string;
  reference: string;
  organizationName: string;
  // One of theirs that was chosen, instead of a name for a new one.
  organization: OrganizationOption | null;
  // The account that has the email already, once the admin confirmed it.
  confirmedAccountID: string | null;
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
  confirmedAccountID: null,
  about: "",
  note: "",
};

export function getSetupForm(setup: PendingCustomerSetup): SetupForm {
  return {
    tier: toTier(setup.tier ?? ""),
    seats: String(setup.seats),
    endDate: setup.ends_at ? getLastDay(setup.ends_at) : "",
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
    confirmedAccountID: null,
    about: setup.about ?? "",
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
    ends_at: keepsSavedEnd(form) ? toDate(form.savedEnd) : plan.ends_at,
    note: plan.note,
    credits: credits?.amount ?? null,
    credit_reference: credits?.reference ?? null,
    organization_name: form.organization
      ? null
      : form.organizationName.trim() || null,
    organization_id: form.organization?.id ?? null,
    confirmed_account_id: form.confirmedAccountID,
    about: form.about.trim() || null,
  };
}

function keepsSavedEnd(form: SetupForm) {
  return !!form.savedEnd && getLastDay(form.savedEnd) === form.endDate;
}

function toDate(value: Date | string | null) {
  return value ? new Date(value) : null;
}

// What the choice's buttons send: the organization their label names, whatever
// the form says by then.
export function toChosen(organization: OrganizationOption) {
  return { organization_id: organization.id, organization_name: null };
}

export function toNew(name: string) {
  return {
    organization_id: null,
    organization_name: name,
    create_another: true,
  };
}

interface StateView {
  label: string;
  variant: "info" | "warning";
  detail: string;
}

export function describeState(setup: PendingCustomerSetup): StateView {
  const gets = describeWhatTheyGet(setup);
  switch (setup.state) {
    case PendingCustomerSetupState.no_account:
      return {
        label: "Hasn't signed up",
        variant: "info",
        detail: `When they sign up with this email and verify it, ${gets}.`,
      };
    case PendingCustomerSetupState.email_not_verified:
      return {
        label: "Email not verified",
        variant: "warning",
        detail: `They signed up but haven't shown this email is theirs. Once they verify it, ${gets}.`,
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
          "Nothing is given while it is. If a closed account is erased, this setup may go with it.",
      };
    case PendingCustomerSetupState.access_revoked:
      return {
        label: "Access taken back",
        variant: "warning",
        detail:
          "An admin turned organizations off for them, so nothing is given. Save it again to go ahead, or cancel it.",
      };
    case PendingCustomerSetupState.organization_unavailable:
      return {
        label: "Organization not available",
        variant: "warning",
        detail: `${setup.organization_name ?? "The organization chosen for this"} has a plan now, or isn't theirs any more. Choose where this goes again, or cancel it.`,
      };
    case PendingCustomerSetupState.choice_needed:
      return {
        label: "Choose an organization",
        variant: "warning",
        detail:
          "They created several that have no plan, and nothing says which one this is for. Save it again to choose.",
      };
    case PendingCustomerSetupState.tier_unknown:
      return {
        label: "Tier not known yet",
        variant: "warning",
        detail:
          "A newer version saved this tier. It is given once every server runs that version.",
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

function describeWhatTheyGet(setup: PendingCustomerSetup) {
  if (setup.organization_id) {
    return `${setup.organization_name ?? "their organization"} gets this plan`;
  }
  return setup.organization_name
    ? `${setup.organization_name} is created for them`
    : "they can create their organization, and it starts with this plan";
}

// A plan's last day is a UTC day, whatever the admin's own time zone.
function formatLastDay(endsAt: Date | string) {
  return new Date(`${getLastDay(endsAt)}T00:00:00Z`).toLocaleDateString(
    "en-GB",
    { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" },
  );
}

export function describeTerms(setup: PendingCustomerSetup) {
  return [
    setup.tier ? getPlanName(setup.tier) : "Unknown tier",
    pluralize(setup.seats, "seat"),
    setup.ends_at ? `through ${formatLastDay(setup.ends_at)}` : null,
    setup.credits
      ? `${formatBalance(setup.credits)} for ${setup.credit_reference}`
      : null,
    setup.organization_name
      ? `${setup.organization_id ? "for" : "named"} ${setup.organization_name}`
      : null,
    setup.about ? "text about the company written" : null,
    setup.note,
  ]
    .filter(Boolean)
    .join(" · ");
}

interface Saved {
  email: string;
  hasCredits: boolean;
  // The form was edited after it was sent.
  hasNewerEdits?: boolean;
}

// Names what was saved, as the form may say something else by now.
export function describeResult(result: CustomerSetupResult, saved: Saved) {
  const { organization, pending } = result;
  const name = organization?.name ?? pending?.organization_name;
  const detail = organization
    ? describeApplied(result, saved.hasCredits)
    : pending
      ? describeState(pending).detail
      : "";
  const newer = saved.hasNewerEdits
    ? "What you changed after that isn't saved yet."
    : "";
  return {
    title: organization
      ? `${name} is ready for ${saved.email}`
      : `Saved the setup for ${saved.email}${name ? ` (${name})` : ""}`,
    description: [detail, newer].filter(Boolean).join(" ") || undefined,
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

const SIGN_IN_METHODS: Record<string, string> = {
  credential: "a password",
  google: "Google",
  microsoft: "Microsoft",
  apple: "Apple",
};

export function describeAccount(account: ExistingAccount) {
  const methods = account.sign_in_methods.map(
    (method) => SIGN_IN_METHODS[method] ?? method,
  );
  return [
    `Created ${formatGrantDate(account.created_at)}.`,
    methods.length ? `Signs in with ${methods.join(" and ")}.` : null,
    account.last_signed_in_at
      ? `Last signed in ${formatGrantDate(account.last_signed_in_at)}.`
      : "No recent sign-in on record.",
    "Nothing is saved yet.",
  ]
    .filter(Boolean)
    .join(" ");
}

export function describeChoice({ without_plan = [], named }: SetupChoice) {
  const names = without_plan.map((organization) => organization.name);
  const others = names.slice(1);
  const theirs = `${names.join(", ")}, which ${others.length ? "have" : "has"} no plan`;
  const question = named
    ? `Is this for ${others.length ? "one of them" : "that one"}, or for a new organization called ${named}?`
    : "Which one is this for? For a new one, enter its name above.";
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
