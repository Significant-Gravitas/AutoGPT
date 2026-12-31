import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import type { User } from "@/lib/auth/types";
import { getPlanName, pluralize } from "../../../users/helpers";
import { formatDollars } from "../TeamPlans/helpers";
import { getLastDay } from "../../dates";

// What the buyer has to do next, which is what the message tells them.
type NextStep = "sign-up" | "verify" | "create" | "sign-in";

interface MessageTerms {
  email: string;
  tier: string;
  seats: number;
  endsAt: Date | string | null;
  credits: number | null;
  organizationName: string | null;
  /** Home asks a new organization's owner who is joining them. */
  isNewOrganization: boolean;
}

/** The message for the buyer of a waiting setup; null while it waits on
 * staff or on the server. */
export function getBuyerMessage(
  setup: PendingCustomerSetup,
  staff: User | null,
) {
  const step = getNextStep(setup);
  if (!step || !setup.tier) return null;
  return writeMessage(
    step,
    {
      email: setup.email,
      tier: setup.tier,
      seats: setup.seats,
      endsAt: setup.ends_at,
      credits: setup.credits,
      organizationName: setup.organization_name,
      isNewOrganization: setup.organization_id === null,
    },
    staff,
  );
}

/** The message for a buyer whose organization has its plan already. */
export function getGivenMessage(
  given: {
    email: string;
    organization: OrgPlanSummary;
    isNewOrganization: boolean;
    credits: number | null;
  },
  staff: User | null,
) {
  const { organization, ...rest } = given;
  if (!organization.plan) return null;
  return writeMessage(
    "sign-in",
    {
      ...rest,
      tier: organization.plan.tier,
      seats: organization.plan.seats,
      endsAt: organization.plan.ends_at,
      organizationName: organization.name,
    },
    staff,
  );
}

function getNextStep(setup: PendingCustomerSetup): NextStep | null {
  switch (setup.state) {
    case PendingCustomerSetupState.no_account:
      return "sign-up";
    case PendingCustomerSetupState.email_not_verified:
      return "verify";
    case PendingCustomerSetupState.organization:
      return "create";
    case PendingCustomerSetupState.next_sign_in:
      return setup.organization_name ? "sign-in" : "create";
    default:
      return null;
  }
}

function writeMessage(step: NextStep, terms: MessageTerms, staff: User | null) {
  return ["Hello,", ...writeBody(step, terms), signOff(staff)].join("\n\n");
}

function writeBody(step: NextStep, terms: MessageTerms) {
  const { email, organizationName } = terms;
  // Where the setup was saved, which is where the buyer has to go.
  const site = window.location.host;
  const plan = getBuyerPlanName(terms.tier);
  const seats = pluralize(terms.seats, "seat");
  const credits = terms.credits
    ? `${formatDollars(terms.credits)} of credits`
    : null;
  const until = terms.endsAt
    ? `through ${formatBuyerDay(terms.endsAt)}`
    : "with no last day";
  const all = credits
    ? `the ${plan}, ${seats} and ${credits}`
    : `the ${plan} and ${seats}`;

  switch (step) {
    case "sign-up": {
      const steps = [
        `1. Sign up at ${site} with exactly this address: ${email}`,
        "2. Verify it from the email we send you.",
      ];
      const terms = [seats, until, credits ? `with ${credits}` : null];
      const opening = `Your AutoGPT ${plan} is ready: ${terms.filter(Boolean).join(", ")}.`;
      return organizationName
        ? [
            opening,
            steps.join("\n"),
            `${organizationName} will be there when you sign in, with all of it.`,
          ]
        : [
            opening,
            [
              ...steps,
              "3. Name your organization and create it. It starts with all of it.",
            ].join("\n"),
          ];
    }
    case "verify":
      return [
        `You're one step away. Open the email AutoGPT sent to ${email} and verify your address.`,
        organizationName
          ? `${organizationName} starts right after, with ${all}.`
          : `Then name your organization and create it. It starts with ${all}.`,
      ];
    case "create":
      return [
        `Your AutoGPT ${plan} is waiting. Sign in at ${site} with ${email} and press "Create organization". It starts with ${all}.`,
      ];
    case "sign-in":
      return [
        `Your AutoGPT ${plan} is ready. Sign in at ${site} with ${email}.`,
        `${organizationName} is there, with ${all}, ${until}.${terms.isNewOrganization ? " Home asks who is joining you." : ""}`,
      ];
  }
}

// Billing calls the Business tier "Team plan", so that is what a buyer reads.
function getBuyerPlanName(tier: string) {
  return `${tier === SubscriptionTier.BUSINESS ? "Team" : getPlanName(tier)} plan`;
}

// In the buyer's own year a date has no year.
function formatBuyerDay(endsAt: Date | string, now = new Date()) {
  const day = getLastDay(endsAt);
  return day.toLocaleDateString("en-US", {
    day: "numeric",
    month: "short",
    year: day.getUTCFullYear() === now.getUTCFullYear() ? undefined : "numeric",
    timeZone: "UTC",
  });
}

function signOff(staff: User | null) {
  const name = getStaffName(staff);
  return name ? `${name}, AutoGPT` : "AutoGPT";
}

/** What the member of staff goes by: "Dana". */
export function getStaffName(staff: User | null) {
  const { preferred_name: preferred, name } = staff?.user_metadata ?? {};
  const first = preferred?.trim() || name?.trim().split(/\s+/)[0];
  // Some accounts have their email address for a name.
  return first && !first.includes("@") ? first : null;
}
