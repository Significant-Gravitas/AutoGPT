import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import { getPlanName, pluralize } from "../../../users/helpers";
import { describeDaysAhead, formatDay, formatLastDay } from "../../dates";
import { formatCreditCount, parseDollars } from "../../dollars";
import type { CheckedAccount } from "../AddressCheck/checkAddress";
import { getEnd, type SetupForm } from "../CustomerSetups/form";
import { formatDollars } from "../../dollars";

const COUNTS = ["one", "two", "three", "four", "five"];

export function describeTheirs(organizations: OrganizationOption[]) {
  const { length } = organizations;
  const count = COUNTS[length - 1] ?? String(length);
  return `They already made ${count} that ${length === 1 ? "has" : "have"} no plan.`;
}

/** What step 1 settled, on the line it folds to. */
export function describeBuyer(
  address: string,
  account: CheckedAccount | null,
  serverAccount: ExistingAccount | null,
) {
  if (!account && serverAccount) {
    return `${address} · their account, made ${formatDay(serverAccount.created_at)}`;
  }
  if (!account) return `${address} · no account yet, so it waits`;
  if (account.user.banned) {
    return `${address} · their account, banned, so nothing is given while it is`;
  }
  return account.user.emailVerified
    ? `${address} · their account, made ${formatDay(account.user.createdAt)}`
    : `${address} · their account, not verified yet, so it waits`;
}

/** What step 2 settled, on the line it folds to. */
export function describePurchase(form: SetupForm) {
  const credits = parseDollars(form.dollars);
  return [
    getOrganizationName(form) ?? "No name yet",
    `${getPlanName(form.tier)}, ${pluralize(Number(form.seats), "seat")}`,
    credits === null ? null : formatDollars(credits),
  ]
    .filter(Boolean)
    .join(" · ");
}

export function getOrganizationName(form: SetupForm) {
  return form.organization?.name ?? (form.organizationName.trim() || null);
}

interface Line {
  label: string;
  value: string;
  note?: string;
}

/** The sale read back before it is saved, with what each fact means. */
export function getReviewLines(
  address: string,
  account: CheckedAccount | null,
  /** The server's word of an account that the check didn't see. */
  serverAccount: ExistingAccount | null,
  form: SetupForm,
): Line[] {
  const isGivenNow =
    account !== null && account.user.emailVerified && !account.user.banned;
  const seats = Number(form.seats);

  // The server doesn't say of its account whether the address is verified.
  function getMoment() {
    if (!account && serverAccount) return "unknown";
    return isGivenNow ? "now" : "later";
  }

  const endsAt = getEnd(form);
  const credits = parseDollars(form.dollars);
  const about = form.about.trim();
  const lines: (Line | null)[] = [
    {
      label: "For",
      value: address,
      note: describeWhose(account, serverAccount),
    },
    describeOrganization(address, form, getMoment()),
    about
      ? {
          label: "About",
          value: about.includes("\n") ? `${about.split("\n")[0]} …` : about,
          note: "The buyer reads it and can change it.",
        }
      : null,
    {
      label: "Plan",
      value: `${getPlanName(form.tier)}, ${pluralize(seats, "seat")}`,
      note:
        seats === 1
          ? "The buyer takes it, so none are left to invite."
          : `The buyer takes one, so ${(seats - 1).toLocaleString("en-US")} are left to invite.`,
    },
    form.hasNoLastDay || !endsAt
      ? {
          label: "Last day",
          value: "No last day",
          note: "The plan lasts until someone cancels it.",
        }
      : {
          label: "Last day",
          value: formatLastDay(endsAt),
          note: `${describeDaysAhead(endsAt)}.`,
        },
    credits === null
      ? { label: "Credits", value: "None" }
      : {
          label: "Credits",
          value: `${formatDollars(credits)}, which is ${formatCreditCount(credits)}`,
          note: `For ${form.invoice.trim()}. ${isGivenNow ? "Goes in now and can't be taken back here." : "Can't be taken back here."}`,
        },
  ];
  return lines.filter((line) => line !== null);
}

function describeWhose(
  account: CheckedAccount | null,
  serverAccount: ExistingAccount | null,
) {
  if (!account && serverAccount) {
    return `Their account, made ${formatDay(serverAccount.created_at)}.`;
  }
  if (!account) {
    return "No account yet. It waits until they sign up with this address and verify it.";
  }
  if (account.user.banned) {
    return "This account is banned, so nothing is given while it is.";
  }
  return account.user.emailVerified
    ? `Their account, made ${formatDay(account.user.createdAt)}.`
    : "Their account. It waits until they verify this address.";
}

const CREATED = {
  now: (address: string) => `Created now, with ${address} as its owner.`,
  later: () => "Created for them when they sign in.",
  unknown: () =>
    "Created now if they have verified this address, and otherwise when they sign in.",
};

function describeOrganization(
  address: string,
  form: SetupForm,
  moment: "now" | "later" | "unknown",
): Line {
  const label = "Organization";
  if (form.organization) {
    return {
      label,
      value: form.organization.name,
      note: "They made it. The plan goes on it now.",
    };
  }
  const name = form.organizationName.trim();
  if (!name) {
    return {
      label,
      value: "They name it",
      note: "The plan waits for the organization they create.",
    };
  }
  return {
    label,
    value: name,
    note: CREATED[moment](address),
  };
}
