import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import { pluralize } from "../../../users/helpers";
import { countDaysSince } from "../../dates";

/** What staff do about a setup that is stuck, each a dialog of its own but the
 * last, which opens the account. */
export type SetupFix =
  | "rename"
  | "choose"
  | "last-day"
  | "give-again"
  | "choose-another"
  | "open-account";

interface StateView {
  /** One word or two for the list. */
  word: string;
  sentence: string;
  /** Set when nothing is given until staff act. */
  fix?: { kind: SetupFix; label: string };
}

export function describeState(setup: PendingCustomerSetup): StateView {
  switch (setup.state) {
    case PendingCustomerSetupState.no_account:
      return {
        word: "Hasn't signed up",
        sentence:
          "Nothing is given until they sign up with this address and verify it.",
      };
    case PendingCustomerSetupState.email_not_verified:
      return {
        word: "Signed up, not verified",
        sentence:
          "They signed up. Nothing is given until they verify this address.",
      };
    case PendingCustomerSetupState.next_sign_in:
      return {
        word: "At their next sign-in",
        sentence: "It is given the next time they sign in.",
      };
    case PendingCustomerSetupState.organization:
      return {
        word: "No organization yet",
        sentence:
          "Organizations are on for them. The one they create starts with this plan.",
      };
    case PendingCustomerSetupState.tier_unknown:
      return {
        word: "Waiting on a server update",
        sentence:
          "A newer version saved this tier. It is given once every server has that version.",
      };
    case PendingCustomerSetupState.name_taken:
      return {
        word: "Name taken",
        sentence: `They already have an organization called ${setup.organization_name}, so this one needs another name.`,
        fix: { kind: "rename", label: "Rename" },
      };
    case PendingCustomerSetupState.choice_needed:
      return {
        word: "Which organization?",
        sentence:
          "They made several organizations that have no plan. Which one is this for?",
        fix: { kind: "choose", label: "Choose" },
      };
    case PendingCustomerSetupState.access_revoked:
      return {
        word: "Access taken back",
        sentence:
          "Organizations were turned off for them, so nothing is given.",
        fix: { kind: "give-again", label: "Give it again" },
      };
    case PendingCustomerSetupState.organization_unavailable:
      return {
        word: "Organization not available",
        sentence: `${setup.organization_name ?? "The organization chosen for this"} has a plan now, or isn't theirs any more.`,
        fix: { kind: "choose-another", label: "Choose another" },
      };
    case PendingCustomerSetupState.account_unavailable:
      return {
        word: "Account closed",
        sentence:
          "Their account is closed or banned, so nothing is given while it is.",
        fix: { kind: "open-account", label: "Open account" },
      };
    case PendingCustomerSetupState.ended:
      return {
        word: "Last day passed",
        sentence:
          "The plan's last day passed before they signed up, so nothing was given.",
        fix: { kind: "last-day", label: "Change last day" },
      };
    default:
      return {
        word: "Waiting",
        sentence:
          "This page doesn't know what the setup waits for. Load the page again.",
      };
  }
}

export function needsStaff(setup: PendingCustomerSetup) {
  return describeState(setup).fix !== undefined;
}

const WAITS_ON_THE_BUYER = new Set<PendingCustomerSetup["state"]>([
  PendingCustomerSetupState.no_account,
  PendingCustomerSetupState.email_not_verified,
  PendingCustomerSetupState.next_sign_in,
  PendingCustomerSetupState.organization,
]);

/** The state word, with how long the setup has waited when it waits on the
 * buyer: "Hasn't signed up, 54 days". */
export function getStateWord(setup: PendingCustomerSetup, now = new Date()) {
  const { word } = describeState(setup);
  if (!WAITS_ON_THE_BUYER.has(setup.state)) return word;
  const days = countDaysSince(setup.created_at, now);
  return `${word}, ${days === 0 ? "saved today" : pluralize(days, "day")}`;
}

export function getSetupName(setup: PendingCustomerSetup) {
  return setup.organization_name ?? "No name yet";
}
