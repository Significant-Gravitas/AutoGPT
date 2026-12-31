import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import type { RefusalCode } from "../../failures";
import type { CheckedAccount } from "../AddressCheck/checkAddress";

const NEEDS_A_NAME: (RefusalCode | null)[] = [
  "owns_that_name",
  "owns_one_with_a_plan",
  "owns_one_somebody_else_created",
];

/** Whether another name for the organization is what a refusal asks for. */
export function needsAName(code: RefusalCode | null) {
  return NEEDS_A_NAME.includes(code);
}

/** Why nothing can be moved, now or any more. */
export interface Stop {
  why: string;
  /** The address that shows what came of it. */
  lookUp?: string;
}

export const LAST_DAY_PASSED: Stop = {
  why: "The plan's last day has already passed. Change the last day first, then fix the address.",
};

/** A setup that is gone after moves to *emails* that weren't answered: one of
 * them may have given it at once, or somebody canceled it. */
export function describeGone(
  setup: PendingCustomerSetup,
  emails: string[],
): Stop {
  const what = setup.credits ? "the plan and credits" : "the plan";
  const who = emails.join(" or ");
  return {
    why: `This setup isn't waiting any more. Either the move went through and ${who} has ${what} now, or it was canceled meanwhile. Look ${who} up to see.`,
    lookUp: emails.at(-1),
  };
}

/** What a question says of the setup until it is answered. */
export function describeSoFar(unanswered: string[]) {
  return unanswered.length > 0
    ? `It isn't known yet whether the setup was moved to ${unanswered.join(" or ")}.`
    : "Nothing has moved yet.";
}

export function hasEnded(setup: PendingCustomerSetup) {
  return setup.ends_at !== null && setup.ends_at <= new Date();
}

/** For an account that only the server's question names: whether it has proved
 * the address isn't said there. */
export function describeMaybeAtOnce(setup: PendingCustomerSetup) {
  return setup.credits
    ? "If they have proved this address, the plan and credits are given at once. Credits can't be taken back."
    : "If they have proved this address, the plan is given at once.";
}

/** What a move does at once, or null when the setup waits on. */
export function describeGivenAtOnce(
  setup: PendingCustomerSetup,
  account: CheckedAccount | null,
) {
  if (!account?.user.emailVerified || account.user.banned) return null;
  const what = setup.credits ? "the plan and credits" : "the plan";
  // The server keeps some of those that were stopped until staff give them again.
  const given =
    setup.state === PendingCustomerSetupState.access_revoked
      ? "may be"
      : setup.credits
        ? "are"
        : "is";
  return [
    `${account.user.email} has proved this address, so ${what} ${given} given at once.`,
    setup.credits ? "Credits can't be taken back." : null,
  ]
    .filter(Boolean)
    .join(" ");
}
