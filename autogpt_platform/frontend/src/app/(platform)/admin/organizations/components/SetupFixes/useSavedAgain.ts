"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { getTiming } from "../AddressCheck/timing";
import { useCheckedAccount } from "../AddressCheck/useCheckedAccount";
import { describeSavedAgain } from "./whereItGoes";

/** What saving *setup* again does for whoever has it. The server knows of an
 * account that had it and changed its address, and asks about that one. */
export function useSavedAgain(
  setup: PendingCustomerSetup,
  choice: SetupChoice | null,
) {
  const query = useCheckedAccount(setup.email);
  const asked = choice?.account;
  const isAnother = !!asked && asked.id !== query.data?.user.id;
  const account = isAnother ? undefined : query.data;
  // Organizations turn on for them wherever the setup goes.
  const timing = account ? getTiming(account, true) : null;

  return {
    isChecking: query.isFetching,
    /** It has proved the address, and is neither banned nor closed. */
    isTheirs: timing === "may-be-now",
    whatFollows: describeSavedAgain(setup, account),
  };
}
