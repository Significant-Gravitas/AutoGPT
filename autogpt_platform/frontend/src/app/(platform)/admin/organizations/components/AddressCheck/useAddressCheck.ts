"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useState } from "react";
import { describeFailure, describeRefusal } from "../../failures";
import { normalizeAddress } from "./checkAddress";
import { useCheckedAccount } from "./useCheckedAccount";

/** An address staff type and check before anything is saved for it. */
export function useAddressCheck(
  setups: PendingCustomerSetup[],
  /** Filled in, and checked at once. */
  initialAddress = "",
) {
  const [address, setAddress] = useState(initialAddress);
  const [checked, setChecked] = useState<string | null>(
    normalizeAddress(initialAddress) || null,
  );
  const [confirmedID, setConfirmedID] = useState<string | null>(null);
  const query = useCheckedAccount(checked);
  const account = query.data ?? null;
  const waiting = checked
    ? setups.find((setup) => normalizeAddress(setup.email) === checked)
    : undefined;
  const isConfirmed = account !== null && confirmedID === account.user.id;

  function change(value: string) {
    setAddress(value);
    setChecked(null);
    setConfirmedID(null);
  }

  function check() {
    const next = normalizeAddress(address);
    if (!next) return;
    if (next === checked) void query.refetch();
    setChecked(next);
    setConfirmedID(null);
  }

  return {
    address,
    change,
    check,
    checked,
    account,
    waiting,
    isChecking: query.isFetching,
    isFailed: query.isError && !query.isFetching,
    /** Checking the same address again gets the same answer. */
    isRefused: describeRefusal(query.error) !== null,
    /** The server's own reason, if it gave one. */
    failure: describeFailure(query.error, "Couldn't check this address."),
    isKnown: query.isSuccess && !query.isFetching,
    isConfirmed,
    confirm: () => setConfirmedID(account?.user.id ?? null),
    /** Whoever has the address is settled, so something can be saved for it. */
    isSettled:
      query.isSuccess &&
      !query.isFetching &&
      !waiting &&
      (account === null || isConfirmed),
  };
}

export type AddressCheckState = ReturnType<typeof useAddressCheck>;
