"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useState } from "react";
import {
  type CheckedAccount,
  getOwned,
  getOwnedWithoutPlan,
} from "../AddressCheck/checkAddress";
import {
  type Destination,
  toDestinationTerms,
} from "../SetupFixes/destination";

/** Where the setup goes at the new address, when the account there owns
 * organizations already: settled before the old setup is canceled, as the
 * server asks or refuses only after that. */
export function useNewPlace(
  setup: PendingCustomerSetup,
  account: CheckedAccount | null,
) {
  const [chosen, setChosen] = useState<Destination | null>(null);
  // Of an account that hasn't shown the address is theirs, the server doesn't
  // look at the organizations.
  const known = account?.user.emailVerified ? account : null;
  const owned = known ? getOwned(known) : [];
  const options = known
    ? getOwnedWithoutPlan(known).map((org) => ({
        id: org.org_id,
        name: org.name,
      }))
    : [];
  const typedName = setup.organization_id
    ? ""
    : (setup.organization_name ?? "");
  const destination: Destination | null =
    chosen ?? (options.length === 0 ? { kind: "new", name: typedName } : null);
  const name = destination?.kind === "new" ? destination.name.trim() : null;
  const isNameUsed =
    !!name &&
    owned.some((org) => org.name.trim().toLowerCase() === name.toLowerCase());
  const isAsked = owned.length > 0;

  function choose(next: Destination) {
    const isFirstNew = next.kind === "new" && chosen?.kind !== "new";
    const isEmpty = next.kind === "new" && !next.name;
    setChosen(
      isFirstNew && isEmpty && options.length > 0
        ? { kind: "new", name: typedName }
        : next,
    );
  }

  return {
    isAsked,
    owned: owned.map((org) => org.name),
    options,
    destination,
    choose,
    reset: () => setChosen(null),
    isNameUsed,
    isSettled:
      !isAsked || destination?.kind === "theirs" || (!!name && !isNameUsed),
    terms: isAsked && destination ? toDestinationTerms(destination) : {},
  };
}
