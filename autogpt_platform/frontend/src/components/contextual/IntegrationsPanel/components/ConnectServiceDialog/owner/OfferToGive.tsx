"use client";

import { GiveConnectionDialog } from "@/components/contextual/SharedConnections/GiveConnection/GiveConnectionDialog";
import { entryToConnect } from "@/components/contextual/SharedConnections/GiveConnection/helpers";
import { sayGivenAway } from "@/components/contextual/SharedConnections/GiveConnection/useGiveAway";

import type { ConnectOwner } from "./ConnectOwner";
import type { useOfferToGive } from "./useOfferToGive";

interface Props {
  offer: ReturnType<typeof useOfferToGive>["offer"];
  /** Opens the sign-in again, for another account. */
  onSignInInstead: (provider: string, owner: ConnectOwner) => void;
}

/** "Give this one…", after signing in for others with an account the person
 *  had connected as their own. */
export function OfferToGive({ offer, onSignInInstead }: Props) {
  const { giving } = offer;
  if (!giving) return null;
  return (
    <GiveConnectionDialog
      key={offer.openings}
      orgID={giving.orgID}
      connection={giving.credential}
      preset={giving.owner}
      isOpen={offer.isOpen}
      onClose={offer.close}
      onGiven={giving.onGiven ?? sayGivenAway}
      onSignInInstead={(owner) => {
        offer.close();
        onSignInInstead(entryToConnect(giving.credential), owner);
      }}
    />
  );
}
