"use client";

import { useEffect, useState } from "react";

import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";

import { ConnectForOthers } from "./ConnectForOthers";
import {
  ConnectionPicker,
  type ConnectionPickerProps,
} from "./ConnectionPicker";
import { canBeShared } from "./helpers";

interface Props
  extends Omit<ConnectionPickerProps, "isShareable" | "onConnectFor"> {
  /** What the connection can be: a key, a sign-in. */
  types: string[];
}

/** One service of a run: whose connection it uses, and the way to connect one
 *  for the others. That outlives the block it is opened from: while a new
 *  connection is given away, it is the person's own for a moment. */
export function RunConnection({ types, ...picker }: Props) {
  const { place, provider, scopes, connections, selected, onSelect } = picker;
  const [receiver, setReceiver] = useState<ConnectOwner | null>(null);
  const [isConnecting, setIsConnecting] = useState(false);
  const [givenID, setGivenID] = useState<string | null>(null);
  const isListed = connections.some(({ id }) => id === givenID);

  useEffect(
    function useTheGivenOne() {
      if (!givenID || !isListed) return;
      setGivenID(null);
      if (selected?.id !== givenID) onSelect(givenID);
    },
    [givenID, isListed, selected?.id, onSelect],
  );

  return (
    <>
      <ConnectionPicker
        {...picker}
        isShareable={canBeShared(provider, types)}
        onConnectFor={(owner) => {
          setReceiver(owner);
          setIsConnecting(true);
        }}
      />
      {receiver ? (
        <ConnectForOthers
          place={place}
          owner={receiver}
          provider={provider}
          types={types}
          scopes={scopes}
          isOpen={isConnecting}
          onClose={() => setIsConnecting(false)}
          onServes={setGivenID}
        />
      ) : null}
    </>
  );
}
