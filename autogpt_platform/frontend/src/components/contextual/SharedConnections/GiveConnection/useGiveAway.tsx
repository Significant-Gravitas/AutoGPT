"use client";

import { useState } from "react";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { Button } from "@/components/atoms/Button/Button";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { accountName, ownLine, whyItStays } from "./helpers";
import { useOwnConnections } from "./useOwnConnections";

/** Giving a connection from the person's own list. */
export function useGiveAway(orgID: string) {
  const own = useOwnConnections(orgID);
  const { user } = useAuth();
  const [connection, setConnection] = useState<CredentialsMetaResponse | null>(
    null,
  );
  const [step, setStep] = useState<"give" | "sign-in" | null>(null);
  // A new key for each opening, so that nothing chosen before is there.
  const [openings, setOpenings] = useState(0);
  const [receiver, setReceiver] = useState<ConnectOwner | null>(null);
  const find = (id: string) => own.find((each) => each.id === id) ?? null;

  return {
    connection,
    step,
    setStep,
    openings,
    receiver,
    signInInstead: (owner: ConnectOwner) => {
      setReceiver(owner);
      setStep("sign-in");
    },
    giving: {
      give: (id: string) => {
        setConnection(find(id));
        setOpenings((count) => count + 1);
        setStep("give");
      },
      whyItStays: (id: string) => {
        const each = find(id);
        return each && whyItStays(each);
      },
      lineOf: (id: string) => {
        const each = find(id);
        return each ? ownLine(each, user?.email) : undefined;
      },
    },
  };
}

export function sayGivenAway(given: SharedCredentialMeta, owner: ConnectOwner) {
  const isTeam = owner.kind === "team";
  toast({
    title: `${accountName(given)} is ${owner.name}'s`,
    description: isTeam
      ? `Choose which of ${owner.name}'s experts use it.`
      : `Everyone at ${owner.name} can use it.`,
    variant: "success",
    action: isTeam ? (
      <Button
        as="NextLink"
        href={`/teams/${owner.id}?tab=experts`}
        variant="secondary"
        size="small"
      >
        Open {owner.name}
      </Button>
    ) : undefined,
  });
}
