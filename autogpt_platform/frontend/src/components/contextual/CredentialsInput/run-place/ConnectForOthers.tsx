"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { ConnectServiceDialog } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/ConnectServiceDialog";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import {
  sayGiven,
  whatItHas,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useGiveNewConnection";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { namePartsLacking } from "@/components/contextual/SharedConnections/google-parts";
import { toast } from "@/components/molecules/Toast/use-toast";

import { hasRequiredScopes } from "../components/CredentialsGroupedView/helpers";
import type { RunPlace } from "./helpers";

interface Props {
  place: RunPlace;
  /** Whom it was opened for. */
  owner: ConnectOwner;
  provider: string;
  /** What the connection can be, and has to allow. */
  types: string[];
  scopes: string[] | undefined;
  isOpen: boolean;
  onClose: () => void;
  /** It serves here. */
  onServes: (credentialID: string) => void;
}

/** Connects a service a workflow needs for its team or the organization. */
export function ConnectForOthers({
  place,
  owner,
  provider,
  types,
  scopes,
  isOpen,
  onClose,
  onServes,
}: Props) {
  function handleGiven(
    credential: CredentialsMetaResponse,
    receiver: ConnectOwner,
  ) {
    // Another service or another team can be chosen there.
    const isForHere =
      credential.provider === provider &&
      types.includes(credential.type) &&
      (receiver.kind === "organization" || receiver.id === place.team?.id);
    if (!isForHere) {
      sayGiven(credential, receiver);
      return;
    }
    if (
      !hasRequiredScopes(
        { type: credential.type, scopes: credential.scopes ?? undefined },
        scopes,
      )
    ) {
      const parts = namePartsLacking(
        { ...credential, scopes: credential.scopes ?? null },
        scopes ?? [],
      );
      toast({
        title: `${receiver.name} has ${serviceName(credential)}${parts ? `, without ${parts}` : ""}`,
        description: parts
          ? `This workflow still needs ${parts}.`
          : "It doesn't allow everything this workflow needs.",
        variant: "info",
      });
      return;
    }
    toast({
      title: whatItHas(credential, receiver),
      description: "This workflow can run with it.",
      variant: "success",
    });
    onServes(credential.id);
  }

  return (
    <ConnectServiceDialog
      open={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
      initialProviderId={provider}
      methods={types}
      askWhose={{ orgID: place.orgID, preset: owner, isForOthers: true }}
      onGiven={handleGiven}
    />
  );
}
