"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { useGiveConnection } from "@/components/contextual/SharedConnections/useGiveConnection";
import { toast } from "@/components/molecules/Toast/use-toast";

import type { ConnectOwner } from "./ConnectOwner";

interface Args {
  credential: CredentialsMetaResponse;
  orgID: string;
  owner: ConnectOwner;
  onGiven?: (credential: CredentialsMetaResponse, owner: ConnectOwner) => void;
}

/** For a form that can't say which connection it just made. */
export function sayStillYours() {
  toast({
    title: "Connected, but it is still only yours",
    description: "It is on your own list.",
    variant: "destructive",
  });
}

/** The second half of connecting for others: what was just connected is the
 *  person's own until it is given. */
export function useGiveNewConnection() {
  const give = useGiveConnection();

  return async function giveNewConnection(args: Args) {
    const { credential, orgID, owner, onGiven } = args;
    const service = serviceName(credential);
    try {
      await give(credential, {
        orgID,
        teamID: owner.kind === "team" ? owner.id : null,
      });
    } catch {
      const { dismiss } = toast({
        title: "Connected, but it is still only yours",
        description: `${credential.username || credential.title || service} couldn't be given to ${owner.name}. It is on your own list.`,
        variant: "destructive",
        dismissable: false,
        action: (
          <Button
            variant="secondary"
            size="small"
            onClick={() => {
              dismiss();
              void giveNewConnection(args);
            }}
          >
            Try again
          </Button>
        ),
      });
      return;
    }
    if (onGiven) {
      onGiven(credential, owner);
      return;
    }
    toast({
      title: `${owner.name} has ${service}`,
      description: `All ${owner.memberCount} members can use it.${owner.kind === "team" ? " Choose which experts do." : ""}`,
      variant: "success",
    });
  };
}
