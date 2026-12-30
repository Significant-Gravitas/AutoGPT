"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { Button } from "@/components/atoms/Button/Button";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { useGiveConnection } from "@/components/contextual/SharedConnections/useGiveConnection";
import { toast } from "@/components/molecules/Toast/use-toast";

import type { ConnectOwner } from "./ConnectOwner";

interface Args {
  credential: CredentialsMetaResponse;
  orgID: string;
  owner: ConnectOwner;
  onGiven?: (connection: SharedCredentialMeta, owner: ConnectOwner) => void;
}

/** For a form that can't say which connection it just made. */
export function sayStillYours() {
  toast({
    title: "Connected, but it is still only yours",
    description: "It is on your own list.",
    variant: "destructive",
    duration: Infinity,
  });
}

/** "Finance has Stripe". A sign-in says whose it is, for somebody who took
 *  their own account by habit. */
export function whatItHas(
  connection: SharedCredentialMeta,
  owner: ConnectOwner,
) {
  const account =
    connection.type === "oauth2" && connection.username
      ? `, signed in as ${connection.username}`
      : "";
  return `${owner.name} has ${serviceName(connection)}${account}`;
}

export function sayGiven(
  connection: SharedCredentialMeta,
  owner: ConnectOwner,
) {
  toast({
    title: whatItHas(connection, owner),
    description: `All ${owner.memberCount} members can use it.${owner.kind === "team" ? " Choose which experts do." : ""}`,
    variant: "success",
  });
}

/** The second half of connecting for others: what was just connected is the
 *  person's own until it is given. */
export function useGiveNewConnection() {
  const give = useGiveConnection();

  return async function giveNewConnection(args: Args) {
    const { credential, orgID, owner, onGiven } = args;
    let connection: SharedCredentialMeta;
    try {
      connection = await give(credential, {
        orgID,
        teamID: owner.kind === "team" ? owner.id : null,
      });
    } catch {
      const { dismiss } = toast({
        title: "Connected, but it is still only yours",
        description: `${credential.username || credential.title || serviceName(credential)} couldn't be given to ${owner.name}. It is on your own list.`,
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
    (onGiven ?? sayGiven)(connection, owner);
  };
}
