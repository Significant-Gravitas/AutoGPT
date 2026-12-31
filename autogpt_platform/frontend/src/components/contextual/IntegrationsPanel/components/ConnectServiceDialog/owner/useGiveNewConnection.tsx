"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { whoCanUseIt } from "@/components/contextual/SharedConnections/helpers";
import { useGiveConnection } from "@/components/contextual/SharedConnections/useGiveConnection";
import { toast } from "@/components/molecules/Toast/use-toast";

import type { ConnectOwner } from "./ConnectOwner";
import { useMadeHere } from "./useMadeHere";

interface Args {
  orgID: string | null;
  isOpen: boolean;
}

interface Giving {
  credential: CredentialsMetaResponse;
  orgID: string;
  owner: ConnectOwner;
  onGiven?: (credential: CredentialsMetaResponse, owner: ConnectOwner) => void;
}

const STILL_YOURS = "Connected, but it is still only yours";

/** For a form that can't say which connection it just made. */
export function sayStillYours(description = "It is on your own list.") {
  toast({ title: STILL_YOURS, description, variant: "destructive" });
}

/** The second half of connecting for others: what was just connected is the
 *  person's own until it is given, for good. Only a connection made in this
 *  dialog is: one they had before stays theirs. */
export function useGiveNewConnection({ orgID, isOpen }: Args) {
  const give = useGiveConnection();
  const wasMadeHere = useMadeHere({ orgID, isOpen });

  async function giveIfNew(giving: Giving) {
    const { credential, owner } = giving;
    const account = accountOf(credential);
    const isNew = await wasMadeHere(credential.id);
    if (isNew) return handOver(giving);
    if (isNew === null)
      return sayStillYours(
        `We couldn't check whether you had ${account} connected before, so ${owner.name} didn't get it.`,
      );
    toast({
      title: `${account} stays yours`,
      description: `You had it connected already, so ${owner.name} didn't get it. Use another account for ${owner.name}.`,
      variant: "destructive",
    });
  }

  async function handOver(giving: Giving) {
    const { credential, orgID, owner, onGiven } = giving;
    try {
      await give(credential, {
        orgID,
        teamID: owner.kind === "team" ? owner.id : null,
      });
    } catch {
      const { dismiss } = toast({
        title: STILL_YOURS,
        description: `${accountOf(credential)} couldn't be given to ${owner.name}. It is on your own list.`,
        variant: "destructive",
        dismissable: false,
        action: (
          <Button
            variant="secondary"
            size="small"
            onClick={() => {
              dismiss();
              void handOver(giving);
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
      title: `${owner.name} has ${serviceName(credential)}`,
      description: whoCanUseIt(owner),
      variant: "success",
    });
  }

  return giveIfNew;
}

function accountOf(credential: CredentialsMetaResponse) {
  return credential.username || credential.title || serviceName(credential);
}
