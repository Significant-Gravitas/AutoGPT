"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { whoCanUseIt } from "@/components/contextual/SharedConnections/helpers";
import { useGiveConnection } from "@/components/contextual/SharedConnections/useGiveConnection";
import { startSentence } from "@/components/molecules/TeamRow/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import { ownerInSentence, type ConnectOwner } from "./ConnectOwner";
import { isOnOwnList, useMadeHere } from "./useMadeHere";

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

/** When a form can't say which connection it made, or the person has turned to
 *  something else before it was made. */
export function sayStillYours() {
  toast({
    title: STILL_YOURS,
    description: "It is on your own list.",
    variant: "destructive",
    duration: Infinity,
  });
}

/** The second half of connecting for others: what was just connected is the
 *  person's own until it is given, for good. Only a connection made in this
 *  dialog is: one they had before stays theirs. */
export function useGiveNewConnection({ orgID, isOpen }: Args) {
  const { give, refresh } = useGiveConnection();
  const wasMadeHere = useMadeHere({ orgID, isOpen });

  async function giveIfNew(giving: Giving) {
    const { credential, owner } = giving;
    const isNew = await wasMadeHere(credential);
    if (isNew) return handOver(giving);
    toast({
      ...(isNew === null
        ? couldBeTheirs(credential, owner)
        : wasTheirs(credential, owner)),
      variant: "destructive",
      duration: Infinity,
    });
  }

  async function handOver(giving: Giving) {
    const { credential, orgID, owner } = giving;
    try {
      await give(credential, {
        orgID,
        teamID: owner.kind === "team" ? owner.id : null,
      });
    } catch {
      // The answer can get lost after it was given.
      const isStillTheirs = await isOnOwnList(credential.id, orgID);
      if (isStillTheirs === false) {
        await refresh();
        sayGiven(giving);
        return;
      }
      if (isStillTheirs === null) {
        toast({
          title: `We don't know whether ${ownerInSentence(owner, "the")} got ${accountOf(credential)}`,
          description: "Load this page again to see whose it is.",
          variant: "destructive",
          duration: Infinity,
        });
        return;
      }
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
    sayGiven(giving);
  }

  return giveIfNew;
}

function sayGiven({ credential, owner, onGiven }: Giving) {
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

function accountOf(credential: CredentialsMetaResponse) {
  return namedAccount(credential) ?? serviceName(credential);
}

/** An MCP server's connection has its address for a title, not an account. */
function namedAccount({ username, title, provider }: CredentialsMetaResponse) {
  return username || (provider === "mcp" ? null : title) || null;
}

function wasTheirs(credential: CredentialsMetaResponse, owner: ConnectOwner) {
  const name = ownerInSentence(owner, "the");
  const it = namedAccount(credential) ? "it" : "this account";
  return {
    title: `${startSentence(name)} didn't get ${accountOf(credential)}`,
    description: `You already had ${it} connected as your own, so it stays yours. Sign in with another account for ${name}.`,
  };
}

function couldBeTheirs(
  credential: CredentialsMetaResponse,
  owner: ConnectOwner,
) {
  const name = ownerInSentence(owner, "the");
  return {
    title: STILL_YOURS,
    description: `We couldn't check whether you already had ${accountOf(credential)} connected, so ${name} didn't get it. It is on your own list.`,
  };
}
