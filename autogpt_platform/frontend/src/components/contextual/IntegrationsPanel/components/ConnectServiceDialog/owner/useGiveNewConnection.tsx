"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { whoCanUseIt } from "@/components/contextual/SharedConnections/helpers";
import { useGiveConnection } from "@/components/contextual/SharedConnections/useGiveConnection";
import { whoseIsIt } from "@/components/contextual/SharedConnections/whose-is-it";
import { startSentence } from "@/components/molecules/TeamRow/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import { ownerInSentence, type ConnectOwner } from "./ConnectOwner";
import { useMadeHere } from "./useMadeHere";
import { useOfferToGive, type Giving } from "./useOfferToGive";

interface Args {
  orgID: string | null;
  isOpen: boolean;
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

/** "Finance has Stripe". A sign-in says whose it is, for somebody who took
 *  their own account by habit. */
export function whatItHas(
  credential: CredentialsMetaResponse,
  owner: ConnectOwner,
) {
  const account =
    credential.type === "oauth2" && credential.username
      ? `, signed in as ${credential.username}`
      : "";
  return `${owner.name} has ${serviceName(credential)}${account}`;
}

export function sayGiven(
  credential: CredentialsMetaResponse,
  owner: ConnectOwner,
) {
  toast({
    title: whatItHas(credential, owner),
    description: `${whoCanUseIt(owner)}${owner.kind === "team" ? " Choose which experts do." : ""}`,
    variant: "success",
  });
}

/** The second half of connecting for others: what was just connected is the
 *  person's own until it is given, for good. Only a connection made in this
 *  dialog is: one they had before stays theirs. */
export function useGiveNewConnection({ orgID, isOpen }: Args) {
  const { give, refresh } = useGiveConnection();
  const { wasMadeHere, ownListRead } = useMadeHere({ orgID, isOpen });
  const { sayTheirs, offer } = useOfferToGive();

  async function giveIfNew(giving: Giving) {
    const { credential, owner } = giving;
    const isNew = await wasMadeHere(credential);
    if (isNew) return handOver(giving);
    sayTheirs(
      giving,
      isNew === null
        ? couldBeTheirs(credential, owner)
        : wasTheirs(credential, owner),
    );
  }

  async function handOver(giving: Giving) {
    const { credential, orgID, owner, onGiven = sayGiven } = giving;
    try {
      await give(credential, {
        orgID,
        teamID: owner.kind === "team" ? owner.id : null,
      });
    } catch {
      // The answer can get lost after it was given.
      const whose = await whoseIsIt({
        credentialID: credential.id,
        orgID,
        teamID: owner.kind === "team" ? owner.id : null,
      });
      if (whose === "theirs") {
        await refresh();
        onGiven(credential, owner);
        return;
      }
      if (whose === null) {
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
    onGiven(credential, owner);
  }

  return { giveNewConnection: giveIfNew, ownListRead, offer };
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
  const why = `You already had ${it} connected as your own, so it stays yours. Sign in with another account for ${name}`;
  return {
    title: `${startSentence(name)} didn't get ${accountOf(credential)}`,
    description: `${why}.`,
    orGive: `${why}, or give this one.`,
  };
}

function couldBeTheirs(
  credential: CredentialsMetaResponse,
  owner: ConnectOwner,
) {
  const name = ownerInSentence(owner, "the");
  const why = `We couldn't check whether you already had ${accountOf(credential)} connected, so ${name} didn't get it. It is on your own list`;
  return {
    title: STILL_YOURS,
    description: `${why}.`,
    orGive: `${why}, and you can give it to ${name} from there.`,
  };
}
