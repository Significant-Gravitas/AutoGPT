"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { teamInSentence } from "@/app/(platform)/teams/helpers";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { Button } from "@/components/atoms/Button/Button";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { whoCanUseIt } from "@/components/contextual/SharedConnections/helpers";
import { useGiveConnection } from "@/components/contextual/SharedConnections/useGiveConnection";
import { startSentence } from "@/components/molecules/TeamRow/helpers";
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
  onGiven?: (connection: SharedCredentialMeta, owner: ConnectOwner) => void;
}

const STILL_YOURS = "Connected, but it is still only yours";

/** For a form that can't say which connection it just made. */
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
    description: `${whoCanUseIt(owner)}${owner.kind === "team" ? " Choose which experts do." : ""}`,
    variant: "success",
  });
}

/** The second half of connecting for others: what was just connected is the
 *  person's own until it is given, for good. Only a connection made in this
 *  dialog is: one they had before stays theirs. */
export function useGiveNewConnection({ orgID, isOpen }: Args) {
  const give = useGiveConnection();
  const wasMadeHere = useMadeHere({ orgID, isOpen });

  async function giveIfNew(giving: Giving) {
    const { credential, owner } = giving;
    const isNew = await wasMadeHere(credential.id);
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
    const { credential, orgID, owner, onGiven } = giving;
    let connection: SharedCredentialMeta;
    try {
      connection = await give(credential, {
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
    (onGiven ?? sayGiven)(connection, owner);
  }

  return giveIfNew;
}

function accountOf(credential: CredentialsMetaResponse) {
  return namedAccount(credential) ?? serviceName(credential);
}

/** An MCP server's connection has its address for a title, not an account. */
function namedAccount({ username, title, provider }: CredentialsMetaResponse) {
  return username || (provider === "mcp" ? null : title) || null;
}

function wasTheirs(credential: CredentialsMetaResponse, owner: ConnectOwner) {
  const name = teamInSentence(owner.name, "the team");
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
  const name = teamInSentence(owner.name, "the team");
  return {
    title: STILL_YOURS,
    description: `We couldn't check whether you already had ${accountOf(credential)} connected, so ${name} didn't get it. It is on your own list.`,
  };
}
