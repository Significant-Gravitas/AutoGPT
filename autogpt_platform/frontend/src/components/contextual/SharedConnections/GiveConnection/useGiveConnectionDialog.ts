"use client";

import { useState } from "react";

import { teamInSentence } from "@/app/(platform)/teams/helpers";
import { firstName } from "@/app/(platform)/teams/people";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { okData } from "@/app/api/helpers";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { useConnectOwners } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useConnectOwners";
import { isOnOwnList } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useMadeHere";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { useGiveConnection } from "../useGiveConnection";
import { useStoppedConnecting } from "../useStoppedConnecting";
import { accountName, whoWill } from "./helpers";

interface Failure {
  words: string;
  /** It may be the team's by now, so there is no second try. */
  isLost?: boolean;
}

interface Args {
  orgID: string;
  connection: CredentialsMetaResponse;
  preset: ConnectOwner | null;
  expertName?: string;
  onClose: () => void;
  onGiven: (connection: CredentialsMetaResponse, owner: ConnectOwner) => void;
}

export function useGiveConnectionDialog({
  orgID,
  connection,
  preset,
  expertName,
  onClose,
  onGiven,
}: Args) {
  const { user } = useAuth();
  const owners = useConnectOwners(orgID);
  const [owner, setOwner] = useState(preset);
  const [isAsking, setIsAsking] = useState(preset === null);
  const [isGiving, setIsGiving] = useState(false);
  const [failure, setFailure] = useState<Failure | null>(null);
  const { give, refresh } = useGiveConnection();
  const { stopped } = useStoppedConnecting(orgID);
  const isTeam = owner?.kind === "team";
  const { data: members } = useGetV2ListWorkspaceMembers(
    orgID,
    owner?.id ?? "",
    { query: { select: okData, enabled: isTeam } },
  );
  const name = owner
    ? isTeam
      ? teamInSentence(owner.name, "the team")
      : owner.name
    : "";
  const others = isTeam
    ? members
        ?.filter((member) => member.user_id !== user?.id)
        .map(firstName)
        .concat(expertName ?? [])
    : null;

  async function handleGive() {
    if (!owner) return;
    setFailure(null);
    setIsGiving(true);
    const failed = await tryToGive(owner);
    setIsGiving(false);
    setFailure(failed);
    if (failed) return;
    onClose();
    onGiven(connection, owner);
  }

  async function tryToGive(receiver: ConnectOwner): Promise<Failure | null> {
    try {
      await give(connection, {
        orgID,
        teamID: receiver.kind === "team" ? receiver.id : null,
      });
      return null;
    } catch (error) {
      const refusal = whyRefused(error, receiver);
      if (refusal) return { words: refusal };
      const account = accountName(connection);
      // The answer can get lost after it was given.
      const isStillTheirs = await isOnOwnList(connection.id, orgID);
      if (isStillTheirs)
        return {
          words: `Couldn't give ${account} to ${receiver.name}. It is still yours. Please try again.`,
        };
      const isGone = error instanceof ApiError && error.status === 404;
      if (isStillTheirs === null || isGone)
        return {
          words: `We couldn't check whether ${receiver.name} got ${account}. Load this page again to see whose it is.`,
          isLost: true,
        };
      await refresh();
      return null;
    }
  }

  // The server's words, in `shared_credential_access.py`.
  function whyRefused(error: unknown, { name, kind }: ConnectOwner) {
    const status = error instanceof ApiError ? error.status : null;
    const detail = error instanceof ApiError ? error.message : "";
    // No plan: the server says why, and whom to ask.
    if (status === 402) return detail;
    if (status === 409) return "A trigger uses it. Remove the trigger first.";
    if (detail.includes("stays with the account"))
      return "Stays with the account that made it.";
    if (detail.includes("holds at most"))
      return kind === "team"
        ? `${name} holds 100 connections, the most a team can have. Remove one first.`
        : `${name} holds 100 connections, the most it can have. Remove one first.`;
    if (status === 403 && kind === "team")
      return `You're no longer a team admin of ${name}. It is still yours.`;
    return null;
  }

  return {
    ...owners,
    hasNobody: !owners.org && owners.teams.length + owners.others.length === 0,
    email: user?.email,
    owner,
    choose: (next: ConnectOwner) => {
      setOwner(next);
      setIsAsking(false);
      setFailure(null);
    },
    isAsking,
    askAgain: () => setIsAsking(true),
    name,
    who: owner
      ? whoWill({
          others: others ?? null,
          memberCount: owner.memberCount ?? 0,
          name,
        })
      : "",
    /** The server refuses a new sign-in then, and lets a connection be given. */
    canSignInInstead: stopped === null,
    isGiving,
    failure: failure?.words,
    isLost: failure?.isLost ?? false,
    handleGive,
  };
}
