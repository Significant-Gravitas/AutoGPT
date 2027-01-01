"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";

import { teamInSentence } from "@/app/(platform)/teams/helpers";
import { firstName } from "@/app/(platform)/teams/people";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { okData } from "@/app/api/helpers";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { useConnectOwners } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useConnectOwners";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { useGiveConnection } from "../useGiveConnection";
import { useStoppedConnecting } from "../useStoppedConnecting";
import { whoseIsIt } from "../whose-is-it";
import { accountName } from "./helpers";
import { forgetLostGive, lostGive, rememberLostGive } from "./lost-gives";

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
  isOpen: boolean;
  onClose: () => void;
  onGiven: (connection: CredentialsMetaResponse, owner: ConnectOwner) => void;
}

export function useGiveConnectionDialog({
  orgID,
  connection,
  preset,
  expertName,
  isOpen,
  onClose,
  onGiven,
}: Args) {
  const { user } = useAuth();
  const owners = useConnectOwners(orgID);
  const queryClient = useQueryClient();
  const [before] = useState(() => lostGive(queryClient, connection.id));
  const [owner, setOwner] = useState(before?.owner ?? preset);
  const [isAsking, setIsAsking] = useState(owner === null);
  const [isGiving, setIsGiving] = useState(false);
  const [failure, setFailure] = useState<Failure | null>(
    before && { words: before.words, isLost: true },
  );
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
  const people = isTeam
    ? (members
        ?.filter((member) => member.user_id !== user?.id)
        .map(firstName) ?? null)
    : null;

  // What became of an earlier one may be known by now.
  useEffect(
    function lookAgain() {
      if (!isOpen || !before) return;
      let isLeft = false;
      void whoseIsIt(placeOf(before.owner)).then(async (whose) => {
        if (isLeft || !whose) return;
        forgetLostGive(queryClient, connection.id);
        if (whose === "own") return setFailure(null);
        await refresh();
        if (isLeft) return;
        onClose();
        onGiven(connection, before.owner);
      });
      return () => {
        isLeft = true;
      };
    },
    [isOpen],
  );

  function placeOf(receiver: ConnectOwner) {
    return {
      credentialID: connection.id,
      orgID,
      teamID: receiver.kind === "team" ? receiver.id : null,
    };
  }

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
      const whose = await whoseIsIt(placeOf(receiver));
      if (whose === "own")
        return {
          words: `Couldn't give ${account} to ${receiver.name}. It is still yours. Please try again.`,
        };
      if (whose === "theirs") {
        await refresh();
        return null;
      }
      const words = `We couldn't check whether ${receiver.name} got ${account}. Load this page again to see whose it is.`;
      rememberLostGive(queryClient, connection.id, { owner: receiver, words });
      return { words, isLost: true };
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
    if (status === 403)
      return `You're no longer ${kind === "team" ? "a team admin" : "an owner or admin"} of ${name}. It is still yours.`;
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
    /** By first name, without the person. Null while they aren't known. */
    people,
    /** Once the plan has stopped, no expert is given anything new. */
    expertName: stopped === null ? expertName : undefined,
    /** The server refuses a new sign-in then, and lets a connection be given. */
    canSignInInstead: stopped === null,
    isGiving,
    failure: failure?.words,
    isLost: failure?.isLost ?? false,
    handleGive,
  };
}
