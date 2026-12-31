"use client";

import { useState } from "react";

import { teamInSentence } from "@/app/(platform)/teams/helpers";
import { firstName } from "@/app/(platform)/teams/people";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { okData } from "@/app/api/helpers";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { useConnectOwners } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useConnectOwners";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { useGiveConnection } from "../useGiveConnection";
import { useStoppedConnecting } from "../useStoppedConnecting";
import { accountName, whoWill, type OwnConnection } from "./helpers";

interface Args {
  orgID: string;
  connection: OwnConnection;
  preset: ConnectOwner | null;
  expertName?: string;
  onClose: () => void;
  onGiven: (connection: SharedCredentialMeta, owner: ConnectOwner) => void;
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
  const [failure, setFailure] = useState<string | null>(null);
  const give = useGiveConnection();
  const stopped = useStoppedConnecting({ orgID, orgName: owners.orgName });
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
    try {
      const given = await give(connection, {
        orgID,
        teamID: isTeam ? owner.id : null,
      });
      onClose();
      onGiven(given, owner);
    } catch (error) {
      setFailure(whyNot(error, owner));
    }
    setIsGiving(false);
  }

  // The server's words, in `shared_credential_access.py`.
  function whyNot(error: unknown, { name, kind }: ConnectOwner) {
    const status = error instanceof ApiError ? error.status : null;
    const detail = error instanceof ApiError ? error.message : "";
    if (status === 409) return "A trigger uses it. Remove the trigger first.";
    if (detail.includes("stays with the account"))
      return "Stays with the account that made it.";
    if (detail.includes("holds at most"))
      return kind === "team"
        ? `${name} holds 100 connections, the most a team can have. Remove one first.`
        : `${name} holds 100 connections, the most it can have. Remove one first.`;
    if (status === 403 && kind === "team")
      return `You're no longer a team admin of ${name}. It is still yours.`;
    return `Couldn't give ${accountName(connection)} to ${name}. It is still yours. Please try again.`;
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
    stopped,
    isGiving,
    failure,
    handleGive,
  };
}
