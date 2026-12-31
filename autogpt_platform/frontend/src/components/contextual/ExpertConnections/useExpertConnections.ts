"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  giveTeamExpertConnection,
  takeTeamExpertConnection,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import {
  sayGiven,
  whatItHas,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useGiveNewConnection";
import { refreshTeamExperts } from "@/components/contextual/SharedConnections/refreshConnections";
import { useStoppedConnecting } from "@/components/contextual/SharedConnections/useStoppedConnecting";
import { useTeamConnections } from "@/components/contextual/SharedConnections/useTeamConnections";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

import { neededProviders } from "./helpers";
import { useRoutineConnections } from "./useRoutineConnections";

interface Args {
  orgID: string;
  team: TeamResponse;
  expert: TeamExpert;
  canChoose: boolean;
}

export function useExpertConnections({ orgID, team, expert, canChoose }: Args) {
  const queryClient = useQueryClient();
  const request = getTenantRequestInit(orgID, null);
  const connections = useTeamConnections({
    orgID,
    teamID: team.id,
    experts: [expert],
  });
  // What was just switched, until the server's own answer shows it.
  const [switched, setSwitched] = useState<Record<string, boolean>>({});
  const [failure, setFailure] = useState<string | null>(null);
  const [isConnecting, setIsConnecting] = useState(false);
  const [wantedProvider, setWantedProvider] = useState<string | null>(null);
  const { stopped, stoppedSwitching } = useStoppedConnecting(orgID);
  const { hasRoutines, routinesOf, lost, beforeTakingAway } =
    useRoutineConnections({
      expert,
      canChoose,
    });
  const all = [...connections.ofTeam, ...connections.ofOrg];

  async function change(connectionID: string, isOn: boolean) {
    await (isOn
      ? giveTeamExpertConnection(
          orgID,
          team.id,
          expert.id,
          { credential_id: connectionID },
          request,
        )
      : takeTeamExpertConnection(
          orgID,
          team.id,
          expert.id,
          connectionID,
          request,
        ));
    await refreshTeamExperts(queryClient);
  }

  function noteFailure(error: unknown) {
    // A plan that is missing or has ended: the server says whom to ask.
    const why =
      error instanceof ApiError && error.status === 402
        ? error.message
        : "Please try again.";
    setFailure(`Couldn't change what ${expert.name} uses. ${why}`);
  }

  async function handleSwitch(connection: SharedCredentialMeta, isOn: boolean) {
    const noteLost = isOn ? null : beforeTakingAway(connection);
    setFailure(null);
    setSwitched((before) => ({ ...before, [connection.id]: isOn }));
    try {
      await change(connection.id, isOn);
      noteLost?.();
    } catch (error) {
      noteFailure(error);
    }
    setSwitched(({ [connection.id]: _, ...rest }) => rest);
  }

  // Connected from here, so it is for this expert too.
  async function handleConnected(
    credential: CredentialsMetaResponse,
    owner: ConnectOwner,
  ) {
    const isWithinReach =
      owner.kind === "organization" ||
      (owner.kind === "team" && owner.id === team.id);
    if (!isWithinReach) {
      sayGiven(credential, owner);
      return;
    }
    try {
      await change(credential.id, true);
      toast({
        title: whatItHas(credential, owner),
        description: `${expert.name} can use it.`,
        variant: "success",
      });
    } catch (error) {
      sayGiven(credential, owner);
      noteFailure(error);
    }
  }

  function isUsedByID(connectionID: string) {
    const connection = all.find(({ id }) => id === connectionID);
    if (!connection) return false;
    return (
      switched[connectionID] ??
      (connections.usersOf(connection)?.length ?? 0) > 0
    );
  }

  return {
    ofTeam: connections.ofTeam,
    ofOrg: connections.ofOrg,
    isLoading: connections.isLoading || connections.areUsersLoading,
    isError: connections.isError || connections.areUsersUnknown,
    retry: connections.refetch,
    missing: neededProviders(expert).filter(
      (provider) => !all.some((connection) => connection.provider === provider),
    ),
    needs: (connection: SharedCredentialMeta) =>
      neededProviders(expert).includes(connection.provider),
    isUsed: ({ id }: SharedCredentialMeta) => isUsedByID(id),
    isUsedByID,
    isSwitching: (connection: SharedCredentialMeta) =>
      connection.id in switched,
    handleSwitch,
    failure,
    hasRoutines,
    routinesOf,
    lost,
    stopped,
    stoppedSwitching,
    isConnecting,
    setIsConnecting,
    wantedProvider,
    connect: (provider: string | null) => {
      setWantedProvider(provider);
      setIsConnecting(true);
    },
    handleConnected,
  };
}
