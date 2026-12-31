"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  getListTeamExpertConnectionsQueryKey,
  giveTeamExpertConnection,
  listTeamExpertConnections,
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

const CANT_TELL =
  "We couldn't check whether that was saved. Load this page again to see.";

function wasRefused(error: unknown) {
  return error instanceof ApiError && error.status >= 400 && error.status < 500;
}

type UsedList = Awaited<ReturnType<typeof listTeamExpertConnections>>;

function without(list: UsedList, connectionID: string): UsedList {
  if (list.status !== 200) return list;
  const connections = list.data.connections.filter(
    ({ id }) => id !== connectionID,
  );
  return { ...list, data: { ...list.data, connections } };
}

interface Args {
  orgID: string;
  team: TeamResponse;
  expert: TeamExpert;
  canChoose: boolean;
}

export function useExpertConnections({ orgID, team, expert, canChoose }: Args) {
  const queryClient = useQueryClient();
  const request = getTenantRequestInit(orgID, null);
  // What is known to be saved is kept, also when reading it again fails.
  const usedKey = getListTeamExpertConnectionsQueryKey(
    orgID,
    team.id,
    expert.id,
  );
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
  const { mayHaveRoutines, routinesOf, lost, beforeTakingAway } =
    useRoutineConnections({
      expert,
      canChoose,
    });
  const all = [...connections.ofTeam, ...connections.ofOrg];

  async function change(connectionID: string, isOn: boolean) {
    if (isOn) {
      const list = await giveTeamExpertConnection(
        orgID,
        team.id,
        expert.id,
        { credential_id: connectionID },
        request,
      );
      queryClient.setQueryData(usedKey, list);
    } else {
      await takeTeamExpertConnection(
        orgID,
        team.id,
        expert.id,
        connectionID,
        request,
      );
      queryClient.setQueryData<UsedList>(
        usedKey,
        (list) => list && without(list, connectionID),
      );
    }
    void refreshTeamExperts(queryClient);
  }

  // The server may have done it although its answer got lost. Null when that
  // can't be read either.
  async function readIsOn(connectionID: string) {
    try {
      const response = await listTeamExpertConnections(
        orgID,
        team.id,
        expert.id,
        request,
      );
      queryClient.setQueryData(usedKey, response);
      void refreshTeamExperts(queryClient);
      return response.status === 200
        ? response.data.connections.some(({ id }) => id === connectionID)
        : null;
    } catch {
      return null;
    }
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
      const isOnNow = wasRefused(error) ? !isOn : await readIsOn(connection.id);
      if (isOnNow === isOn) noteLost?.();
      else if (isOnNow === null) setFailure(CANT_TELL);
      else noteFailure(error);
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
    setFailure(null);
    try {
      await change(credential.id, true);
    } catch (error) {
      const isOnNow = wasRefused(error) ? false : await readIsOn(credential.id);
      if (!isOnNow) {
        sayGiven(credential, owner);
        if (isOnNow === null) setFailure(CANT_TELL);
        else noteFailure(error);
        return;
      }
    }
    toast({
      title: whatItHas(credential, owner),
      description: `${expert.name} can use it.`,
      variant: "success",
    });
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
    mayHaveRoutines,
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
