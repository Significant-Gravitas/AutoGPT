"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  giveTeamExpertConnection,
  takeTeamExpertConnection,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import {
  sayGiven,
  whatItHas,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useGiveNewConnection";
import { refreshConnections } from "@/components/contextual/SharedConnections/refreshConnections";
import { useStoppedConnecting } from "@/components/contextual/SharedConnections/useStoppedConnecting";
import { useTeamConnections } from "@/components/contextual/SharedConnections/useTeamConnections";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import { neededProviders } from "./helpers";

interface Args {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  expert: TeamExpert;
}

export function useExpertConnections({ orgID, orgName, team, expert }: Args) {
  const queryClient = useQueryClient();
  const request = getTenantRequestInit(orgID, null);
  const connections = useTeamConnections({
    orgID,
    teamID: team.id,
    experts: [expert],
  });
  // What was just switched, until the server's own answer shows it.
  const [switched, setSwitched] = useState<Record<string, boolean>>({});
  const [isConnecting, setIsConnecting] = useState(false);
  const [wantedProvider, setWantedProvider] = useState<string | null>(null);
  const stopped = useStoppedConnecting({ orgID, orgName });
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
    await refreshConnections(queryClient);
  }

  function sayFailed() {
    toast({
      title: `Couldn't change what ${expert.name} uses`,
      description: "Please try again.",
      variant: "destructive",
    });
  }

  async function handleSwitch(connection: SharedCredentialMeta, isOn: boolean) {
    const service = serviceName(connection);
    const keeper = connection.team_id ? team.name : orgName;
    setSwitched((before) => ({ ...before, [connection.id]: isOn }));
    try {
      await change(connection.id, isOn);
      toast({
        title: isOn
          ? `${expert.name} can use ${service}`
          : `${expert.name} no longer uses ${service}`,
        description: isOn
          ? `${keeper} keeps it either way.`
          : `${keeper} keeps it.`,
        variant: "success",
      });
    } catch {
      sayFailed();
    }
    setSwitched(({ [connection.id]: _, ...rest }) => rest);
  }

  // Connected from here, so it is for this expert too.
  async function handleConnected(
    connection: SharedCredentialMeta,
    owner: ConnectOwner,
  ) {
    const isWithinReach =
      owner.kind === "organization" ||
      (owner.kind === "team" && owner.id === team.id);
    if (!isWithinReach) {
      sayGiven(connection, owner);
      return;
    }
    try {
      await change(connection.id, true);
      toast({
        title: whatItHas(connection, owner),
        description: `${expert.name} can use it.`,
        variant: "success",
      });
    } catch {
      sayGiven(connection, owner);
      sayFailed();
    }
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
    isUsed: (connection: SharedCredentialMeta) =>
      switched[connection.id] ??
      (connections.usersOf(connection)?.length ?? 0) > 0,
    isSwitching: (connection: SharedCredentialMeta) =>
      connection.id in switched,
    handleSwitch,
    stopped,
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
