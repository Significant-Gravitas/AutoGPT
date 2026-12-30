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
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import {
  sayGiven,
  whatItHas,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useGiveNewConnection";
import { refreshConnections } from "@/components/contextual/SharedConnections/refreshConnections";
import {
  whyItStays,
  type OwnConnection,
} from "@/components/contextual/SharedConnections/GiveConnection/helpers";
import { useOwnConnections } from "@/components/contextual/SharedConnections/GiveConnection/useOwnConnections";
import {
  usePlanEnded,
  useStoppedConnecting,
} from "@/components/contextual/SharedConnections/useStoppedConnecting";
import { useTeamConnections } from "@/components/contextual/SharedConnections/useTeamConnections";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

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
  const [failure, setFailure] = useState<string | null>(null);
  const [step, setStep] = useState<"get" | "give" | "connect" | null>(null);
  const [wantedProvider, setWantedProvider] = useState<string | null>(null);
  const [own, setOwn] = useState<OwnConnection | null>(null);
  const givable = useOwnConnections(orgID).filter(
    (connection) => !whyItStays(connection),
  );
  const ofProvider = (provider: string | null) =>
    givable.filter((connection) => connection.provider === provider);
  const stopped = useStoppedConnecting({ orgID, orgName });
  const planEnded = usePlanEnded({ orgID, orgName });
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

  function noteFailure(error: unknown) {
    // A plan that is missing or has ended: the server says whom to ask.
    const why =
      error instanceof ApiError && error.status === 402
        ? error.message
        : "Please try again.";
    setFailure(`Couldn't change what ${expert.name} uses. ${why}`);
  }

  async function handleSwitch(connection: SharedCredentialMeta, isOn: boolean) {
    setFailure(null);
    setSwitched((before) => ({ ...before, [connection.id]: isOn }));
    try {
      await change(connection.id, isOn);
    } catch (error) {
      noteFailure(error);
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
    } catch (error) {
      sayGiven(connection, owner);
      noteFailure(error);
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
    failure,
    stopped,
    planEnded,
    step,
    setStep,
    wantedProvider,
    connect: (provider: string | null) => {
      setWantedProvider(provider);
      setStep(ofProvider(provider).length > 0 ? "get" : "connect");
    },
    mine: ofProvider(wantedProvider),
    own,
    giveOwn: (connection: OwnConnection) => {
      setOwn(connection);
      setStep("give");
    },
    handleConnected,
  };
}
