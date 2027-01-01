"use client";

import { useEffect, useRef, useState } from "react";

import { firstName } from "@/app/(platform)/teams/people";
import { useTeamRights } from "@/app/(platform)/teams/useTeamRights";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import {
  sayGiven,
  whatItHas,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/useGiveNewConnection";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import {
  gapsIn,
  lackingFor,
  namePartsInSentence,
  wouldServe,
} from "@/components/contextual/SharedConnections/google-parts";
import { useStoppedConnecting } from "@/components/contextual/SharedConnections/useStoppedConnecting";
import { whyItStays } from "@/components/contextual/SharedConnections/GiveConnection/helpers";
import { useOwnConnections } from "@/components/contextual/SharedConnections/GiveConnection/useOwnConnections";
import { useTeamConnections } from "@/components/contextual/SharedConnections/useTeamConnections";
import { toast } from "@/components/molecules/Toast/use-toast";
import { GOOGLE_PROVIDER } from "@/lib/google-access";

import { neededProviders } from "./helpers";
import { useRoutineConnections } from "./useRoutineConnections";
import { useSwitches } from "./useSwitches";

interface Args {
  orgID: string;
  team: TeamResponse;
  expert: TeamExpert;
  canChoose: boolean;
  isShown: boolean;
}

export function useExpertConnections({
  orgID,
  team,
  expert,
  canChoose,
  isShown,
}: Args) {
  const connections = useTeamConnections({
    orgID,
    teamID: team.id,
    experts: [expert],
  });
  const { change, switchedTo, failures } = useSwitches({
    orgID,
    expert,
    isShown,
  });
  const [step, setStep] = useState<"get" | "give" | "connect" | null>(null);
  const [wantedProvider, setWantedProvider] = useState<string | null>(null);
  const [own, setOwn] = useState<CredentialsMetaResponse | null>(null);
  // A new key for each opening, so that a refusal isn't there the next time.
  const [openings, setOpenings] = useState(0);
  const givable = useOwnConnections(orgID).filter(
    (connection) => !whyItStays(connection),
  );
  const ofProvider = (provider: string | null) =>
    givable.filter((connection) => connection.provider === provider);
  const { stopped, stoppedGetting, stoppedSwitching } =
    useStoppedConnecting(orgID);
  const { mayHaveRoutines, routinesOf, lost, beforeTakingAway } =
    useRoutineConnections({
      expert,
      canChoose,
    });
  const canConnect = useTeamRights(orgID).canChange(team);
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData, enabled: !canConnect },
  });
  const all = [...connections.ofTeam, ...connections.ofOrg];
  const needed = neededProviders(expert);
  const used = all.filter(({ id }) => isUsedByID(id));
  // Connecting takes a while, and the switches can be pressed meanwhile.
  const usedNow = useRef(used);
  useEffect(() => {
    usedNow.current = used;
  });
  // What none of the ones it uses allows.
  const lacking = gapsIn(expert.workflows, used);

  async function handleSwitch(connection: SharedCredentialMeta, isOn: boolean) {
    const noteLost = isOn ? null : beforeTakingAway(connection);
    const isSaved = await change({
      connectionID: connection.id,
      service: serviceName(connection),
      isOn,
    });
    if (isSaved) noteLost?.();
  }

  // Connected from here, so it is for this expert too.
  async function handleConnected(
    credential: CredentialsMetaResponse,
    owner: ConnectOwner,
  ) {
    const isWithinReach =
      owner.kind === "organization" ||
      (owner.kind === "team" && owner.id === team.id);
    const isUsed =
      isWithinReach &&
      stoppedSwitching === null &&
      (await change({
        connectionID: credential.id,
        service: serviceName(credential),
        isOn: true,
      }));
    if (!isUsed) {
      sayGiven(credential, owner);
      return;
    }
    const without =
      credential.provider === GOOGLE_PROVIDER
        ? lackingFor(
            credential,
            gapsIn(expert.workflows, [
              ...usedNow.current.filter(({ id }) => id !== credential.id),
              credential,
            ]),
          )
        : [];
    if (without.length > 0) {
      const names = namePartsInSentence(without);
      toast({
        title: `${owner.name} has ${serviceName(credential)}, without ${names}`,
        description: `${expert.name} still needs ${without.length > 1 ? "them" : names}.`,
        variant: "info",
      });
      return;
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
      switchedTo(connectionID) ??
      (connections.usersOf(connection)?.length ?? 0) > 0
    );
  }

  return {
    ofTeam: connections.ofTeam,
    ofOrg: connections.ofOrg,
    isLoading: connections.isLoading || connections.areUsersLoading,
    isError: connections.isError || connections.areUsersUnknown,
    retry: connections.refetch,
    canConnect,
    adminNames: (members ?? [])
      .filter((member) => member.is_admin)
      .map(firstName),
    missing: needed.filter(
      (provider) => !all.some((connection) => connection.provider === provider),
    ),
    /** What its workflows wait for: no connection to Google here allows all
     *  that one of them needs. */
    gaps: gapsIn(expert.workflows, all),
    needs: (connection: SharedCredentialMeta) =>
      needed.includes(connection.provider) || wouldServe(connection, lacking),
    isUsed: ({ id }: SharedCredentialMeta) => isUsedByID(id),
    isUsedByID,
    isSwitching: ({ id }: SharedCredentialMeta) => switchedTo(id) !== undefined,
    handleSwitch,
    failures,
    mayHaveRoutines,
    routinesOf,
    lost,
    /** Giving one's own still works once the plan has stopped. */
    stoppedFor: (provider: string | null) =>
      ofProvider(provider).length > 0 ? null : stopped,
    stoppedGetting,
    stoppedSwitching,
    step,
    setStep,
    wantedProvider,
    connect: (provider: string | null) => {
      setWantedProvider(provider);
      setStep(ofProvider(provider).length > 0 ? "get" : "connect");
    },
    mine: ofProvider(wantedProvider),
    own,
    openings,
    giveOwn: (connection: CredentialsMetaResponse) => {
      setOwn(connection);
      setOpenings((count) => count + 1);
      setStep("give");
    },
    handleConnected,
  };
}
