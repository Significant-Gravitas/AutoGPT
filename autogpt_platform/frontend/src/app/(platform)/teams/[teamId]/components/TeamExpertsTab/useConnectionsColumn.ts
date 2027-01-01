"use client";

import { useState } from "react";

import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
<<<<<<< HEAD
=======
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { gapsIn } from "@/components/contextual/SharedConnections/google-parts";
>>>>>>> feat/orgs-team-sign-in-scopes
import {
  accountLine,
  whatIsKept,
  whoUsesIt,
} from "@/components/contextual/SharedConnections/helpers";
import type { ConnectionOwner } from "@/components/contextual/SharedConnections/RemoveConnectionDialog";
import { useStoppedConnecting } from "@/components/contextual/SharedConnections/useStoppedConnecting";
import { useTeamConnections } from "@/components/contextual/SharedConnections/useTeamConnections";
import { useOrgTeamStore } from "@/services/org-team/store";

import { useTeamRights } from "../../../useTeamRights";

interface Args {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  experts: TeamExpert[];
  areExpertsKnown: boolean;
}

export function useConnectionsColumn({
  orgID,
  orgName,
  team,
  experts,
  areExpertsKnown,
}: Args) {
  const [isConnecting, setIsConnecting] = useState(false);
  const [removal, setRemoval] = useState<SharedCredentialMeta | null>(null);
  const [isRemovalOpen, setIsRemovalOpen] = useState(false);
  // A new key for each opening, so that a refusal isn't there the next time.
  const [removals, setRemovals] = useState(0);
  const connections = useTeamConnections({ orgID, teamID: team.id, experts });
  const { ofTeam, ofOrg, unknownUsers } = connections;
  const { canChange, isOrgAdmin } = useTeamRights(orgID);
  const { stopped } = useStoppedConnecting(orgID);
  const orgSize = useOrgTeamStore(
    (state) => state.orgs.find((org) => org.id === orgID)?.memberCount ?? null,
  );
  // General is everybody, so what is connected there is the organization's.
  const hasTeamList = !team.is_default || ofTeam.length > 0;
  const preset: ConnectOwner = team.is_default
    ? {
        kind: "organization",
        id: orgID,
        name: orgName,
        memberCount: orgSize,
      }
    : {
        kind: "team",
        id: team.id,
        name: team.name,
        memberCount: team.member_count,
      };

  // Of all the experts here, what no connection serves.
  const waiting = gapsIn(
    experts.flatMap(({ workflows }) => workflows),
    [...ofTeam, ...ofOrg],
  ).flatMap(({ workflows }) => workflows);

  function usersOf(connection: SharedCredentialMeta) {
    return areExpertsKnown ? connections.usersOf(connection) : null;
  }

  function detailOf(connection: SharedCredentialMeta, nobody: string | null) {
    const users = usersOf(connection);
    const isKnown = users && (users.length > 0 || unknownUsers.length === 0);
    const account = accountLine(connection, waiting);
    return isKnown && nobody
      ? `${account} · ${whoUsesIt(users, nobody)}`
      : account;
  }

  function ownerOf(connection: SharedCredentialMeta): ConnectionOwner {
    return connection.team_id
      ? { kind: "team", name: team.name, memberCount: team.member_count }
      : { kind: "organization", name: orgName, memberCount: orgSize };
  }

  function keptWithout(connection: SharedCredentialMeta) {
    const others = ({ id }: SharedCredentialMeta) => id !== connection.id;
    return whatIsKept({
      own: ofTeam.filter(others),
      shared: ofOrg.filter(others),
      orgName,
    });
  }

  return {
    ofTeam,
    ofOrg,
    hasTeamList,
    canConnect: canChange(team),
    canConnectOrg: isOrgAdmin,
    isLoading: connections.isLoading,
    isError: connections.isError,
    refetch: connections.refetch,
    stopped,
    preset,
    isConnecting,
    setIsConnecting,
    removal,
    isRemovalOpen,
    removalKey: removals,
    setRemoval: (connection: SharedCredentialMeta) => {
      setRemoval(connection);
      setRemovals((count) => count + 1);
      setIsRemovalOpen(true);
    },
    closeRemoval: () => setIsRemovalOpen(false),
    usersOf,
    unknownUsers,
    detailOf,
    ownerOf,
    keptWithout,
  };
}
