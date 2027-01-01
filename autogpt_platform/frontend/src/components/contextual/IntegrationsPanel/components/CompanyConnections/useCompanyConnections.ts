"use client";

import { useState } from "react";

import {
  firstName,
  joinNames,
  personName,
} from "@/app/(platform)/teams/people";
import { useTeamRights } from "@/app/(platform)/teams/useTeamRights";
import { useGetV1ListSharedCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaces,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { okData } from "@/app/api/helpers";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { useStoppedConnecting } from "@/components/contextual/SharedConnections/useStoppedConnecting";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useTeamExperts } from "@/services/experts/useTeamExperts";
import type { Org } from "@/services/org-team/store";
import { useOrgWork } from "@/services/org-team/useOrgWork";

/** What the organization has connected, and the person's teams. */
export function useCompanyConnections({ id: orgID }: Org) {
  const [isConnecting, setIsConnecting] = useState(false);
  const [removal, setRemoval] = useState<SharedCredentialMeta | null>(null);
  const [isRemovalOpen, setIsRemovalOpen] = useState(false);
  // A new key for each opening, so that a refusal isn't there the next time.
  const [removals, setRemovals] = useState(0);
  const query = useGetV1ListSharedCredentials(undefined, {
    request: getTenantRequestInit(orgID, null),
    query: { select: okData },
  });
  const { isOrgAdmin } = useTeamRights(orgID);
  const { stopped } = useStoppedConnecting(orgID);
  const { offReason } = useOrgWork(orgID);
  const { data: members } = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });
  const { data: workspaces } = useGetV2ListWorkspaces(orgID, undefined, {
    query: { select: okData },
  });
  const teams = (workspaces ?? []).filter(
    (team) => team.is_member && !team.is_default,
  );
  // Their connections stand beside their experts, on each team's page.
  const { isClosed } = useTeamExperts(
    teams.length > 0 ? orgID : null,
    teams[0]?.id ?? null,
  );
  const managers = (members ?? [])
    .filter((member) => member.is_owner || member.is_admin)
    .sort((a, b) => Number(b.is_owner) - Number(a.is_owner));
  const connections = (query.data ?? [])
    .filter(({ owner_type }) => owner_type === "ORG")
    .sort((a, b) => serviceName(a).localeCompare(serviceName(b)));

  return {
    connections,
    isLoading: query.isLoading,
    isError: query.isError && !query.data,
    refetch: query.refetch,
    canConnect: isOrgAdmin,
    /** "Nadia, Elena and Jonas connect and remove these.", for somebody who
     *  can't. */
    whoConnects:
      managers.length === 0
        ? null
        : managers.length === 1
          ? `${personName(managers[0])} connects and removes these.`
          : `${joinNames(managers.map(firstName))} connect and remove these.`,
    teams: isClosed ? [] : teams,
    stopped,
    offReason,
    isConnecting,
    setIsConnecting,
    removal,
    isRemovalOpen,
    removalKey: removals,
    remove: (connection: SharedCredentialMeta) => {
      setRemoval(connection);
      setRemovals((count) => count + 1);
      setIsRemovalOpen(true);
    },
    closeRemoval: () => setIsRemovalOpen(false),
  };
}
