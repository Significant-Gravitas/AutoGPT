"use client";

import { createContext, useContext, useMemo, type ReactNode } from "react";

import { useGetV1ListSharedCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { useGetV2GetWorkspaceDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { GraphTriggerInfo } from "@/app/api/__generated__/models/graphTriggerInfo";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import {
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { useOrgTeamStore } from "@/services/org-team/store";

import { withShared, withoutShared, type RunPlace } from "./helpers";

const RunPlaceContext = createContext<RunPlace | null>(null);

// The person's own, without the others'. Undefined outside of any place, and
// null while they are on their way.
const OwnConnectionsContext = createContext<
  CredentialsProvidersContextType | null | undefined
>(undefined);

/** Null for work on one's own, where every connection is one's own. */
export function useRunPlace() {
  return useContext(RunPlaceContext);
}

interface Props {
  organizationID: string | null | undefined;
  teamID: string | null | undefined;
  /** How its trigger is set up, for a workflow that has one. */
  trigger?: GraphTriggerInfo | null;
  children: ReactNode;
}

/** Offers the connections of the workflow's team and organization to every
 *  picker inside, next to the person's own. What it stands around stays as it
 *  is when the workflow or the organization is known later. */
export function RunPlaceProvider({
  organizationID,
  teamID,
  trigger,
  children,
}: Props) {
  // The workflow's own, which needn't be the one that is open: a link names it.
  const org = useOrgTeamStore(({ orgs }) =>
    orgs.find(({ id }) => id === organizationID),
  );
  const outer = useRunPlace();
  const own = useContext(CredentialsProvidersContext);
  const outerOwn = useContext(OwnConnectionsContext);
  // One inside another has nothing to add.
  const company = !outer && org && !org.isPersonal ? org : null;
  const orgID = company?.id ?? "";
  const {
    data: shared,
    isLoading,
    failureCount,
    errorUpdateCount,
    refetch,
  } = useGetV1ListSharedCredentials(teamID ? { team_id: teamID } : undefined, {
    request: getTenantRequestInit(orgID, null),
    query: { select: okData, enabled: company !== null },
  });
  const { data: details, ...team } = useGetV2GetWorkspaceDetails(
    orgID,
    teamID ?? "",
    {
      query: { select: okData, enabled: company !== null && !!teamID },
    },
  );

  // From the first failure on; it is tried again meanwhile, and later.
  const isUnread = !shared && failureCount + errorUpdateCount > 0;
  const isAwaited =
    (isLoading && !isUnread) || (team.isLoading && team.failureCount === 0);
  const ownOnly = trigger?.credentials_input_name ? trigger.provider : null;

  // Kept the same between renders: the pickers fill themselves whenever it
  // changes. Null while the shared ones are on their way, so that a run's
  // team connection isn't taken for a deleted one.
  const isHere = company !== null;
  const isUnknown = !outer && !!organizationID && !org;
  const providers = useMemo(() => {
    if (!own) return own;
    // Whose the workflow is isn't known: what isn't listed may be a team's.
    if (isUnknown) return withShared(own, null, null);
    if (!isHere) return own;
    return isAwaited ? null : withShared(own, shared ?? null, ownOnly);
  }, [own, isHere, isUnknown, shared, isAwaited, ownOnly]);

  const place = company && {
    orgID,
    orgName: company.name,
    orgAvatarUrl: company.avatarUrl,
    team:
      teamID && !details?.is_default
        ? { id: teamID, name: details?.name ?? null }
        : null,
    isUnread,
    ownOnly,
    readSharedAgain: async () => {
      const { data, isError } = await refetch();
      return isError ? null : (data ?? null);
    },
  };

  return (
    <RunPlaceContext.Provider value={outer ?? place}>
      <OwnConnectionsContext.Provider
        value={outerOwn === undefined ? own : outerOwn}
      >
        <CredentialsProvidersContext.Provider value={providers}>
          {children}
        </CredentialsProvidersContext.Provider>
      </OwnConnectionsContext.Provider>
    </RunPlaceContext.Provider>
  );
}

/** Around what the server does with the person's own connection only: inside,
 *  there are no others and no place a run is in, and nothing waits for them.
 *  A `RunPlaceProvider` in there would bring them back. */
export function OwnConnectionsOnly({ children }: { children: ReactNode }) {
  const all = useContext(CredentialsProvidersContext);
  const own = useContext(OwnConnectionsContext);
  return (
    <RunPlaceContext.Provider value={null}>
      <CredentialsProvidersContext.Provider
        value={own === undefined ? all : own}
      >
        {children}
      </CredentialsProvidersContext.Provider>
    </RunPlaceContext.Provider>
  );
}

/** Around what the server does with the person's own connection only: inside,
 *  there are no others. */
export function OwnConnectionsOnly({ children }: { children: ReactNode }) {
  const providers = useContext(CredentialsProvidersContext);
  const own = useMemo(() => providers && withoutShared(providers), [providers]);
  return (
    <RunPlaceContext.Provider value={null}>
      <CredentialsProvidersContext.Provider value={own}>
        {children}
      </CredentialsProvidersContext.Provider>
    </RunPlaceContext.Provider>
  );
}
