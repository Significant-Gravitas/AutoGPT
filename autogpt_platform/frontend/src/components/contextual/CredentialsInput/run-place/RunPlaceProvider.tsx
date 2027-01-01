"use client";

import { createContext, useContext, useMemo, type ReactNode } from "react";

import { useGetV1ListSharedCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { useGetV2GetWorkspaceDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { GraphTriggerInfo } from "@/app/api/__generated__/models/graphTriggerInfo";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import { useCompany } from "@/services/org-team/useCompany";

import { withShared, type RunPlace } from "./helpers";

const RunPlaceContext = createContext<RunPlace | null>(null);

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
 *  picker inside, next to the person's own. */
export function RunPlaceProvider(props: Props) {
  const company = useCompany();
  const outer = useRunPlace();
  if (!company || props.organizationID !== company.id || outer)
    return props.children;
  return <CompanyRunPlace {...props} />;
}

function CompanyRunPlace({ teamID, trigger, children }: Props) {
  const company = useCompany();
  const own = useContext(CredentialsProvidersContext);
  const orgID = company?.id ?? "";
  const {
    data: shared,
    isLoading,
    isError,
  } = useGetV1ListSharedCredentials(teamID ? { team_id: teamID } : undefined, {
    request: getTenantRequestInit(orgID, null),
    query: { select: okData, enabled: company !== null },
  });
  const { data: team } = useGetV2GetWorkspaceDetails(orgID, teamID ?? "", {
    query: { select: okData, enabled: company !== null && !!teamID },
  });

  const ownOnly = trigger?.credentials_input_name ? trigger.provider : null;

  // Kept the same between renders: the pickers fill themselves whenever it
  // changes. Null while the shared ones are on their way, so that a run's
  // team connection isn't taken for a deleted one.
  const providers = useMemo(
    () => (own && !isLoading ? withShared(own, shared ?? null, ownOnly) : null),
    [own, shared, isLoading, ownOnly],
  );
  if (!company) return children;

  return (
    <RunPlaceContext.Provider
      value={{
        orgID,
        orgName: company.name,
        orgAvatarUrl: company.avatarUrl,
        team:
          team && !team.is_default ? { id: team.id, name: team.name } : null,
        isUnread: isError && !shared,
        ownOnly,
      }}
    >
      <CredentialsProvidersContext.Provider value={providers}>
        {children}
      </CredentialsProvidersContext.Provider>
    </RunPlaceContext.Provider>
  );
}
