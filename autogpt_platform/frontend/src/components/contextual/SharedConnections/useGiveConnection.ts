"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useContext } from "react";

import { postV1GiveCredentialToTeam } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";

import { refreshConnections } from "./refreshConnections";

interface Receiver {
  orgID: string;
  // Null for the whole organization.
  teamID: string | null;
}

/** Gives one of the person's own connections to a team or the organization.
 *  Only after they were told that others will act as them. */
export function useGiveConnection() {
  const queryClient = useQueryClient();
  const credentialsActions = useContext(CredentialsActionsContext);

  // It isn't the person's any more, also where they pick one for a step.
  async function refresh() {
    credentialsActions?.reload();
    await refreshConnections(queryClient);
  }

  async function give(
    credential: Pick<CredentialsMetaResponse, "id">,
    { orgID, teamID }: Receiver,
  ) {
    const response = await postV1GiveCredentialToTeam(
      credential.id,
      { team_id: teamID, confirm_sign_in: true },
      getTenantRequestInit(orgID, null),
    );
    if (response.status !== 200 || !response.data.given)
      throw new Error("It wasn't given");
    await refresh();
  }

  return { give, refresh };
}
