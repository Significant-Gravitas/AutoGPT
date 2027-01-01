import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import {
  useGrantExpertCredentials,
  useRevokeExpertCredential,
} from "@/services/experts/scoped-mutations";
import { useListExpertCredentials } from "@/services/experts/scoped-queries";
import { useGetV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { okData } from "@/app/api/helpers";
import { filterSystemCredentials } from "@/components/contextual/CredentialsInput/helpers";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { invalidateExpertGrantQueries } from "@/services/experts/invalidate-experts";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

export function useExpertIntegrationsSection(expertId: string) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const [isConnecting, setIsConnecting] = useState(false);
  const [isUsingExisting, setIsUsingExisting] = useState(false);
  // Whether the dialog we just closed actually created something. Closing
  // without a credential means the user backed out, and the picker they came
  // from should come back rather than the click going nowhere.

  const grantedQuery = useListExpertCredentials(expertId, {
    query: { select: (response) => okData(response) ?? [] },
  });
  // System credentials (platform LLM keys) are filtered out because they are
  // never granted and never revocable — offering them would suggest otherwise.
  const credentialsScope = useOrgConnectionScope("credentials");
  const connectedQuery = useGetV1ListCredentials({
    request: credentialsScope.request,
    query: {
      queryKey: credentialsScope.queryKey,
      enabled: credentialsScope.ready,
      select: (response) =>
        response.status === 200 ? filterSystemCredentials(response.data) : [],
    },
  });

  const granted = grantedQuery.data ?? [];
  const grantedIds = new Set(granted.map((g) => g.credential_id));
  const grantable = (connectedQuery.data ?? []).filter(
    (credential) => !grantedIds.has(credential.id),
  );

  // The expert and the roster carry the provider logos, so they go stale too.
  function invalidate() {
    invalidateExpertGrantQueries(queryClient, expertId);
  }

  const { mutate: grant, isPending: isGranting } = useGrantExpertCredentials({
    mutation: {
      onSuccess: invalidate,
      onError: () =>
        toast({ title: "Could not add integration", variant: "destructive" }),
    },
  });

  const { mutate: revoke, isPending: isRevoking } = useRevokeExpertCredential({
    mutation: {
      onSuccess: invalidate,
      onError: () =>
        toast({
          title: "Could not remove integration",
          variant: "destructive",
        }),
    },
  });

  function openUseExisting() {
    setIsUsingExisting(true);
  }

  function closeUseExisting() {
    setIsUsingExisting(false);
  }

  function openConnect() {
    setIsConnecting(true);
  }

  // The dialog names the credential it created, so a credential the user
  // happens to add elsewhere while it is open is never swept in.
  function connectCredential(credential: CredentialsMetaResponse) {
    grant({ expertId, data: { credential_ids: [credential.id] } });
  }

  function grantExistingCredential(credentialId: string) {
    grant({ expertId, data: { credential_ids: [credentialId] } });
  }

  function closeConnect() {
    setIsConnecting(false);
  }

  function removeIntegration(credentialId: string) {
    revoke({ expertId, credentialId });
  }

  async function refetch() {
    await Promise.all([grantedQuery.refetch(), connectedQuery.refetch()]);
  }

  return {
    granted,
    grantable,
    // Both queries are reported separately: a failed connected-credentials read
    // must not claim the expert has no access, and a failed granted read must
    // not claim there is nothing left to add. Collapsing either into an empty
    // array would render a confident lie.
    isLoading: grantedQuery.isLoading,
    isError: grantedQuery.isError,
    isGrantableLoading: connectedQuery.isLoading,
    isGrantableError: connectedQuery.isError,
    refetch,
    isConnecting,
    isUsingExisting,
    openUseExisting,
    closeUseExisting,
    openConnect,
    closeConnect,
    connectCredential,
    grantExistingCredential,
    removeIntegration,
    isGranting,
    isRevoking,
  };
}
