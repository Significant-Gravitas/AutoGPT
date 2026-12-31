import { useCopilotTenantScope } from "../../CopilotTenantScopeContext";
import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import { useGetV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { useListExpertCredentials } from "@/services/experts/scoped-queries";
import { connectedIntegrationsFromCredentials } from "./helpers";

export function useConnectedIntegrations(expertId?: string | null) {
  const tenantScope = useCopilotTenantScope();
  const credentialsScope = useOrgConnectionScope(
    "credentials",
    tenantScope.organizationId,
  );
  const credentials = useGetV1ListCredentials({
    request: credentialsScope.request,
    query: {
      queryKey: credentialsScope.queryKey,
      enabled: credentialsScope.ready && !expertId,
      select: (response) => (response.status === 200 ? response.data : []),
    },
  });
  const grants = useListExpertCredentials(
    expertId ?? "",
    {
      request: credentialsScope.request,
      query: {
        enabled: Boolean(expertId),
        select: (response) => (response.status === 200 ? response.data : []),
      },
    },
    undefined,
    { organizationId: tenantScope.organizationId, teamId: tenantScope.teamId },
  );
  if (expertId) {
    if (grants.isError) return [];
    return connectedIntegrationsFromCredentials(
      (grants.data ?? []).map((credential) => ({
        id: credential.credential_id,
        provider: credential.provider,
        title: credential.title,
        username: null,
        service: credential.service,
        service_name: credential.service_name,
      })),
    );
  }
  return connectedIntegrationsFromCredentials(
    credentials.isError ? [] : (credentials.data ?? []),
  );
}
