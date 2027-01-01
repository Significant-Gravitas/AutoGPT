import { useGetV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { okData } from "@/app/api/helpers";
import { filterSystemCredentials } from "@/components/contextual/CredentialsInput/helpers";
import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";

/** The person's own connections in the organization, as the server sends
 *  them. None without an organization. */
export function useOwnConnections(orgID: string | null) {
  const scope = useOrgConnectionScope("credentials", orgID);
  const { data } = useGetV1ListCredentials({
    request: scope.request,
    query: {
      queryKey: scope.queryKey,
      enabled: scope.ready && orgID !== null,
      select: okData,
    },
  });
  return filterSystemCredentials(data ?? []);
}
