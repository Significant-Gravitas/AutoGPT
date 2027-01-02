import { useQuery } from "@tanstack/react-query";
import { usePinToConnectionsOrg } from "@/providers/agent-credentials/connections-org";
import { postV1VerifyMicrosoftConnectionCapabilities } from "@/app/api/__generated__/endpoints/integrations/integrations";

export function getMicrosoftAccessQueryKey(credentialID: string) {
  return ["microsoft-access", credentialID] as const;
}

export function useMicrosoftAccessCheck(credentialID?: string) {
  const pin = usePinToConnectionsOrg();
  return useQuery({
    queryKey: getMicrosoftAccessQueryKey(credentialID ?? ""),
    enabled: Boolean(credentialID),
    // A 400 is Microsoft refusing the grant; retrying only repeats it.
    retry: false,
    queryFn: async () => {
      const response = await postV1VerifyMicrosoftConnectionCapabilities(
        { credential_id: credentialID ?? "" },
        pin(),
      );
      return response.status === 200 ? response.data : null;
    },
  });
}
