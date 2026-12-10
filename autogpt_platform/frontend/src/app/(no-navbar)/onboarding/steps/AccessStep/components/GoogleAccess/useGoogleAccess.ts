import { useState } from "react";
import { useGetV1ListCredentialsByProvider } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { useOAuthConnect } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useOAuthConnect";
import {
  GOOGLE_ACCESS_SCOPES,
  GOOGLE_PROVIDER,
  type GoogleService,
  missingServices,
  pickGoogleCredential,
} from "@/lib/google-access";

export function useGoogleAccess() {
  const saved = useGetV1ListCredentialsByProvider(GOOGLE_PROVIDER);
  const allCredentials = saved.data?.status === 200 ? saved.data.data : [];
  const credentials = allCredentials.filter((item) => item.type === "oauth2");
  const [selectedID, setSelectedID] = useState("");
  const credential =
    credentials.find((item) => item.id === selectedID) ??
    pickGoogleCredential(credentials);

  const oauth = useOAuthConnect({
    provider: GOOGLE_PROVIDER,
    scopes: GOOGLE_ACCESS_SCOPES,
    onSuccess: handleConnected,
  });

  async function handleConnected(value?: CredentialsMetaResponse) {
    await saved.refetch();
    if (value?.type === "oauth2") {
      setSelectedID(value.id);
    }
  }

  function connect() {
    void oauth.connect();
  }

  // Services left unticked on Google's consent screen are asked for again,
  // added to the same account.
  function allow(services: readonly GoogleService[]) {
    if (!credential || services.length === 0) return;
    void oauth.connectWith({
      scopes: services.flatMap((service) => service.scopes),
      credentialID: credential.id,
    });
  }

  return {
    isLoading: saved.isLoading,
    // Not the same as "not connected": connecting again from there could add
    // a second connection for the same account.
    lookupFailed: saved.isError,
    lookupError: saved.error,
    retry: () => void saved.refetch(),
    credentials,
    credential,
    missing: credential ? missingServices(credential) : [],
    isPending: oauth.isPending,
    select: setSelectedID,
    connect,
    allow,
  };
}
