import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  getGetV1ListCredentialsByProviderQueryKey,
  useGetV1ListCredentialsByProvider,
} from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { useOAuthConnect } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useOAuthConnect";
import {
  useConnectionsPlace,
  usePinToConnectionsOrg,
} from "@/providers/agent-credentials/connections-org";
import {
  getMicrosoftSetupReason,
  MICROSOFT_PROVIDER,
  type MicrosoftSetupReason,
} from "@/lib/microsoft-setup";
import {
  getMicrosoftAccessQueryKey,
  useMicrosoftAccessCheck,
} from "./useMicrosoftAccessCheck";
import { allowsAll, pendingScopes } from "./helpers";

interface Args {
  /** What a first sign-in asks for. Omit for the basics. */
  scopes?: string[];
  /** What the connection must allow before it can be used. */
  requiredScopes?: string[];
  /** The account to start on. */
  credentialID?: string;
  /** Start by signing in to another account. */
  addingNew?: boolean;
}

export function useMicrosoftConnection({
  scopes,
  requiredScopes = [],
  credentialID = "",
  addingNew = false,
}: Args) {
  const queryClient = useQueryClient();
  const place = useConnectionsPlace();
  const pin = usePinToConnectionsOrg();
  const saved = useGetV1ListCredentialsByProvider(
    MICROSOFT_PROVIDER,
    place && {
      request: pin(),
      query: {
        queryKey: [
          ...getGetV1ListCredentialsByProviderQueryKey(MICROSOFT_PROVIDER),
          place.organizationId,
        ],
      },
    },
  );
  const credentials = saved.data?.status === 200 ? saved.data.data : [];
  const [selectedID, setSelectedID] = useState(credentialID);
  const [recovery, setRecovery] = useState<MicrosoftSetupReason | null>(null);
  const [adding, setAdding] = useState(addingNew);
  const credential =
    credentials.find((item) => item.id === selectedID) ??
    credentials.find((item) => allowsAll(item, requiredScopes)) ??
    credentials[0];
  const access = useMicrosoftAccessCheck(credential?.id);
  // A failed check leaves the last answer cached, which no longer holds.
  const check = access.isError ? undefined : (access.data ?? undefined);
  // Microsoft refusing the connection (an expired or revoked grant) comes back
  // with its reason; anything else is worth checking again.
  const checkFailure = access.error
    ? getMicrosoftSetupReason(access.error)
    : null;

  const oauth = useOAuthConnect({
    provider: MICROSOFT_PROVIDER,
    scopes,
    onSuccess: handleConnected,
    onError: handleError,
  });

  function handleError(error: unknown) {
    setRecovery(getMicrosoftSetupReason(error) ?? "sign_in_failed");
  }

  async function handleConnected(value?: CredentialsMetaResponse) {
    setRecovery(null);
    setAdding(false);
    await saved.refetch();
    if (!value) return;
    setSelectedID(value.id);
    await queryClient.invalidateQueries({
      queryKey: getMicrosoftAccessQueryKey(value.id),
    });
  }

  // A new attempt starts clean: the last one's error no longer applies.
  function signIn() {
    setRecovery(null);
    void oauth.connect();
  }

  // Aimed at the account on screen, so signing in to a different one is refused
  // instead of leaving this one broken.
  function reconnect() {
    if (!credential) return;
    setRecovery(null);
    void oauth.connectWith({ credentialID: credential.id });
  }

  // Without browser sign-in, another account connects with a code from the
  // same view as the first one.
  function addAccount() {
    setRecovery(null);
    setAdding(true);
  }

  function cancelAddAccount() {
    setRecovery(null);
    setAdding(false);
  }

  function allow(requested: string[]) {
    if (!credential || requested.length === 0) return;
    setRecovery(null);
    void oauth.connectWith({ scopes: requested, credentialID: credential.id });
  }

  // The services' statuses are the answer now; the last error no longer is.
  function recheck() {
    setRecovery(null);
    void access.refetch();
  }

  return {
    credentials,
    credential,
    isMissingScopes: !credential || !allowsAll(credential, requiredScopes),
    check,
    isChecked: access.isSuccess && !access.isFetching && Boolean(check),
    checking: access.isFetching,
    checkFailure,
    isLoading: saved.isLoading,
    pending: pendingScopes(check),
    recovery,
    adding,
    oauth,
    signIn,
    reconnect,
    addAccount,
    cancelAddAccount,
    allow,
    recheck,
    select: setSelectedID,
    handleConnected,
    handleError,
  };
}
