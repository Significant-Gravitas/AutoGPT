import { useState } from "react";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { MicrosoftSignIn } from "@/components/contextual/MicrosoftConnection/components/MicrosoftSignIn";
import {
  getMicrosoftSetupReason,
  MICROSOFT_PROVIDER,
  type MicrosoftSetupReason,
} from "@/lib/microsoft-setup";

import { useOAuthConnect } from "./useOAuthConnect";

interface Props {
  browserAvailable: boolean;
  onSuccess: (credential?: CredentialsMetaResponse) => void;
}

/** Signing in to Microsoft for a team or the organization. The accounts the
 *  person has connected for themselves aren't offered here. */
export function MicrosoftForOthers({ browserAvailable, onSuccess }: Props) {
  const [recovery, setRecovery] = useState<MicrosoftSetupReason | null>(null);
  const oauth = useOAuthConnect({
    provider: MICROSOFT_PROVIDER,
    onSuccess,
    onError: handleError,
  });

  function handleError(error: unknown) {
    setRecovery(getMicrosoftSetupReason(error) ?? "sign_in_failed");
  }

  function signIn() {
    setRecovery(null);
    void oauth.connect();
  }

  return (
    <MicrosoftSignIn
      browserAvailable={browserAvailable}
      loading={false}
      pending={oauth.isPending}
      recovery={recovery}
      onSignIn={signIn}
      onDeviceConnected={onSuccess}
      onDeviceError={handleError}
    />
  );
}
