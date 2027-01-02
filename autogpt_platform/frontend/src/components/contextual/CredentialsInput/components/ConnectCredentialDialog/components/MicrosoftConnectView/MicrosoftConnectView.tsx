"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Text } from "@/components/atoms/Text/Text";
import { MicrosoftConnectionPanel } from "@/components/contextual/MicrosoftConnection/MicrosoftConnectionPanel";
import { useMicrosoftBrowserSignIn } from "@/components/contextual/MicrosoftConnection/useMicrosoftBrowserSignIn";
import { MICROSOFT_BASE_SCOPES } from "@/lib/microsoft-setup";

interface Props {
  requiredScopes?: string[];
  credentialID?: string;
  addingNew?: boolean;
  onDone: (credential?: CredentialsMetaResponse) => void;
}

export function MicrosoftConnectView({
  requiredScopes = [],
  credentialID,
  addingNew,
  onDone,
}: Props) {
  const { browserAvailable, isLoading } = useMicrosoftBrowserSignIn();

  if (isLoading)
    return (
      <Text variant="body" role="status" tone="muted">
        Loading…
      </Text>
    );

  return (
    <MicrosoftConnectionPanel
      browserAvailable={browserAvailable}
      scopes={Array.from(
        new Set([...MICROSOFT_BASE_SCOPES, ...requiredScopes]),
      )}
      requiredScopes={requiredScopes}
      credentialID={credentialID}
      addingNew={addingNew}
      onDone={onDone}
    />
  );
}
