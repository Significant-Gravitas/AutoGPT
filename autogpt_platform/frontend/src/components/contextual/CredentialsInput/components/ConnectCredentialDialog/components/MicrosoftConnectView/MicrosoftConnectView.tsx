"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Text } from "@/components/atoms/Text/Text";
import { MicrosoftConnectionPanel } from "@/components/contextual/MicrosoftConnection/MicrosoftConnectionPanel";
import { useMicrosoftBrowserSignIn } from "@/components/contextual/MicrosoftConnection/useMicrosoftBrowserSignIn";

interface Props {
  onDone: (credential?: CredentialsMetaResponse) => void;
}

export function MicrosoftConnectView({ onDone }: Props) {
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
      onDone={onDone}
    />
  );
}
