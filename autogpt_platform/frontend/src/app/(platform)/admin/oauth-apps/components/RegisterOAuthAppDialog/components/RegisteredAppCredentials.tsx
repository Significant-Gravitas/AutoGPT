"use client";

import type { RegisteredOAuthApp } from "@/app/api/__generated__/models/registeredOAuthApp";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { CopyableValue } from "./CopyableValue";

interface Props {
  app: RegisteredOAuthApp;
  onClose: () => void;
}

export function RegisteredAppCredentials({ app, onClose }: Props) {
  return (
    <div className="flex flex-col gap-4 px-1">
      <CopyableValue label="Client ID" value={app.client_id} />
      {app.client_secret ? (
        <>
          <Text variant="body" tone="body">
            Copy the client secret now and keep it somewhere safe. It won&apos;t
            be shown again: if it&apos;s lost, delete the app and register it
            again. This closes only with Done.
          </Text>
          <CopyableValue
            label="Client secret"
            value={app.client_secret}
            secret
          />
        </>
      ) : (
        <Text variant="body" tone="body">
          This is a public client, so it has no secret. It signs in with PKCE.
        </Text>
      )}
      <Button variant="primary" size="large" onClick={onClose}>
        Done
      </Button>
    </div>
  );
}
