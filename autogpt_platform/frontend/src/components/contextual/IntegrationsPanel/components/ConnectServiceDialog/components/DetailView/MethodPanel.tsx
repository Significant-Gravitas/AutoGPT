"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

import { Text } from "@/components/atoms/Text/Text";

import {
  AuthType,
  type AuthMethod,
  type ConnectableProvider,
} from "../../helpers";
import { ApiKeyConnectForm } from "./ApiKeyConnectForm";
import { DeviceAuthConnectButton } from "@/components/contextual/DeviceAuth/DeviceAuthConnectButton";
import { ChatGPTConnectExplainer } from "./ChatGPTConnectExplainer";
import { InlineHostScopedForm } from "../ConnectMethodView/InlineHostScopedForm";
import { InlineUserPasswordForm } from "../ConnectMethodView/InlineUserPasswordForm";
import { OAuthConnectButton } from "./OAuthConnectButton";
import { useIsForOthers } from "../../owner/ConnectOwner";
import { ConnectOwnerField } from "../../owner/ConnectOwnerField";
import { UnsupportedNotice } from "./UnsupportedNotice";

const TAB_LABEL: Record<AuthMethod, string> = {
  [AuthType.oauth2]: "OAuth",
  [AuthType.api_key]: "API key", // pragma: allowlist secret
  [AuthType.user_password]: "User / password", // pragma: allowlist secret
  [AuthType.host_scoped]: "Host",
  [AuthType.device_code]: "Device auth",
};

interface Props {
  method: AuthMethod;
  provider: ConnectableProvider;
  onSuccess: (credential?: CredentialsMetaResponse) => void;
}

export function MethodPanel({ method, provider, onSuccess }: Props) {
  const authProvider = getAuthProvider(provider, method);
  const isForOthers = useIsForOthers();
  if (method === AuthType.oauth2) {
    const isChatGPT = authProvider === "codex";
    // The server keeps this sign-in with the person's own account.
    if (isChatGPT && isForOthers)
      return (
        <div className="flex flex-col gap-3">
          <ConnectOwnerField isSignIn={false} />
          <Text variant="body" tone="secondary">
            A ChatGPT sign-in stays with the account that made it.
          </Text>
        </div>
      );
    return (
      <div className="flex flex-col gap-4">
        {isChatGPT && <ChatGPTConnectExplainer />}
        <OAuthConnectButton
          provider={authProvider}
          providerName={isChatGPT ? "ChatGPT" : provider.name}
          buttonLabel={isChatGPT ? "Sign in with ChatGPT" : undefined}
          termsNotice={isChatGPT ? "OpenAI" : undefined}
          onSuccess={onSuccess}
        />
      </div>
    );
  }
  if (method === AuthType.api_key) {
    return (
      <ApiKeyConnectForm
        provider={authProvider}
        providerName={provider.name}
        onSuccess={onSuccess}
      />
    );
  }
  if (method === AuthType.device_code) {
    return (
      <div className="flex flex-col gap-4">
        <ConnectOwnerField isSignIn />
        <DeviceAuthConnectButton
          provider={provider.id}
          providerName={provider.name}
          onSuccess={onSuccess}
        />
      </div>
    );
  }
  if (method === AuthType.host_scoped) {
    return (
      <InlineHostScopedForm provider={provider.id} onSuccess={onSuccess} />
    );
  }
  if (method === AuthType.user_password) {
    return (
      <InlineUserPasswordForm
        provider={provider.id}
        providerName={provider.name}
        onSuccess={onSuccess}
      />
    );
  }
  return (
    <UnsupportedNotice
      providerName={provider.name}
      detail={`${TAB_LABEL[method]} sign-in for ${provider.name} is not yet wired up in this dialog.`}
    />
  );
}

export function getAuthProvider(
  provider: ConnectableProvider,
  method: AuthMethod,
): string {
  return provider.authProviderByType?.[method] ?? provider.id;
}

export function getAuthMethodLabel(
  provider: ConnectableProvider,
  method: AuthMethod,
): string {
  if (
    method === AuthType.oauth2 &&
    getAuthProvider(provider, method) === "codex"
  ) {
    return "ChatGPT";
  }
  return TAB_LABEL[method];
}

export { TAB_LABEL };
