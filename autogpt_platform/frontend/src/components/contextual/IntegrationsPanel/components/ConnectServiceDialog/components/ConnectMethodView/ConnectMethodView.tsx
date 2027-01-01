"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { AutoGPTLogo } from "@/components/atoms/AutoGPTLogo/AutoGPTLogo";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { DeviceAuthConnectButton } from "@/components/contextual/DeviceAuth/DeviceAuthConnectButton";
import { McpFirstPanel } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/McpFirstPanel";
import { ProviderAvatar } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/ProviderAvatar";
import type { ApiKeyConnectFormValues } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/schema";
import { UnsupportedNotice } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/UnsupportedNotice";
import {
  AuthType,
  getSignInFallbackLabel,
  type AuthMethod,
  type ConnectableProvider,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/helpers";
import type { UseFormReturn } from "react-hook-form";
import { OAuthServerField } from "@/components/contextual/OAuthServerField/OAuthServerField";
import type { OAuthServerState } from "@/components/contextual/OAuthServerField/useOAuthServer";
import { InlineApiKeyForm } from "./InlineApiKeyForm";
import { InlineHostScopedForm } from "./InlineHostScopedForm";
import { InlineUserPasswordForm } from "./InlineUserPasswordForm";
import {
  WorkflowConnectionView,
  type WorkflowConnectOptions,
} from "./WorkflowConnectionView";
import {
  GlobeIcon,
  Key01Icon,
  SecurityCheckIcon,
  SmartPhone01Icon,
  UserIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { AnimatePresence, domAnimation, LazyMotion, m } from "framer-motion";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  workflowConnect?: WorkflowConnectOptions;
  provider: ConnectableProvider;
  selectedMethod: AuthMethod | null;
  onSelectMethod: (method: AuthMethod | null) => void;
  apiKeyForm: UseFormReturn<ApiKeyConnectFormValues>;
  onApiKeySubmit: (values: ApiKeyConnectFormValues) => void;
  /** The host the requesting block will call, when one is in scope. */
  hostScopedHost?: string;
  /** The account server OAuth signs in on, for a provider that has one per
   *  account (Zendesk): its field opens in the OAuth card. Required, so no
   *  host can forget it: Continue only says what is missing through it. */
  oauthServer: OAuthServerState;
  /** A method that completes inside this view rather than through the
   *  panel footer's Continue: device auth, host-scoped, user/password. */
  onInlineConnectSuccess: (credential?: CredentialsMetaResponse) => void;
  /** Offers the vendor's own sign-in beside the block methods. The host
   *  owns which side shows, since the sign-in carries its own Back. */
  mcpSignIn?: {
    showNative: boolean;
    onShowNativeChange: (showNative: boolean) => void;
    onBack: () => void;
  };
}

export const METHOD_ORDER: AuthMethod[] = [
  AuthType.oauth2,
  AuthType.device_code,
  AuthType.api_key,
  AuthType.user_password,
  AuthType.host_scoped,
];

const METHOD_COPY: Record<
  AuthMethod,
  {
    label: string;
    description: string;
    icon: IconSvgElement;
    recommended?: boolean;
  }
> = {
  [AuthType.oauth2]: {
    label: "OAuth",
    description: "One-click secure access.",
    icon: SecurityCheckIcon,
    recommended: true,
  },
  [AuthType.api_key]: {
    label: "API Key",
    description: "Paste your token for a custom setup.",
    icon: Key01Icon,
  },
  [AuthType.user_password]: {
    label: "Username & password",
    description: "Sign in with account credentials.",
    icon: UserIcon,
  },
  [AuthType.host_scoped]: {
    label: "Website access",
    description: "Paste a key or headers used only for one website.",
    icon: GlobeIcon,
  },
  [AuthType.device_code]: {
    label: "Device auth",
    description: "Approve on your phone with a short code.",
    icon: SmartPhone01Icon,
  },
};

// The connect step behind a provider click: logo pair, "Connect AutoGPT
// to X", method radio cards. Form methods expand their inputs inline as
// an accordion; OAuth is driven by the panel footer's Continue.
export function ConnectMethodView({
  workflowConnect,
  provider,
  selectedMethod,
  onSelectMethod,
  apiKeyForm,
  onApiKeySubmit,
  hostScopedHost,
  oauthServer,
  onInlineConnectSuccess,
  mcpSignIn,
}: Props) {
  const methods = METHOD_ORDER.filter((method) =>
    provider.supportedAuthTypes.includes(method),
  );
  const offersMcp = Boolean(provider.mcpServer && mcpSignIn);
  const showMcp = offersMcp && !mcpSignIn?.showNative;

  function handleUseSignIn() {
    onSelectMethod(null);
    mcpSignIn?.onShowNativeChange(false);
  }

  if (workflowConnect)
    return (
      <WorkflowConnectionView
        provider={provider}
        options={workflowConnect}
        form={apiKeyForm}
        onApiKeySubmit={onApiKeySubmit}
        onConnected={onInlineConnectSuccess}
      />
    );

  return (
    // `m` + a local provider, so this renders both standalone and inside
    // the copilot tool chain's strict LazyMotion, which rejects `motion`.
    <LazyMotion features={domAnimation}>
      <div className="flex flex-col gap-5 pt-2">
        <div className="flex items-center justify-center gap-6">
          <span className="relative flex h-20 w-20 items-center justify-center rounded-full bg-surface shadow-lg ring-1 ring-separator">
            <AutoGPTLogo
              hideText
              className="absolute top-1/2 left-1/2 h-8 w-[4.4rem] -translate-x-[77%] -translate-y-1/2"
            />
          </span>
          <span aria-hidden className="grid grid-cols-3 gap-1.5">
            {Array.from({ length: 9 }, (_, dot) => (
              <span
                key={dot}
                className="h-1 w-1 rounded-full bg-accent-strong/30"
              />
            ))}
          </span>
          <span className="flex h-20 w-20 items-center justify-center rounded-full bg-surface shadow-lg ring-1 ring-separator">
            <ProviderAvatar
              id={provider.iconId ?? provider.id}
              name={provider.name}
            />
          </span>
        </div>

        <div className="flex flex-col gap-1.5 text-center">
          <Text variant="h3" tone="primary" className="!text-lead !leading-10">
            {showMcp
              ? `Connect ${provider.name}`
              : `Connect AutoGPT to ${provider.name}`}
          </Text>
          {showMcp ? null : (
            <Text variant="body" tone="muted">
              Choose how you&apos;d like to connect your {provider.name}{" "}
              account.
            </Text>
          )}
        </div>

        {showMcp && provider.mcpServer ? (
          <McpFirstPanel
            serviceName={provider.name}
            server={provider.mcpServer}
            nativeMethods={methods}
            onUseNative={() => mcpSignIn?.onShowNativeChange(true)}
            onSuccess={onInlineConnectSuccess}
            onBack={mcpSignIn?.onBack}
          />
        ) : (
          <div className="flex flex-col gap-4">
            <div className="flex flex-col gap-1 rounded-2xl bg-surface-hover p-1.5">
              {methods.map((method) => {
                const copy = METHOD_COPY[method];
                const isSelected = selectedMethod === method;
                const hasInlineForm =
                  method !== AuthType.oauth2 ||
                  Boolean(oauthServer.rule && oauthServer.isRequired);
                return (
                  <div
                    key={method}
                    className={
                      isSelected ? "rounded-xl bg-surface shadow-sm" : ""
                    }
                  >
                    <button
                      type="button"
                      onClick={() => onSelectMethod(method)}
                      className={
                        isSelected
                          ? "flex w-full items-center gap-3 rounded-xl p-3 text-left"
                          : "flex w-full items-center gap-3 rounded-xl p-3 text-left transition-colors hover:bg-surface/60"
                      }
                    >
                      <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-surface shadow-sm">
                        <Icon icon={copy.icon} size={22} tone="body" />
                      </span>
                      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                        <span className="flex items-center gap-2">
                          <Text
                            variant="body"
                            weight="semibold"
                            leading="5"
                            as="span"
                            tone="primary"
                          >
                            {copy.label}
                          </Text>
                          {copy.recommended && (
                            <span className="rounded-md bg-accent-surface px-1.5 py-0.5 text-tiny leading-inherit font-semibold tracking-wide text-accent-strong">
                              RECOMMENDED
                            </span>
                          )}
                        </span>
                        <Text
                          variant="small"
                          leading="4"
                          as="span"
                          tone="muted"
                        >
                          {copy.description}
                        </Text>
                      </span>
                      <span
                        aria-hidden
                        className={
                          isSelected
                            ? "flex h-5 w-5 shrink-0 items-center justify-center rounded-full border-2 border-brand"
                            : "h-5 w-5 shrink-0 rounded-full border-2 border-border-base"
                        }
                      >
                        {isSelected && (
                          <span className="h-2.5 w-2.5 rounded-full bg-brand" />
                        )}
                      </span>
                    </button>
                    {/* Form methods open in place: the card grows to reveal the
                      inputs, submit included — no separate step. */}
                    <AnimatePresence initial={false}>
                      {isSelected && hasInlineForm && (
                        <m.div
                          key="form"
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: "auto", opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{
                            duration: duration.base,
                            ease: ease.out,
                          }}
                          className="overflow-hidden"
                        >
                          <div className="px-3 pb-3">
                            {method === AuthType.oauth2 ? (
                              <OAuthServerField server={oauthServer} />
                            ) : method === AuthType.api_key ? (
                              <InlineApiKeyForm
                                form={apiKeyForm}
                                providerName={provider.name}
                                onSubmit={onApiKeySubmit}
                              />
                            ) : method === AuthType.device_code ? (
                              <DeviceAuthConnectButton
                                provider={provider.id}
                                providerName={provider.name}
                                onSuccess={onInlineConnectSuccess}
                              />
                            ) : method === AuthType.host_scoped ? (
                              <InlineHostScopedForm
                                provider={provider.id}
                                host={hostScopedHost}
                                onSuccess={onInlineConnectSuccess}
                              />
                            ) : method === AuthType.user_password ? (
                              <InlineUserPasswordForm
                                provider={provider.id}
                                providerName={provider.name}
                                onSuccess={onInlineConnectSuccess}
                              />
                            ) : (
                              <UnsupportedNotice providerName={provider.name} />
                            )}
                          </div>
                        </m.div>
                      )}
                    </AnimatePresence>
                  </div>
                );
              })}
            </div>
            {offersMcp ? (
              <Button variant="ghost" size="small" onClick={handleUseSignIn}>
                {getSignInFallbackLabel(provider)}
              </Button>
            ) : null}
          </div>
        )}
      </div>
    </LazyMotion>
  );
}
