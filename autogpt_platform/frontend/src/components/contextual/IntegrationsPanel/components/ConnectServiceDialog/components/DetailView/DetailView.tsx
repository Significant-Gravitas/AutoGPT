"use client";
import { motion, useReducedMotion } from "framer-motion";
import { useState } from "react";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import {
  AuthType,
  ConnectableProvider,
  getSignInFallbackLabel,
  opensOnNativeMethods,
  type AuthMethod,
} from "../../helpers";
import { useConnectOwner, useIsForOthers } from "../../owner/ConnectOwner";
import { ConnectOwnerField } from "../../owner/ConnectOwnerField";
import { McpConnectPanel } from "./McpConnectPanel";
import { McpFirstPanel } from "./McpFirstPanel";
import { MicrosoftForOthers } from "./MicrosoftForOthers";
import { getAuthMethodLabel, MethodPanel } from "./MethodPanel";
import { ProviderAvatar } from "./ProviderAvatar";
import { UnsupportedNotice } from "./UnsupportedNotice";
import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { MicrosoftConnectionPanel } from "@/components/contextual/MicrosoftConnection/MicrosoftConnectionPanel";
import { MICROSOFT_PROVIDER } from "@/lib/microsoft-setup";
import { duration, ease } from "@/components/styles/motion";

const MCP_PROVIDER_ID = "mcp";

interface Props {
  provider: ConnectableProvider;
  onBack: () => void;
  onSuccess: (credential?: CredentialsMetaResponse) => void;
  preferMcp?: boolean;
}

const TAB_PRIORITY: AuthMethod[] = [
  AuthType.oauth2,
  AuthType.device_code,
  AuthType.api_key,
  AuthType.user_password,
  AuthType.host_scoped,
];

// Per-provider last-selected tab. Lives in module scope so it survives dialog
// close/reopen during the same session without surviving a hard refresh.
const lastTabByProvider = new Map<string, AuthMethod>();

// Standard product-UI ease-out — keep transitions under Emil's 300ms ceiling.
const PANEL_TRANSITION = { duration: duration.base, ease: ease.out };

export function DetailView({
  provider,
  onBack,
  onSuccess,
  preferMcp = false,
}: Props) {
  const description = provider.description;
  const reduceMotion = useReducedMotion();
  const isForOthers = useIsForOthers();
  // Another form in its place would hide what is being connected.
  const isSettled = useConnectOwner()?.isSettled ?? false;
  const hasBrowserSignIn = provider.supportedAuthTypes.includes(
    AuthType.oauth2,
  );
  const tabs = TAB_PRIORITY.filter((method) =>
    provider.supportedAuthTypes.includes(method),
  );

  const remembered = lastTabByProvider.get(provider.id);
  const defaultTab =
    remembered && tabs.includes(remembered) ? remembered : tabs[0];
  const [showNative, setShowNative] = useState(
    opensOnNativeMethods(preferMcp, tabs.length),
  );

  return (
    <div className="flex flex-col gap-5 pl-1">
      <div className="flex items-center gap-3 pl-1">
        <Button
          variant="icon"
          size="icon"
          onClick={onBack}
          disabled={isSettled}
          aria-label="Back to services"
          className="size-9 shrink-0"
          withTooltip={false}
        >
          <Icon icon={ArrowLeft02Icon} size={18} />
        </Button>
        <ProviderAvatar
          id={provider.iconId ?? provider.id}
          name={provider.name}
        />
        <div className="flex min-w-0 flex-col gap-1">
          <Text variant="h4" as="h2">
            {provider.name}
          </Text>
          {description ? (
            <Text variant="small" tone="muted">
              {description}
            </Text>
          ) : null}
        </div>
      </div>

      {provider.id === MICROSOFT_PROVIDER ? (
        <>
          <ConnectOwnerField isSignIn />
          {isForOthers ? (
            <MicrosoftForOthers
              browserAvailable={hasBrowserSignIn}
              onSuccess={onSuccess}
            />
          ) : (
            <MicrosoftConnectionPanel
              browserAvailable={hasBrowserSignIn}
              onDone={onSuccess}
            />
          )}
        </>
      ) : provider.mcpServer && !showNative ? (
        <McpFirstPanel
          serviceName={provider.name}
          server={provider.mcpServer}
          nativeMethods={tabs}
          onUseNative={() => setShowNative(true)}
          onSuccess={onSuccess}
        />
      ) : provider.id === MCP_PROVIDER_ID ? (
        <McpConnectPanel onSuccess={onSuccess} />
      ) : tabs.length === 0 ? (
        <UnsupportedNotice providerName={provider.name} />
      ) : (
        <div className="flex flex-col gap-4">
          {tabs.length === 1 ? (
            <MethodPanel
              method={tabs[0]}
              provider={provider}
              onSuccess={onSuccess}
            />
          ) : (
            <TabsLine
              defaultValue={defaultTab}
              onValueChange={(value) => {
                const next = value as AuthMethod;
                if (tabs.includes(next))
                  lastTabByProvider.set(provider.id, next);
              }}
            >
              <TabsLineList>
                {tabs.map((method) => (
                  <TabsLineTrigger
                    key={method}
                    value={method}
                    disabled={isSettled}
                  >
                    {getAuthMethodLabel(provider, method)}
                  </TabsLineTrigger>
                ))}
              </TabsLineList>
              {tabs.map((method) => (
                <TabsLineContent key={method} value={method}>
                  <motion.div
                    initial={
                      reduceMotion
                        ? { opacity: 0 }
                        : { opacity: 0, x: 6, filter: "blur(2px)" }
                    }
                    animate={{ opacity: 1, x: 0, filter: "blur(0px)" }}
                    transition={PANEL_TRANSITION}
                  >
                    <MethodPanel
                      method={method}
                      provider={provider}
                      onSuccess={onSuccess}
                    />
                  </motion.div>
                </TabsLineContent>
              ))}
            </TabsLine>
          )}
          {provider.mcpServer ? (
            <Button
              variant="ghost"
              size="small"
              disabled={isSettled}
              onClick={() => setShowNative(false)}
            >
              {getSignInFallbackLabel(provider)}
            </Button>
          ) : null}
        </div>
      )}
    </div>
  );
}
