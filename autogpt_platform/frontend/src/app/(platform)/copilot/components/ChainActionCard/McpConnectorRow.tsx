"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { ProviderAvatar } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/ProviderAvatar";
import { MCPAuthSchemeField } from "@/components/contextual/MCPAuthSchemeField/MCPAuthSchemeField";
import {
  mcpAuthTokenHint,
  mcpAuthTokenLabel,
  mcpAuthTokenPlaceholder,
} from "@/components/contextual/MCPAuthSchemeField/helpers";
import { useMCPAuthScheme } from "@/components/contextual/MCPAuthSchemeField/useMCPAuthScheme";
import {
  prepareMCPAuthCredential,
  validateMCPAuthCredential,
} from "@/lib/mcp-auth";
import { isKey } from "@/lib/keyboard";
import { CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { useId, useState } from "react";
import type { McpConnectorRequest } from "./helpers";
import { Text } from "@/components/atoms/Text/Text";

function hostOf(serverUrl: string): string | null {
  try {
    return new URL(serverUrl).hostname;
  } catch {
    return null;
  }
}

/** MCP server row inside the connectors table. Visually mirrors
 *  ConnectorRow but connects through the MCP OAuth/token flow the hidden
 *  MCPSetupCard drives via the request callbacks. */
export function McpConnectorRow({ request }: { request: McpConnectorRequest }) {
  const hintId = useId();
  const errorId = useId();
  const [token, setToken] = useState("");
  const [validationError, setValidationError] = useState<string | null>(null);
  const {
    scheme: authScheme,
    selectScheme,
    detectSchemeFrom,
  } = useMCPAuthScheme(request.authScheme, token);
  const host = hostOf(request.serverUrl);
  // A catalogued server names its logo. Otherwise "mcp.notion.com" →
  // "notion" so existing /integrations/*.png icons resolve; unknown services
  // fall back to the avatar's initial.
  const iconId =
    request.iconId ??
    (host ?? request.service)
      .replace(/^mcp\./, "")
      .split(".")[0]
      .toLowerCase();
  const tokenFieldOpen = request.showManualToken && !request.connected;

  function submitCredential() {
    const message = validateMCPAuthCredential(token, authScheme);
    setValidationError(message);
    if (message) return;

    const credential = prepareMCPAuthCredential(token, authScheme);
    if (credential) request.onUseToken(credential);
  }

  return (
    <div className="flex flex-col">
      <div className="flex items-center gap-3 px-4 py-3">
        <span className="flex size-10 shrink-0 items-center justify-center overflow-hidden rounded-2xl border border-separator bg-surface p-1.5">
          <ProviderAvatar id={iconId} name={request.service} />
        </span>

        <div className="flex min-w-0 flex-1 flex-col">
          <Text
            variant="body"
            weight="medium"
            leading="5"
            as="span"
            tone="primary"
            className="truncate"
          >
            {request.service}
          </Text>
          {host && (
            <Text
              variant="body"
              leading="5"
              as="span"
              tone="muted"
              className="truncate"
            >
              {host}
            </Text>
          )}
        </div>

        {request.connected ? (
          <span className="flex shrink-0 items-center gap-1.5 text-body font-medium text-foreground-tertiary">
            <Icon icon={CheckmarkCircle02Icon} size={16} />
            Connected
          </span>
        ) : request.grantable ? (
          <Button
            variant="primary"
            size="small"
            className="shrink-0"
            disabled={request.granting || request.loading}
            onClick={request.onGrant}
          >
            {request.granting ? "Granting…" : "Grant access"}
          </Button>
        ) : request.tokenOnly ? (
          !tokenFieldOpen && (
            <Button
              variant="primary"
              size="small"
              className="shrink-0"
              disabled={request.loading}
              onClick={request.onConnect}
            >
              Add token
            </Button>
          )
        ) : (
          <Button
            variant="primary"
            size="small"
            className="shrink-0"
            disabled={request.loading}
            onClick={request.onConnect}
          >
            {request.loading ? "Connecting…" : "Connect"}
          </Button>
        )}
      </div>

      {request.error && !request.connected && (
        <div
          role="alert"
          className="mx-4 mb-3 rounded-xl border border-error/30 bg-error-surface px-3 py-2 text-body text-error-foreground"
        >
          {request.error}
        </div>
      )}

      {tokenFieldOpen && (
        <div className="mx-4 mb-3 grid gap-2">
          {request.setupInstructions && (
            <Text variant="small" leading="4" tone="muted">
              {request.setupInstructions}
            </Text>
          )}
          <MCPAuthSchemeField
            value={authScheme}
            onChange={selectScheme}
            disabled={request.loading}
            nameSuffix={request.service}
            className="grid gap-1"
            labelVariant="small"
            labelWeight="medium"
            labelTone="body"
            selectClassName="rounded-xl bg-surface-muted px-3 py-2 text-body text-foreground-emphasis ring-1 ring-separator"
          />
          <Text variant="small" leading="4" tone="muted" id={hintId}>
            {mcpAuthTokenHint(authScheme)}
          </Text>
          <div className="flex gap-2">
            <input
              type="password"
              aria-describedby={
                validationError ? `${hintId} ${errorId}` : hintId
              }
              aria-label={`${mcpAuthTokenLabel(authScheme)} for ${request.service}`}
              placeholder={mcpAuthTokenPlaceholder(authScheme)}
              value={token}
              onChange={(e) => {
                const nextToken = e.target.value;
                setToken(nextToken);
                detectSchemeFrom(nextToken);
                setValidationError(null);
              }}
              onKeyDown={(e) =>
                isKey(e, "Enter") &&
                !request.loading &&
                token.trim() &&
                submitCredential()
              }
              className="flex-1 rounded-2xl bg-surface-muted px-3 py-2 text-body text-foreground-emphasis ring-1 ring-separator transition-shadow placeholder:text-foreground-subtle focus:ring-border-strong focus:outline-none"
            />
            <Button
              variant="secondary"
              size="small"
              disabled={request.loading || !token.trim()}
              onClick={submitCredential}
            >
              Use Token
            </Button>
          </div>
          {validationError && (
            <p
              id={errorId}
              role="alert"
              aria-live="polite"
              className="text-caption text-error-foreground"
            >
              {validationError}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
