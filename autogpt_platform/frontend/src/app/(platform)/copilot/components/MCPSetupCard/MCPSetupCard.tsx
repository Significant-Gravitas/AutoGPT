"use client";

import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import { useListExpertCredentials } from "@/services/experts/scoped-queries";
import { useGetV1ListCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import {
  postV2DiscoverAvailableToolsOnAnMcpServer,
  postV2StoreABearerTokenForAnMcpServer,
} from "@/app/api/__generated__/endpoints/mcp/mcp";
import { okData } from "@/app/api/helpers";
import type { SetupRequirementsResponse } from "@/app/api/__generated__/models/setupRequirementsResponse";
import { Button } from "@/components/atoms/Button/Button";
import { MCPAuthSchemeField } from "@/components/contextual/MCPAuthSchemeField/MCPAuthSchemeField";
import {
  mcpAuthTokenHint,
  mcpAuthTokenLabel,
  mcpAuthTokenPlaceholder,
} from "@/components/contextual/MCPAuthSchemeField/helpers";
import { useMCPAuthScheme } from "@/components/contextual/MCPAuthSchemeField/useMCPAuthScheme";
import { isKey } from "@/lib/keyboard";
import {
  detectMCPAuthScheme,
  prepareMCPAuthCredential,
  validateMCPAuthCredential,
  type MCPAuthScheme,
} from "@/lib/mcp-auth";
import { getErrorMessage } from "@/lib/mcp-errors";
import {
  clearSignInFailure,
  showHandedOverFailure,
  showSignInFailure,
} from "@/lib/sign-in-failure";
import { normalizeMcpUrl } from "@/lib/mcp-url";
import { connectMCPOAuth } from "@/lib/mcp-oauth";
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import { useReadConnectionsAgain } from "@/providers/agent-credentials/useReadConnectionsAgain";
import { grantToExpert } from "@/services/experts/grant-to-expert";
import { useQueryClient } from "@tanstack/react-query";
import { useContext, useEffect, useId, useRef, useState } from "react";
import { useCopilotChatActions } from "../CopilotChatActionsProvider/useCopilotChatActions";
import { ContentMessage } from "../ToolAccordion/AccordionContent";
import { ChainActionsContext } from "../ToolChain/chainActions";
import { CredentialRejectionNotice } from "../CredentialRejectionNotice/CredentialRejectionNotice";
import { coerceExpertGrant } from "../SetupRequirementsCard/helpers";
import { useCopilotTenantScope } from "../../CopilotTenantScopeContext";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  output: SetupRequirementsResponse;
  /**
   * Message sent to the chat after a successful connection.
   * Defaults to a generic "credentials connected, please retry" message.
   */
  retryInstruction?: string;
}

async function storeManualToken(
  serverUrl: string,
  token: string,
  request: RequestInit,
) {
  // Probe before storing so a rejected credential never shows as Connected.
  const probe = await postV2DiscoverAvailableToolsOnAnMcpServer(
    {
      server_url: serverUrl,
      auth_token: token,
    },
    request,
  );
  if (probe.status !== 200) {
    const probeDetail =
      probe.data && typeof probe.data === "object" && "detail" in probe.data
        ? probe.data.detail
        : null;
    throw new Error(
      typeof probeDetail === "string"
        ? probeDetail
        : "This server did not accept the credential.",
    );
  }

  const res = await postV2StoreABearerTokenForAnMcpServer(
    {
      server_url: serverUrl,
      token,
    },
    request,
  );
  if (!(res.status >= 200 && res.status < 300)) {
    const detail =
      res.data && typeof res.data === "object" && "detail" in res.data
        ? res.data.detail
        : null;
    throw new Error(
      typeof detail === "string" ? detail : "Failed to store token",
    );
  }
  return res.status === 200 ? res.data.id : undefined;
}

/**
 * Credential setup card for MCP servers — replaces the generic
 * SetupRequirementsCard (which uses the standard integration OAuth route)
 * with the MCP-specific OAuth flow (`/api/v2/mcp/oauth/*`).
 *
 * OAuth flow: initiate login → popup → exchange code for tokens.
 * Fallback: if the server doesn't support MCP OAuth (400), prompts the user
 * to provide an API credential manually. A catalogued server that takes only
 * a token skips the sign-in and asks for the token straight away.
 */
export function MCPSetupCard({ output, retryInstruction }: Props) {
  const { onSend } = useCopilotChatActions();
  const queryClient = useQueryClient();
  const allProviders = useContext(CredentialsProvidersContext);
  const readConnectionsAgain = useReadConnectionsAgain();
  const chainActions = useContext(ChainActionsContext);
  const actionId = useId();
  const manualTokenInputId = `${actionId}-manual-auth-token`;
  const manualTokenHintId = `${actionId}-manual-auth-hint`;

  // setup_info.agent_id is set to the server_url in the backend
  const serverUrl = output.setup_info.agent_id;
  // agent_name is computed by the backend as the display name for the service
  const service = output.setup_info.agent_name;
  const rejection = output.rejection ?? null;
  const catalog = output.mcp_catalog ?? null;
  // A token or password but no sign-in. A server that needs no credential
  // at all is not one of them.
  const tokenOnly = Boolean(
    catalog &&
    !catalog.auth_methods.includes("oauth") &&
    catalog.auth_methods.some((m) => m === "bearer" || m === "basic"),
  );
  const setupInstructions = tokenOnly
    ? (catalog?.setup_instructions ?? null)
    : null;
  const catalogScheme: MCPAuthScheme =
    tokenOnly &&
    catalog?.auth_methods.includes("basic") &&
    !catalog.auth_methods.includes("bearer")
      ? "basic"
      : "bearer";
  const expertGrant = Object.values(
    output.setup_info.user_readiness?.missing_credentials ?? {},
  )
    .map((entry) =>
      coerceExpertGrant((entry as { expert_grant?: unknown }).expert_grant),
    )
    .find(Boolean);

  // Initial connection state comes from the backend.  When the model
  // calls `run_mcp_tool` with `surface_connect_card=true`, the response's
  // `has_all_credentials` reflects whether the user already has a stored
  // credential for this server — so we render "Connected — Reconnect"
  // straight away instead of a bare Connect button.
  const initiallyConnected = Boolean(
    output.setup_info?.user_readiness?.has_all_credentials,
  );

  // The persisted backend state above is a snapshot from the moment the
  // card was emitted.  On chat refresh that snapshot is stale — the user
  // may have completed sign-in in a prior session.  Re-fetch the live
  // cred list and OR it into ``connected`` so a previously-connected
  // server still renders the "Connected — Reconnect" pill after a
  // page reload.  We OR rather than override: once the user clicks
  // Connect successfully in this component, ``localConnected`` stays
  // true even if the live-cred query is briefly stale.
  const normalizedServer = normalizeMcpUrl(serverUrl);
  const tenantScope = useCopilotTenantScope();
  const credentialsScope = useOrgConnectionScope(
    "credentials",
    tenantScope.organizationId,
  );
  const {
    data: liveCredsRes,
    isFetchedAfterMount: liveCredsFetched,
    isError: liveCredsError,
  } = useGetV1ListCredentials({
    request: credentialsScope.request,
    query: {
      queryKey: credentialsScope.queryKey,
      enabled: credentialsScope.ready,
      select: (res) => (res.status === 200 ? res.data : null),
      // No staleTime — when this card mounts (e.g. immediately after the
      // backend's ``invalidate_mcp_credential`` deleted a stale row),
      // we want a fresh fetch.  A non-zero staleTime would let the
      // previously-cached "cred exists" override the post-invalidation
      // truth, briefly rendering "Connected" on a card whose
      // ``has_all_credentials=false`` snapshot is the authoritative
      // post-invalidation state.
      refetchOnMount: "always",
    },
  });
  // Tri-state, because "we don't know yet" must fall back to the persisted
  // snapshot rather than to disconnected. Unknown covers: this mount's fetch
  // hasn't landed (React Query keeps serving the previous cache until it
  // does, and that cache still lists rows the backend just invalidated), the
  // refetch settled but errored (stale data is still served), and a non-200
  // that ``select`` mapped to null.
  //
  // ``isFetchedAfterMount`` rather than ``isFetching``: this query key is
  // app-wide, so ``isFetching`` also goes true on window focus and on every
  // credential mutation elsewhere, blanking a genuinely connected card.
  // On an expert's card the account's own credential is not enough: only one
  // granted to the expert counts, so an ungranted one still offers Grant
  // access. The grant list follows the same tri-state rule as the cred list.
  const {
    data: expertGrants,
    isFetchedAfterMount: expertGrantsFetched,
    isError: expertGrantsError,
  } = useListExpertCredentials(
    expertGrant?.expertId ?? "",
    {
      query: {
        enabled: Boolean(expertGrant),
        select: (res) => okData(res) ?? [],
      },
    },
    undefined,
    { organizationId: tenantScope.organizationId, teamId: tenantScope.teamId },
  );
  const grantedIds = expertGrant
    ? new Set((expertGrants ?? []).map((grant) => grant.credential_id))
    : null;
  const serverCredentials = !Array.isArray(liveCredsRes)
    ? []
    : liveCredsRes.filter(
        (c) =>
          c.provider === "mcp" &&
          typeof c.host === "string" &&
          normalizeMcpUrl(c.host) === normalizedServer,
      );
  const liveCredential = serverCredentials.find(
    (c) => !grantedIds || grantedIds.has(c.id),
  );
  const grantsUnknown =
    Boolean(expertGrant) && (!expertGrantsFetched || expertGrantsError);
  const liveHasCred: boolean | "unknown" =
    !liveCredsFetched ||
    liveCredsError ||
    !Array.isArray(liveCredsRes) ||
    grantsUnknown
      ? "unknown"
      : Boolean(liveCredential);
  const storedCredential = liveCredential ?? serverCredentials[0];
  const storedManualAuthScheme: MCPAuthScheme = storedCredential
    ? storedCredential.mcp_auth_scheme === "basic"
      ? "basic"
      : "bearer"
    : catalogScheme;

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showManualToken, setShowManualToken] = useState(false);
  const [manualToken, setManualToken] = useState("");
  const {
    scheme: manualAuthScheme,
    selectScheme,
    detectSchemeFrom,
  } = useMCPAuthScheme(storedManualAuthScheme, manualToken);
  // ``localConnected`` is set ONLY when the user successfully completes
  // OAuth / manual-token in this component instance.  It is NOT seeded
  // from ``initiallyConnected`` — that path is handled via ``liveSays``
  // below.  Seeding from the persisted snapshot would shadow a later
  // ``liveHasCred=false`` (e.g. cred revoked) and keep the Connected
  // pill stuck.
  const [localConnected, setLocalConnected] = useState(false);
  // The chain sent this card's line; a later send must not repeat it.
  const [lineSent, setLineSent] = useState(false);
  // When Reconnect fails (or any in-card flow errors out), force the
  // not-connected branch even though the live cred row still exists —
  // otherwise ``liveHasCred=true`` would keep the pill rendered and the
  // user couldn't see the error banner or the manual-token input.  Reset
  // on the next attempt so the user can retry.
  const [forceDisconnected, setForceDisconnected] = useState(false);
  const oauthRequest = useRef<AbortController | null>(null);
  const [granting, setGranting] = useState(false);
  const grantInFlight = useRef(false);
  const [grantError, setGrantError] = useState<string | null>(null);
  const [failedGrantId, setFailedGrantId] = useState<string | null>(null);
  const grantableId = failedGrantId ?? expertGrant?.credentials[0]?.id ?? null;
  // Combined view:
  //   1. ``forceDisconnected`` (set by the catch block) wins.
  //   2. ``localConnected`` (just completed sign-in in this component) wins.
  //   3. Live API truth wins over the persisted snapshot — a true tells
  //      us the cred is there, a false tells us it isn't.
  //   4. When live state is unknown (loading/network/auth error), fall
  //      back to the persisted ``initiallyConnected`` snapshot rather
  //      than defaulting to disconnected.
  const liveSays = liveHasCred === "unknown" ? initiallyConnected : liveHasCred;
  // A rejected credential never counts as connected, whatever a stale cred
  // list says — only a sign-in completed in this card does.
  const connected =
    !forceDisconnected && (localConnected || (!rejection && liveSays));
  // Setter compatible with the existing call-sites — they only ever set
  // ``true`` after a successful flow or ``false`` to drop the pill.
  const setConnected = setLocalConnected;
  const retryMessage = retryInstruction ?? "I've connected. Please retry.";
  const owesLine = localConnected && !lineSent;

  useEffect(() => () => oauthRequest.current?.abort(), []);

  async function finish(credentialId: string | undefined) {
    if (expertGrant && credentialId) {
      if (grantInFlight.current) return;
      grantInFlight.current = true;
      setGranting(true);
      setGrantError(null);
      const ok = await grantToExpert(
        queryClient,
        expertGrant.expertId,
        credentialId,
        credentialsScope.request,
      ).finally(() => {
        grantInFlight.current = false;
        setGranting(false);
      });
      if (!ok) {
        setFailedGrantId(credentialId);
        setGrantError(
          "Connected, but could not grant access. Try Grant access again.",
        );
        return;
      }
    }
    setConnected(true);
    setLineSent(false);
    // Inside a tool chain the chain sends one reply for every card, this
    // one's line included.
    if (!chainActions) onSend(retryMessage);
  }

  function handleGrantExisting() {
    if (grantableId) void finish(grantableId);
  }

  function openTokenField() {
    setError(null);
    setGrantError(null);
    setShowManualToken(true);
    // Keep the field open even if the credential list lands afterwards with
    // a stored token; on Reconnect it replaces the Connected pill.
    setForceDisconnected(true);
  }

  async function handleConnect() {
    if (loading || oauthRequest.current) return;
    if (tokenOnly) {
      openTokenField();
      return;
    }
    const controller = new AbortController();
    oauthRequest.current = controller;
    const { signal } = controller;
    setError(null);
    setGrantError(null);
    setShowManualToken(false);
    setLoading(true);
    await connectOAuth(signal).finally(() => {
      if (oauthRequest.current === controller) {
        oauthRequest.current = null;
        if (!signal.aborted) setLoading(false);
      }
    });
  }

  async function connectOAuth(signal: AbortSignal) {
    const exchange = allProviders?.mcp?.mcpOAuthCallback;
    let isSignedIn = false;
    let isHandedOver = false;
    clearSignInFailure();
    try {
      const credential = await connectMCPOAuth({
        serverURL: serverUrl,
        signal,
        request: credentialsScope.request,
        exchange,
        beforeExchange: async () => {
          isHandedOver = true;
        },
      });
      signal.throwIfAborted();
      if ("reason" in credential) {
        setConnected(false);
        setForceDisconnected(true);
        if (credential.noOAuth) setShowManualToken(true);
        setError(credential.reason);
        return;
      }
      isSignedIn = true;
      clearSignInFailure();
      setForceDisconnected(false);
      await finish(credential.id);
    } catch (error: unknown) {
      if (signal.aborted) return;
      setConnected(false);
      setForceDisconnected(true);
      if (isSignedIn) {
        setError(getErrorMessage(error));
        return;
      }
      if (!isHandedOver) showSignInFailure(error, service, setError);
      else if (showHandedOverFailure(error, service, setError))
        readConnectionsAgain();
    }
  }

  async function handleManualToken(tokenArg?: string) {
    // Re-entrancy guard first — mirrors ``handleConnect`` so both flows
    // present the same shape to readers.  See the comment on
    // ``handleConnect``'s guard for the double-click race this prevents.
    if (loading) return;
    // Chain rows pass an already-prepared value; do not prepare it again.
    const token =
      tokenArg === undefined
        ? prepareMCPAuthCredential(manualToken, manualAuthScheme)
        : tokenArg.trim();
    if (!token) return;

    const invalid = validateMCPAuthCredential(
      token,
      detectMCPAuthScheme(token) ?? manualAuthScheme,
    );
    if (invalid) {
      setForceDisconnected(true);
      setError(invalid);
      return;
    }

    setLoading(true);
    setError(null);
    setGrantError(null);
    try {
      const credentialId = await storeManualToken(
        serverUrl,
        token,
        credentialsScope.request,
      );
      // Only clear the force-disconnect override AFTER the API confirms
      // the token was stored.  Clearing it before the await would let
      // ``liveHasCred=true`` (from an existing stale cred) re-render the
      // Connected pill while the request is still in flight, briefly
      // showing a false "Connected" state to the user.
      setForceDisconnected(false);
      await finish(credentialId);
    } catch (e: unknown) {
      // Keep the force-disconnect override on so the not-connected
      // branch (error banner + manual-token input) stays visible — an
      // existing ``liveHasCred=true`` would otherwise re-render the
      // Connected pill.
      setForceDisconnected(true);
      const err = e as Record<string, unknown>;
      setError(
        (typeof err?.message === "string" ? err.message : null) ||
          "Failed to save token. Please try again.",
      );
    }
    setLoading(false);
  }

  const handleConnectRef = useRef(handleConnect);
  const handleManualTokenRef = useRef(handleManualToken);
  const handleGrantRef = useRef(handleGrantExisting);
  const retryMessageRef = useRef(retryMessage);

  useEffect(() => {
    handleConnectRef.current = handleConnect;
    handleManualTokenRef.current = handleManualToken;
    handleGrantRef.current = handleGrantExisting;
    retryMessageRef.current = retryMessage;
  });

  // Inside a tool chain the card renders nothing itself — it registers an
  // MCP row with the chain's connectors table and stays mounted (hidden)
  // as the state machine driving that row's callbacks.
  useEffect(() => {
    if (!chainActions) return;
    chainActions.register(actionId, {
      id: actionId,
      ready: connected,
      // Only a sign-in completed here owes Otto a line; a server that was
      // already connected when the chat loaded stays silent.
      justConnected: owesLine,
      buildMessage: () => (owesLine ? retryMessageRef.current : null),
      onSent: () => setLineSent(true),
      mcp: {
        id: actionId,
        service,
        serverUrl,
        iconId: catalog?.icon_id ?? null,
        tokenOnly,
        setupInstructions,
        connected,
        loading,
        error: error ?? grantError,
        showManualToken,
        authScheme: manualAuthScheme,
        grantable: Boolean(grantableId),
        granting,
        onConnect: () => void handleConnectRef.current(),
        onUseToken: (token) => {
          setManualToken(token);
          void handleManualTokenRef.current(token);
        },
        onGrant: () => handleGrantRef.current(),
      },
    });
    return () => chainActions.unregister(actionId);
  }, [
    chainActions,
    actionId,
    connected,
    owesLine,
    loading,
    error,
    grantError,
    grantableId,
    granting,
    showManualToken,
    manualAuthScheme,
    serverUrl,
    service,
    catalog?.icon_id,
    tokenOnly,
    setupInstructions,
  ]);

  if (chainActions) return null;

  // Already-connected state.  Shown when the backend reports
  // ``has_all_credentials=true`` (model called with
  // ``surface_connect_card=true`` and creds already exist), or after the
  // user just completed a Connect flow in this component instance.  Always
  // expose Reconnect so the user can swap accounts.
  if (connected) {
    // No error banner here — any caught error flips ``forceDisconnected``
    // to true which forces ``connected=false``, so an error inside the
    // connected branch is unreachable.  The not-connected branch below
    // owns the error display.
    return (
      <div className="mt-2 grid gap-2">
        <div className="rounded-lg border border-success/40 bg-success-surface px-3 py-2 text-body text-success-foreground">
          Connected to {service}.{" "}
          <button
            type="button"
            onClick={handleConnect}
            disabled={loading}
            className="ml-1 underline underline-offset-2 hover:no-underline disabled:opacity-60"
          >
            {loading ? "Reconnecting…" : "Reconnect"}
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="mt-2 grid gap-2">
      <ContentMessage>{output.message}</ContentMessage>

      {rejection && <CredentialRejectionNotice rejection={rejection} />}

      <div className="rounded-2xl border bg-canvas p-4">
        {grantableId ? (
          <Button
            variant="primary"
            size="small"
            onClick={handleGrantExisting}
            disabled={granting || loading}
            className="mr-2"
          >
            {granting ? "Granting…" : "Grant access"}
          </Button>
        ) : null}
        {!(tokenOnly && showManualToken) && (
          <Button
            variant={grantableId ? "secondary" : "primary"}
            size="small"
            onClick={handleConnect}
            disabled={loading || granting}
          >
            {tokenOnly
              ? "Add token"
              : loading
                ? "Connecting…"
                : `Connect ${service}`}
          </Button>
        )}

        {(error || grantError) && (
          <div
            role="alert"
            aria-live="polite"
            className="mt-2 rounded-lg border border-error/30 bg-error-surface px-3 py-2 text-body text-error-foreground"
          >
            {error ?? grantError}
          </div>
        )}

        {showManualToken && (
          <div className="mt-3 grid gap-2">
            {setupInstructions && (
              <Text variant="small" leading="4" tone="muted">
                {setupInstructions}
              </Text>
            )}
            <MCPAuthSchemeField
              value={manualAuthScheme}
              onChange={selectScheme}
              disabled={loading}
              nameSuffix={service}
              className="grid gap-1"
              labelVariant="small"
              labelWeight="medium"
              labelTone="body"
              selectClassName="rounded border bg-canvas px-2 py-1.5 text-body"
            />
            <Text
              variant="small"
              weight="medium"
              leading="4"
              as="label"
              tone="body"
              htmlFor={manualTokenInputId}
            >
              {`${mcpAuthTokenLabel(manualAuthScheme)} for ${service}`}
            </Text>
            <Text
              variant="small"
              leading="4"
              tone="muted"
              id={manualTokenHintId}
            >
              {mcpAuthTokenHint(manualAuthScheme)}
            </Text>
            <div className="flex gap-2">
              <input
                id={manualTokenInputId}
                aria-describedby={manualTokenHintId}
                type="password"
                placeholder={mcpAuthTokenPlaceholder(manualAuthScheme)}
                value={manualToken}
                onChange={(e) => {
                  const nextToken = e.target.value;
                  setManualToken(nextToken);
                  detectSchemeFrom(nextToken);
                }}
                onKeyDown={(e) =>
                  isKey(e, "Enter") && !loading && handleManualToken()
                }
                className="flex-1 rounded border px-2 py-1 text-body"
              />
              <Button
                variant="secondary"
                size="small"
                onClick={() => handleManualToken()}
                disabled={loading || !manualToken.trim()}
              >
                {loading ? "Verifying…" : "Use Token"}
              </Button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
